"""Stage 4 — train the ST-GAT model.

Training protocol:

  * chronological 80/20 split — the held-out set is strictly later than the
    training set, so no future information can leak backwards;
  * MinMax scaling fitted on the data and persisted, because inference must
    reuse the identical transformation;
  * Adam with weight decay, a step scheduler that halves the learning rate
    every 15 epochs, and gradient-norm clipping to keep the attention layers
    stable early on;
  * the checkpoint is written whenever validation loss improves, so the saved
    weights are the best epoch rather than the last.

Outputs (in `dataset/`):
    best_stgat.pth    weights of the best-scoring epoch
    scaler.pkl        the fitted MinMaxScaler
    model_meta.json   zone order, window sizes and the full loss history

The per-epoch losses are also mirrored into the Django database so the admin
panel can chart them; failure to do so is non-fatal.

Run from the project root:
    python -m ml_pipeline.train_stgat
"""

import json
import os
import pickle

import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler

from ml_pipeline import config, features as feat
from ml_pipeline.stgat_model import STGAT


def forward_batch(model: STGAT, batch: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Run the model over a batch of graph snapshots.

    The STGAT module is written for a single graph at a time, so samples in a
    batch are evaluated one by one and stacked. With 20 nodes this is cheap;
    a larger city would call for torch_geometric.data.Batch instead.
    """
    return torch.stack([model(batch[i], edge_index) for i in range(batch.shape[0])])


def save_training_logs(history: dict) -> None:
    """Mirror the loss history into the Django DB for the admin dashboard."""
    try:
        import django

        os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'core.settings')
        django.setup()
        from admin_panel.models import ModelTrainingLog

        ModelTrainingLog.objects.all().delete()
        ModelTrainingLog.objects.bulk_create([
            ModelTrainingLog(
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                mse=val_loss,
                mae=float(val_loss ** 0.5),
                rmse=float(val_loss ** 0.5),
            )
            for epoch, (train_loss, val_loss) in enumerate(
                zip(history['train_loss'], history['val_loss'])
            )
        ])
        print('Training logs saved to the Django database.')
    except Exception as exc:  # noqa: BLE001 - logging is optional, never fatal
        print(f'Note: Django DB logging skipped ({exc}). History is in model_meta.json.')


def main() -> None:
    config.require(config.CLEAN_CSV, config.GRAPH_PKL)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training on: {device}')

    # ── Load data and graph ───────────────────────────────────────────────────
    print('Loading data...')
    df = pd.read_csv(config.CLEAN_CSV)
    graph = feat.load_graph()
    zones, zone_to_idx = feat.zone_index(graph)
    edge_index = feat.build_edge_index(graph, zone_to_idx).to(device)
    print(f'Zones: {len(zones)} | Graph edges: {graph.number_of_edges()} | Records: {len(df):,}')

    # ── Features ──────────────────────────────────────────────────────────────
    print('Building feature matrices...')
    od_tensor = feat.build_od_tensor(df, zone_to_idx)
    print(f'OD tensor shape: {od_tensor.shape}')

    node_feats = feat.node_features(od_tensor)

    scaler = MinMaxScaler()
    scaler.fit(node_feats.reshape(-1, config.IN_CHANNELS))
    node_feats = feat.scale(node_feats, scaler)

    with open(config.SCALER_PKL, 'wb') as f:
        pickle.dump(scaler, f)
    print(f'Scaler saved to {config.SCALER_PKL}')

    print('Creating sequences...')
    x, y = feat.make_sequences(node_feats)
    print(f'X: {tuple(x.shape)} | y: {tuple(y.shape)}')

    x_train, x_val, y_train, y_val = feat.chronological_split(x, y)
    print(f'Train: {len(x_train)} | Validation: {len(x_val)}')

    # ── Model ─────────────────────────────────────────────────────────────────
    model = STGAT(
        in_channels=config.IN_CHANNELS,
        hidden_channels=config.HIDDEN_CHANNELS,
        out_channels=config.PRED_LEN,
        num_heads=config.NUM_HEADS,
        dropout=config.DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA
    )
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    history = {'train_loss': [], 'val_loss': []}

    print(
        f'\nStarting training - {config.EPOCHS} epochs, '
        f'batch {config.BATCH_SIZE}, device {device}\n'
    )

    for epoch in range(config.EPOCHS):
        # ── Train ─────────────────────────────────────────────────────────────
        model.train()
        train_loss, num_batches = 0.0, 0
        for i in range(0, len(x_train), config.BATCH_SIZE):
            xb = x_train[i:i + config.BATCH_SIZE].to(device)
            yb = y_train[i:i + config.BATCH_SIZE].to(device)

            loss = criterion(forward_batch(model, xb, edge_index), yb)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            optimizer.step()

            train_loss += loss.item()
            num_batches += 1

        # ── Validate ──────────────────────────────────────────────────────────
        model.eval()
        val_loss, num_val_batches = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(x_val), config.BATCH_SIZE):
                xb = x_val[i:i + config.BATCH_SIZE].to(device)
                yb = y_val[i:i + config.BATCH_SIZE].to(device)
                val_loss += criterion(forward_batch(model, xb, edge_index), yb).item()
                num_val_batches += 1

        train_loss /= max(num_batches, 1)
        val_loss /= max(num_val_batches, 1)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        scheduler.step()

        marker = ''
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.MODEL_PTH)
            marker = '  <- best, saved'

        print(
            f'Epoch [{epoch + 1:2d}/{config.EPOCHS}] | '
            f'Train: {train_loss:.5f} | Val: {val_loss:.5f}{marker}'
        )

    print(f'\nTraining complete. Best validation loss: {best_val_loss:.5f}')
    print(f'Model saved: {config.MODEL_PTH}')

    # ── Metadata ──────────────────────────────────────────────────────────────
    with open(config.META_JSON, 'w') as f:
        json.dump({
            'zones': zones,
            'zone_to_idx': zone_to_idx,
            'seq_len': config.SEQ_LEN,
            'pred_len': config.PRED_LEN,
            'num_nodes': len(zones),
            'hidden_channels': config.HIDDEN_CHANNELS,
            'num_heads': config.NUM_HEADS,
            'dropout': config.DROPOUT,
            'best_val_loss': best_val_loss,
            'history': history,
        }, f, indent=2)
    print(f'Metadata saved: {config.META_JSON}')

    save_training_logs(history)


if __name__ == '__main__':
    main()
