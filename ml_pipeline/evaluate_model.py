"""Stage 5 — score the trained model on the held-out period.

The evaluation window is the final 20% of the timeline, reconstructed with the
same chronological split used during training, so these numbers describe
performance on data the model never saw.

Metrics follow the thesis: MSE, MAE and RMSE. They are reported twice —

  * in scaled units (0-1), directly comparable to the training loss;
  * in trips, obtained by inverting the MinMax transform, which is the number
    a transport planner can actually interpret.

Output: dataset/evaluation_metrics.json

Run from the project root:
    python -m ml_pipeline.evaluate_model
"""

import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from ml_pipeline import config, features as feat
from ml_pipeline.stgat_model import STGAT


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return MSE, MAE and RMSE for flattened prediction arrays."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        'mse': mse,
        'mae': float(mean_absolute_error(y_true, y_pred)),
        'rmse': float(np.sqrt(mse)),
    }


def main() -> None:
    config.require(config.MODEL_PTH, config.META_JSON, config.SCALER_PKL,
                   config.GRAPH_PKL, config.CLEAN_CSV)

    with open(config.META_JSON) as f:
        meta = json.load(f)
    scaler = feat.load_scaler()
    graph = feat.load_graph()
    zones, zone_to_idx = feat.zone_index(graph)
    edge_index = feat.build_edge_index(graph, zone_to_idx)

    seq_len = meta['seq_len']
    pred_len = meta['pred_len']

    # ── Rebuild the exact tensors training used ───────────────────────────────
    print('Rebuilding evaluation tensors...')
    df = pd.read_csv(config.CLEAN_CSV)
    node_feats = feat.scale(feat.node_features(feat.build_od_tensor(df, zone_to_idx)), scaler)
    x, y = feat.make_sequences(node_feats, seq_len, pred_len)
    _, x_test, _, y_test = feat.chronological_split(x, y)
    print(f'Held-out samples: {len(x_test)} (of {len(x)} total)')

    # ── Load the best checkpoint ──────────────────────────────────────────────
    model = STGAT(
        in_channels=config.IN_CHANNELS,
        hidden_channels=meta.get('hidden_channels', config.HIDDEN_CHANNELS),
        out_channels=pred_len,
        num_heads=meta.get('num_heads', config.NUM_HEADS),
        dropout=meta.get('dropout', config.DROPOUT),
    )
    model.load_state_dict(torch.load(config.MODEL_PTH, map_location='cpu'))
    model.eval()

    # ── Predict ───────────────────────────────────────────────────────────────
    predictions = []
    with torch.no_grad():
        for i in range(len(x_test)):
            predictions.append(model(x_test[i], edge_index).numpy())

    y_pred = np.asarray(predictions)
    y_true = y_test.numpy()

    scaled = compute_metrics(y_true.reshape(-1), y_pred.reshape(-1))
    trips = compute_metrics(
        feat.inverse_scale_outflow(y_true, scaler).reshape(-1),
        feat.inverse_scale_outflow(y_pred, scaler).reshape(-1),
    )

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'=' * 52}")
    print('  ST-GAT Model Evaluation (held-out 20%)')
    print(f"{'=' * 52}")
    print(f"  {'':<6}{'scaled (0-1)':>18}{'trips':>18}")
    print(f"  {'MSE':<6}{scaled['mse']:>18.6f}{trips['mse']:>18.2f}")
    print(f"  {'MAE':<6}{scaled['mae']:>18.6f}{trips['mae']:>18.2f}")
    print(f"  {'RMSE':<6}{scaled['rmse']:>18.6f}{trips['rmse']:>18.2f}")
    print(f"{'=' * 52}")

    with open(config.METRICS_JSON, 'w') as f:
        json.dump({
            'scaled': scaled,
            'trips': trips,
            'test_samples': len(x_test),
            'num_zones': len(zones),
            'seq_len': seq_len,
            'pred_len': pred_len,
        }, f, indent=2)
    print(f'Metrics saved to: {config.METRICS_JSON}')


if __name__ == '__main__':
    main()
