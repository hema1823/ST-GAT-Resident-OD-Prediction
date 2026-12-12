"""Single source of truth for pipeline paths and hyper-parameters.

Every script in `ml_pipeline/` imports from here, so changing a window length
or an output location is a one-line edit instead of a search-and-replace.

The pipeline writes all artefacts into one directory (`dataset/` by default,
overridable with the DATASET_DIR environment variable so the Django app and
the scripts always agree on where things live).
"""

import os
from pathlib import Path

# ── Locations ─────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = Path(os.environ.get('DATASET_DIR', ROOT_DIR / 'dataset'))

# Stage 1 — synthetic signalling data (generate_dataset.py)
RAW_CSV = DATASET_DIR / 'od_signaling_data.csv'
ZONES_CSV = DATASET_DIR / 'zone_metadata.csv'

# Stage 2 — DTW-cleaned data (dtw_cleaner.py)
CLEAN_CSV = DATASET_DIR / 'od_cleaned.csv'

# Stage 3 — spatial graph (graph_builder.py)
GRAPH_PKL = DATASET_DIR / 'road_graph.pkl'

# Stage 4 — trained model and its companions (train_stgat.py)
MODEL_PTH = DATASET_DIR / 'best_stgat.pth'
SCALER_PKL = DATASET_DIR / 'scaler.pkl'
META_JSON = DATASET_DIR / 'model_meta.json'

# Stage 5 — test-set scores (evaluate_model.py)
METRICS_JSON = DATASET_DIR / 'evaluation_metrics.json'


# ── Dataset generation ────────────────────────────────────────────────────────
NUM_ZONES = 20              # graph nodes
NUM_DAYS = 90               # three months of history
INTERVALS_PER_DAY = 48      # one record every 30 minutes
RANDOM_SEED = 42            # fixed so the dataset is reproducible

# Geographic anchor of the synthetic grid (Vijayawada, India).
BASE_LAT, BASE_LON = 16.50, 80.64
ZONE_SPACING_DEG = 0.02     # ~2 km between neighbouring zones


# ── Graph construction ────────────────────────────────────────────────────────
MIN_EDGE_FLOW = 5.0         # OD pairs with a lower mean flow are not connected


# ── Model and training ────────────────────────────────────────────────────────
SEQ_LEN = 12                # input window: 12 x 30 min = 6 hours of history
PRED_LEN = 6                # forecast horizon: 6 x 30 min = 3 hours ahead
IN_CHANNELS = 2             # per-node features: [outflow, inflow]
HIDDEN_CHANNELS = 64        # GAT / temporal-conv width
NUM_HEADS = 4               # graph-attention heads
DROPOUT = 0.3

BATCH_SIZE = 128
EPOCHS = 50
LEARNING_RATE = 0.002
WEIGHT_DECAY = 1e-4
LR_STEP_SIZE = 15           # halve the learning rate every 15 epochs
LR_GAMMA = 0.5
GRAD_CLIP_NORM = 1.0
TRAIN_SPLIT = 0.8           # chronological split — the last 20% is held out


def ensure_dataset_dir() -> Path:
    """Create the artefact directory if it does not exist yet."""
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    return DATASET_DIR


def require(*paths: Path) -> None:
    """Exit with a helpful message if a pipeline stage has not been run yet.

    Keeping this in one place means every script fails the same readable way
    instead of raising a bare FileNotFoundError.
    """
    missing = [p for p in paths if not Path(p).exists()]
    if not missing:
        return

    import sys

    print('ERROR: required file(s) not found:')
    for p in missing:
        print(f'  - {p}')
    print('\nRun the pipeline from the project root, in order:')
    print('  python -m ml_pipeline.generate_dataset')
    print('  python -m ml_pipeline.dtw_cleaner')
    print('  python -m ml_pipeline.graph_builder')
    print('  python -m ml_pipeline.train_stgat')
    print('\nOr run every stage at once:  python -m ml_pipeline.run_pipeline')
    sys.exit(1)
