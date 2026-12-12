"""ST-GAT inference for the web application.

Serving a trained model is not the same job as handling an HTTP request, so it
lives here rather than in views.py. The view parses the form and renders a
template; this module loads the checkpoint and produces a forecast.

The feature pipeline is imported from `ml_pipeline.features`, the same code
training uses. That is the point: if inference built its tensors separately,
the two could drift apart and the model would silently be fed inputs it was
never fitted on.

The model and its companions are cached after the first request — reloading a
checkpoint on every form submission would dominate the response time.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache

import pandas as pd

from core import datasets
from ml_pipeline import config

# PyTorch is imported inside the functions that need it, not at module level.
# Importing it costs several seconds and ~1 GB of address space, and the map,
# trends and report pages never touch the model — so `runserver` starts, and
# `manage.py check` passes, without paying for it.

# Each forecast step covers one dataset interval (30 minutes).
MINUTES_PER_STEP = 24 * 60 // config.INTERVALS_PER_DAY


@dataclass(frozen=True)
class ZoneForecast:
    """Predicted outflow for one zone at one horizon step."""

    zone: str
    step: int               # 1 = the next interval
    minutes_ahead: int
    predicted_outflow: float


@lru_cache(maxsize=1)
def _load_model_bundle():
    """Load and cache the checkpoint, scaler, graph and metadata.

    Cached for the lifetime of the process. Call `reload_model()` after
    retraining so the next request picks up the new weights.
    """
    import torch

    from ml_pipeline import features as feat
    from ml_pipeline.stgat_model import STGAT

    with open(datasets.artifact_path('model_meta.json')) as f:
        meta = json.load(f)

    graph = datasets.load_graph()
    zones, zone_to_idx = feat.zone_index(graph)
    edge_index = feat.build_edge_index(graph, zone_to_idx)

    with open(datasets.artifact_path('scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)

    model = STGAT(
        in_channels=config.IN_CHANNELS,
        hidden_channels=meta.get('hidden_channels', config.HIDDEN_CHANNELS),
        out_channels=meta['pred_len'],
        num_heads=meta.get('num_heads', config.NUM_HEADS),
        dropout=meta.get('dropout', config.DROPOUT),
    )
    model.load_state_dict(
        torch.load(datasets.artifact_path('best_stgat.pth'), map_location='cpu')
    )
    model.eval()

    return model, scaler, edge_index, zones, zone_to_idx, meta


def reload_model() -> None:
    """Drop the cached model so the next prediction uses fresh weights."""
    _load_model_bundle.cache_clear()


def predict_next_intervals() -> tuple[list[ZoneForecast], pd.Timestamp]:
    """Forecast outflow for every zone over the full horizon.

    The most recent `seq_len` intervals in the cleaned dataset are used as the
    input window, so the forecast always continues from the end of the
    available history.

    Returns the forecasts and the timestamp of the last observed interval.
    """
    import torch

    from ml_pipeline import features as feat

    model, scaler, edge_index, zones, zone_to_idx, meta = _load_model_bundle()
    seq_len, pred_len = meta['seq_len'], meta['pred_len']

    df = datasets.load_cleaned_od()
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Keep only the window the model needs, then build features exactly as
    # training did.
    recent_steps = sorted(df['timestamp'].unique())[-seq_len:]
    window = df[df['timestamp'].isin(recent_steps)]
    last_observed = pd.Timestamp(recent_steps[-1])

    node_feats = feat.scale(
        feat.node_features(feat.build_od_tensor(window, zone_to_idx)), scaler
    )
    # [T, N, C] -> [N, T, C], the node-first layout STGAT expects.
    x = torch.tensor(node_feats.transpose(1, 0, 2), dtype=torch.float32)

    with torch.no_grad():
        scaled_prediction = model(x, edge_index).numpy()   # [N, pred_len]

    trips = feat.inverse_scale_outflow(scaled_prediction, scaler)

    return [
        ZoneForecast(
            zone=zones[node],
            step=step + 1,
            minutes_ahead=(step + 1) * MINUTES_PER_STEP,
            predicted_outflow=round(float(trips[node, step]), 2),
        )
        for node in range(len(zones))
        for step in range(pred_len)
    ], last_observed


def forecast_for_step(forecasts: list[ZoneForecast], step: int = 1) -> list[dict]:
    """Zone ranking for a single horizon step, busiest first."""
    rows = [
        {'zone': f.zone, 'predicted_outflow': f.predicted_outflow}
        for f in forecasts if f.step == step
    ]
    return sorted(rows, key=lambda r: r['predicted_outflow'], reverse=True)


def horizon_for_zone(forecasts: list[ZoneForecast], zone: str, origin: pd.Timestamp) -> list[dict]:
    """The full forecast curve for one zone, with a timestamp per step."""
    return [
        {
            'step': f.step,
            'minutes_ahead': f.minutes_ahead,
            'valid_at': (origin + timedelta(minutes=f.minutes_ahead)).strftime('%Y-%m-%d %H:%M'),
            'predicted_outflow': f.predicted_outflow,
        }
        for f in sorted(forecasts, key=lambda f: f.step)
        if f.zone == zone
    ]
