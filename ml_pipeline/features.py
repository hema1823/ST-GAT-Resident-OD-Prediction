"""Shared feature engineering for training, evaluation and live inference.

Training, evaluation and the Django prediction view must all turn the same CSV
into exactly the same tensors — otherwise the model is served inputs it was
never trained on. Keeping that transformation in one module makes the
guarantee structural rather than a matter of discipline.

The transformation, end to end:

    raw rows (origin, destination, timestamp, flow)
        -> OD tensor      [T, N, N]
        -> node features  [T, N, 2]   (per zone: total outflow, total inflow)
        -> scaled         [T, N, 2]   (MinMax, fitted on the training data)
        -> sequences      X [S, N, SEQ_LEN, 2], y [S, N, PRED_LEN]

where T = time steps, N = zones, S = sliding-window samples.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

from ml_pipeline import config


# ── Graph helpers ─────────────────────────────────────────────────────────────
def load_graph(path: Path = config.GRAPH_PKL) -> nx.DiGraph:
    """Load the pickled zone graph produced by graph_builder.py."""
    with open(path, 'rb') as f:
        return pickle.load(f)


def zone_index(graph: nx.DiGraph) -> tuple[list[str], dict[str, int]]:
    """Return zones in a stable sorted order plus a name -> row-index map.

    Sorting matters: the node order defines which row of every tensor belongs
    to which zone, and it has to be identical at train and inference time.
    """
    zones = sorted(graph.nodes())
    return zones, {z: i for i, z in enumerate(zones)}


def build_edge_index(graph: nx.DiGraph, zone_to_idx: dict[str, int]) -> torch.Tensor:
    """Convert graph edges into the [2, num_edges] COO tensor PyG expects."""
    edges = [(zone_to_idx[u], zone_to_idx[v]) for u, v in graph.edges()]
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


# ── Tensor construction ───────────────────────────────────────────────────────
def build_od_tensor(df: pd.DataFrame, zone_to_idx: dict[str, int]) -> np.ndarray:
    """Build the [T, N, N] origin-destination tensor from long-format rows.

    Uses one vectorised numpy scatter instead of a per-row Python loop: with
    ~1.6 M rows the loop version takes minutes, this takes under a second.

    Rows referencing zones that are not graph nodes are dropped.
    """
    num_nodes = len(zone_to_idx)

    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')

    df['origin_idx'] = df['origin_zone'].map(zone_to_idx)
    df['dest_idx'] = df['dest_zone'].map(zone_to_idx)
    df = df.dropna(subset=['origin_idx', 'dest_idx'])
    df['origin_idx'] = df['origin_idx'].astype(int)
    df['dest_idx'] = df['dest_idx'].astype(int)

    # factorize(sort=True) numbers the distinct timestamps in chronological
    # order in one pass. Building a dict of timestamp -> index instead risks a
    # type mismatch between numpy datetime64 keys and pandas Timestamp lookups.
    time_codes, time_steps = pd.factorize(df['timestamp'], sort=True)
    df['time_idx'] = time_codes

    od = np.zeros((len(time_steps), num_nodes, num_nodes), dtype=np.float32)
    od[df['time_idx'].values, df['origin_idx'].values, df['dest_idx'].values] = df['od_flow'].values
    return od


def node_features(od_tensor: np.ndarray) -> np.ndarray:
    """Reduce the OD tensor to two interpretable features per zone per step.

    Channel 0 is outflow (row sum: trips leaving the zone) and channel 1 is
    inflow (column sum: trips arriving). This turns an N x N problem into an
    N x 2 one, which is what makes a 20-node graph network tractable.

    Returns an array of shape [T, N, 2].
    """
    return np.stack([od_tensor.sum(axis=2), od_tensor.sum(axis=1)], axis=2)


def make_sequences(
    features: np.ndarray,
    seq_len: int = config.SEQ_LEN,
    pred_len: int = config.PRED_LEN,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut the scaled feature series into sliding input/target windows.

    Each sample looks `seq_len` steps back and predicts the next `pred_len`
    outflow values (channel 0) for every zone.

    Returns X of shape [S, N, seq_len, 2] and y of shape [S, N, pred_len] —
    the node-first layout the STGAT module consumes.
    """
    total_steps = features.shape[0]
    num_samples = total_steps - seq_len - pred_len
    if num_samples <= 0:
        raise ValueError(
            f'Not enough time steps ({total_steps}) for seq_len={seq_len} '
            f'and pred_len={pred_len}.'
        )

    x_windows = np.stack([features[i:i + seq_len] for i in range(num_samples)])
    y_windows = np.stack(
        [features[i + seq_len:i + seq_len + pred_len, :, 0] for i in range(num_samples)]
    )

    # [S, T, N, C] -> [S, N, T, C]   and   [S, T, N] -> [S, N, T]
    x = torch.tensor(x_windows, dtype=torch.float32).permute(0, 2, 1, 3)
    y = torch.tensor(y_windows, dtype=torch.float32).permute(0, 2, 1)
    return x, y


def scale(features: np.ndarray, scaler) -> np.ndarray:
    """Apply a fitted MinMaxScaler while preserving the [T, N, 2] shape."""
    t, n, c = features.shape
    return scaler.transform(features.reshape(-1, c)).reshape(t, n, c)


def inverse_scale_outflow(values: np.ndarray, scaler) -> np.ndarray:
    """Map scaled outflow predictions back to trip counts.

    The scaler was fitted on two columns, so the inflow column is padded with
    zeros before the inverse transform and discarded afterwards.
    """
    flat = np.asarray(values).reshape(-1)
    padded = np.column_stack([flat, np.zeros_like(flat)])
    return scaler.inverse_transform(padded)[:, 0].reshape(np.asarray(values).shape)


def chronological_split(
    x: torch.Tensor, y: torch.Tensor, train_fraction: float = config.TRAIN_SPLIT
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split samples by time, never at random.

    A random split would let the model see future time steps during training
    and leak them into the held-out score, so the earliest `train_fraction` of
    the windows is used for fitting and the most recent remainder for testing.
    """
    split = int(train_fraction * len(x))
    return x[:split], x[split:], y[:split], y[split:]


def load_scaler(path: Path = config.SCALER_PKL):
    """Load the MinMaxScaler fitted during training."""
    with open(path, 'rb') as f:
        return pickle.load(f)
