# Dataset

## Where the data comes from

The data is **simulated**. Real mobile-signalling records are personal data
under telecom privacy regulation and were not obtainable for this thesis, so
[`ml_pipeline/generate_dataset.py`](../ml_pipeline/generate_dataset.py)
produces a synthetic corpus with the statistical structure such data is known
to have.

This is stated first, not in a footnote, because it determines what the results
mean. See [LIMITATIONS.md](LIMITATIONS.md).

## Scale

| Property | Value |
|---|---|
| Zones | 20 |
| Period | 90 days, from 2024-01-01 |
| Interval | 30 minutes (48 per day) |
| OD pairs | 380 (20 × 19, self-pairs excluded) |
| Rows | 90 × 48 × 380 ≈ **1.64 million** |
| Time steps | 4,320 |
| Random seed | 42 — the dataset is reproducible |

## Generation model

Flow for one origin–destination pair in one interval:

```
expected = base_flow(hour) × weekend_factor × season_factor × distance_factor
flow     = Poisson(max(expected, 1))
```

**Time of day** — bimodal, with the evening peak larger than the morning one:

| Period | Hours | Base flow |
|---|---|---|
| Night | 00:00–06:00 | 10 |
| Morning peak | 08:00–10:00 | 150 |
| Midday | 12:00–14:00 | 80 |
| Evening peak | 17:00–19:00 | 180 |
| Off-peak | all other hours | 50 |

**Day of week** — weekends are scaled by 0.6.

**Season** — winter 0.85, summer 1.1, monsoon 0.75, autumn 1.0. The monsoon
suppresses travel most, matching Indian urban mobility.

**Distance decay** — `exp(-0.15 × |origin_index - dest_index|)`, the standard
gravity-model assumption that nearby zones exchange more trips.

**Noise** — the final count is drawn from a Poisson distribution, the natural
noise model for counts of discrete events.

## Zone layout

Zones sit on a 5-column grid anchored at Vijayawada, India
(16.50°N, 80.64°E), spaced 0.02° (≈2 km) apart. Each is randomly assigned a
land-use type: residential 40%, commercial 30%, industrial 20%, transit 10%.

## File schemas

### `od_signaling_data.csv` / `od_cleaned.csv`

One row per (timestamp, origin, destination).

| Column | Type | Description |
|---|---|---|
| `timestamp` | datetime | Start of the 30-minute interval |
| `date` | date | Calendar date |
| `hour` | int | Hour of day, 0–23 |
| `interval_id` | int | Interval within the day, 0–47 |
| `day_of_week` | str | Monday … Sunday |
| `is_weekend` | int | 0 or 1 |
| `season` | str | winter / summer / monsoon / autumn |
| `origin_zone` | str | e.g. `Zone_03` |
| `dest_zone` | str | e.g. `Zone_11` |
| `od_flow` | int | **Target variable** — trips in this interval |
| `origin_lat`, `origin_lon` | float | Origin coordinates |
| `dest_lat`, `dest_lon` | float | Destination coordinates |
| `origin_type`, `dest_type` | str | Land-use types |

`od_cleaned.csv` has the identical schema with anomalous days removed.

### `zone_metadata.csv`

| Column | Type | Description |
|---|---|---|
| `zone_id` | str | `Zone_00` … `Zone_19` |
| `lat`, `lon` | float | Centroid coordinates |
| `type` | str | Land-use type |

## Artefacts in `dataset/`

| File | Written by | Contents |
|---|---|---|
| `od_signaling_data.csv` | stage 1 | Raw simulated records |
| `zone_metadata.csv` | stage 1 | Zone coordinates and types |
| `od_cleaned.csv` | stage 2 | After DTW cleaning |
| `road_graph.pkl` | stage 3 | `networkx.DiGraph`, edges weighted by mean flow |
| `scaler.pkl` | stage 4 | Fitted `MinMaxScaler` — required at inference |
| `best_stgat.pth` | stage 4 | Weights of the best-validation epoch |
| `model_meta.json` | stage 4 | Zone order, window sizes, loss history |
| `evaluation_metrics.json` | stage 5 | Held-out MSE, MAE, RMSE |

The directory is git-ignored: roughly 300 MB, fully reproducible from
`python -m ml_pipeline.run_pipeline`.

**Zone order matters.** `model_meta.json` records the sorted zone list that
defines which tensor row belongs to which zone. Inference reads it back rather
than re-deriving the order, so a graph rebuilt with different zones cannot
silently mismatch the checkpoint.

## From rows to tensors

Implemented once in [`ml_pipeline/features.py`](../ml_pipeline/features.py) and
shared by training, evaluation and the web application:

```
raw rows                          1.64 M rows, long format
  → OD tensor       [T, N, N]     4320 × 20 × 20
  → node features   [T, N, 2]     outflow (row sum), inflow (column sum)
  → scaled          [T, N, 2]     MinMax, fitted on the data
  → sequences       X [S, N, 12, 2], y [S, N, 6]
```

The OD tensor is built with a single vectorised numpy scatter rather than a
per-row loop. At 1.64 M rows the loop version takes minutes; this takes under
a second.

## Using real data instead

The pipeline will accept real records that match the schema above. Replace
stage 1 with your own loader writing `od_signaling_data.csv` and
`zone_metadata.csv`, then run stages 2–5 unchanged. Expect to revisit:

- `MIN_EDGE_FLOW` — the pruning threshold, which depends on absolute volumes;
- `OUTLIER_PERCENTILE` — tunable against real anomalies, unlike here;
- `SEQ_LEN` / `PRED_LEN` — if the sampling interval is not 30 minutes.
