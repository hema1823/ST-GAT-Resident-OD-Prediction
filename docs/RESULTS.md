# Results

## Reproducing them

```bash
python -m ml_pipeline.run_pipeline      # all five stages
python -m ml_pipeline.evaluate_model    # if the model is already trained
```

Scores are printed and written to `dataset/evaluation_metrics.json`:

```json
{
  "scaled": { "mse": ..., "mae": ..., "rmse": ... },
  "trips":  { "mse": ..., "mae": ..., "rmse": ... },
  "test_samples": ...,
  "num_zones": 20,
  "seq_len": 12,
  "pred_len": 6
}
```

This document deliberately does not hard-code numbers. The dataset is generated
on your machine, and a README that quotes metrics nobody can check is worse
than one that tells you how to produce them.

## What is being measured

| Property | Value |
|---|---|
| Evaluation set | The final 20% of the timeline, by time |
| Seen during training? | No — the split is chronological |
| Target | Per-zone outflow, 6 steps (3 hours) ahead |
| Predictions scored | `test_samples × 20 zones × 6 horizon steps` |

The metrics are reported in two units:

- **scaled (0–1)** — directly comparable to the training loss printed each
  epoch;
- **trips** — the MinMax transform inverted, which is the number a transport
  planner can interpret. An MAE of 4.2 trips means the forecast is off by about
  four trips per zone per half-hour.

Report the trips figure when describing the work to a non-specialist; report
the scaled figure when comparing against the loss curve.

## The three metrics

| Metric | Formula | Reads as |
|---|---|---|
| MSE | mean((y − ŷ)²) | Penalises large errors quadratically — sensitive to peak-hour misses |
| MAE | mean(\|y − ŷ\|) | Average error in the original units; robust to outliers |
| RMSE | √MSE | Back in the original units, still peak-sensitive |

MAE below RMSE indicates most predictions are close with a few larger misses —
typically the transitions into and out of peak hours, which is where the
problem is genuinely hardest.

## Training diagnostics

`model_meta.json` stores the full per-epoch loss history, and the admin panel
charts it at `/admin-panel/metrics/`. What to look for:

- **Validation tracking training, both falling** — healthy.
- **Validation flattening while training keeps falling** — overfitting; the
  best-validation checkpoint already guards against shipping it, but consider
  raising `DROPOUT` or lowering `EPOCHS`.
- **Both flat and high** — underfitting; raise `HIDDEN_CHANNELS` or the
  learning rate.
- **Visible steps every 15 epochs** — the `StepLR` scheduler halving the
  learning rate. Expected.

## Interpreting these numbers honestly

Three caveats belong with any number this pipeline produces:

1. **The data is synthetic.** The generator uses smooth multiplicative factors
   and Poisson noise. Real demand has strikes, weather, roadworks and events,
   none of which appear here. A low error on simulated data demonstrates the
   pipeline works end to end; it does not demonstrate the model would work on a
   real city.

2. **There is no baseline in this repository.** The thesis compares ST-GAT
   against ST-GCN, DMS, GMM, PSAM-CNN, ST-Transformer and COMD, but those are
   literature figures from their own papers and datasets — they are not
   re-implemented here. Nothing in this codebase establishes that ST-GAT beats
   them. The honest comparison to run first is a seasonal-naive baseline
   ("same interval, yesterday"), which on data this regular is a genuinely
   strong competitor.

3. **One run is not a result.** Weights are initialised randomly. A credible
   claim needs several seeds and a reported spread, not a single number.

See [LIMITATIONS.md](LIMITATIONS.md) for the full list and what addressing each
would involve.
