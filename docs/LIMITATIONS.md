# Limitations and future work

Stated plainly, because a reviewer will find these anyway and it is better that
the author found them first.

## 1. The data is simulated

**What.** No real mobile-signalling records were used. The corpus comes from
[`generate_dataset.py`](../ml_pipeline/generate_dataset.py), which encodes
known structure — bimodal peaks, a weekly cycle, seasonality, distance decay,
Poisson counts.

**Why it matters.** The generator's assumptions and the model's inductive
biases point the same way. Real demand carries weather, incidents, events,
roadworks and construction; none appear here. Good scores confirm the pipeline
is correct, not that the model would transfer to a city.

**To address.** Obtain anonymised aggregated signalling data under a data-use
agreement, or substitute a public mobility dataset — NYC taxi trips, TfL
Oyster, or a bike-share feed — all of which have genuine OD structure.

## 2. No baselines are implemented

**What.** The thesis compares ST-GAT with ST-GCN, DMS, GMM, PSAM-CNN,
ST-Transformer and COMD. Those are figures reported in their own papers, on
their own datasets. None is re-implemented in this repository.

**Why it matters.** Numbers from different datasets are not comparable. This
codebase contains no evidence that ST-GAT outperforms any of them.

**To address, in increasing order of effort:**

1. **Seasonal-naive** — predict each interval from the same interval yesterday.
   Ten lines of code, and on data this regular a genuinely strong competitor.
   Any model that cannot beat it is not earning its complexity.
2. **Historical average** per (zone, hour, weekday).
3. **ST-GCN** — replace `GATConv` with `GCNConv`, change nothing else. This is
   the ablation that directly tests the thesis's central claim: does *learned*
   attention beat a *fixed* adjacency?
4. The published architectures, retrained on this dataset.

## 3. The model predicts marginals, not the OD matrix

**What.** Each zone is reduced to outflow and inflow. The model forecasts how
much demand a zone generates and attracts, not the 20×20 matrix of who travels
where.

**Why it matters.** The title says "OD prediction"; the implementation predicts
OD *marginals*. For capacity planning at a zone that is often enough, but it is
a weaker claim than the framing implies.

**To address.** Predict the full matrix (380 outputs per step — likely too many
for 90 days of data), or reconstruct it from the predicted marginals using
iterative proportional fitting against a historical seed matrix. The second is
the standard transport-planning approach and a natural next step.

## 4. Single run, single configuration

**What.** One training run, one seed, one set of hyper-parameters. No
confidence intervals, no sensitivity analysis.

**To address.** Train across 5+ seeds and report mean ± standard deviation.
Sweep `SEQ_LEN`, `HIDDEN_CHANNELS` and `NUM_HEADS`. Ablate the DTW cleaning
stage — it is presented as a contribution but its effect on final accuracy is
never measured.

## 5. The confidence score is a placeholder

**What.** `ODPrediction.confidence_score` is always 0.85, a constant in
`prediction/views.py`.

**Why it matters.** It appears in the interface as though it were a calibrated
probability. It is not.

**To address.** Either remove it, or produce a real interval — quantile
regression, MC-dropout at inference, or a deep ensemble.

## 6. DTW cleaning is unvalidated

**What.** The 95th-percentile threshold assumes ~5% of days are anomalous. On
synthetic data there is no ground truth about which days are "really"
anomalous, so the choice cannot be justified empirically.

**To address.** Inject known anomalies into the generator and measure precision
and recall of the cleaner. Then compare final accuracy with and without the
stage.

## 7. Engineering gaps

| Gap | Impact | Fix |
|---|---|---|
| Tests cover the web layer only | The pipeline and the model are unverified by tests | Add shape-contract tests for `features.py` and a one-epoch training smoke test |
| Batching loops over samples | Slow on larger graphs | `torch_geometric.data.Batch` |
| Training runs only from the CLI | The admin "Model Training" page displays logs but cannot start a run | Celery or `django-rq` task |
| CSVs re-read per request | Slow page loads on large data | Cache aggregates, or precompute into `analytics.MobilityPattern` |
| Uploaded datasets are stored but unused | The upload page implies a pipeline it does not trigger | Wire uploads into stage 2 |
| Graph is static | Fixed topology, as derived at build time | Learn or periodically rebuild the adjacency |

## What this project does establish

Being clear about the gaps is not the same as dismissing the work. It shows:

- a complete, reproducible ML pipeline from data generation to evaluation;
- a correct implementation of graph attention over a spatio-temporal problem,
  with a defensible rationale for every architectural choice;
- a genuine train/serve split in which inference reuses the exact feature code
  training used — a mistake many larger projects make;
- a working multi-user web application with role separation, visualisation and
  export, around the model rather than merely alongside it;
- a test suite that covers authorisation and data isolation, including an
  explicit regression test against privilege escalation through the signup
  form.

The honest next step is item 2.3 — swap `GATConv` for `GCNConv` and measure.
That single experiment would turn the thesis's central claim from a citation
into a result.
