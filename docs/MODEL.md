# The ST-GAT model

## Why attention and not convolution

A graph convolutional network propagates information using a fixed adjacency
matrix: zone *j*'s influence on zone *i* is a constant, decided before training
by whoever built the graph.

Urban travel does not work that way. A residential zone drives a business
district hard at 09:00 and barely at all at 14:00. The *same* pair of zones has
a different relationship depending on the hour.

A graph attention layer computes the weight between two nodes from their
current features:

```
e_ij = LeakyReLU( aᵀ [ W h_i ‖ W h_j ] )          unnormalised attention
α_ij = softmax_j( e_ij )                          normalised over neighbours
h_i' = σ( Σ_j∈N(i) α_ij · W h_j )                 weighted aggregation
```

Because `h_i` and `h_j` are the features at *this* timestep, `α_ij` changes with
the input. The morning relationship and the afternoon relationship are learned
as different weightings of the same edge. That is the model's central claim.

**Multi-head attention.** Layer 1 runs 4 attention heads in parallel and
concatenates them, letting the layer attend to several neighbourhood patterns
at once (commuting, leisure, freight) instead of collapsing them into one.
Layer 2 uses a single head and averages, bringing the width back to
`hidden_channels` for the temporal stage.

## Why convolution and not recurrence for time

Within the 12-step window the model needs to recognise *shapes* — a ramp, a
plateau, a sharp peak — not to carry state across hundreds of steps. Dilated or
plain 1-D convolutions read the whole window in parallel; an LSTM would process
it sequentially for no gain at this length.

Two stacked layers with `kernel_size=3` give a receptive field of 5 intervals
(2.5 hours), so a single output position sees both a short burst and the
longer build-up around it.

## Shape walkthrough

For one sample, with `N` = 20 zones, `T` = 12 input steps, `H` = 64 hidden
units and a horizon of 6:

| Step | Operation | Shape |
|---|---|---|
| Input | outflow + inflow per zone per step | `[20, 12, 2]` |
| Per timestep *t* | `GATConv(2 → 64, heads=4, concat)` | `[20, 256]` |
| | `GATConv(256 → 64, heads=1, average)` | `[20, 64]` |
| Stack over *t* | channels before length, for `Conv1d` | `[20, 64, 12]` |
| Temporal | `Conv1d(64→64, k=3, pad=1)` ×2 + BatchNorm | `[20, 64, 12]` |
| Take last step | the most recent representation | `[20, 64]` |
| Output head | `Linear(64 → 6)` | `[20, 6]` |

The spatial encoder is applied with *shared weights* at every timestep — the
same question ("who influences this zone right now?") is asked twelve times,
and the answers differ because the inputs differ.

Taking only the final timestep is deliberate: after two convolutions with a
5-step receptive field it already summarises the window, and it keeps the
output head small.

## Why two features per node, not an N×N matrix

Predicting the full 20×20 OD matrix means 380 outputs per timestep from 90 days
of data. Reducing each zone to **outflow** (row sum) and **inflow** (column
sum) turns it into 20 nodes × 2 channels — a problem a graph network can
actually fit at this data scale.

The cost is stated plainly: the model forecasts *how much* demand a zone
generates and attracts, not the full matrix of who goes where. See
[LIMITATIONS.md](LIMITATIONS.md).

## DTW-based cleaning

The thesis's data-quality contribution, implemented in
[`ml_pipeline/dtw_cleaner.py`](../ml_pipeline/dtw_cleaner.py).

### The problem a threshold cannot solve

Signalling data is noisy in a particular way. A zone's daily demand curve has a
characteristic *shape*, but individual days drift: a peak arrives twenty
minutes late, a handset hands over between towers, an outage flattens an hour.

Compare two days point-by-point (Euclidean distance) and a normal day whose
peak is shifted by 30 minutes scores as badly as a genuinely broken one. Both
get discarded, or neither does.

### What DTW does instead

Dynamic Time Warping finds the lowest-cost alignment between two series while
allowing the time axis to stretch locally. A shifted-but-normal day aligns
cheaply; a day with the wrong shape does not, however it is aligned. That is
exactly the distinction needed.

### The procedure

For each of the 380 origin–destination pairs:

1. Order the flow series by time and cut it into whole days (48 intervals).
2. Build a reference day as the element-wise **median** across days. The
   median, not the mean — the outliers being searched for must not distort the
   template that identifies them.
3. Measure the DTW distance from every day to that template.
4. Discard days above the **95th percentile** of those distances.

Pairs with less than one full day of observations pass through untouched.

### Choosing the percentile

95 is a judgement call, not a derived constant. It assumes roughly 5% of days
are anomalous. The value is `OUTLIER_PERCENTILE` in `dtw_cleaner.py`; raising
it keeps more data, lowering it cleans more aggressively. On synthetic data
this trade-off cannot be tuned honestly — there is no ground truth about which
days are "really" anomalous.

## Training protocol

| Decision | Choice | Reason |
|---|---|---|
| Split | Chronological 80/20 | A random split lets the model see future intervals and leak them into the score. The test period is strictly later than training. |
| Scaling | MinMax, fitted once, persisted | Inference must reuse the identical transform — hence `scaler.pkl`. |
| Loss | MSE | Matches the primary reported metric. |
| Optimiser | Adam, lr 0.002, weight decay 1e-4 | Weight decay regularises the attention parameters. |
| Scheduler | StepLR, ×0.5 every 15 epochs | Large early steps, fine late ones. |
| Gradient clipping | Max norm 1.0 | Attention layers can produce large early gradients. |
| Checkpointing | Best validation loss, not last epoch | The final epoch is not necessarily the best one. |

All values are in [`ml_pipeline/config.py`](../ml_pipeline/config.py).

## Batching note

`STGAT.forward` handles one graph snapshot at a time, so `train_stgat.py`
loops over a batch and stacks the results:

```python
torch.stack([model(batch[i], edge_index) for i in range(batch.shape[0])])
```

With 20 nodes this is inexpensive. For a city-scale graph the right fix is
`torch_geometric.data.Batch`, which merges samples into one disconnected graph
and runs them in a single pass.
