# ST-GAT: Resident Origin–Destination Prediction from Mobile Signalling Data

A spatio-temporal graph attention network that forecasts urban travel demand,
delivered as a reproducible research pipeline and a working Django web
application.

> Bachelor's thesis project — *ST-GAT Resident OD Prediction Model Based on
> Mobile Signalling Data*. The full thesis document is in
> [`docs/thesis/`](docs/thesis/).

---

## The problem

Transport planners need to know, for each part of a city, how many people will
travel from where to where in the next few hours. That is the **origin–destination
(OD) prediction** problem, and it is hard for two reasons:

- **Spatial dependencies are dynamic.** A residential district drives demand in
  a business district at 09:00 and barely influences it at 14:00. Models built
  on a fixed adjacency matrix — graph *convolutional* networks — bake those
  relationships in as constants.
- **Temporal patterns are multi-scale.** Demand carries a daily rhythm, a
  weekly cycle and a seasonal trend simultaneously.

## The approach

ST-GAT handles each dimension with the mechanism suited to it:

| Dimension | Mechanism | What it buys |
|---|---|---|
| Spatial | Two **graph attention** layers (4 heads, then 1) | Attention weights between zones are computed from the input, so influence changes with the hour instead of being fixed in the adjacency matrix |
| Temporal | Two **1-D convolutions** over the time axis | A 5-interval receptive field captures short bursts and longer build-ups together |
| Data quality | **DTW-based cleaning** | Dynamic Time Warping separates a genuinely anomalous day from a normal day whose peak merely arrives late — a distinction a volume threshold cannot make |

Full derivation and shape-by-shape walkthrough: **[docs/MODEL.md](docs/MODEL.md)**.

---

## Repository map

```
ST-GAT-Resident-OD-Prediction/
├── ml_pipeline/              Research pipeline — five stages, run in order
│   ├── config.py             All paths and hyper-parameters, in one place
│   ├── generate_dataset.py   1. Simulate mobile-signalling OD records
│   ├── dtw_cleaner.py        2. Remove anomalous days using DTW
│   ├── graph_builder.py      3. Build the weighted zone graph
│   ├── features.py              Shared rows → tensors transformation
│   ├── stgat_model.py           The ST-GAT architecture
│   ├── train_stgat.py        4. Train, with a chronological split
│   ├── evaluate_model.py     5. Score on the held-out period
│   └── run_pipeline.py          Run every stage with one command
│
├── core/                     Django project: settings, URLs, dataset access
├── accounts/                 Authentication, roles, dashboard   (+ tests)
├── visualization/            Folium map and traffic-flow charts (+ tests)
├── prediction/               ST-GAT inference (views + services)
├── analytics/                Daily / weekly / seasonal trend analysis
├── admin_panel/              Staff-only data, training, users   (+ tests)
├── reports/                  CSV and PDF export                 (+ tests)
├── templates/                Bootstrap 5 interface
│
└── docs/                     Documentation (start with ARCHITECTURE.md)
```

---

## Quick start

Requires **Python 3.11 or 3.12** (PyTorch publishes no wheels for 3.13+).

```bash
git clone https://github.com/hema1823/ST-GAT-Resident-OD-Prediction.git
cd ST-GAT-Resident-OD-Prediction

python -m venv mobile_venv
mobile_venv\Scripts\activate          # Windows
# source mobile_venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Build the data and train the model — one command runs all five stages:

```bash
python -m ml_pipeline.run_pipeline
```

Then start the web application:

```bash
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

Open <http://127.0.0.1:8000/>. No database server is needed: the project
defaults to SQLite. To reproduce the thesis setup on MySQL, see
[docs/SETUP.md](docs/SETUP.md).

To verify the application without generating any data:

```bash
python manage.py test        # 26 tests, runs in seconds
```

Full instructions, including running the stages individually and the expected
runtime of each: **[docs/SETUP.md](docs/SETUP.md)**.

---

## What the application does

| Screen | Route | Purpose |
|---|---|---|
| Dashboard | `/accounts/dashboard/` | Prediction counts, uploads, last training run |
| Travel Map | `/visualization/map/` | Zone markers, demand heat layer, top 10 OD pairs |
| Traffic Flow | `/visualization/traffic/` | Average flow by hour of day |
| OD Prediction | `/prediction/` | Run ST-GAT inference, ranked zones + forecast curve |
| Trend Analysis | `/analytics/trends/` | Daily, weekly and seasonal patterns |
| Reports | `/reports/` | Export predictions as CSV or PDF |
| Admin Panel | `/admin-panel/` | Staff only: datasets, training logs, metrics, graph, users |

Two roles, mapped onto Django's `is_staff` flag. Registration always creates a
standard user; administrator rights are granted by an existing administrator.
Route-by-route detail: **[docs/WEB_APP.md](docs/WEB_APP.md)**.

---

## Model configuration

| Parameter | Value | Meaning |
|---|---|---|
| Zones (graph nodes) | 20 | Urban zones on a 5-column grid |
| Node features | 2 | Outflow and inflow per zone per interval |
| Input window | 12 intervals | 6 hours of history |
| Forecast horizon | 6 intervals | 3 hours ahead, in 30-minute steps |
| Hidden units | 64 | GAT and temporal-convolution width |
| Attention heads | 4 → 1 | Concatenated in layer 1, averaged in layer 2 |
| Dropout | 0.3 | Applied inside and between attention layers |
| Optimiser | Adam | lr 0.002, weight decay 1e-4, halved every 15 epochs |
| Epochs | 50 | Best-validation checkpoint is kept |
| Split | 80 / 20 | Chronological — the test period is strictly later |

Every value lives in [`ml_pipeline/config.py`](ml_pipeline/config.py); nothing
is duplicated across scripts.

## Results

`python -m ml_pipeline.evaluate_model` reports MSE, MAE and RMSE on the
held-out final 20% of the timeline, in both scaled units and trips, and writes
them to `dataset/evaluation_metrics.json`.

Because the metrics depend on the dataset you generate, this README does not
hard-code numbers — see [docs/RESULTS.md](docs/RESULTS.md) for how to produce
and read them, and what they do and do not establish.

## Scope and honest limitations

This project demonstrates a complete, working pipeline. Two things it is
**not**, stated plainly because reviewers deserve to know before reading the
code:

- The data is **simulated**, not real signalling records. Real mobile data is
  personal data and was not obtainable; the generator reproduces the known
  statistical structure (peak hours, weekly cycle, seasonality, distance decay,
  Poisson counts) but cannot stand in for field validation.
- The **baseline comparisons** discussed in the thesis (ST-GCN, DMS, GMM,
  PSAM-CNN, ST-Transformer, COMD) are a literature review, not re-implementations
  in this repository. No benchmark in this codebase establishes that ST-GAT
  beats them.

The full list, with what each would take to address:
**[docs/LIMITATIONS.md](docs/LIMITATIONS.md)**.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the pipeline and the web app fit together |
| [docs/MODEL.md](docs/MODEL.md) | ST-GAT architecture, DTW cleaning, design decisions |
| [docs/DATASET.md](docs/DATASET.md) | Schema, generation assumptions, artefacts |
| [docs/SETUP.md](docs/SETUP.md) | Installation, MySQL, troubleshooting |
| [docs/WEB_APP.md](docs/WEB_APP.md) | Routes, roles, data models |
| [docs/RESULTS.md](docs/RESULTS.md) | Reproducing and interpreting the metrics |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | What this project does not establish |

## Licence

Released under the MIT Licence — see [LICENSE](LICENSE).
