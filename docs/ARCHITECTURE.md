# Architecture

The project has two halves that meet at one directory.

```
                    RESEARCH PIPELINE                          WEB APPLICATION
                 (offline, run by hand)                      (online, per request)

  ┌──────────────────────────────┐                      ┌──────────────────────────┐
  │ 1. generate_dataset.py       │                      │  accounts/     login     │
  │    simulate OD records       │                      │  visualization/  map     │
  └──────────────┬───────────────┘                      │  analytics/    trends    │
                 │ od_signaling_data.csv                │  prediction/   forecast  │
                 │ zone_metadata.csv                    │  reports/      export    │
  ┌──────────────▼───────────────┐                      │  admin_panel/  manage    │
  │ 2. dtw_cleaner.py            │                      └────────────┬─────────────┘
  │    drop anomalous days       │                                   │
  └──────────────┬───────────────┘                                   │ reads
                 │ od_cleaned.csv                                    │
  ┌──────────────▼───────────────┐         ┌───────────────────┐     │
  │ 3. graph_builder.py          │────────▶│                   │◀────┘
  │    weighted zone graph       │  road_  │    dataset/       │
  └──────────────┬───────────────┘  graph  │                   │
                 │                  .pkl   │  the only shared  │
  ┌──────────────▼───────────────┐         │  surface between  │
  │ 4. train_stgat.py            │────────▶│  the two halves   │
  │    fit the network           │  .pth   │                   │
  └──────────────┬───────────────┘  .pkl   └───────────────────┘
                 │                  .json
  ┌──────────────▼───────────────┐
  │ 5. evaluate_model.py         │
  │    score on held-out data    │
  └──────────────────────────────┘
```

## Why the split

Training is slow, stateful and occasional. Serving is fast, stateless and
continuous. Keeping them apart means a Django request never triggers training,
and the pipeline can be re-run without touching the web application.

They communicate only through files in `dataset/` — never by importing each
other's logic — with one deliberate exception described below.

## The one shared import: `ml_pipeline.features`

`prediction/services.py` imports `ml_pipeline.features`, the same module
`train_stgat.py` uses to turn raw rows into tensors.

This is intentional, and it is the most important structural decision in the
codebase. If inference built its own tensors, the two implementations could
drift — a transposed axis, a different scaler, a changed window length — and
the model would silently be fed inputs it was never fitted on. The predictions
would still *look* plausible. Sharing the module makes train/serve consistency
structural rather than a matter of remembering.

The original code had exactly this duplication, in three places.

## Pipeline stages

| Stage | Module | Reads | Writes |
|---|---|---|---|
| 1 | `generate_dataset.py` | — | `od_signaling_data.csv`, `zone_metadata.csv` |
| 2 | `dtw_cleaner.py` | `od_signaling_data.csv` | `od_cleaned.csv` |
| 3 | `graph_builder.py` | `od_cleaned.csv`, `zone_metadata.csv` | `road_graph.pkl` |
| 4 | `train_stgat.py` | `od_cleaned.csv`, `road_graph.pkl` | `best_stgat.pth`, `scaler.pkl`, `model_meta.json` |
| 5 | `evaluate_model.py` | all of the above | `evaluation_metrics.json` |

Each stage calls `config.require(...)` first, so running one out of order
produces an instruction rather than a traceback:

```
ERROR: required file(s) not found:
  - .../dataset/od_cleaned.csv

Run the pipeline from the project root, in order:
  python -m ml_pipeline.generate_dataset
  ...
```

## Django application

One app per functional module of the thesis:

| App | Responsibility | Key files |
|---|---|---|
| `core` | Settings, root URLs, artefact access | `settings.py`, `urls.py`, `datasets.py` |
| `accounts` | Login, registration, roles, dashboard | `views.py`, `models.py` |
| `visualization` | Folium map, heat layer, hourly flow | `views.py` |
| `prediction` | ST-GAT inference | `views.py`, `services.py` |
| `analytics` | Daily / weekly / seasonal trends | `views.py` |
| `admin_panel` | Datasets, training logs, metrics, users | `views.py`, `models.py` |
| `reports` | CSV and PDF export | `views.py` |

### Layering inside `prediction`

```
  views.py       parse the form, render the template, persist results
     │
     ▼
  services.py    load the checkpoint (cached), build tensors, run the model
     │
     ▼
  ml_pipeline/   features.py (shared) + stgat_model.py (the network)
```

Views stay thin. A view that also loaded checkpoints and reshaped tensors
would be impossible to test without an HTTP request, and the model would be
re-read from disk on every submission.

### `core/datasets.py`

Every view that reads a pipeline artefact goes through this module. It solves
two problems the original code had:

- **Paths were relative.** `pd.read_csv("dataset/od_cleaned.csv")` only works
  if the server happens to be started from the project root. Paths are now
  absolute, derived from `settings.DATASET_DIR`.
- **Missing files produced tracebacks.** A fresh checkout with no data now
  raises `PipelineArtifactMissing` carrying the exact command that produces
  the file, which the view turns into a flash message.

## Configuration

Nothing secret is committed. `core/settings.py` reads every environment-specific
value from the environment, with development defaults that let the project run
immediately after cloning:

| Variable | Default | Purpose |
|---|---|---|
| `DJANGO_SECRET_KEY` | insecure placeholder | Session signing |
| `DJANGO_DEBUG` | `True` | Debug mode |
| `DJANGO_ALLOWED_HOSTS` | `localhost,127.0.0.1` | Permitted hosts |
| `DB_ENGINE` | `sqlite` | `sqlite` or `mysql` |
| `DB_NAME` / `DB_USER` / `DB_PASSWORD` / `DB_HOST` / `DB_PORT` | — | MySQL connection |
| `DATASET_DIR` | `<root>/dataset` | Where artefacts live |

Copy `.env.example` to `.env` to set them locally; `.env` is git-ignored.

Pipeline hyper-parameters are separate, in `ml_pipeline/config.py` — they
describe the experiment, not the deployment, so they belong in version control.
