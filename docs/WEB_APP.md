# Web application

A Django 5.2 application that makes the model and the data inspectable. It
implements the functional requirements from the thesis — six for users, six for
administrators.

## Roles

Two roles, both mapped onto Django's built-in `is_staff` flag:

| Role | Can reach | Granted by |
|---|---|---|
| **User** | Dashboard, map, traffic flow, prediction, trends, reports | Registration form |
| **Admin** | Everything above plus `/admin-panel/` | An existing administrator, or `createsuperuser` |

`is_staff` is the authoritative check — it is what `@staff_member_required`
reads. `UserProfile.role` is the human-readable label shown in the interface,
kept in step by `admin_panel.views.change_user_role`.

**Registration always creates a standard user.** The role cannot be chosen at
signup; a form that could grant its own staff access would make the permission
check decorative.

## Routes

### Public

| Route | View | Purpose |
|---|---|---|
| `/` | redirect | Sends visitors to the login page |
| `/accounts/login/` | `accounts.login_view` | Sign in |
| `/accounts/register/` | `accounts.register_view` | Create a standard account |

### Authenticated

| Route | View | Purpose |
|---|---|---|
| `/accounts/dashboard/` | `dashboard_view` | Prediction count, pending requests, uploads, last training epoch |
| `/accounts/logout/` | `logout_view` | End the session |
| `/visualization/map/` | `map_view` | Folium map: zone markers coloured by land use, demand heat layer, top 10 OD pairs |
| `/visualization/traffic/` | `traffic_flow_view` | Average flow by hour of day |
| `/prediction/` | `predict_view` | Prediction form |
| `/prediction/run/` | `run_prediction` | Run inference; ranked zones plus the selected zone's forecast curve |
| `/analytics/trends/` | `temporal_trends` | Daily, weekly and seasonal averages |
| `/reports/` | `export_view` | Preview the 50 most recent predictions |
| `/reports/csv/` | `download_csv` | Export all of the user's predictions |
| `/reports/pdf/` | `download_pdf` | Export the 20 most recent as PDF |

Report queries are filtered by `user=request.user`, so one account can never
download another's forecasts.

### Staff only

Every view below is wrapped in `@staff_member_required`.

| Route | View | Purpose |
|---|---|---|
| `/admin-panel/users/` | `user_management` | List accounts with role counts |
| `/admin-panel/users/toggle/<id>/` | `toggle_user_status` | Activate or deactivate |
| `/admin-panel/users/delete/<id>/` | `delete_user` | Remove an account |
| `/admin-panel/users/role/<id>/` | `change_user_role` | Promote or demote |
| `/admin-panel/data/` | `data_management` | Upload a signalling CSV |
| `/admin-panel/train/` | `model_training` | Per-epoch loss history |
| `/admin-panel/metrics/` | `performance_metrics` | Loss curve plus MSE / MAE / RMSE |
| `/admin-panel/graph/` | `graph_config` | Node and edge counts of the current graph |
| `/django-admin/` | Django admin | Raw model access |

Administrators cannot deactivate, delete or demote their own account — a guard
against locking the last administrator out.

## Data models

### `accounts.UserProfile`
One-to-one with `auth.User`. Holds `role` (`admin` / `user`) and `created_at`.

### `prediction.ODPrediction`
One forecast value: user, origin zone, destination zone, predicted flow, target
interval, confidence score, generation timestamp. `dest_zone` holds the literal
string `"All"` when the row is a zone's total outflow rather than a specific
pair.

### `prediction.PredictionRequest`
A queued batch forecast — region, time span, status
(`pending` / `running` / `complete` / `failed`), optional result file. Reserved
for the asynchronous mode described in the thesis; the interactive path writes
`ODPrediction` rows directly.

### `admin_panel.UploadedDataset`
An uploaded CSV: name, file, row count, upload time, cleaned flag.

### `admin_panel.ModelTrainingLog`
One row per epoch, mirrored from `train_stgat.py`: train loss, validation loss,
MSE, MAE, RMSE. Written so the admin panel can chart convergence without
reading files off disk.

> These MSE/MAE/RMSE values are derived from the validation loss, not a
> held-out evaluation. The authoritative scores come from
> `python -m ml_pipeline.evaluate_model`.

### `admin_panel.SystemConfig`
Key/value settings editable without a redeploy.

### `reports.ExportedReport`
Record of a generated report file.

### `analytics.MobilityPattern`
Aggregate mobility statistics per zone, date and hour. Defined for the
analytics module; the trend views currently compute their aggregates directly
from the cleaned CSV.

## Request flow for a prediction

```
POST /prediction/run/
  │
  ├─ prediction/views.py      read origin_zone and target_time from the form
  │     │
  │     ▼
  ├─ prediction/services.py   load checkpoint, scaler, graph, metadata (cached
  │     │                     after the first request)
  │     │                     take the last 12 intervals of od_cleaned.csv
  │     │                     build tensors via ml_pipeline.features
  │     │                     run the model, invert the scaling
  │     ▼
  ├─ ODPrediction.objects.bulk_create(...)      persist for later export
  │
  └─ render prediction/results.html             ranking + horizon curve
```

The model is cached in-process with `functools.lru_cache`; reloading a
checkpoint on every submission would dominate the response time. After
retraining, call `services.reload_model()` or restart the server to pick up
new weights.

## Tests

```bash
python manage.py test
```

| File | Covers |
|---|---|
| `accounts/tests.py` | Login, registration, password validation, duplicate usernames, and a regression test that a forged `role=admin` field cannot grant staff access |
| `admin_panel/tests.py` | Staff gating on every panel route, the self-protection guards, and role/`is_staff` staying in step |
| `reports/tests.py` | CSV and PDF generation, and that one account cannot download another's predictions |
| `visualization/tests.py` | Login requirements, and graceful redirect-with-message when pipeline artefacts are missing |

The suite uses a throwaway database and needs no generated data, so it runs on
a fresh clone.

## Templates

Bootstrap 5 with a fixed sidebar, extending `templates/base.html`. Admin links
in the sidebar are wrapped in `{% if user.is_staff %}` — presentation only; the
authorisation is enforced by the view decorators.

Charts use Chart.js; the map is rendered server-side by folium and embedded as
HTML.
