# Setup

## Requirements

- **Python 3.11 or 3.12.** PyTorch does not publish wheels for 3.13+, so
  `pip install torch` fails on newer interpreters. Check with `python -V`.
- ~2 GB disk for dependencies, ~300 MB for generated data.
- No database server required — SQLite is the default.
- A CUDA GPU is optional; training falls back to CPU automatically.

## Installation

```bash
git clone https://github.com/hema1823/ST-GAT-Resident-OD-Prediction.git
cd ST-GAT-Resident-OD-Prediction

python -m venv mobile_venv
mobile_venv\Scripts\activate          # Windows
# source mobile_venv/bin/activate     # macOS / Linux

pip install --upgrade pip
pip install -r requirements.txt
```

### If `torch-geometric` fails to install

Install PyTorch first, then the geometric extension:

```bash
pip install torch==2.10.0 torchvision==0.25.0
pip install torch-geometric==2.7.0
```

## Configuration (optional)

Everything has a working default. To change anything, copy the template:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

`.env` is git-ignored — never commit real credentials.

## Running the pipeline

All five stages at once:

```bash
python -m ml_pipeline.run_pipeline
```

Stages whose output already exists are skipped, so an interrupted run can
simply be restarted. Use `--force` to rebuild everything, or
`--from train` to resume at a specific stage.

Or run them individually, in this order:

```bash
python -m ml_pipeline.generate_dataset   # ~2 min   1.64 M rows
python -m ml_pipeline.dtw_cleaner        # ~5 min   380 OD pairs
python -m ml_pipeline.graph_builder      # ~10 s    20 nodes
python -m ml_pipeline.train_stgat        # 20-60 min CPU, ~5 min GPU
python -m ml_pipeline.evaluate_model     # ~2 min   MSE / MAE / RMSE
```

Timings are indicative, measured on a mid-range laptop CPU.

Run every command **from the project root** — `python -m` resolves packages
relative to the working directory.

## Running the web application

```bash
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

Open <http://127.0.0.1:8000/>. The superuser you created has `is_staff` set and
can reach the admin panel; accounts created through the registration form are
standard users.

The pipeline does not have to finish before the server starts — pages that need
missing artefacts show a message naming the command that produces them.

## Running the tests

```bash
python manage.py test
```

26 tests covering authentication, registration, authorisation, the
administrator self-protection guards, report isolation between accounts, and
graceful handling of missing pipeline artefacts. They use a throwaway test
database and need no generated data, so they run on a fresh clone in seconds.

To run one app's tests:

```bash
python manage.py test accounts
```

## Using MySQL instead of SQLite

To reproduce the thesis configuration:

```bash
pip install -r requirements-mysql.txt
```

In MySQL:

```sql
CREATE DATABASE urban_od_db CHARACTER SET utf8mb4;
```

In `.env`:

```
DB_ENGINE=mysql
DB_NAME=urban_od_db
DB_USER=root
DB_PASSWORD=your-password
DB_HOST=localhost
DB_PORT=3306
```

Then `python manage.py migrate`.

On Windows, `mysqlclient` needs the MySQL C connector to build. If it fails,
staying on SQLite costs nothing — no part of this project depends on a
MySQL-specific feature.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ERROR: required file(s) not found` | A pipeline stage has not run. The message lists the commands in order. |
| `PipelineArtifactMissing` flash message in the UI | Same cause, surfaced in the browser. Run the named command. |
| `No module named 'ml_pipeline'` | You are not in the project root. `cd` there and retry. |
| `No module named 'torch'` | The virtual environment is not active, or Python is 3.13+. |
| `django.db.utils.OperationalError` | MySQL is selected but not reachable. Check the `DB_*` values, or set `DB_ENGINE=sqlite`. |
| Training is very slow | Expected on CPU. Lower `EPOCHS` in `ml_pipeline/config.py` to smoke-test the pipeline. |
| `CUDA out of memory` | Lower `BATCH_SIZE` in `ml_pipeline/config.py`. |

## Production notes

The defaults are for development. Before exposing this on a network:

- set `DJANGO_DEBUG=False` and a real `DJANGO_SECRET_KEY`;
- list the real hostnames in `DJANGO_ALLOWED_HOSTS`;
- serve behind a WSGI server (gunicorn, uWSGI) rather than `runserver`;
- run `python manage.py collectstatic` and serve `staticfiles/` from the web
  server;
- serve over HTTPS and enable `SECURE_*` settings.
