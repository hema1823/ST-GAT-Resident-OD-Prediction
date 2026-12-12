"""Read-only access to the artefacts produced by the ML pipeline.

Views across several apps need the same CSV files. Loading them through this
module instead of calling `pd.read_csv("dataset/...")` inline fixes two real
problems:

  * paths are absolute, built from settings.DATASET_DIR, so a view works no
    matter which directory the server was started from;
  * a missing artefact raises `PipelineArtifactMissing` with an instruction on
    how to produce it, rather than a bare FileNotFoundError traceback.

The web application never writes here — generating data is the pipeline's job.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from django.conf import settings


class PipelineArtifactMissing(FileNotFoundError):
    """Raised when a view needs an artefact the pipeline has not produced."""


# Which command regenerates each artefact, used to build the error message.
_PRODUCED_BY = {
    'od_signaling_data.csv': 'python -m ml_pipeline.generate_dataset',
    'zone_metadata.csv': 'python -m ml_pipeline.generate_dataset',
    'od_cleaned.csv': 'python -m ml_pipeline.dtw_cleaner',
    'road_graph.pkl': 'python -m ml_pipeline.graph_builder',
    'best_stgat.pth': 'python -m ml_pipeline.train_stgat',
    'scaler.pkl': 'python -m ml_pipeline.train_stgat',
    'model_meta.json': 'python -m ml_pipeline.train_stgat',
}


def artifact_path(filename: str) -> Path:
    """Return the absolute path of a pipeline artefact, checking it exists."""
    path = Path(settings.DATASET_DIR) / filename
    if not path.exists():
        command = _PRODUCED_BY.get(filename, 'python -m ml_pipeline.run_pipeline')
        raise PipelineArtifactMissing(
            f'{filename} not found in {settings.DATASET_DIR}. '
            f'Generate it from the project root with: {command}'
        )
    return path


def load_cleaned_od() -> pd.DataFrame:
    """The DTW-cleaned origin-destination records."""
    return pd.read_csv(artifact_path('od_cleaned.csv'))


def load_zones() -> pd.DataFrame:
    """Zone coordinates and land-use types."""
    return pd.read_csv(artifact_path('zone_metadata.csv'))


def load_graph():
    """The pickled networkx graph of zones and travel relationships."""
    with open(artifact_path('road_graph.pkl'), 'rb') as f:
        return pickle.load(f)


def graph_exists() -> bool:
    """Check for the graph without raising — used by the admin status page."""
    return (Path(settings.DATASET_DIR) / 'road_graph.pkl').exists()
