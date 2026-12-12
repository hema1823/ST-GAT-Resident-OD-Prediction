"""Stage 2 — Dynamic Time Warping based data cleaning.

This is the cleaning contribution of the thesis. Mobile-signalling data is
noisy in a specific way: a zone's daily demand curve has a characteristic
*shape*, but individual days drift — a peak arrives twenty minutes late, a
handset hands over between towers, an outage flattens an hour. A plain
threshold on flow volume cannot tell a genuinely unusual day from a normal day
that is merely shifted in time.

Dynamic Time Warping compares two series by finding the lowest-cost alignment
between them, allowing the time axis to stretch locally. A day that has the
usual shape but is shifted earns a small DTW distance; a day whose shape is
genuinely wrong earns a large one. That is exactly the distinction needed here.

Algorithm, per origin-destination pair:

    1. Order the pair's flow series by time and cut it into whole days
       (48 half-hour intervals each).
    2. Build a reference day by taking the element-wise *median* across days.
       The median is used rather than the mean so that the outliers being
       searched for do not distort the template.
    3. Measure the DTW distance from every day to that template.
    4. Discard days whose distance exceeds the 95th percentile.

Pairs with fewer than one full day of observations are passed through
untouched — there is nothing to compare them against.

Input : dataset/od_signaling_data.csv
Output: dataset/od_cleaned.csv

Run from the project root:
    python -m ml_pipeline.dtw_cleaner
"""

import numpy as np
import pandas as pd
from dtaidistance import dtw

from ml_pipeline import config

OUTLIER_PERCENTILE = 95  # days above this DTW-distance percentile are dropped
MIN_OBSERVATIONS = 10    # below this, a pair is too short to judge


def _resolve_distance_fn():
    """Pick the fastest DTW implementation this installation actually has.

    `dtw.distance_fast` is a Cython extension and is an order of magnitude
    quicker, but the compiled library is missing from some wheels — notably
    pure-Python installs. Probing once here keeps the pipeline runnable
    everywhere instead of failing on the first OD pair.
    """
    try:
        dtw.distance_fast(np.zeros(2, dtype=np.double), np.zeros(2, dtype=np.double))
        return dtw.distance_fast, True
    except Exception:  # noqa: BLE001 - any failure means fall back
        return dtw.distance, False


DTW_DISTANCE, USING_C_LIBRARY = _resolve_distance_fn()


def clean_pair(series: np.ndarray, intervals_per_day: int) -> list[int] | None:
    """Return the indices to keep for one OD pair, or None to keep everything.

    Returning None (rather than the full index list) lets the caller skip
    re-slicing the dataframe when no cleaning applies.
    """
    if len(series) < intervals_per_day:
        return None

    num_days = len(series) // intervals_per_day
    days = series[:num_days * intervals_per_day].reshape(num_days, intervals_per_day)

    # Median across days: a shape that outliers cannot drag around.
    template = np.median(days, axis=0).astype(np.double)

    distances = np.array([
        DTW_DISTANCE(day.astype(np.double), template) for day in days
    ])
    if distances.size == 0:
        return None

    threshold = np.percentile(distances, OUTLIER_PERCENTILE)
    keep: list[int] = []
    for day_idx, distance in enumerate(distances):
        if distance <= threshold:
            start = day_idx * intervals_per_day
            keep.extend(range(start, start + intervals_per_day))
    return [i for i in keep if i < len(series)]


def clean_with_dtw(df: pd.DataFrame, intervals_per_day: int | None = None) -> pd.DataFrame:
    """Remove anomalous days from every OD time series in the dataframe."""
    intervals_per_day = intervals_per_day or config.INTERVALS_PER_DAY

    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')

    groups = df.groupby(['origin_zone', 'dest_zone'], sort=False)
    total = groups.ngroups
    backend = 'compiled C' if USING_C_LIBRARY else 'pure Python (slower)'
    print(f'Processing {total} OD pairs using the {backend} DTW backend...')

    cleaned_frames = []
    for idx, (_pair, group) in enumerate(groups, start=1):
        group = group.sort_values('timestamp')
        series = group['od_flow'].to_numpy(dtype=float)

        if len(series) < MIN_OBSERVATIONS:
            cleaned_frames.append(group)
        else:
            keep = clean_pair(series, intervals_per_day)
            cleaned_frames.append(group if keep is None else group.iloc[keep])

        if idx % 50 == 0:
            print(f'  Processed {idx}/{total} pairs...')

    return pd.concat(cleaned_frames).reset_index(drop=True)


def main() -> None:
    config.require(config.RAW_CSV)

    print(f'Loading dataset from: {config.RAW_CSV}')
    df = pd.read_csv(config.RAW_CSV)
    print(f'Loaded {len(df):,} records. Starting DTW cleaning...')

    cleaned = clean_with_dtw(df)
    cleaned.to_csv(config.CLEAN_CSV, index=False)

    removed = len(df) - len(cleaned)
    share = removed / len(df) * 100 if len(df) else 0
    print(f'\nDone. Cleaned dataset saved to: {config.CLEAN_CSV}')
    print(f'Records: {len(df):,} -> {len(cleaned):,} '
          f'({removed:,} anomalous rows removed, {share:.1f}%)')


if __name__ == '__main__':
    main()
