"""Stage 1 — generate the synthetic mobile-signalling dataset.

Real cell-phone signalling records are personal data and could not be obtained
for this thesis, so the pipeline is demonstrated on a simulator that reproduces
the statistical structure such data is known to have:

  * bimodal daily demand — a morning peak (08:00-10:00) and a larger evening
    peak (17:00-19:00), with near-zero movement overnight;
  * a weekly cycle — weekend demand is ~40% lower than weekday demand;
  * a seasonal cycle — four multipliers covering winter, summer, monsoon and
    autumn, with the monsoon suppressing travel most;
  * distance decay — flow between two zones falls off exponentially with the
    distance between them, the standard gravity-model assumption;
  * count noise — the final flow is drawn from a Poisson distribution, which
    is the natural noise model for counts of discrete trips.

Output (written to `dataset/`):
    od_signaling_data.csv   one row per (timestamp, origin, destination)
    zone_metadata.csv       one row per zone: coordinates and land-use type

Run from the project root:
    python -m ml_pipeline.generate_dataset
"""

import numpy as np
import pandas as pd

from datetime import datetime, timedelta

from ml_pipeline import config

# Multiplier applied to the base flow depending on the time of day.
HOURLY_BASE_FLOW = {
    'night': 10,       # 00:00-06:00
    'morning_peak': 150,   # 08:00-10:00
    'midday': 80,      # 12:00-14:00
    'evening_peak': 180,   # 17:00-19:00
    'off_peak': 50,    # everything else
}

WEEKEND_FACTOR = 0.6
SEASON_FACTORS = {'winter': 0.85, 'summer': 1.1, 'monsoon': 0.75, 'autumn': 1.0}
DISTANCE_DECAY = 0.15  # larger value -> flows drop off faster with distance

ZONE_TYPES = ['residential', 'commercial', 'industrial', 'transit']
ZONE_TYPE_WEIGHTS = [0.4, 0.3, 0.2, 0.1]

START_DATE = datetime(2024, 1, 1)


def base_flow_for_hour(hour: float) -> int:
    """Return the average trip volume for a given hour of the day."""
    if 0 <= hour <= 6:
        return HOURLY_BASE_FLOW['night']
    if 8 <= hour <= 10:
        return HOURLY_BASE_FLOW['morning_peak']
    if 12 <= hour <= 14:
        return HOURLY_BASE_FLOW['midday']
    if 17 <= hour <= 19:
        return HOURLY_BASE_FLOW['evening_peak']
    return HOURLY_BASE_FLOW['off_peak']


def season_for_month(month: int) -> str:
    """Map a calendar month to one of four Indian seasons."""
    if month in (12, 1, 2):
        return 'winter'
    if month in (3, 4, 5):
        return 'summer'
    if month in (6, 7, 8):
        return 'monsoon'
    return 'autumn'


def build_zones(rng: np.random.Generator) -> dict[str, dict]:
    """Lay the zones out on a 5-column grid and assign each a land-use type."""
    zones = {}
    for i in range(config.NUM_ZONES):
        zones[f'Zone_{i:02d}'] = {
            'lat': config.BASE_LAT + (i // 5) * config.ZONE_SPACING_DEG,
            'lon': config.BASE_LON + (i % 5) * config.ZONE_SPACING_DEG,
            'type': rng.choice(ZONE_TYPES, p=ZONE_TYPE_WEIGHTS),
        }
    return zones


def generate() -> pd.DataFrame:
    """Simulate every origin-destination flow for the full study period."""
    rng = np.random.default_rng(config.RANDOM_SEED)
    zones = build_zones(rng)
    zone_ids = list(zones)

    records = []
    for day in range(config.NUM_DAYS):
        current_date = START_DATE + timedelta(days=day)
        is_weekend = current_date.weekday() >= 5
        season = season_for_month(current_date.month)

        weekend_factor = WEEKEND_FACTOR if is_weekend else 1.0
        season_factor = SEASON_FACTORS[season]

        for interval in range(config.INTERVALS_PER_DAY):
            hour = interval * 0.5  # 30-minute slots
            timestamp = current_date + timedelta(minutes=interval * 30)
            base = base_flow_for_hour(hour)

            for origin in range(config.NUM_ZONES):
                for dest in range(config.NUM_ZONES):
                    if origin == dest:
                        continue  # intra-zone trips are out of scope

                    distance_factor = np.exp(-DISTANCE_DECAY * abs(origin - dest))
                    expected = base * weekend_factor * season_factor * distance_factor
                    flow = rng.poisson(max(expected, 1))

                    origin_id, dest_id = zone_ids[origin], zone_ids[dest]
                    records.append({
                        'timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                        'date': current_date.strftime('%Y-%m-%d'),
                        'hour': int(hour),
                        'interval_id': interval,
                        'day_of_week': current_date.strftime('%A'),
                        'is_weekend': int(is_weekend),
                        'season': season,
                        'origin_zone': origin_id,
                        'dest_zone': dest_id,
                        'od_flow': flow,
                        'origin_lat': zones[origin_id]['lat'],
                        'origin_lon': zones[origin_id]['lon'],
                        'dest_lat': zones[dest_id]['lat'],
                        'dest_lon': zones[dest_id]['lon'],
                        'origin_type': zones[origin_id]['type'],
                        'dest_type': zones[dest_id]['type'],
                    })

    config.ensure_dataset_dir()
    df = pd.DataFrame(records)
    df.to_csv(config.RAW_CSV, index=False)

    pd.DataFrame(
        [{'zone_id': zid, **attrs} for zid, attrs in zones.items()]
    ).to_csv(config.ZONES_CSV, index=False)

    return df


def main() -> None:
    expected_rows = (
        config.NUM_DAYS
        * config.INTERVALS_PER_DAY
        * config.NUM_ZONES
        * (config.NUM_ZONES - 1)
    )
    print(
        f'Simulating {config.NUM_DAYS} days x {config.INTERVALS_PER_DAY} intervals '
        f'x {config.NUM_ZONES} zones (~{expected_rows:,} rows)...'
    )
    df = generate()
    print(f'\nDataset generated: {len(df):,} records')
    print(f'  OD records : {config.RAW_CSV}')
    print(f'  Zone table : {config.ZONES_CSV}')
    print('\nPreview:')
    print(df.head())


if __name__ == '__main__':
    main()
