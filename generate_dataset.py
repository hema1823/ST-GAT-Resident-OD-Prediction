# generate_dataset.py
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os

np.random.seed(42)

# Define 20 urban zones (representing real city grid)
NUM_ZONES = 20
NUM_DAYS = 90  # 3 months of data
INTERVAL_MINUTES = 30  # 30-min intervals = 48 per day

zones = [f"Zone_{i:02d}" for i in range(NUM_ZONES)]

# Zone coordinates (lat/lon grid resembling a city like Vijayawada)
base_lat, base_lon = 16.50, 80.64
zone_coords = {
    f"Zone_{i:02d}": {
        "lat": base_lat + (i // 5) * 0.02,
        "lon": base_lon + (i % 5) * 0.02,
        "type": np.random.choice(["residential","commercial","industrial","transit"], p=[0.4,0.3,0.2,0.1])
    }
    for i in range(NUM_ZONES)
}

records = []
start_date = datetime(2024, 1, 1)

for day in range(NUM_DAYS):
    current_date = start_date + timedelta(days=day)
    is_weekend = current_date.weekday() >= 5
    season = "winter" if current_date.month in [12,1,2] else \
             "summer" if current_date.month in [3,4,5] else \
             "monsoon" if current_date.month in [6,7,8] else "autumn"

    for interval in range(48):  # 48 half-hour slots per day
        hour = interval * 0.5
        # Morning peak: 8-10 AM, Evening peak: 5-7 PM
        if 8 <= hour <= 10:
            base_flow = 150
        elif 17 <= hour <= 19:
            base_flow = 180
        elif 12 <= hour <= 14:
            base_flow = 80
        elif 0 <= hour <= 6:
            base_flow = 10
        else:
            base_flow = 50

        weekend_factor = 0.6 if is_weekend else 1.0
        season_factor = {"winter": 0.85, "summer": 1.1, "monsoon": 0.75, "autumn": 1.0}[season]

        timestamp = current_date + timedelta(minutes=interval * 30)

        for origin in range(NUM_ZONES):
            for dest in range(NUM_ZONES):
                if origin == dest:
                    continue
                # Distance-decay: nearby zones have higher flows
                dist = abs(origin - dest)
                dist_factor = np.exp(-0.15 * dist)

                flow = base_flow * weekend_factor * season_factor * dist_factor
                noise = np.random.poisson(max(flow, 1))
                
                records.append({
                    "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "date": current_date.strftime("%Y-%m-%d"),
                    "hour": int(hour),
                    "interval_id": interval,
                    "day_of_week": current_date.strftime("%A"),
                    "is_weekend": int(is_weekend),
                    "season": season,
                    "origin_zone": f"Zone_{origin:02d}",
                    "dest_zone": f"Zone_{dest:02d}",
                    "od_flow": noise,
                    "origin_lat": zone_coords[f"Zone_{origin:02d}"]["lat"],
                    "origin_lon": zone_coords[f"Zone_{origin:02d}"]["lon"],
                    "dest_lat": zone_coords[f"Zone_{dest:02d}"]["lat"],
                    "dest_lon": zone_coords[f"Zone_{dest:02d}"]["lon"],
                    "origin_type": zone_coords[f"Zone_{origin:02d}"]["type"],
                    "dest_type": zone_coords[f"Zone_{dest:02d}"]["type"],
                })

df = pd.DataFrame(records)
os.makedirs("dataset", exist_ok=True)
df.to_csv("dataset/od_signaling_data.csv", index=False)

# Save zone metadata
pd.DataFrame([
    {"zone_id": k, **v} for k, v in zone_coords.items()
]).to_csv("dataset/zone_metadata.csv", index=False)

print(f"Dataset generated: {len(df)} records")
print(df.head())
    