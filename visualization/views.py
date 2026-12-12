"""Map and traffic-flow views.

Answers the "where" question: which zones generate demand, which pairs carry
the heaviest flows, and how volume moves through the day.
"""

import json

import folium
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render
from folium.plugins import HeatMap

from core.datasets import PipelineArtifactMissing, load_cleaned_od, load_zones
from ml_pipeline import config

# Colour per land-use type, matched to the legend in the template.
ZONE_COLOURS = {
    'residential': 'blue',
    'commercial': 'red',
    'industrial': 'orange',
    'transit': 'green',
}

TOP_OD_PAIRS = 10


@login_required
def map_view(request):
    """Render a folium map: zone markers plus an origin-demand heat layer."""
    try:
        df = load_cleaned_od()
        zones = load_zones()
    except PipelineArtifactMissing as exc:
        messages.error(request, str(exc))
        return redirect('dashboard')

    # OpenStreetMap needs no API key; CartoDB basemaps now require one.
    city_map = folium.Map(
        location=[config.BASE_LAT, config.BASE_LON],
        zoom_start=13,
        tiles='OpenStreetMap',
    )

    for _, zone in zones.iterrows():
        folium.CircleMarker(
            location=[zone['lat'], zone['lon']],
            radius=8,
            color=ZONE_COLOURS.get(zone['type'], 'gray'),
            fill=True,
            fill_opacity=0.7,
            popup=f"<b>{zone['zone_id']}</b><br>Type: {zone['type']}",
        ).add_to(city_map)

    # Heat intensity = mean outbound flow observed at each origin location.
    origin_demand = df.groupby(['origin_lat', 'origin_lon'])['od_flow'].mean().reset_index()
    HeatMap(origin_demand.values.tolist()).add_to(city_map)

    top_pairs = (
        df.groupby(['origin_zone', 'dest_zone'])['od_flow']
        .mean()
        .nlargest(TOP_OD_PAIRS)
        .round(2)
        .reset_index()
    )

    return render(request, 'visualization/map.html', {
        'map_html': city_map._repr_html_(),
        'top_od': top_pairs.to_dict('records'),
    })


@login_required
def traffic_flow_view(request):
    """Chart the average flow for each hour of the day."""
    try:
        df = load_cleaned_od()
    except PipelineArtifactMissing as exc:
        messages.error(request, str(exc))
        return redirect('dashboard')

    hourly = df.groupby('hour')['od_flow'].mean().round(2).reset_index()

    return render(request, 'visualization/traffic_flow.html', {
        'chart_data': json.dumps({
            'hours': hourly['hour'].tolist(),
            'flows': hourly['od_flow'].tolist(),
        })
    })
