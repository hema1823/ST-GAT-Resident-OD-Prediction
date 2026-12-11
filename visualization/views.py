from django.shortcuts import render
from django.contrib.auth.decorators import login_required
import pandas as pd, json, os, folium
from folium.plugins import HeatMap

@login_required
def map_view(request):
    df = pd.read_csv("dataset/od_cleaned.csv")
    zones = pd.read_csv("dataset/zone_metadata.csv")

    m = folium.Map(location=[16.50, 80.64], zoom_start=13, tiles='CartoDB positron')

    # Add zone markers
    for _, row in zones.iterrows():
        color = {'residential':'blue','commercial':'red','industrial':'orange','transit':'green'}.get(row['type'],'gray')
        folium.CircleMarker(
            location=[row['lat'], row['lon']],
            radius=8, color=color, fill=True, fill_opacity=0.7,
            popup=f"<b>{row['zone_id']}</b><br>Type: {row['type']}"
        ).add_to(m)

    # Heatmap of flows
    heat_data = df.groupby(['origin_lat','origin_lon'])['od_flow'].mean().reset_index()
    HeatMap([[r['origin_lat'], r['origin_lon'], r['od_flow']] for _, r in heat_data.iterrows()]).add_to(m)

    map_html = m._repr_html_()
    
    # Top OD pairs
    top_od = df.groupby(['origin_zone','dest_zone'])['od_flow'].mean().nlargest(10).reset_index()
    top_od_list = top_od.to_dict('records')

    return render(request, 'visualization/map.html', {
        'map_html': map_html, 'top_od': top_od_list
    })

@login_required
def traffic_flow_view(request):
    df = pd.read_csv("dataset/od_cleaned.csv")
    # Hourly traffic trend
    hourly = df.groupby('hour')['od_flow'].mean().reset_index()
    chart_data = {'hours': hourly['hour'].tolist(), 'flows': hourly['od_flow'].tolist()}
    return render(request, 'visualization/traffic_flow.html', {'chart_data': json.dumps(chart_data)})
