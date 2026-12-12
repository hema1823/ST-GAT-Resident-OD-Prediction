"""Temporal trend analysis.

Surfaces the three cycles the ST-GAT temporal branch is built to learn —
daily, weekly and seasonal — so a planner can see the patterns the model is
fitting rather than only its output.
"""

import json

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render

from core.datasets import PipelineArtifactMissing, load_cleaned_od

DAY_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


@login_required
def temporal_trends(request):
    """Average flow by hour of day, day of week and season."""
    try:
        df = load_cleaned_od()
    except PipelineArtifactMissing as exc:
        messages.error(request, str(exc))
        return redirect('dashboard')

    daily = df.groupby('hour')['od_flow'].mean().round(2).reset_index()

    # reindex keeps calendar order; groupby alone would sort alphabetically.
    weekly = (
        df.groupby('day_of_week')['od_flow'].mean().reindex(DAY_ORDER).round(2).reset_index()
    )

    seasonal = df.groupby('season')['od_flow'].mean().round(2).reset_index()

    chart = {
        'daily': {'labels': daily['hour'].tolist(), 'data': daily['od_flow'].tolist()},
        'weekly': {'labels': weekly['day_of_week'].tolist(), 'data': weekly['od_flow'].tolist()},
        'seasonal': {'labels': seasonal['season'].tolist(), 'data': seasonal['od_flow'].tolist()},
    }
    return render(request, 'analytics/trends.html', {'chart': json.dumps(chart)})
