"""Views for requesting an ST-GAT forecast and viewing the result.

The views stay thin: form handling and rendering here, model loading and
tensor work in `prediction/services.py`.
"""

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.shortcuts import redirect, render

from core.datasets import PipelineArtifactMissing, load_zones
from ml_pipeline import config

from . import services
from .models import ODPrediction

# Stored alongside each prediction. The current model outputs a point estimate
# with no uncertainty head, so this is a fixed placeholder rather than a
# calibrated probability — see docs/LIMITATIONS.md.
PLACEHOLDER_CONFIDENCE = 0.85


@login_required
def predict_view(request):
    """Render the prediction form, populated with the available zones."""
    try:
        zones = load_zones()['zone_id'].tolist()
    except PipelineArtifactMissing as exc:
        messages.error(request, str(exc))
        zones = []

    return render(request, 'prediction/predict.html', {
        'zones': zones,
        'seq_len_hours': config.SEQ_LEN * services.MINUTES_PER_STEP / 60,
        'pred_len_hours': config.PRED_LEN * services.MINUTES_PER_STEP / 60,
        'num_zones': config.NUM_ZONES,
    })


@login_required
def run_prediction(request):
    """Run inference and show the zone ranking plus the selected zone's curve."""
    if request.method != 'POST':
        return redirect('predict')

    origin = request.POST.get('origin_zone')
    target_time = request.POST.get('target_time', '')

    try:
        forecasts, last_observed = services.predict_next_intervals()
    except PipelineArtifactMissing as exc:
        messages.error(request, str(exc))
        return redirect('predict')

    ranking = services.forecast_for_step(forecasts, step=1)
    origin_curve = services.horizon_for_zone(forecasts, origin, last_observed)

    # Persist the first-step forecast so it can be exported later.
    ODPrediction.objects.bulk_create([
        ODPrediction(
            user=request.user,
            origin_zone=row['zone'],
            dest_zone='All',
            predicted_flow=row['predicted_outflow'],
            target_interval=target_time,
            confidence_score=PLACEHOLDER_CONFIDENCE,
        )
        for row in ranking
    ])

    return render(request, 'prediction/results.html', {
        'results': ranking,
        'origin': origin,
        'origin_curve': origin_curve,
        'last_observed': last_observed.strftime('%Y-%m-%d %H:%M'),
    })
