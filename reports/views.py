"""Export stored predictions as CSV or PDF.

Every query is filtered by `user=request.user`, so one account can never
download another account's forecasts.
"""

import csv

from django.contrib.auth.decorators import login_required
from django.http import HttpResponse
from django.shortcuts import render
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from prediction.models import ODPrediction

PREVIEW_ROWS = 50   # shown on the export page
PDF_ROWS = 20       # included in the generated PDF

# PDF layout constants (points from the bottom-left corner of an A4 page).
PAGE_TOP = 800
LEFT_MARGIN = 50
LINE_HEIGHT = 18
BOTTOM_MARGIN = 50


@login_required
def export_view(request):
    """Preview the current user's most recent predictions."""
    predictions = (
        ODPrediction.objects.filter(user=request.user)
        .order_by('-prediction_time')[:PREVIEW_ROWS]
    )
    return render(request, 'reports/export.html', {'predictions': predictions})


@login_required
def download_csv(request):
    """Stream every prediction belonging to the user as a CSV attachment."""
    predictions = ODPrediction.objects.filter(user=request.user).order_by('-prediction_time')

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="od_predictions.csv"'

    writer = csv.writer(response)
    writer.writerow([
        'Origin Zone', 'Destination Zone', 'Predicted Flow',
        'Target Interval', 'Confidence', 'Prediction Time',
    ])
    for prediction in predictions:
        writer.writerow([
            prediction.origin_zone,
            prediction.dest_zone,
            prediction.predicted_flow,
            prediction.target_interval,
            prediction.confidence_score,
            prediction.prediction_time.strftime('%Y-%m-%d %H:%M:%S'),
        ])
    return response


@login_required
def download_pdf(request):
    """Render a short PDF summary of the user's latest predictions."""
    predictions = list(
        ODPrediction.objects.filter(user=request.user)
        .order_by('-prediction_time')[:PDF_ROWS]
    )

    response = HttpResponse(content_type='application/pdf')
    response['Content-Disposition'] = 'attachment; filename="od_report.pdf"'

    pdf = canvas.Canvas(response, pagesize=A4)
    pdf.setFont('Helvetica-Bold', 16)
    pdf.drawString(LEFT_MARGIN, PAGE_TOP, 'Urban OD Prediction Report')

    pdf.setFont('Helvetica', 11)
    y = PAGE_TOP - 40
    pdf.drawString(LEFT_MARGIN, y, f'Predictions included: {len(predictions)}')

    y -= 30
    pdf.drawString(LEFT_MARGIN, y, 'Origin -> Destination | Predicted Flow | Generated At')
    y -= LINE_HEIGHT

    for prediction in predictions:
        pdf.drawString(
            LEFT_MARGIN, y,
            f'{prediction.origin_zone} -> {prediction.dest_zone} | '
            f'{prediction.predicted_flow:.2f} | '
            f'{prediction.prediction_time.strftime("%Y-%m-%d %H:%M")}'
        )
        y -= LINE_HEIGHT
        if y < BOTTOM_MARGIN:
            pdf.showPage()
            pdf.setFont('Helvetica', 11)
            y = PAGE_TOP

    pdf.save()
    return response
