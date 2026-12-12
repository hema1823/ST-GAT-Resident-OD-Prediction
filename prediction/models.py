"""Persistence for prediction requests and their results.

Storing forecasts rather than recomputing them on demand gives the reports app
something stable to export and leaves an audit trail of what the model said
and when.
"""

from django.contrib.auth.models import User
from django.db import models


class ODPrediction(models.Model):
    """One forecast value: the flow predicted for a zone in a time interval.

    `dest_zone` holds the literal string "All" when the row represents a
    zone's total outflow rather than a specific origin-destination pair.
    """

    user = models.ForeignKey(User, on_delete=models.CASCADE)
    origin_zone = models.CharField(max_length=50)
    dest_zone = models.CharField(max_length=50)
    predicted_flow = models.FloatField()
    prediction_time = models.DateTimeField(auto_now_add=True)
    target_interval = models.CharField(max_length=50)
    confidence_score = models.FloatField(default=0.0)

    def __str__(self) -> str:
        return f'{self.origin_zone} -> {self.dest_zone}: {self.predicted_flow:.2f}'


class PredictionRequest(models.Model):
    """A queued batch forecast for a region over a time span.

    Reserved for the asynchronous batch mode described in the thesis; the
    interactive path writes ODPrediction rows directly. The dashboard counts
    rows with status='pending'.
    """

    STATUS_PENDING = 'pending'
    STATUS_RUNNING = 'running'
    STATUS_COMPLETE = 'complete'
    STATUS_FAILED = 'failed'
    STATUS_CHOICES = [
        (STATUS_PENDING, 'Pending'),
        (STATUS_RUNNING, 'Running'),
        (STATUS_COMPLETE, 'Complete'),
        (STATUS_FAILED, 'Failed'),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE)
    region = models.CharField(max_length=100)
    start_time = models.DateTimeField()
    end_time = models.DateTimeField()
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=STATUS_PENDING)
    created_at = models.DateTimeField(auto_now_add=True)
    result_file = models.FileField(upload_to='predictions/', blank=True, null=True)

    def __str__(self) -> str:
        return f'{self.region} [{self.status}]'
