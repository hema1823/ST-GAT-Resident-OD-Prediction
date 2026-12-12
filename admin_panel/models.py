"""Operational records for the administration panel.

These tables describe the *system*, not the city: what data was uploaded, how
training went, and how the deployment is configured.
"""

from django.db import models


class UploadedDataset(models.Model):
    """A signalling CSV uploaded through the admin panel."""

    name = models.CharField(max_length=200)
    file = models.FileField(upload_to='datasets/')
    uploaded_at = models.DateTimeField(auto_now_add=True)
    cleaned = models.BooleanField(default=False)  # True once DTW cleaning has been applied
    record_count = models.IntegerField(default=0)

    def __str__(self) -> str:
        return f'{self.name} ({self.record_count:,} rows)'


class ModelTrainingLog(models.Model):
    """One epoch of training, mirrored from train_stgat.py.

    The pipeline writes these rows so the admin panel can chart convergence
    without reading files off disk. MSE/MAE/RMSE are derived from the
    validation loss; authoritative held-out scores come from
    `python -m ml_pipeline.evaluate_model`.
    """

    epoch = models.IntegerField()
    train_loss = models.FloatField()
    val_loss = models.FloatField()
    mse = models.FloatField(default=0)
    mae = models.FloatField(default=0)
    rmse = models.FloatField(default=0)
    trained_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f'Epoch {self.epoch}: val {self.val_loss:.5f}'


class SystemConfig(models.Model):
    """Runtime key/value settings editable without a redeploy."""

    key = models.CharField(max_length=100, unique=True)
    value = models.TextField()
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return self.key
