"""Staff-only administration: users, datasets, training logs and graph status.

Every view is wrapped in @staff_member_required, so a standard account cannot
reach any of them even by typing the URL directly.
"""

import json

from django.contrib import messages
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth.models import User
from django.shortcuts import get_object_or_404, redirect, render

from accounts.models import UserProfile
from core import datasets

from .models import ModelTrainingLog, UploadedDataset


@staff_member_required
def user_management(request):
    """List every account with role counts for the summary tiles."""
    users       = User.objects.all().order_by('-date_joined').select_related('userprofile')
    total       = users.count()
    active      = users.filter(is_active=True).count()
    admin_count = users.filter(is_staff=True).count()
    user_count  = users.filter(is_staff=False).count()

    return render(request, 'admin_panel/user_management.html', {
        'users':       users,
        'total':       total,
        'active':      active,
        'admin_count': admin_count,
        'user_count':  user_count,
    })


@staff_member_required
def toggle_user_status(request, user_id):
    """Activate or deactivate an account. Self-targeting is blocked so an
    administrator cannot lock themselves out of the panel."""
    user = get_object_or_404(User, id=user_id)
    if user == request.user:
        messages.error(request, "You cannot deactivate your own account.")
        return redirect('user_management')
    user.is_active = not user.is_active
    user.save()
    status = "activated" if user.is_active else "deactivated"
    messages.success(request, f"User '{user.username}' has been {status}.")
    return redirect('user_management')


@staff_member_required
def delete_user(request, user_id):
    """Permanently remove an account and everything it owns (cascade)."""
    user = get_object_or_404(User, id=user_id)
    if user == request.user:
        messages.error(request, "You cannot delete your own account.")
        return redirect('user_management')
    username = user.username
    user.delete()
    messages.success(request, f"User '{username}' has been deleted.")
    return redirect('user_management')


@staff_member_required
def change_user_role(request, user_id):
    """Promote or demote an account.

    This is the only path to staff status: registration always creates a
    standard user, so administrator access can only be granted by an existing
    administrator.
    """
    if request.method == 'POST':
        user = get_object_or_404(User, id=user_id)
        new_role = request.POST.get('role')
        if user == request.user:
            messages.error(request, "You cannot change your own role.")
            return redirect('user_management')
        profile, created = UserProfile.objects.get_or_create(user=user)
        profile.role = new_role
        profile.save()
        user.is_staff = (new_role == 'admin')
        user.save()
        messages.success(request, f"Role updated to '{new_role}' for '{user.username}'.")
    return redirect('user_management')


@staff_member_required
def data_management(request):
    """Upload a signalling CSV and record how many rows it contains."""
    if request.method == 'POST' and request.FILES.get('dataset'):
        import pandas as pd

        upload = request.FILES['dataset']
        record = UploadedDataset.objects.create(name=upload.name, file=upload)
        try:
            record.record_count = len(pd.read_csv(record.file.path))
            record.save()
            messages.success(request, f"Dataset '{upload.name}' uploaded successfully.")
        except Exception as exc:  # noqa: BLE001 - surface parse errors to the admin
            record.delete()
            messages.error(request, f"Could not read '{upload.name}' as CSV: {exc}")

    uploads = UploadedDataset.objects.all().order_by('-uploaded_at')
    return render(request, 'admin_panel/data_management.html', {'datasets': uploads})


@staff_member_required
def model_training(request):
    """Show the per-epoch loss history written by train_stgat.py."""
    logs = ModelTrainingLog.objects.all().order_by('epoch')
    return render(request, 'admin_panel/model_training.html', {'logs': logs})


@staff_member_required
def performance_metrics(request):
    """Plot training and validation loss alongside the final MSE/MAE/RMSE."""
    logs     = ModelTrainingLog.objects.all().order_by('epoch')
    last_log = logs.last()
    loss_data = {
        'epochs': list(logs.values_list('epoch', flat=True)),
        'train':  list(logs.values_list('train_loss', flat=True)),
        'val':    list(logs.values_list('val_loss', flat=True)),
    }
    metrics = {
        'mse':  round(last_log.mse,  6) if last_log else None,
        'mae':  round(last_log.mae,  6) if last_log else None,
        'rmse': round(last_log.rmse, 6) if last_log else None,
    }
    return render(request, 'admin_panel/metrics.html', {
        'loss_data': json.dumps(loss_data),
        'logs':      logs,
        'metrics':   metrics,
        'last_log':  last_log,
    })


@staff_member_required
def graph_config(request):
    """Report the structure of the graph the attention layers run on.

    Renders empty counts rather than failing when the pipeline has not been
    run yet, so the page is still reachable on a fresh checkout.
    """
    graph_info = {'nodes': 0, 'edges': 0, 'node_list': []}

    if datasets.graph_exists():
        graph = datasets.load_graph()
        graph_info = {
            'nodes':     graph.number_of_nodes(),
            'edges':     graph.number_of_edges(),
            'node_list': list(graph.nodes(data=True))[:10],
        }
    else:
        messages.info(
            request,
            'No graph found yet. Build it with: python -m ml_pipeline.graph_builder'
        )

    return render(request, 'admin_panel/graph_config.html', {'graph_info': graph_info})
