"""Authentication, registration and the landing dashboard.

Two roles exist, mapped onto Django's own `is_staff` flag:

    user   can view maps, trends, run predictions and export reports
    admin  additionally reaches /admin-panel/ (data, training, user management)

Registration always creates a standard user. Promotion is an administrator
action in the admin panel — letting the signup form grant its own staff access
would make the role check decorative.
"""

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError
from django.shortcuts import redirect, render

from .models import UserProfile


def login_view(request):
    """Authenticate a user and send them to the dashboard."""
    if request.user.is_authenticated:
        return redirect('dashboard')

    if request.method == 'POST':
        user = authenticate(
            request,
            username=request.POST.get('username'),
            password=request.POST.get('password'),
        )
        if user:
            login(request, user)
            return redirect('dashboard')
        # One generic message for both cases: naming which field was wrong
        # would let an attacker enumerate valid usernames.
        messages.error(request, 'Invalid username or password.')

    return render(request, 'accounts/login.html')


def register_view(request):
    """Create a standard account after validating the submitted credentials."""
    if request.user.is_authenticated:
        return redirect('dashboard')

    if request.method != 'POST':
        return render(request, 'accounts/register.html')

    username = (request.POST.get('username') or '').strip()
    email = (request.POST.get('email') or '').strip()
    password = request.POST.get('password1') or ''
    confirmation = request.POST.get('password2') or ''

    error = None
    if not username or not password:
        error = 'Username and password are required.'
    elif password != confirmation:
        error = 'Passwords do not match.'
    elif User.objects.filter(username__iexact=username).exists():
        error = 'Username already taken.'
    elif email and User.objects.filter(email__iexact=email).exists():
        error = 'Email already registered.'
    else:
        # Enforce the AUTH_PASSWORD_VALIDATORS configured in settings.py.
        try:
            validate_password(password)
        except ValidationError as exc:
            error = ' '.join(exc.messages)

    if error:
        messages.error(request, error)
        return render(request, 'accounts/register.html', {'username': username, 'email': email})

    user = User.objects.create_user(username=username, email=email, password=password)
    UserProfile.objects.create(user=user, role=UserProfile.ROLE_USER)

    messages.success(request, 'Account created. Please log in.')
    return redirect('login')


@login_required
def dashboard_view(request):
    """Summarise system activity for the signed-in user."""
    # Imported here rather than at module level to keep the app dependency
    # graph acyclic — prediction and admin_panel both reference accounts.
    from admin_panel.models import ModelTrainingLog, UploadedDataset
    from prediction.models import ODPrediction, PredictionRequest

    stats = {
        'total_predictions': ODPrediction.objects.count(),
        'pending_requests': PredictionRequest.objects.filter(
            status=PredictionRequest.STATUS_PENDING
        ).count(),
        'datasets_uploaded': UploadedDataset.objects.count(),
        'last_training': ModelTrainingLog.objects.order_by('epoch').last(),
    }
    return render(request, 'accounts/dashboard.html', {'stats': stats})


def logout_view(request):
    """End the session and return to the login page."""
    logout(request)
    return redirect('login')
