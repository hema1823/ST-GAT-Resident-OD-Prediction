"""Root URL configuration.

Every feature lives in its own Django app and is mounted under a prefix:

    /accounts/        authentication, registration, dashboard
    /visualization/   folium map + traffic-flow charts
    /prediction/      ST-GAT inference form and results
    /analytics/       daily / weekly / seasonal trend charts
    /admin-panel/     staff-only data, training and user management
    /reports/         CSV and PDF export
    /django-admin/    Django's built-in admin site

See docs/WEB_APP.md for the full route table.
"""

from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.shortcuts import redirect
from django.urls import include, path

urlpatterns = [
    path('django-admin/', admin.site.urls),
    path('accounts/', include('accounts.urls')),
    path('visualization/', include('visualization.urls')),
    path('prediction/', include('prediction.urls')),
    path('analytics/', include('analytics.urls')),
    path('admin-panel/', include('admin_panel.urls')),
    path('reports/', include('reports.urls')),
    path('', lambda request: redirect('login'), name='home'),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
