from django.urls import path
from . import views
urlpatterns = [
    path('map/', views.map_view, name='map'),
    path('traffic/', views.traffic_flow_view, name='traffic_flow'),
]
