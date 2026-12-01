from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard_view, name='dashboard'),
    path('upload/', views.upload_view, name='upload'),
    path('switch-model/', views.switch_model_view, name='switch_model'),
    path('export-csv/', views.export_anomalies_csv, name='export_csv'),
    path('single-test/', views.single_predict_view, name='single_predict'),
    path('about/', views.about_view, name='about'),
    path('api/detect/', views.live_api_view, name='api_detect'),
]
