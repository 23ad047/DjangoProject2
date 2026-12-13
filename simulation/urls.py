from django.urls import path
from . import views

urlpatterns = [
    # path('', views.simulation_view, name='dashboard'),
    path('', views.step1_view, name='step1'),         # 1ページ目
    path('family-plan/', views.family_plan_view, name='family_plan'),
    path('dashboard/', views.simulation_view, name='dashboard'), # 3ページ目
    path('investment-plan/', views.investment_plan_view, name='investment_plan'),
    path('real-estate-plan/', views.real_estate_plan_view, name='real_estate_plan'),
    path('insurance-plan/', views.insurance_plan_view, name='insurance_plan'),
]