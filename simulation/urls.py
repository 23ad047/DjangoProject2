from django.urls import path
from . import views

urlpatterns = [
    # 通常バージョン（budget_mode="full"）
    path('', views.step1_view, name='step1'),
    path('family-plan/', views.family_plan_view, name='family_plan'),
    path('dashboard/', views.simulation_view, name='dashboard'),
    path('investment-plan/', views.investment_plan_view, name='investment_plan'),
    path('real-estate-plan/', views.real_estate_plan_view, name='real_estate_plan'),
    path('insurance-plan/', views.insurance_plan_view, name='insurance_plan'),

    # 簡略化バージョン（budget_mode="simple"）URL
    path('simple/', views.step1_view, {'default_mode': 'simple'}, name='step1_simple'),
    path('simple/family-plan/', views.family_plan_view, {'default_mode': 'simple'}, name='family_plan_simple'),
    path('simple/dashboard/', views.simulation_view, {'default_mode': 'simple'}, name='dashboard_simple'),
    path('simple/investment-plan/', views.investment_plan_view, {'default_mode': 'simple'}, name='investment_plan_simple'),
    path('simple/real-estate-plan/', views.real_estate_plan_view, {'default_mode': 'simple'}, name='real_estate_plan_simple'),
    path('simple/insurance-plan/', views.insurance_plan_view, {'default_mode': 'simple'}, name='insurance_plan_simple'),
]