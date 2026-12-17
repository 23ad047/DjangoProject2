from django.urls import path
from . import views

urlpatterns = [
    # 1. mid + full（標準・通常教養娯楽費）
    path('', views.step1_view, {'default_barrier': 'mid', 'default_mode': 'full'}, name='step1'),
    path('family-plan/', views.family_plan_view, {'default_barrier': 'mid', 'default_mode': 'full'}, name='family_plan'),
    path('dashboard/', views.simulation_view, {'default_barrier': 'mid', 'default_mode': 'full'}, name='dashboard'),
    path('investment-plan/', views.investment_plan_view, {'default_barrier': 'mid', 'default_mode': 'full'}, name='investment_plan'),
    path('real-estate-plan/', views.real_estate_plan_view, {'default_barrier': 'mid', 'default_mode': 'full'}, name='real_estate_plan'),
    path('insurance-plan/', views.insurance_plan_view, {'default_barrier': 'mid', 'default_mode': 'full'}, name='insurance_plan'),

    # 2. mid + simple（標準・簡略教養娯楽費）
    path('simple/', views.step1_view, {'default_barrier': 'mid', 'default_mode': 'simple'}, name='step1_simple'),
    path('simple/family-plan/', views.family_plan_view, {'default_barrier': 'mid', 'default_mode': 'simple'}, name='family_plan_simple'),
    path('simple/dashboard/', views.simulation_view, {'default_barrier': 'mid', 'default_mode': 'simple'}, name='dashboard_simple'),
    path('simple/investment-plan/', views.investment_plan_view, {'default_barrier': 'mid', 'default_mode': 'simple'}, name='investment_plan_simple'),
    path('simple/real-estate-plan/', views.real_estate_plan_view, {'default_barrier': 'mid', 'default_mode': 'simple'}, name='real_estate_plan_simple'),
    path('simple/insurance-plan/', views.insurance_plan_view, {'default_barrier': 'mid', 'default_mode': 'simple'}, name='insurance_plan_simple'),

    # 3. low + full（障壁低・通常教養娯楽費）
    path('low/', views.step1_view, {'default_barrier': 'low', 'default_mode': 'full'}, name='step1_low'),
    path('low/family-plan/', views.family_plan_view, {'default_barrier': 'low', 'default_mode': 'full'}, name='family_plan_low'),
    path('low/dashboard/', views.simulation_view, {'default_barrier': 'low', 'default_mode': 'full'}, name='dashboard_low'),
    path('low/investment-plan/', views.investment_plan_view, {'default_barrier': 'low', 'default_mode': 'full'}, name='investment_plan_low'),
    path('low/real-estate-plan/', views.real_estate_plan_view, {'default_barrier': 'low', 'default_mode': 'full'}, name='real_estate_plan_low'),
    path('low/insurance-plan/', views.insurance_plan_view, {'default_barrier': 'low', 'default_mode': 'full'}, name='insurance_plan_low'),

    # 4. low + simple（障壁低・簡略教養娯楽費）
    path('low/simple/', views.step1_view, {'default_barrier': 'low', 'default_mode': 'simple'}, name='step1_low_simple'),
    path('low/simple/family-plan/', views.family_plan_view, {'default_barrier': 'low', 'default_mode': 'simple'}, name='family_plan_low_simple'),
    path('low/simple/dashboard/', views.simulation_view, {'default_barrier': 'low', 'default_mode': 'simple'}, name='dashboard_low_simple'),
    path('low/simple/investment-plan/', views.investment_plan_view, {'default_barrier': 'low', 'default_mode': 'simple'}, name='investment_plan_low_simple'),
    path('low/simple/real-estate-plan/', views.real_estate_plan_view, {'default_barrier': 'low', 'default_mode': 'simple'}, name='real_estate_plan_low_simple'),
    path('low/simple/insurance-plan/', views.insurance_plan_view, {'default_barrier': 'low', 'default_mode': 'simple'}, name='insurance_plan_low_simple'),
]