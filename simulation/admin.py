from django.contrib import admin
from .models import OperationLog


@admin.register(OperationLog)
class OperationLogAdmin(admin.ModelAdmin):
    list_display = (
        "created_at",
        "session_key",
        "barrier_level",
        "budget_mode",
        "event_name",
        "path_and_query",
    )
    list_filter = ("barrier_level", "budget_mode", "event_name")
    search_fields = ("session_key", "path_and_query")
    readonly_fields = (
        "created_at",
        "session_key",
        "barrier_level",
        "budget_mode",
        "event_name",
        "path_and_query",
    )
    ordering = ("-created_at",)
