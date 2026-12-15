from django.db import models


class OperationLog(models.Model):
    created_at = models.DateTimeField(auto_now_add=True)
    session_key = models.CharField(max_length=64, db_index=True)
    barrier_level = models.CharField(max_length=16, blank=True, default="")
    budget_mode = models.CharField(max_length=16, blank=True, default="")
    event_name = models.CharField(max_length=64)
    path_and_query = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.created_at:%Y-%m-%d %H:%M:%S} | {self.session_key[:8]} | {self.event_name}"