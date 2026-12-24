from django.contrib import admin

from .models import BatchJob, ModelVersion, Prediction, PredictionCategory


class CategoryInline(admin.TabularInline):
    model = PredictionCategory
    extra = 0
    can_delete = False
    readonly_fields = ("name", "probability", "threshold", "flagged")

    def has_add_permission(self, request, obj=None):
        return False


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):
    """Stored results are records of what a model returned; administrators can review and filter them but not edit them."""
    list_display = ("id", "owner", "model_id", "language", "outcome_label", "probability", "status", "human_review_recommended", "batch", "created_at")
    list_filter = ("model_id", "language", "scored", "is_toxic", "status", "human_review_recommended", "created_at", "model_version")
    search_fields = ("input_text", "owner__email", "owner__username", "row_ref")
    date_hierarchy = "created_at"
    list_select_related = ("owner", "batch", "model_version")
    readonly_fields = [f.name for f in Prediction._meta.fields]
    inlines = [CategoryInline]
    list_per_page = 50

    @admin.display(description="Outcome")
    def outcome_label(self, obj):
        return obj.get_outcome_display()

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False


@admin.register(BatchJob)
class BatchJobAdmin(admin.ModelAdmin):
    list_display = ("id", "owner", "filename", "model_id", "status", "total_rows", "valid_rows", "invalid_rows", "scored_rows", "created_at")
    list_filter = ("status", "model_id", "created_at")
    search_fields = ("filename", "owner__email", "owner__username")
    date_hierarchy = "created_at"
    list_select_related = ("owner",)
    readonly_fields = [f.name for f in BatchJob._meta.fields]

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False


@admin.register(ModelVersion)
class ModelVersionAdmin(admin.ModelAdmin):
    list_display = ("model_id", "candidate", "model_version", "manifest_sha256", "first_seen_at")
    list_filter = ("model_id", "candidate")
    search_fields = ("candidate", "model_version", "manifest_sha256")
    readonly_fields = [f.name for f in ModelVersion._meta.fields]

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False
