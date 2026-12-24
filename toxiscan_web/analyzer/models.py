from django.conf import settings
from django.db import models

MODEL_CHOICES = [("A", "Model A"), ("B", "Model B"), ("C", "Model C")]
LANGUAGE_CHOICES = [("banglish", "Banglish"), ("bangla", "Bangla script"), ("mixed", "Mixed script"),
                    ("none", "No Bangla or Latin letters")]
OUTCOME_CHOICES = [("toxic", "Predicted toxic"), ("non_toxic", "Predicted non-toxic"), ("not_analysed", "Not analysed")]


class ModelVersion(models.Model):
    """The exact frozen model (by manifest hash) that produced a result. Created the first time a result carries it."""
    model_id = models.CharField(max_length=1, choices=MODEL_CHOICES)
    candidate = models.CharField(max_length=40, blank=True)              # B4cal / R9c / C3aug
    model_version = models.CharField(max_length=80, blank=True)          # from the runtime's own version block
    manifest_sha256 = models.CharField(max_length=64)
    first_seen_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["model_id", "-first_seen_at"]
        constraints = [models.UniqueConstraint(fields=["model_id", "manifest_sha256"], name="unique_model_manifest")]

    def __str__(self):
        return f"Model {self.model_id} {self.candidate} {self.model_version} ({self.manifest_sha256[:8]})"


class BatchJob(models.Model):
    class Status(models.TextChoices):
        PROCESSING = "processing", "Processing"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="batch_jobs")
    filename = models.CharField(max_length=200)
    model_id = models.CharField(max_length=1, choices=MODEL_CHOICES)
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PROCESSING, db_index=True)
    total_rows = models.PositiveIntegerField(default=0)
    valid_rows = models.PositiveIntegerField(default=0)
    invalid_rows = models.PositiveIntegerField(default=0)
    scored_rows = models.PositiveIntegerField(default=0)
    unscored_rows = models.PositiveIntegerField(default=0)
    # Invalid rows are kept, never dropped: [{"row": 7, "ref": "id-7", "text": "...", "reason": "..."}]
    issues = models.JSONField(default=list, blank=True)
    failure_reason = models.CharField(max_length=300, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["owner", "-created_at"])]

    def __str__(self):
        return f"Batch {self.pk} ({self.filename}, Model {self.model_id}, {self.status})"


class Prediction(models.Model):
    """One analysed text and the model's answer. Always owned by one user; shown only to that user."""
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="predictions")
    batch = models.ForeignKey(BatchJob, on_delete=models.CASCADE, null=True, blank=True, related_name="predictions")
    row_number = models.PositiveIntegerField(null=True, blank=True)       # line number in the uploaded file (header = 1)
    row_ref = models.CharField(max_length=200, blank=True)                # optional "id" column of the upload

    input_text = models.TextField()
    model_id = models.CharField(max_length=1, choices=MODEL_CHOICES, db_index=True)
    model_version = models.ForeignKey(ModelVersion, on_delete=models.PROTECT, null=True, blank=True, related_name="predictions")
    language = models.CharField(max_length=10, choices=LANGUAGE_CHOICES, db_index=True)   # detected from the letters in the text

    status = models.CharField(max_length=40)                              # the runtime's status, or an application status
    scored = models.BooleanField(default=False)
    is_toxic = models.BooleanField(null=True, blank=True)                 # None whenever the text was not scored
    probability = models.FloatField(null=True, blank=True)                # calibrated probability of toxic (benchmark != this)
    threshold = models.FloatField(null=True, blank=True)
    human_review_recommended = models.BooleanField(default=False)
    human_review_reasons = models.JSONField(default=list, blank=True)
    warnings = models.JSONField(default=list, blank=True)
    result = models.JSONField(default=dict, blank=True)                   # the adapter's complete result, as returned
    processing_ms = models.PositiveIntegerField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at", "-id"]
        indexes = [models.Index(fields=["owner", "-created_at"]), models.Index(fields=["owner", "model_id"]),
                   models.Index(fields=["batch", "row_number"])]

    def __str__(self):
        return f"Prediction {self.pk} (Model {self.model_id}, {self.outcome})"

    @property
    def outcome(self) -> str:
        if not self.scored or self.is_toxic is None:
            return "not_analysed"
        return "toxic" if self.is_toxic else "non_toxic"

    def get_outcome_display(self) -> str:
        return dict(OUTCOME_CHOICES)[self.outcome]

    @property
    def flagged_categories(self) -> list[str]:
        return [c.name for c in self.categories.all() if c.flagged]


class PredictionCategory(models.Model):
    """The nine category outputs of a scored prediction (separate outputs; they need not add up to one)."""
    prediction = models.ForeignKey(Prediction, on_delete=models.CASCADE, related_name="categories")
    name = models.CharField(max_length=40, db_index=True)
    probability = models.FloatField()
    threshold = models.FloatField()
    flagged = models.BooleanField(default=False)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["prediction", "name"], name="unique_category_per_prediction")]
        indexes = [models.Index(fields=["name", "flagged"])]

    def __str__(self):
        return f"{self.name}: {self.probability:.3f} ({'flagged' if self.flagged else 'not flagged'})"
