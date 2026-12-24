from django import forms
from django.conf import settings

from .constants import CATEGORY_ORDER
from .models import LANGUAGE_CHOICES, OUTCOME_CHOICES

MODEL_CHOICES = [("A", "Model A"), ("B", "Model B"), ("C", "Model C")]


def _check_model_enabled(model_id):
    if model_id not in settings.TOXISCAN_MODELS:
        raise forms.ValidationError("This model is switched off in this installation. Please choose another one.")
    return model_id


class AnalyzeForm(forms.Form):
    # strip=False: the text is passed to the model exactly as typed (only line endings are unified, see clean_text).
    text = forms.CharField(strip=False, required=True, error_messages={"required": "Please enter some text to analyse."})
    model = forms.ChoiceField(choices=MODEL_CHOICES, required=True, error_messages={
        "required": "Please choose a model.", "invalid_choice": "Please choose Model A, B or C."})

    def clean_text(self):
        text = self.cleaned_data["text"].replace("\r\n", "\n").replace("\r", "\n")   # browsers submit CRLF; count as one character
        if not text.strip():
            raise forms.ValidationError("Please enter some text to analyse.")
        limit = settings.TOXISCAN_MAX_CHARS
        if len(text) > limit:
            raise forms.ValidationError(
                f"The text has {len(text):,} characters; the limit is {limit:,}. "
                "ToxiScan never shortens text for you, so please shorten it and submit again.")
        return text

    def clean_model(self):
        return _check_model_enabled(self.cleaned_data["model"])


class BatchUploadForm(forms.Form):
    file = forms.FileField(label="CSV file", error_messages={"required": "Please choose a CSV file to upload."})
    model = forms.ChoiceField(choices=MODEL_CHOICES, required=True, error_messages={
        "required": "Please choose a model.", "invalid_choice": "Please choose Model A, B or C."})

    def clean_file(self):
        f = self.cleaned_data["file"]
        if not f.name.lower().endswith(".csv"):
            raise forms.ValidationError("Please upload a file whose name ends in .csv.")
        limit = settings.TOXISCAN_BATCH_MAX_BYTES
        if f.size > limit:
            raise forms.ValidationError(f"The file is {f.size:,} bytes; the limit is {limit:,} bytes.")
        return f

    def clean_model(self):
        return _check_model_enabled(self.cleaned_data["model"])


class HistoryFilterForm(forms.Form):
    """Search and filters for the signed-in user's own history (all fields optional, submitted by GET)."""
    q = forms.CharField(label="Search text", required=False, max_length=200)
    model = forms.ChoiceField(label="Model", required=False, choices=[("", "Any model")] + MODEL_CHOICES)
    language = forms.ChoiceField(label="Language / script", required=False, choices=[("", "Any")] + LANGUAGE_CHOICES)
    outcome = forms.ChoiceField(label="Outcome", required=False, choices=[("", "Any")] + OUTCOME_CHOICES)
    category = forms.ChoiceField(label="Category detected", required=False, choices=[("", "Any")] + [(c, c) for c in CATEGORY_ORDER])
    source = forms.ChoiceField(label="Source", required=False, choices=[("", "Any"), ("single", "Single analysis"), ("batch", "Batch upload")])
    date_from = forms.DateField(label="From", required=False, widget=forms.DateInput(attrs={"type": "date"}))
    date_to = forms.DateField(label="To", required=False, widget=forms.DateInput(attrs={"type": "date"}))

    def clean(self):
        data = super().clean()
        if data.get("date_from") and data.get("date_to") and data["date_from"] > data["date_to"]:
            self.add_error("date_to", "The end date must not be before the start date.")
        return data
