from django import forms
from django.conf import settings

MODEL_CHOICES = [("A", "Model A"), ("B", "Model B"), ("C", "Model C")]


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
        model_id = self.cleaned_data["model"]
        if model_id not in settings.TOXISCAN_MODELS:
            raise forms.ValidationError("This model is switched off in this installation. Please choose another one.")
        return model_id
