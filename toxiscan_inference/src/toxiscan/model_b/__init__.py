"""ToxiScan Model B: Bangla-script toxicity classifier (development phase, Prompt 1 of 2).

Model B reads ONLY the ``text_bangla`` column. The Banglish counterpart is used only for
development-time paired linguistic analysis and never reaches a classifier.
Everything Model B writes lives under ``artifacts/model_b/``; Model A code and artifacts are
imported read-only and never modified.
"""
import os as _os

# MB-DEV-2: transformers 5.x enables Hugging Face "Hub kernels" by default and re-kernelizes on
# model.train()/eval(); for ELECTRA (BanglaBERT) that tries to fetch kernels-community/activation,
# which requires trust_remote_code. Model B never enables remote code, so Hub kernels are disabled
# for every Model B process (standard PyTorch layers are used, as for XLM-R).
_os.environ["USE_HUB_KERNELS"] = "0"
