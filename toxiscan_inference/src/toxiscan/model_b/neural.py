"""Neural architectures for Model B.

* CharCNN and its character vocabulary are Model A's (imported read-only from ``phase2.models``):
  Unicode code points after NFC (+ lower-casing, which only affects Latin letters), masked pooling.
* ``JointEncoder``: any pretrained Hugging Face encoder (XLM-R, BanglaBERT/ELECTRA) with two heads
  (1 binary logit, 9 independent category logits). Heads output raw logits; BCEWithLogitsLoss applies the
  sigmoid internally. ``trust_remote_code`` is always False.
"""
from __future__ import annotations

import torch
from torch import nn

from ..phase2.models import PAD, UNK, CharCNN, CharVocab, count_parameters, joint_loss  # noqa: F401 (re-export)
from . import mb_config as C


class JointEncoder(nn.Module):
    def __init__(self, hf_key: str, dropout: float = 0.1, n_labels: int = 9, encoder=None):
        super().__init__()
        spec = C.HF_CANDIDATES[hf_key]
        self.config = dict(hf_key=hf_key, hf_id=spec["hf_id"], revision=spec["revision"], dropout=dropout,
                           n_labels=n_labels)
        if encoder is None:
            from transformers import AutoModel
            kw = {"revision": spec["revision"], "trust_remote_code": False, "use_kernels": False}  # no Hub kernels (they would need trust_remote_code); MB-DEV-2
            if spec["weights"].endswith(".bin"):
                kw["use_safetensors"] = False        # BanglaBERT ships only pytorch_model.bin (weights_only loader)
            if hf_key == "xlmr":
                kw["add_pooling_layer"] = False      # identical to Model A (pooler unused)
            encoder = AutoModel.from_pretrained(spec["hf_id"], **kw)
        self.encoder = encoder
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.binary_head = nn.Linear(hidden, 1)
        self.multilabel_head = nn.Linear(hidden, n_labels)

    @classmethod
    def from_saved_config(cls, hf_key: str, encoder_config_dir, dropout=0.1, n_labels=9):
        """Architecture only (no download): used to reload a saved bundle."""
        from transformers import AutoConfig, AutoModel
        cfg = AutoConfig.from_pretrained(encoder_config_dir)
        kw = {"add_pooling_layer": False} if hf_key == "xlmr" else {}
        return cls(hf_key, dropout, n_labels, encoder=AutoModel.from_config(cfg, **kw))

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        h = self.drop(h)                                    # first token (<s> / [CLS])
        return self.binary_head(h).squeeze(-1), self.multilabel_head(h)

