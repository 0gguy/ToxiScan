"""Neural architectures for Model A. Both share the same two-head output design:

* one binary toxicity logit                        -> sigmoid -> P(toxic)
* nine independent multi-label toxicity logits     -> sigmoid -> P(label_j)  (NOT softmax)

The heads output raw logits; ``BCEWithLogitsLoss`` applies the sigmoid internally (numerically stable).
"""
from __future__ import annotations

import json
import unicodedata
from collections import Counter

import torch
from torch import nn

PAD, UNK = 0, 1


# ------------------------------------------------------------------------------------------
# Character vocabulary (learned from FIT comments only)
# ------------------------------------------------------------------------------------------
class CharVocab:
    def __init__(self, chars: list[str], lowercase: bool = True):
        self.lowercase = lowercase
        self.itos = ["<pad>", "<unk>"] + list(chars)
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @staticmethod
    def normalise(text: str, lowercase: bool = True) -> str:
        text = unicodedata.normalize("NFC", text)
        return text.lower() if lowercase else text

    @classmethod
    def build(cls, texts, min_freq: int = 2, lowercase: bool = True) -> "CharVocab":
        cnt = Counter(ch for t in texts for ch in cls.normalise(t, lowercase))
        chars = sorted(c for c, n in cnt.items() if n >= min_freq)
        return cls(chars, lowercase)

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(c, UNK) for c in self.normalise(text, self.lowercase)][:max_len]
        return ids or [UNK]          # empty string -> one UNK so that pooling is defined

    def __len__(self):
        return len(self.itos)

    def to_json(self) -> str:
        return json.dumps({"itos": self.itos, "lowercase": self.lowercase}, ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> "CharVocab":
        d = json.loads(s)
        return cls(d["itos"][2:], d["lowercase"])


# ------------------------------------------------------------------------------------------
# Character-level CNN
# ------------------------------------------------------------------------------------------
class CharCNN(nn.Module):
    """Embedding -> parallel Conv1D (kernel 3/4/5) -> ReLU -> masked max+mean pooling -> heads."""

    def __init__(self, vocab_size: int, emb_dim: int = 64, n_filters: int = 192,
                 kernels=(3, 4, 5), hidden: int = 256, dropout: float = 0.4, n_labels: int = 9):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, emb_dim=emb_dim, n_filters=n_filters,
                           kernels=list(kernels), hidden=hidden, dropout=dropout, n_labels=n_labels)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, n_filters, k, padding=k // 2) for k in kernels])
        feat = 2 * n_filters * len(kernels)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.binary_head = nn.Linear(hidden, 1)
        self.multilabel_head = nn.Linear(hidden, n_labels)

    def forward(self, input_ids, attention_mask):
        x = self.drop(self.emb(input_ids)).transpose(1, 2)            # (B, E, T)
        L = input_ids.size(1)
        mask = attention_mask[:, None, :].bool()                       # (B, 1, T)
        pooled = []
        for conv in self.convs:
            h = torch.relu(conv(x))[:, :, :L]                          # even kernels give T+1 -> trim
            # Masked pooling: padded positions can never win the max or enter the mean,
            # so padding length carries no predictive signal.
            pooled.append(h.masked_fill(~mask, float("-inf")).amax(dim=2))
            pooled.append((h * mask).sum(2) / mask.sum(2).clamp(min=1))
        z = self.proj(self.drop(torch.cat(pooled, 1)))
        return self.binary_head(z).squeeze(-1), self.multilabel_head(z)


# ------------------------------------------------------------------------------------------
# Pretrained Transformer encoder with two heads
# ------------------------------------------------------------------------------------------
class JointTransformer(nn.Module):
    def __init__(self, hf_id: str, revision: str, dropout: float = 0.1, n_labels: int = 9,
                 encoder=None, gradient_checkpointing: bool = False):
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.config = dict(hf_id=hf_id, revision=revision, dropout=dropout, n_labels=n_labels)
        if encoder is None:
            encoder = AutoModel.from_pretrained(hf_id, revision=revision, trust_remote_code=False,
                                                add_pooling_layer=False)
        self.encoder = encoder
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.binary_head = nn.Linear(hidden, 1)
        self.multilabel_head = nn.Linear(hidden, n_labels)

    @classmethod
    def from_config_only(cls, hf_id, revision, dropout=0.1, n_labels=9):
        """Architecture without downloading pretrained weights (used when reloading a saved bundle)."""
        from transformers import AutoConfig, AutoModel
        cfg = AutoConfig.from_pretrained(hf_id, revision=revision, trust_remote_code=False)
        enc = AutoModel.from_config(cfg, add_pooling_layer=False)
        return cls(hf_id, revision, dropout, n_labels, encoder=enc)

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        h = self.drop(h)                                                # first token (<s> / [CLS])
        return self.binary_head(h).squeeze(-1), self.multilabel_head(h)


def joint_loss(bin_logit, ml_logit, y_bin, y_ml, pos_weight=None, w_bin: float = 1.0, w_ml: float = 1.0):
    """total = w_bin * BCE(binary) + w_ml * mean_j BCE(label_j; pos_weight_j). Inputs are LOGITS."""
    lb = nn.functional.binary_cross_entropy_with_logits(bin_logit.float(), y_bin)
    lm = nn.functional.binary_cross_entropy_with_logits(ml_logit.float(), y_ml, pos_weight=pos_weight)
    return w_bin * lb + w_ml * lm, lb.detach(), lm.detach()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
