"""Stage 5: data verification, cleaning and duplicate grouping for the paired corpus.

Key ideas (explained for viva preparation):

* ``Banglish.xlsx`` and ``Bangla.xlsx`` are two scripts of the *same* comments,
  row by row. Each original row therefore becomes one **pair** with a stable
  ``pair_id`` (``P00000`` = original row 0) created *before* anything is
  dropped or shuffled.
* We never edit annotations. Rows whose labels are logically impossible or that
  disagree with an identical copy are **quarantined** (excluded and logged).
* Duplicates are detected in *both* scripts. Two pairs that share a duplicate
  (or a reliably identified near-duplicate) in either script are put in the
  same **group**; a whole group always goes to one partition, so the same
  comment can never appear in both training and evaluation data.
"""
from __future__ import annotations

import difflib
import unicodedata

import numpy as np
import pandas as pd
import regex
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config

BENGALI_CHAR = regex.compile(r"\p{Script=Bengali}")
LATIN_CHAR = regex.compile(r"\p{Script=Latin}")


# --------------------------------------------------------------------------
# Loading and raw verification
# --------------------------------------------------------------------------
def load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both Excel files exactly as stored (read-only)."""
    bl = pd.read_excel(config.BANGLISH_XLSX)
    bn = pd.read_excel(config.BANGLA_XLSX)
    return bl, bn


def verify_raw(bl: pd.DataFrame, bn: pd.DataFrame) -> pd.DataFrame:
    """Independent checks of the raw files. Returns a check/result table."""
    checks = []

    def add(name, value, ok=None):
        checks.append({"check": name, "value": value, "passed": ok})

    add("Banglish shape", str(bl.shape), bl.shape == (10234, 11))
    add("Bangla shape", str(bn.shape), bn.shape == (10234, 11))
    add("Column names identical and as expected",
        list(bl.columns) == list(bn.columns) == config.EXPECTED_COLUMNS,
        list(bl.columns) == list(bn.columns) == config.EXPECTED_COLUMNS)
    add("Label matrices identical row-by-row",
        bool((bl[config.ALL_LABEL_COLS].values == bn[config.ALL_LABEL_COLS].values).all()),
        bool((bl[config.ALL_LABEL_COLS].values == bn[config.ALL_LABEL_COLS].values).all()))
    for name, d in [("Banglish", bl), ("Bangla", bn)]:
        add(f"{name}: missing values", int(d.isna().sum().sum()), None)
        txt = d[config.TEXT_COL]
        add(f"{name}: non-string texts", int((~txt.map(lambda x: isinstance(x, str))).sum()), None)
        add(f"{name}: empty/whitespace texts", int(txt.astype(str).str.strip().eq("").sum()), None)
        bad = ~d[config.ALL_LABEL_COLS].isin([0, 1])
        add(f"{name}: invalid label values (not 0/1)", int(bad.values.sum()), None)
    return pd.DataFrame(checks)


# --------------------------------------------------------------------------
# Text keys used ONLY for duplicate detection (original text is never changed)
# --------------------------------------------------------------------------
def basic_key(text: str) -> str:
    """Unicode NFC + lower case + collapsed whitespace (the EDA's normalisation + NFC)."""
    text = unicodedata.normalize("NFC", str(text)).lower().strip()
    return regex.sub(r"\s+", " ", text)


def strong_key(text: str) -> str:
    """basic_key with punctuation, emoji and symbols removed (letters, marks, digits kept)."""
    text = basic_key(text)
    # Emoji variation selectors and zero-width joiners carry no lexical content.
    text = regex.sub(r"[︀-️​-‍⁠]", "", text)
    text = regex.sub(r"[^\p{L}\p{M}\p{N}\s]", " ", text)
    return regex.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------
# Union-find (disjoint sets) for transitive duplicate groups
# --------------------------------------------------------------------------
class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic: smaller id becomes the root.
            if rb < ra:
                ra, rb = rb, ra
            self.parent[rb] = ra

    def groups(self) -> dict:
        return {i: self.find(i) for i in self.parent}


def link_equal_keys(uf: UnionFind, ids: pd.Series, keys: pd.Series) -> int:
    """Union all ids that share a (non-empty) key. Returns number of links made."""
    links = 0
    frame = pd.DataFrame({"id": ids.values, "key": keys.values})
    frame = frame[frame["key"] != ""]
    for _, grp in frame.groupby("key", sort=True):
        members = sorted(grp["id"])
        for other in members[1:]:
            uf.union(members[0], other)
            links += 1
    return links


# --------------------------------------------------------------------------
# Build the paired table and quality flags
# --------------------------------------------------------------------------
def build_pairs(bl: pd.DataFrame, bn: pd.DataFrame) -> pd.DataFrame:
    """One row per original row index. Labels are taken from Banglish (verified identical)."""
    pairs = pd.DataFrame({
        "pair_id": [f"P{i:05d}" for i in range(len(bl))],
        "source_row": np.arange(len(bl)),           # 0-based row in the Excel sheet body
        "excel_row": np.arange(len(bl)) + 2,        # row number as seen in Excel (header = 1)
        "text_banglish": bl[config.TEXT_COL].astype(str).values,
        "text_bangla": bn[config.TEXT_COL].astype(str).values,
    })
    for col in config.ALL_LABEL_COLS:
        pairs[col] = bl[col].astype(int).values
    pairs["n_toxic_labels"] = pairs[config.TOXIC_LABELS].sum(axis=1)
    pairs[config.BINARY_TARGET] = (pairs["n_toxic_labels"] > 0).astype(int)
    pairs["label_vector"] = pairs[config.ALL_LABEL_COLS].astype(str).agg("".join, axis=1)
    for script in ["banglish", "bangla"]:
        pairs[f"key_basic_{script}"] = pairs[f"text_{script}"].map(basic_key)
        pairs[f"key_strong_{script}"] = pairs[f"text_{script}"].map(strong_key)
    return pairs


def add_quality_flags(pairs: pd.DataFrame) -> pd.DataFrame:
    p = pairs.copy()
    labels = p[config.ALL_LABEL_COLS]
    p["flag_missing_or_empty"] = (
        p["text_banglish"].str.strip().eq("") | p["text_bangla"].str.strip().eq("")
        | p["text_banglish"].isin(["nan", "None"]) | p["text_bangla"].isin(["nan", "None"])
    )
    p["flag_invalid_label"] = ~labels.isin([0, 1]).all(axis=1)
    p["flag_contradictory"] = (p["n_toxic_labels"] > 0) & (p[config.NON_TOXIC_COL] == 1)
    p["flag_unlabelled"] = (p["n_toxic_labels"] == 0) & (p[config.NON_TOXIC_COL] == 0)

    # --- Exact (basic-key) duplicate groups across BOTH scripts -------------
    uf = UnionFind(p["pair_id"].tolist())
    link_equal_keys(uf, p["pair_id"], p["key_basic_banglish"])
    link_equal_keys(uf, p["pair_id"], p["key_basic_bangla"])
    p["exact_dup_group"] = p["pair_id"].map(uf.groups())
    size = p.groupby("exact_dup_group")["pair_id"].transform("size")
    n_vectors = p.groupby("exact_dup_group")["label_vector"].transform("nunique")
    p["exact_dup_group_size"] = size
    p["flag_conflicting_duplicate"] = (size > 1) & (n_vectors > 1)

    # Which script caused the conflict? (diagnostic only)
    def conflict_in(key_col):
        nv = p.groupby(key_col)["label_vector"].transform("nunique")
        return nv > 1
    p["conflict_via_banglish_key"] = conflict_in("key_basic_banglish")
    p["conflict_via_bangla_key"] = conflict_in("key_basic_bangla")

    # --- Redundant copies: identical in BOTH scripts and same labels --------
    # Keep the first (lowest pair_id); later copies add no information.
    dup_both = p.duplicated(["key_basic_banglish", "key_basic_bangla", "label_vector"], keep="first")
    p["flag_redundant_duplicate"] = dup_both & ~p["flag_conflicting_duplicate"]

    # --- Alignment / script diagnostics (flagged, NOT excluded) ------------
    p["flag_bangla_has_no_bengali_letters"] = ~p["text_bangla"].map(lambda s: bool(BENGALI_CHAR.search(s)))
    p["flag_banglish_has_bengali_chars"] = p["text_banglish"].map(lambda s: bool(BENGALI_CHAR.search(s)))
    p["flag_bangla_has_latin_chars"] = p["text_bangla"].map(lambda s: bool(LATIN_CHAR.search(s)))
    wc_bl = p["text_banglish"].str.split().str.len()
    wc_bn = p["text_bangla"].str.split().str.len()
    p["word_count_diff"] = (wc_bl - wc_bn).abs()
    p["flag_alignment_suspect"] = p["flag_bangla_has_no_bengali_letters"] | (p["word_count_diff"] >= 3)
    return p


EXCLUSION_FLAGS = {
    "flag_missing_or_empty": "missing_or_empty_text",
    "flag_invalid_label": "invalid_label_value",
    "flag_contradictory": "contradictory_toxic_and_non_toxic",
    "flag_unlabelled": "unlabelled_no_label_set",
    "flag_conflicting_duplicate": "duplicate_group_with_conflicting_labels",
    "flag_redundant_duplicate": "redundant_copy_identical_in_both_scripts",
}


def apply_exclusions(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    reasons = []
    for _, row in p[list(EXCLUSION_FLAGS)].iterrows():
        reasons.append(";".join(v for k, v in EXCLUSION_FLAGS.items() if row[k]))
    p["exclusion_reasons"] = reasons
    p["retained"] = p["exclusion_reasons"] == ""
    return p


def exclusion_summary(p: pd.DataFrame) -> pd.DataFrame:
    rows = [{"reason": v, "pairs_flagged": int(p[k].sum())} for k, v in EXCLUSION_FLAGS.items()]
    rows.append({"reason": "UNIQUE pairs excluded (any reason)", "pairs_flagged": int((~p["retained"]).sum())})
    rows.append({"reason": "pairs with >1 exclusion reason",
                 "pairs_flagged": int(p["exclusion_reasons"].str.contains(";").sum())})
    rows.append({"reason": "pairs retained", "pairs_flagged": int(p["retained"].sum())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Near-duplicates and final leakage groups
# --------------------------------------------------------------------------
def near_duplicate_edges(p: pd.DataFrame, script: str) -> pd.DataFrame:
    """Conservative near-duplicate links within one script.

    1. Character n-gram TF-IDF cosine >= NEAR_DUP_COSINE_CANDIDATE proposes candidates.
    2. A candidate is accepted only if difflib's SequenceMatcher ratio on the
       strong keys is >= 0.90 when both keys have >= 20 characters, or >= 0.95
       when the shorter key has 10-19 characters. Keys under 10 characters are
       never fuzzy-linked, so short greetings such as "alhamdulillah" are not
       merged with longer comments merely for sharing a phrase.

    The vectoriser here is a *grouping* tool applied to all retained text; it is
    not a model feature and never touches labels.
    """
    keys = p[f"key_strong_{script}"].tolist()
    ids = p["pair_id"].tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    nonempty = [k if k else " " for k in keys]
    X = vec.fit_transform(nonempty)
    S = (X @ X.T).tocoo()
    mask = (S.row < S.col) & (S.data >= config.NEAR_DUP_COSINE_CANDIDATE)
    rows = []
    for i, j, cos in zip(S.row[mask], S.col[mask], S.data[mask]):
        a, b = keys[i], keys[j]
        if not a or not b or a == b:  # identical strong keys are linked separately
            continue
        ratio = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        shortest = min(len(a), len(b))
        accepted = (
            (shortest >= config.NEAR_DUP_MIN_CHARS and ratio >= config.NEAR_DUP_SEQ_RATIO)
            or (config.NEAR_DUP_SHORT_MIN_CHARS <= shortest < config.NEAR_DUP_MIN_CHARS
                and ratio >= config.NEAR_DUP_SHORT_SEQ_RATIO)
        )
        rows.append({"script": script, "pair_a": ids[i], "pair_b": ids[j],
                     "cosine": round(float(cos), 4), "seq_ratio": round(ratio, 4),
                     "accepted": accepted, "key_a": a, "key_b": b})
    return pd.DataFrame(rows)


def assign_leakage_groups(p: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Group retained pairs so that duplicates / near-duplicates in EITHER script share a group."""
    r = p[p["retained"]].copy()
    uf = UnionFind(r["pair_id"].tolist())
    stats = {}
    stats["links_basic_banglish"] = link_equal_keys(uf, r["pair_id"], r["key_basic_banglish"])
    stats["links_basic_bangla"] = link_equal_keys(uf, r["pair_id"], r["key_basic_bangla"])
    stats["links_strong_banglish"] = link_equal_keys(uf, r["pair_id"], r["key_strong_banglish"])
    stats["links_strong_bangla"] = link_equal_keys(uf, r["pair_id"], r["key_strong_bangla"])
    edges = pd.concat([near_duplicate_edges(r, "banglish"), near_duplicate_edges(r, "bangla")],
                      ignore_index=True)
    acc = edges[edges["accepted"]]
    for a, b in zip(acc["pair_a"], acc["pair_b"]):
        uf.union(a, b)
    stats["near_dup_candidates"] = int(len(edges))
    stats["near_dup_links_accepted"] = int(len(acc))
    roots = uf.groups()
    # Readable group ids: G00000.. ordered by the smallest pair_id in each group.
    ordered_roots = sorted(set(roots.values()))
    root_to_gid = {root: f"G{k:05d}" for k, root in enumerate(ordered_roots)}
    r["group_id"] = r["pair_id"].map(lambda x: root_to_gid[roots[x]])
    r["group_size"] = r.groupby("group_id")["pair_id"].transform("size")
    stats["n_groups"] = int(r["group_id"].nunique())
    stats["n_multi_member_groups"] = int((r.groupby("group_id").size() > 1).sum())
    stats["pairs_in_multi_member_groups"] = int((r["group_size"] > 1).sum())
    stats["largest_group_size"] = int(r["group_size"].max())
    return r, edges, stats
