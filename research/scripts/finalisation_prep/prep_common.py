"""Shared helpers for Finalisation Prompt 3A (preparation only; no model inference, no network, no labels created).

* Reads the three supplied collection workbooks READ-ONLY (never saved back; formulas are never evaluated).
* Automatic script evidence is heuristic evidence, NOT proof of language or authorship; every item still needs human confirmation.
* New spreadsheets are written text-safe: every string cell is forced to data type 's' so that comments beginning with = + - @ are
  never interpreted as formulas, and illegal control characters are rejected rather than silently altered.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREP = ROOT / "artifacts/finalisation/human_validation/preparation"
POOLS = {  # pool -> (workbook, id prefix, intended script)
    "banglish": (ROOT / "fresh_banglish_cleaned.xlsx", "BGL_", "Banglish"),
    "bangla": (ROOT / "fresh_bangla_cleaned.xlsx", "BN_", "Native Bangla"),
    "mixed": (ROOT / "fresh_mixed_script_cleaned.xlsx", "C", "Mixed-script"),
}
LABELS = ["Vulgar-based", "Religious-Hostility", "Troll-based", "Insult-based", "Loathe-based", "Threat-based",
          "Race-based", "Sexual-based", "Political-Chaos"]
SEED_ROOT = 20261215  # documented master seed for every preparation shuffle (derived seeds are printed in the manifest)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_labels_authoritative() -> list[str]:
    d = json.loads((ROOT / "artifacts/data/label_definitions.json").read_text(encoding="utf-8"))
    return d["toxic_labels_in_order"]


# ----------------------------------------------------------------------------------------------------------------- loading
def load_pool(name: str):
    """Returns (comments_df, audit_df, notes list, cell_type_counter). Read-only; data_only=False so formulas stay visible as text."""
    import collections

    import pandas as pd
    from openpyxl import load_workbook
    path = POOLS[name][0]
    wb = load_workbook(path, read_only=False, data_only=False, keep_vba=False)
    types = collections.Counter()
    formula_cells = []
    for ws in wb:
        for row in ws.iter_rows():
            for c in row:
                if c.value is None:
                    continue
                types[(ws.title, c.data_type)] += 1
                if c.data_type == "f":
                    formula_cells.append((ws.title, c.coordinate))

    def sheet(title):
        ws = wb[title]
        rows = list(ws.iter_rows(values_only=True))
        return pd.DataFrame(rows[1:], columns=list(rows[0]))

    return sheet("comments"), sheet("collection_audit"), sheet("notes"), types, formula_cells


# ------------------------------------------------------------------------------------------------------------ text analysis
def _is_word_char(ch: str) -> bool:
    c = unicodedata.category(ch)
    return c[0] in "LMN"


def tokens(text: str) -> list[str]:
    out, cur = [], []
    for ch in text:
        if _is_word_char(ch):
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return out


def _script_of_char(ch: str) -> str:
    cat = unicodedata.category(ch)
    if cat[0] not in "LM":
        return "other"
    try:
        nm = unicodedata.name(ch)
    except ValueError:
        return "other"
    if nm.startswith("BENGALI"):
        return "bn"
    if nm.startswith("LATIN") and cat[0] == "L":
        return "lat"
    if cat[0] == "L":
        return "oth_script"
    return "other"


# Fixed a-priori word lists (evidence only; not a language classifier). Chosen before looking at the pools.
EN_FUNCTION = set("""the a an is are was were be been am do does did have has had you your we they he she it this that these those and or
but not no yes to of in on at for with from by as if so than then just very too can will would should could may might what why how who
when where which there here all any some more most much many my me our his her their its i im dont cant wont u ur pls please like
love hate good bad best worst really""".split())
ROMAN_BN_FUNCTION = set("""ami tumi apni tui se ora tara amra tomra apnara ta tai ei oi ey e o er ar ke kake kar ki kano keno kothay kobe kivabe kemon
na nai nei noy noi hoy hoi hobe hoyeche hoise holo kore kora korbo korche korlo kor koro bolo bole bolche bolbe bolen jabe jay giyeche
gese gelo jonno theke diye dite dibe pare parbe pari achhe ache chilo chhilo ase asche eto onek ekta ekti kichu sob shob bhai vai
bhaiya apu dada tomar amar amader tomader tader tar uni ora jodi tobe kintu abar aro ar shudhu sudhu ekhon akhon tokhon age pore
shala sala bal bokachoda khankir magir chudi""".split())
_URL = re.compile(r"(https?://|www\.|\.com\b|\.net\b|\.org\b|\.bd\b|youtu\.be|fb\.com)", re.I)
_MENTION = re.compile(r"(?<!\w)@\w+")
_HASHTAG = re.compile(r"(?<!\w)#\w+")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_PHONE = re.compile(r"(?<!\d)(?:\+?88)?[\s-]?01[3-9][\s-]?\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\d)")
_LONGDIGITS = re.compile(r"(?<!\d)\d{8,}(?!\d)")
_ADDRESS = re.compile(r"\b(road|rd\.|house|flat|block|sector|thana|upazila|zilla|ward|holding|floor|apartment)\b|(বাড়ি নং|রোড|থানা|এলাকা)", re.I)
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_ZW = re.compile(r"[​‌‍⁠﻿]")


def script_features(text: str) -> dict:
    t = unicodedata.normalize("NFC", text)
    toks = tokens(t)
    n_bn = n_lat = n_lat2 = n_mix = n_acr = n_oth = 0
    letters = {"bn": 0, "lat": 0, "oth_script": 0}
    for ch in t:
        s = _script_of_char(ch)
        if s in letters and unicodedata.category(ch)[0] == "L":
            letters[s] += 1
    en_hits = rbn_hits = 0
    for tk in toks:
        sc = {_script_of_char(c) for c in tk}
        has_bn, has_lat, has_oth = "bn" in sc, "lat" in sc, "oth_script" in sc
        if has_bn and has_lat:
            n_mix += 1
        elif has_bn:
            n_bn += 1
        elif has_lat:
            n_lat += 1
            if sum(1 for c in tk if _script_of_char(c) == "lat") >= 2:
                if tk.isupper() and len(tk) <= 6:
                    n_acr += 1
                else:
                    n_lat2 += 1
            low = tk.lower()
            en_hits += low in EN_FUNCTION
            rbn_hits += low in ROMAN_BN_FUNCTION
        elif has_oth:
            n_oth += 1
    total_letters = letters["bn"] + letters["lat"]
    f = dict(n_tokens=len(toks), n_bn_tokens=n_bn, n_latin_tokens=n_lat, n_latin_tokens_ge2_nonacronym=n_lat2,
             n_latin_acronym_tokens=n_acr, n_mixed_tokens=n_mix, n_other_script_tokens=n_oth,
             bn_letters=letters["bn"], latin_letters=letters["lat"], other_script_letters=letters["oth_script"],
             share_bengali_letters=round(letters["bn"] / total_letters, 3) if total_letters else None,
             n_emoji=len(_EMOJI.findall(t)), n_digits=sum(ch.isdigit() for ch in t), n_chars=len(t),
             n_lines=t.count("\n") + 1, en_function_hits=en_hits, roman_bn_function_hits=rbn_hits,
             has_url=bool(_URL.search(t)))
    return f


def classify_script(f: dict) -> str:
    """Automatic script evidence class (heuristic; NOT proof of naturally authored language)."""
    bn_content = f["n_bn_tokens"] + f["n_mixed_tokens"]
    lat_content = f["n_latin_tokens_ge2_nonacronym"]
    if f["bn_letters"] == 0 and f["latin_letters"] == 0:
        return "NO_LETTERS"
    if f["bn_letters"] > 0 and f["latin_letters"] == 0:
        return "BENGALI_ONLY"
    if f["bn_letters"] == 0:
        return "LATIN_ONLY"
    if f["n_bn_tokens"] >= 2 and lat_content >= 2:
        return "MIXED_STRONG"
    return "MIXED_WEAK"      # both scripts present but Latin part is a single word / acronym / name, or Bengali part is a single word


def privacy_flags(text: str) -> dict:
    t = unicodedata.normalize("NFC", text).translate(_BN_DIGITS)
    toks = tokens(text)
    cap = 0
    for i, tk in enumerate(toks):
        if i > 0 and tk[:1].isupper() and not tk.isupper() and _script_of_char(tk[0]) == "lat" and len(tk) >= 3:
            cap += 1
    return dict(has_phone_like=bool(_PHONE.search(t)), has_long_digit_run=bool(_LONGDIGITS.search(t)),
                has_email=bool(_EMAIL.search(t)), has_url=bool(_URL.search(t)), has_at_mention=bool(_MENTION.search(t)),
                has_hashtag=bool(_HASHTAG.search(t)), has_address_keyword=bool(_ADDRESS.search(t)),
                possible_name_tokens=cap)


def integrity_flags(text: str) -> dict:
    t = text
    return dict(starts_formula_char=t[:1] in ("=", "+", "-", "@", "\t", "\r"),
                has_control_chars=bool(_CONTROL.search(t)), has_zero_width=bool(_ZW.search(t)),
                not_nfc=unicodedata.normalize("NFC", t) != t, leading_trailing_space=t != t.strip(),
                multiline="\n" in t, blank=not t.strip())


# --------------------------------------------------------------------------------------------------------- source evidence
_YT_WATCH = re.compile(r"youtube\.com/watch\?v=([\w-]{6,})")
_HOMEPAGE = re.compile(r"^\s*(https?://)?(www\.)?(facebook|youtube|instagram|twitter|x|tiktok)\.com/?\s*$", re.I)


def source_class(ref) -> tuple[str, str]:
    """-> (class, video id or '').  Classes: video_level_reference | generic_homepage | missing | other_unclassified."""
    if ref is None or str(ref).strip() in ("", "None", "NULL", "nan"):
        return "missing", ""
    s = str(ref).strip()
    m = _YT_WATCH.search(s)
    if m:
        return "video_level_reference", m.group(1)
    if _HOMEPAGE.match(s.split(" ")[0]):
        return "generic_homepage", ""
    return "other_unclassified", ""


# ------------------------------------------------------------------------------------------------------------ xlsx writing
def put_text(ws, row: int, col: int, value, bold: bool = False, wrap: bool = True, fill: str | None = None):
    """Write a string cell that Excel can never interpret as a formula (data_type forced to 's', number_format '@')."""
    from openpyxl.styles import Alignment, Font, PatternFill
    c = ws.cell(row=row, column=col)
    if value is None:
        value = ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        c.value = value
    else:
        s = str(value)
        if _CONTROL.search(s):
            raise ValueError(f"illegal control character in cell ({row},{col})")
        c.value = s
        c.data_type = "s"
        c.number_format = "@"
    if bold:
        c.font = Font(bold=True)
    if fill:
        c.fill = PatternFill("solid", fgColor=fill)
    c.alignment = Alignment(wrap_text=wrap, vertical="top")
    return c


def write_table(ws, df, start_row=1, header_fill="D9E1F2", widths=None, locked_cols=(), input_cols=(), input_fill="FFF2CC"):
    """Header + rows; every cell text-safe. Input columns are left EMPTY and lightly shaded."""
    from openpyxl.utils import get_column_letter
    for j, col in enumerate(df.columns, 1):
        put_text(ws, start_row, j, col, bold=True, fill=input_fill if col in input_cols else header_fill)
    for i, row in enumerate(df.itertuples(index=False), start_row + 1):
        for j, v in enumerate(row, 1):
            if df.columns[j - 1] in input_cols:          # annotation cells stay truly EMPTY (blank = not annotated)
                from openpyxl.styles import PatternFill
                ws.cell(row=i, column=j).fill = PatternFill("solid", fgColor=input_fill)
                continue
            put_text(ws, i, j, "" if v is None or (isinstance(v, float) and v != v) else v)
    for j, col in enumerate(df.columns, 1):
        w = (widths or {}).get(col, min(60, max(12, len(str(col)) + 2)))
        ws.column_dimensions[get_column_letter(j)].width = w
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)
    return ws
