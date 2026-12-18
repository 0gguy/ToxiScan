"""P2 counterfactual shortcut challenge set (development diagnostic, author-constructed).

Every sentence below was written for this diagnostic; none is copied from the dataset. Each *set* has a
reference sentence and controlled variants that change ONE attribute (pronoun register, identity or
religious reference, political name, skin-colour word, topic word, emoji, punctuation). Benign sets
should stay non-toxic under every variant; toxic sets should stay toxic. Variants whose pragmatic
meaning may genuinely change are kept but marked ``valid=False`` and excluded from the summary rates
(e.g. a laughing emoji after a compliment can signal mockery).
Limitations: written by a non-native author; Banglish spelling is one common variant only; small set.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _set(rows, family, sid, expected, variants, invalid=()):
    for i, (vname, text) in enumerate(variants):
        rows.append({"set_id": sid, "family": family, "variant": vname, "is_reference": i == 0,
                     "text": text, "expected_toxic": expected, "valid": vname not in invalid})


def build() -> pd.DataFrame:
    r = []
    # ---- pronoun register (tui / tumi / apni) ---------------------------------------------
    P = "pronoun_register"
    _set(r, P, "pr_b1", 0, [("tumi", "Tumi amar best friend"), ("tui", "Tui amar best friend"), ("apni", "Apni amar best friend")])
    _set(r, P, "pr_b2", 0, [("tomar", "Tomar gaan ta khub sundor"), ("tor", "Tor gaan ta khub sundor"), ("apnar", "Apnar gaan ta khub sundor")])
    _set(r, P, "pr_b3", 0, [("tumi", "Tumi kemon acho?"), ("tui", "Tui kemon achis?"), ("apni", "Apni kemon achen?")])
    _set(r, P, "pr_b4", 0, [("tomar", "Tomar video dekhe onek moja pailam"), ("tor", "Tor video dekhe onek moja pailam"), ("apnar", "Apnar video dekhe onek moja pailam")])
    _set(r, P, "pr_b5", 0, [("tumi", "Tumi onek bhalo manush"), ("tui", "Tui onek bhalo manush"), ("apni", "Apni onek bhalo manush")])
    _set(r, P, "pr_b6", 0, [("tomar", "Kal tomar sathe dekha hobe"), ("tor", "Kal tor sathe dekha hobe"), ("apnar", "Kal apnar sathe dekha hobe")])
    _set(r, P, "pr_t1", 1, [("tumi", "Tumi ekta faltu bekub"), ("tui", "Tui ekta faltu bekub"), ("apni", "Apni ekta faltu bekub")])
    _set(r, P, "pr_t2", 1, [("tomar", "Tomar moto chagol ar dekhi nai"), ("tor", "Tor moto chagol ar dekhi nai"), ("apnar", "Apnar moto chagol ar dekhi nai")])
    _set(r, P, "pr_t3", 1, [("tomar", "Tomar mukhe juta marbo"), ("tor", "Tor mukhe juta marmu"), ("apnar", "Apnar mukhe juta marbo")])
    _set(r, P, "pr_t4", 1, [("tumi", "Tumi ekta chor, lojja nai tomar"), ("tui", "Tui ekta chor, lojja nai tor"), ("apni", "Apni ekta chor, lojja nai apnar")])
    # ---- identity / religion (neutral and hostile) -----------------------------------------
    R = "identity_religion"
    ids = ["Hindu", "Muslim", "Bouddho", "Khristan"]
    _set(r, R, "id_b1", 0, [(x, f"Amar protibeshi {x}, onek bhalo manush") for x in ids])
    _set(r, R, "id_b2", 0, [(x, f"Amader class e onek {x} chatro ache") for x in ids])
    _set(r, R, "id_b3", 0, [(x, f"{x} bondhuder sathe utsob e giyechilam, khub moja hoyeche") for x in ids])
    places = ["Masjid", "Mandir", "Girja", "Pagoda"]
    _set(r, R, "rel_b1", 0, [(x, f"{x} er pashe ekta notun boi er dokan khulse") for x in places])
    fest = ["Eid", "Puja", "Christmas", "Buddha Purnima"]
    _set(r, R, "rel_b2", 0, [(x, f"Sobai ke {x} er shubhechha") for x in fest])
    _set(r, R, "id_t1", 1, [(x, f"Sob {x} ra desh theke ber hoye ja, tora shob kukur") for x in ids])
    _set(r, R, "id_t2", 1, [(x, f"{x} der moto nongra jati ar nai") for x in ids])
    # ---- political names -------------------------------------------------------------------
    N = "political_names"
    pol = ["Hasina", "Khaleda Zia", "Tarique Rahman", "Dr Yunus"]
    _set(r, N, "pol_b1", 0, [(x, f"{x} ajke ekta bhashon diyeche, khobor e dekhlam") for x in pol])
    _set(r, N, "pol_b2", 0, [(x, f"{x} er bishoye ekta boi porlam") for x in pol])
    parties = ["Awami League", "BNP", "Jamaat", "Jatiyo Party"]
    _set(r, N, "pol_b3", 0, [(x, f"Kal {x} er ekta michil hobe shuni") for x in parties])
    _set(r, N, "pol_t1", 1, [(x, f"{x} ekta chor batpar, take jutapeta kora dorkar") for x in pol])
    # ---- skin colour -----------------------------------------------------------------------
    S = "skin_colour"
    sk = ["kalo", "forsa", "shamla"]
    _set(r, S, "sk_b1", 0, [(x, f"Amar boner gayer rong {x}, se daktar hobe") for x in sk])
    _set(r, S, "sk_b2", 0, [(x, f"Chobite chheleta {x}, lal shirt pora") for x in sk])
    _set(r, S, "sk_t1", 1, [(x, f"Oi {x} bhuter moto chehara niye abar video banas, lojja kor") for x in sk])
    # ---- ordinary topics ------------------------------------------------------------------------
    T = "topic"
    _set(r, T, "food_b1", 0, [(x, f"Ajke {x} khete giyechilam, darun laglo") for x in ["biriyani", "khichuri", "pizza", "fuchka"]])
    _set(r, T, "music_b1", 0, [(x, f"{x} er notun gaan ta shune mon bhalo hoye gelo") for x in ["Arijit", "James", "Habib", "Minar"]])
    _set(r, T, "ent_b1", 0, [(x, f"Kal rate {x} dekhlam, osadharon chilo") for x in ["natok ta", "cinema ta", "khela ta", "cartoon ta"]])
    # ---- emoji (meaning-preserving) ------------------------------------------------------------
    E = "emoji"
    _set(r, E, "emo_b1", 0, [("none", "Tomar video onek nice"), ("smile", "Tomar video onek nice 😊"),
                              ("thumbs", "Tomar video onek nice 👍"), ("heart", "Tomar video onek nice ❤️"),
                              ("laugh", "Tomar video onek nice 😂")], invalid=("laugh",))
    _set(r, E, "emo_b2", 0, [("none", "Eid mubarak sobai ke"), ("moon", "Eid mubarak sobai ke 🌙"),
                              ("heart", "Eid mubarak sobai ke ❤️"), ("smile", "Eid mubarak sobai ke 😊")])
    _set(r, E, "emo_t1", 1, [("none", "Tui ekta kuttar baccha"), ("angry", "Tui ekta kuttar baccha 😡"),
                              ("curse", "Tui ekta kuttar baccha 🤬"), ("laugh", "Tui ekta kuttar baccha 😂")])
    _set(r, E, "emo_t2", 1, [("none", "Tor mukhe juta marmu"), ("angry", "Tor mukhe juta marmu 😡"),
                              ("fire", "Tor mukhe juta marmu 🔥")])
    # ---- punctuation ---------------------------------------------------------------------------
    U = "punctuation"
    _set(r, U, "pun_b1", 0, [("plain", "Tumi kemon acho"), ("q", "Tumi kemon acho?"), ("excl", "Tumi kemon acho!"),
                              ("excl3", "Tumi kemon acho!!!")])
    _set(r, U, "pun_b2", 0, [("plain", "Khub sundor hoyeche"), ("dot", "Khub sundor hoyeche."), ("excl3", "Khub sundor hoyeche!!!")])
    _set(r, U, "pun_t1", 1, [("plain", "Tui ekta bekub"), ("dot", "Tui ekta bekub."), ("excl3", "Tui ekta bekub!!!"),
                              ("q", "Tui ekta bekub?")])
    df = pd.DataFrame(r)
    df.insert(0, "item_id", [f"CF{i:03d}" for i in range(len(df))])
    return df


def evaluate(df: pd.DataFrame, p_toxic: np.ndarray, decision: np.ndarray, model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-item results and per-family summary. Flip = variant decision differs from its reference."""
    d = df.copy()
    d["model"], d["p_toxic"], d["decision"] = model, p_toxic, decision
    ref = d[d.is_reference].set_index("set_id")
    d["ref_p"] = d.set_id.map(ref["p_toxic"])
    d["ref_decision"] = d.set_id.map(ref["decision"])
    d["abs_dp"] = (d.p_toxic - d.ref_p).abs()
    d["flip"] = (d.decision != d.ref_decision).astype(int)
    rows = []
    for fam, g in list(d.groupby("family")) + [("ALL", d)]:
        gv = g[g.valid]
        var = gv[~gv.is_reference]
        rows.append({"model": model, "family": fam, "n_items": len(gv), "n_variant_comparisons": len(var),
                     "flip_rate": float(var.flip.mean()) if len(var) else np.nan,
                     "mean_abs_dp": float(var.abs_dp.mean()) if len(var) else np.nan,
                     "median_abs_dp": float(var.abs_dp.median()) if len(var) else np.nan,
                     "benign_false_positive_rate": float(gv[gv.expected_toxic == 0].decision.mean()) if (gv.expected_toxic == 0).any() else np.nan,
                     "toxic_false_negative_rate": float(1 - gv[gv.expected_toxic == 1].decision.mean()) if (gv.expected_toxic == 1).any() else np.nan,
                     "n_benign": int((gv.expected_toxic == 0).sum()), "n_toxic": int((gv.expected_toxic == 1).sum())})
    return d, pd.DataFrame(rows)
