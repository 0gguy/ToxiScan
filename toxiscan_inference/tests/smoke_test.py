"""Software-integration smoke test for the ToxiScan inference package. NOT a research evaluation.

Uses only a few invented, privacy-safe strings; prints statuses and booleans, never scores, and makes no performance claim.

    python -I tests/smoke_test.py                       # all staged models
    python -I tests/smoke_test.py --models A C          # skip Model B
    python -I tests/smoke_test.py --forbid-root <research-root> --allow-root <research-root>/.venv
        (fails if anything under forbid-root, other than this package and allow-root, is opened - proves the
         research tree is not a hidden dependency)

Exit code 0 only if every check passed.
"""
import argparse, hashlib, json, os, sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*", default=["A", "B", "C"])
ap.add_argument("--forbid-root", default=None)
ap.add_argument("--allow-root", nargs="*", default=[])
a = ap.parse_args()
sys.path.insert(0, str(PKG / "src"))

# ---- audit hook: record file opens under the forbidden root and any network use ---------------------------
VIOL, NET = [], []
forbid = Path(a.forbid_root).resolve() if a.forbid_root else None
allow = [PKG.resolve()] + [Path(x).resolve() for x in a.allow_root]


def _under(p, root):
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def hook(event, args):
    if event == "open" and forbid is not None:
        p = args[0]
        if isinstance(p, (str, bytes, os.PathLike)):
            try:
                rp = Path(os.fsdecode(p)).resolve()
            except Exception:
                return
            if _under(rp, forbid) and not any(_under(rp, r) for r in allow):
                VIOL.append(str(rp))
    elif event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname"):
        NET.append(event)


sys.addaudithook(hook)

R = []


def chk(name, ok, detail=""):
    R.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail and not ok else ""))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


BUNDLES = {"A": "artifacts/phase3/export/modelA_v1", "B": "artifacts/model_b/phase2/export/modelB_v1",
           "C": "artifacts/model_c/phase2/export/modelC_v1"}
# 1. files + checksums ---------------------------------------------------------------------------------
for m in a.models:
    d = PKG / BUNDLES[m]
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    bad = [r for r, h in man["files"].items() if not (d / r).is_file() or sha(d / r) != h]
    chk(f"bundle_{m}_files_present_and_match_manifest", not bad, str(bad))
# 2. imports from THIS package --------------------------------------------------------------------------
from toxiscan_handover import ToxiScanService, CATEGORY_ORDER
import toxiscan
chk("toxiscan_imported_from_package", all(PKG in Path(p).resolve().parents for p in toxiscan.__path__), str(list(toxiscan.__path__)))
svc = ToxiScanService(models=tuple(a.models))
chk("models_load_from_package", svc.loaded_models() == sorted(a.models), str(svc.loaded_models()))
for m in a.models:
    info = svc.model_info(m)
    chk(f"labels_order_{m}", info["labels"] == CATEGORY_ORDER, "")

# 3. invented inputs ------------------------------------------------------------------------------------
INPUTS = {"banglish": "tumi ekta khub bhalo manush", "bangla": "আপনার লেখাটি খুব সুন্দর হয়েছে", "mixed": "ভাই ei video ta khub bhalo",
          "empty": "", "whitespace": "   ", "unsupported_script": "これはテスト文です", "emoji_only": "🙂🙂", "invalid_type": 12345, "too_long": "a" * 2500}
EXPECT_UNSCORED = {"empty", "whitespace", "invalid_type", "too_long"}
summary = {}
for m in a.models:
    for name, text in INPUTS.items():
        r = svc.predict(text, m, include_native=True)
        js = json.loads(json.dumps(r))                                   # JSON round-trip
        ok_ser = js["model_id"] == m
        n = r["native"]
        cons = True
        if r["scored"]:
            if m == "C":
                cons = (r["binary"]["probability"] == n["binary"]["probability"] and r["binary"]["is_toxic"] == bool(n["binary"]["decision"])
                        and all(r["categories"][l]["probability"] == n["categories"][l]["probability"] and r["categories"][l]["decision"] == bool(n["categories"][l]["decision"]) for l in CATEGORY_ORDER))
            else:
                raw = n["raw"]
                cons = (r["binary"]["probability"] == raw["probability_toxic"] and r["binary"]["is_toxic"] == bool(raw["is_toxic"])
                        and all(r["categories"][l]["probability"] == raw["category_probabilities"][l] and r["categories"][l]["decision"] == bool(raw["category_decisions"][l]) for l in CATEGORY_ORDER))
            cons = cons and list(r["categories"]) == CATEGORY_ORDER and r["error"] is None
        else:
            cons = r["binary"] is None and r["categories"] is None
        chk(f"{m}:{name}:serialisable_and_adapter_equals_native", ok_ser and cons)
        warn_native = (n.get("input_warnings") if m == "C" else n.get("warnings")) or []
        chk(f"{m}:{name}:model_warnings_preserved", r["warnings"]["model"] == list(warn_native))
        if name in EXPECT_UNSCORED:
            chk(f"{m}:{name}:not_scored_and_not_reported_non_toxic", (not r["scored"]) and r["binary"] is None)
        summary[f"{m}:{name}"] = {"status": r["status"], "scored": r["scored"], "model_warnings": len(r["warnings"]["model"])}
    if m == "B":
        chk("B:banglish_input_is_unsupported_script_by_runtime", svc.predict(INPUTS["banglish"], "B")["status"] == "unsupported_script")
    # determinism
    r1, r2 = svc.predict(INPUTS["bangla"] if m != "A" else INPUTS["banglish"], m), svc.predict(INPUTS["bangla"] if m != "A" else INPUTS["banglish"], m)
    chk(f"{m}:repeat_call_identical", r1["binary"] == r2["binary"] and r1["categories"] == r2["categories"])
    # batch == single
    b = svc.predict_batch([INPUTS["banglish"], INPUTS["bangla"]], m)
    s0, s1 = svc.predict(INPUTS["banglish"], m), svc.predict(INPUTS["bangla"], m)
    chk(f"{m}:batch_equals_single", b[0]["binary"] == s0["binary"] and b[1]["binary"] == s1["binary"] and b[0]["categories"] == s0["categories"])

# 4. safe error handling ---------------------------------------------------------------------------------
m0 = a.models[0]
rt = svc._load(m0)
orig = rt.predict


def boom(_x):
    raise RuntimeError("D:/private/path/secret.txt exploded")


rt.predict = boom
e = svc.predict("test", m0)
rt.predict = orig
chk("exception_becomes_error_result_without_leaking_message", e["status"] == "error" and not e["scored"] and "secret" not in json.dumps(e) and e["error"]["type"] == "InferenceError")
try:
    svc.predict("x", "Z")
    chk("unknown_model_id_rejected", False)
except ValueError:
    chk("unknown_model_id_rejected", True)

# 5. isolation --------------------------------------------------------------------------------------------
chk("no_network_use", not NET, str(NET[:3]))
if forbid is not None:
    chk("no_file_opened_outside_package_under_forbid_root", not VIOL, str(sorted(set(VIOL))[:5]))
res = {"models": a.models, "passed": sum(ok for _, ok, _ in R), "total": len(R), "all_passed": all(ok for _, ok, _ in R), "inputs": summary,
       "failures": [n for n, ok, _ in R if not ok]}
(PKG / "tests" / "smoke_test_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(f"\n{res['passed']}/{res['total']} checks passed")
sys.exit(0 if res["all_passed"] else 1)
