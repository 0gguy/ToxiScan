"""External-prediction compatibility artifacts (readiness revision 2, deviation RD-2). No held-out content is involved.

Root cause (RD-2). Model C's external writer (model_c/phase2/external.py) stored ids with ``df.ext_id.values.astype("U")``. Under
pandas 3 that column is a ``StringArray`` whose ``astype("U")`` returns an OBJECT ndarray, so ``np.savez`` pickled the eight
``<model>__<dataset>__ext_id`` members of ``external_predictions.npz``. The coordinated evaluator loads it with
``allow_pickle=False`` (correctly), which raises ``ValueError: Object arrays cannot be loaded``. Model B's BOC predictions are a
zlib-compressed joblib pickle that the rev0/rev1 evaluator loaded with an unrestricted ``joblib.load`` during the one-shot run.

Strategy. The ORIGINAL artifacts are never modified. ONCE, during readiness (never inside the one-shot evaluation):
  * Model C npz - every object member is decoded twice, independently, and the decodings must agree element for element:
      (a) ``static_decode_object_array``: a pickletools opcode walk with a symbolic stack. It executes and imports NOTHING, admits a
          fixed opcode whitelist and exactly the three numpy globals below, and checks the ndarray reconstruction structure;
      (b) ``restricted_unpickle``: ``pickle.Unpickler`` whose ``find_class`` admits ONLY numpy._core.multiarray._reconstruct,
          numpy.ndarray and numpy.dtype (any other global -> refused before construction).
    Every element must be ``str``. Non-object members are read with ``allow_pickle=False`` and copied unchanged.
  * Model B joblib - decoded with joblib's ``NumpyUnpickler`` restricted to NumpyArrayWrapper / numpy.ndarray / numpy.dtype.
  Each is written as an uncompressed npz with Unicode ('<U') id arrays + a provenance record (external_compat_rev2.json) that the
  evaluator manifest pins.
At evaluation time only ``load_model_c_compat`` / ``load_model_b_compat`` run: SHA-256 of the original AND the compat file are
verified (mismatch -> ExternalIntegrityError, fatal), ``np.load(allow_pickle=False)``, keys / dtypes / shapes / ids validated
(violation -> ExternalDataContractError, recoverable), and every Model C numeric array is compared byte-exactly with the original
file's own (non-object, pickle-free) members. Nothing is deserialised with pickle during the evaluation.

Residual risk (documented in reports/FINAL_EVALUATION_READINESS_REVISION_2.md): a matching checksum does not make an untrusted
pickle safe; the restriction to three numpy globals (plus NumpyArrayWrapper for joblib) is what bounds what decoding can construct,
and the decoding ran once, offline, on local artifacts produced by this project's own Model B / Model C prompts.
"""
from __future__ import annotations

import hashlib
import io
import json
import pickle
import pickletools
import zipfile
from pathlib import Path

import numpy as np
import numpy.lib.format as NF


class ExternalIntegrityError(RuntimeError):
    """FATAL: checksum / provenance mismatch or tampering of an external input (never recoverable)."""


class ExternalSecurityError(ExternalIntegrityError):
    """FATAL: a pickle global / opcode outside the whitelist, or a pickle-requiring (object) member inside a pinned compat artifact."""


class ExternalDataContractError(ValueError):
    """RECOVERABLE (external stage only): an external artifact or table violates its documented data contract (format, keys,
    dtypes, shapes, missing / duplicate ids, empty eligible cohort). Raised ONLY by the explicit validators in this module and in
    external.py - never produced by wrapping arbitrary exceptions."""


NUMPY_GLOBALS = frozenset({("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype")})
JOBLIB_GLOBALS = frozenset({("joblib.numpy_pickle", "NumpyArrayWrapper"), ("numpy", "ndarray"), ("numpy", "dtype")})
STATIC_OPCODES = frozenset({"PROTO", "FRAME", "STOP", "MARK", "MEMOIZE", "BINGET", "LONG_BINGET", "SHORT_BINUNICODE", "BINUNICODE",
                            "SHORT_BINBYTES", "BININT1", "BININT2", "BININT", "NEWTRUE", "NEWFALSE", "NONE", "TUPLE", "TUPLE1",
                            "TUPLE2", "TUPLE3", "EMPTY_LIST", "APPEND", "APPENDS", "STACK_GLOBAL", "REDUCE", "BUILD"})
MODEL_C_EXT_MODELS = ("C3", "C4", "C3aug", "R9")
MODEL_C_EXT_DATASETS = ("tb_olid", "boc")
MODEL_B_BOC_MODELS = ("R9c", "B2b_aug", "F5c", "F4c")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + repr(a.shape).encode() + a.tobytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ decoding (readiness only)
class _G:            # symbolic global (never imported)
    def __init__(self, mod, name):
        self.ref = (mod, name)


class _R:            # symbolic REDUCE result
    def __init__(self, fn, args):
        self.fn, self.args, self.state = fn, args, None


def static_decode_object_array(raw: bytes) -> list[str]:
    """Decode a numpy 1-D object array pickle of plain strings WITHOUT executing it (symbolic stack over pickletools opcodes)."""
    stack, memo, marks = [], {}, []
    for op, arg, _pos in pickletools.genops(raw):
        n = op.name
        if n not in STATIC_OPCODES:
            raise ExternalSecurityError(f"pickle opcode {n} is outside the static whitelist")
        if n in ("PROTO", "FRAME"):
            continue
        if n == "STOP":
            break
        if n in ("SHORT_BINUNICODE", "BINUNICODE", "SHORT_BINBYTES", "BININT1", "BININT2", "BININT"):
            stack.append(arg)
        elif n in ("NEWTRUE", "NEWFALSE", "NONE"):
            stack.append({"NEWTRUE": True, "NEWFALSE": False, "NONE": None}[n])
        elif n == "MEMOIZE":
            memo[len(memo)] = stack[-1]
        elif n in ("BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
        elif n == "MARK":
            marks.append(len(stack))
        elif n == "TUPLE":
            k = marks.pop()
            t = tuple(stack[k:])
            del stack[k:]
            stack.append(t)
        elif n in ("TUPLE1", "TUPLE2", "TUPLE3"):
            k = int(n[-1])
            t = tuple(stack[-k:])
            del stack[-k:]
            stack.append(t)
        elif n == "EMPTY_LIST":
            stack.append([])
        elif n == "APPEND":
            v = stack.pop()
            stack[-1].append(v)
        elif n == "APPENDS":
            k = marks.pop()
            items = stack[k:]
            del stack[k:]
            stack[-1].extend(items)
        elif n == "STACK_GLOBAL":
            name, mod = stack.pop(), stack.pop()
            if (mod, name) not in NUMPY_GLOBALS:
                raise ExternalSecurityError(f"pickle global {mod}.{name} is not permitted")
            stack.append(_G(mod, name))
        elif n == "REDUCE":
            args, fn = stack.pop(), stack.pop()
            stack.append(_R(fn, args))
        elif n == "BUILD":
            state = stack.pop()
            if not isinstance(stack[-1], _R):
                raise ExternalDataContractError("BUILD target is not a reconstructed object")
            stack[-1].state = state
    if len(stack) != 1 or not isinstance(stack[0], _R):
        raise ExternalDataContractError("pickle does not reduce to a single reconstructed object")
    top = stack[0]
    if not (isinstance(top.fn, _G) and top.fn.ref == ("numpy._core.multiarray", "_reconstruct")
            and isinstance(top.args, tuple) and isinstance(top.args[0], _G) and top.args[0].ref == ("numpy", "ndarray")):
        raise ExternalDataContractError("pickle is not a numpy ndarray reconstruction")
    st = top.state
    if not (isinstance(st, tuple) and len(st) == 5 and isinstance(st[2], _R) and st[2].fn.ref == ("numpy", "dtype")
            and st[2].args[0] == "O8" and isinstance(st[4], list) and isinstance(st[1], tuple) and len(st[1]) == 1):
        raise ExternalDataContractError("pickle is not a 1-D numpy object array")
    vals = st[4]
    if len(vals) != st[1][0] or not all(type(v) is str for v in vals):
        raise ExternalDataContractError("object array length mismatch or non-string elements")
    return list(vals)


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in NUMPY_GLOBALS:
            raise ExternalSecurityError(f"refused pickle global {module}.{name}")
        return super().find_class(module, name)


def restricted_unpickle(raw: bytes):
    return _NumpyOnlyUnpickler(io.BytesIO(raw)).load()


def _npz_members(path):
    """{name: (dtype, shape, fortran, payload_bytes)} read from the .npy headers (no array construction)."""
    out = {}
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            with z.open(n) as f:
                v = NF.read_magic(f)
                shape, fortran, dtype = (NF.read_array_header_1_0 if v == (1, 0) else NF.read_array_header_2_0)(f)
                out[n[:-4] if n.endswith(".npy") else n] = (dtype, shape, fortran, f.read())
    return out


def decode_model_c_npz(src) -> tuple[dict, dict]:
    """(arrays with '<U' ids, per-member decoding evidence). Readiness-time only."""
    arrays, ev = {}, {}
    for name, (dtype, shape, fortran, payload) in _npz_members(src).items():
        if dtype.hasobject:
            a = static_decode_object_array(payload)
            b = restricted_unpickle(payload)
            if not (isinstance(b, np.ndarray) and b.dtype == object and b.shape == tuple(shape)):
                raise ExternalDataContractError(f"{name}: restricted decoding is not a {shape} object array")
            bl = b.tolist()
            if not all(type(x) is str for x in bl) or a != bl:
                raise ExternalDataContractError(f"{name}: static and restricted decodings disagree")
            u = np.array(a, dtype=str)
            if u.tolist() != a:
                raise ExternalDataContractError(f"{name}: Unicode conversion changed values")
            arrays[name] = u
            ev[name] = {"source_dtype": "object (pickled)", "compat_dtype": u.dtype.str, "shape": list(u.shape),
                        "decoders": "static opcode walk == restricted numpy-only unpickler", "n_unique": int(len(set(a)))}
        else:
            with zipfile.ZipFile(src) as z, z.open(name + ".npy") as f:
                arr = NF.read_array(f, allow_pickle=False)
            arrays[name] = arr
            ev[name] = {"source_dtype": dtype.str, "compat_dtype": arr.dtype.str, "shape": list(arr.shape), "copied_unchanged": True}
        ev[name]["values_sha256"] = array_sha256(arrays[name])
    return arrays, ev


class _RestrictedJoblibUnpickler:
    """joblib NumpyUnpickler subclass built lazily (joblib imported only for this readiness conversion)."""

    @staticmethod
    def load(raw_decompressed: bytes):
        import joblib.numpy_pickle as NP

        class U(NP.NumpyUnpickler):
            def find_class(self, module, name):
                if (module, name) not in JOBLIB_GLOBALS:
                    raise ExternalSecurityError(f"refused joblib pickle global {module}.{name}")
                return super().find_class(module, name)
        return U("", io.BytesIO(raw_decompressed), True).load()


def decode_model_b_joblib(src) -> tuple[dict, dict]:
    import zlib
    raw = Path(src).read_bytes()
    d = zlib.decompressobj()
    data = d.decompress(raw) + d.flush()
    if d.unused_data:
        raise ExternalDataContractError("unexpected trailing data after the zlib stream")
    obj = _RestrictedJoblibUnpickler.load(data)
    if not isinstance(obj, dict) or "ext_id" not in obj:
        raise ExternalDataContractError("Model B BOC predictions are not a dict with 'ext_id'")
    ids = obj["ext_id"]
    if not all(type(x) is str for x in ids):
        raise ExternalDataContractError("Model B BOC ext_id contains non-string values")
    arrays = {"ext_id": np.array(list(ids), dtype=str)}
    if arrays["ext_id"].tolist() != list(ids):
        raise ExternalDataContractError("Unicode conversion changed Model B ids")
    for m in MODEL_B_BOC_MODELS:
        if m not in obj:
            raise ExternalDataContractError(f"Model B BOC predictions lack {m}")
        pb, db, Dm = obj[m]
        for k, v in (("pb", pb), ("db", db), ("Dm", Dm)):
            if not isinstance(v, np.ndarray) or v.dtype == object:
                raise ExternalDataContractError(f"Model B {m}.{k} is not a numeric ndarray")
            arrays[f"{m}__{k}"] = v
    extra = sorted(set(obj) - {"ext_id", *MODEL_B_BOC_MODELS})
    if extra:
        raise ExternalDataContractError(f"unexpected Model B keys {extra}")
    ev = {k: {"dtype": v.dtype.str, "shape": list(v.shape), "values_sha256": array_sha256(v)} for k, v in arrays.items()}
    return arrays, ev


def _write_npz(dst: Path, arrays: dict):
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **arrays)
    z = np.load(dst, allow_pickle=False)                      # read-back without pickle
    for k, v in arrays.items():
        r = z[k]
        if r.dtype != v.dtype or r.shape != v.shape or not np.array_equal(r, v):
            raise ExternalDataContractError(f"compat read-back differs for {k}")


# ------------------------------------------------------------------------------------------------ evaluation-time loaders
def _verify_files(root: Path, rec: dict, what: str):
    for key in ("source", "compat"):
        p = root / rec[key]
        if not p.is_file():
            raise ExternalIntegrityError(f"{what}: {key} file missing ({rec[key]})")
        if sha256(p) != rec[f"{key}_sha256"]:
            raise ExternalIntegrityError(f"{what}: {key} file SHA-256 differs from the pinned value ({rec[key]})")


def _load_npz_no_pickle(path: Path, what: str) -> dict:
    z = np.load(path, allow_pickle=False)
    out = {}
    for k in z.files:
        try:
            out[k] = z[k]
        except ValueError as e:                               # object member: refused (no pickle), never decoded here
            if "allow_pickle" in str(e) or "Object arrays" in str(e):
                raise ExternalSecurityError(f"{what}: member {k} of a pinned compat artifact needs pickle (refused)") from e
            raise
    return out


def load_model_c_compat(root: Path, rec: dict) -> dict:
    """Model C external predictions from the pinned compat artifact. No pickle. See module docstring."""
    what = "Model C external predictions"
    _verify_files(root, rec, what)
    arr = _load_npz_no_pickle(root / rec["compat"], what)
    if set(arr) != set(rec["members"]):
        raise ExternalDataContractError(f"{what}: member set differs from the pinned record")
    for m in MODEL_C_EXT_MODELS:
        for ds in MODEL_C_EXT_DATASETS:
            ids, p, d = (arr.get(f"{m}__{ds}__{f}") for f in ("ext_id", "p_toxic", "decision"))
            if ids is None or p is None or d is None:
                raise ExternalDataContractError(f"{what}: {m}/{ds} lacks ext_id / p_toxic / decision")
            if ids.dtype.kind != "U" or p.dtype.kind != "f" or d.dtype.kind not in "iu":
                raise ExternalDataContractError(f"{what}: {m}/{ds} dtypes {ids.dtype}/{p.dtype}/{d.dtype} violate the contract")
            if not (ids.ndim == p.ndim == d.ndim == 1 and len(ids) == len(p) == len(d)):
                raise ExternalDataContractError(f"{what}: {m}/{ds} array shapes differ")
            if len(set(ids.tolist())) != len(ids):
                raise ExternalDataContractError(f"{what}: {m}/{ds} duplicate ext ids")
            if not np.isin(d, (0, 1)).all():
                raise ExternalDataContractError(f"{what}: {m}/{ds} decisions are not binary")
    orig = np.load(root / rec["source"], allow_pickle=False)  # original numeric members load without pickle
    for k, v in arr.items():
        if k.endswith("__ext_id"):
            continue
        o = orig[k]
        if o.dtype != v.dtype or o.shape != v.shape or not np.array_equal(o, v):
            raise ExternalIntegrityError(f"{what}: compat member {k} differs from the original artifact")
    for k, h in rec["members"].items():
        if array_sha256(arr[k]) != h["values_sha256"]:
            raise ExternalIntegrityError(f"{what}: values of {k} differ from the pinned record")
    return arr


def load_model_b_compat(root: Path, rec: dict) -> dict:
    """{'ext_id': list[str], model: (pb, db, Dm)} from the pinned compat artifact. No pickle; the original joblib is only hashed."""
    what = "Model B BOC predictions"
    _verify_files(root, rec, what)
    arr = _load_npz_no_pickle(root / rec["compat"], what)
    if set(arr) != set(rec["members"]):
        raise ExternalDataContractError(f"{what}: member set differs from the pinned record")
    for k, h in rec["members"].items():
        if array_sha256(arr[k]) != h["values_sha256"]:
            raise ExternalIntegrityError(f"{what}: values of {k} differ from the pinned record")
    ids = arr["ext_id"]
    if ids.dtype.kind != "U" or ids.ndim != 1 or len(set(ids.tolist())) != len(ids):
        raise ExternalDataContractError(f"{what}: ext_id must be unique 1-D Unicode")
    out = {"ext_id": ids.tolist()}
    for m in MODEL_B_BOC_MODELS:
        pb, db, Dm = arr[f"{m}__pb"], arr[f"{m}__db"], arr[f"{m}__Dm"]
        if not (pb.shape == db.shape == (len(ids),) and Dm.shape == (len(ids), 9)):
            raise ExternalDataContractError(f"{what}: {m} array shapes violate the contract")
        if pb.dtype.kind != "f" or not np.isin(db, (0, 1)).all() or not np.isin(Dm, (0, 1)).all():
            raise ExternalDataContractError(f"{what}: {m} dtypes / decision values violate the contract")
        out[m] = (pb, db, Dm)
    return out


def load_compat_config(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ readiness stage
COMPAT_DIR_REL = "artifacts/finalisation/pretest/compat"


def _is_ordered_subsequence(sub: list, full: list) -> bool:
    it = iter(full)
    return all(any(x == y for y in it) for x in sub)


def build_compat(root: Path, plan: dict, compat_dir_rel: str, revision: str, id_reference: dict | None = None,
                 model_c_overlap_counts: dict | None = None) -> dict:
    """Decode both originals (restricted, see module docstring), check the id contract, write the compat npz files and return the
    provenance record. ``id_reference`` = {'tb_olid': [...], 'boc': [...]} ext ids in dataset-loader order (optional)."""
    import time
    root = Path(root)
    src_c, src_b = root / plan["model_c_external_predictions"], root / plan["model_b_boc_predictions"]
    arr_c, ev_c = decode_model_c_npz(src_c)
    arr_b, ev_b = decode_model_b_joblib(src_b)
    idc = {}
    for ds in MODEL_C_EXT_DATASETS:
        seqs = [arr_c[f"{m}__{ds}__ext_id"].tolist() for m in MODEL_C_EXT_MODELS]
        idc[ds] = {"n": len(seqs[0]), "identical_across_models": all(q == seqs[0] for q in seqs), "unique": len(set(seqs[0])) == len(seqs[0])}
        if id_reference is not None:
            idc[ds]["ordered_subsequence_of_dataset_loader"] = _is_ordered_subsequence(seqs[0], id_reference[ds])
        if model_c_overlap_counts is not None:
            idc[ds]["n_matches_model_c_overlap_audit"] = len(seqs[0]) == model_c_overlap_counts[ds]
    bids = arr_b["ext_id"].tolist()
    idb = {"n": len(bids), "unique": len(set(bids)) == len(bids), "identical_to_model_c_boc_ids": bids == arr_c["C3aug__boc__ext_id"].tolist()}
    if id_reference is not None:
        idb["ordered_subsequence_of_dataset_loader"] = _is_ordered_subsequence(bids, id_reference["boc"])
    ok_ids = all(all(v for k, v in d.items() if k != "n") for d in idc.values()) and all(v for k, v in idb.items() if k != "n")
    if not ok_ids:
        raise ExternalDataContractError(f"external id contract failed: {idc} {idb}")
    cdir = root / compat_dir_rel
    dst_c, dst_b = cdir / "model_c_external_predictions_compat.npz", cdir / "model_b_boc_predictions_compat.npz"
    _write_npz(dst_c, arr_c)
    _write_npz(dst_b, arr_b)
    dec = Path(__file__)
    return {"revision": revision, "deviation": "RD-2", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "purpose": "pickle-free, Unicode-id copies of two pinned external prediction artifacts; originals unchanged",
            "decoder_source": "src/toxiscan/finalisation/evaluator/extcompat.py", "decoder_source_sha256": sha256(dec),
            "permitted_globals": {"model_c": sorted(".".join(g) for g in NUMPY_GLOBALS), "model_b": sorted(".".join(g) for g in JOBLIB_GLOBALS)},
            "model_c_external_predictions": {"source": plan["model_c_external_predictions"], "source_sha256": sha256(src_c),
                                             "compat": dst_c.relative_to(root).as_posix(), "compat_sha256": sha256(dst_c), "members": ev_c},
            "model_b_boc_predictions": {"source": plan["model_b_boc_predictions"], "source_sha256": sha256(src_b),
                                        "compat": dst_b.relative_to(root).as_posix(), "compat_sha256": sha256(dst_b), "members": ev_b},
            "id_contract": {"model_c": idc, "model_b": idb}, "no_model_inference": True, "held_out_content_accessed": False}


def stage_build_compat() -> dict:
    """Readiness revision 2: build + verify the two real compat artifacts and their provenance record (external data only)."""
    from .. import cfg as F
    from ...model_b.phase2 import external as EB
    from ...phase3 import external as EA
    plan = json.loads((F.CONFIGS / "external_overlap_plan.json").read_text(encoding="utf-8"))
    inv = json.loads((F.CONFIGS / "candidate_inventory.json").read_text(encoding="utf-8"))
    root = F.ROOT
    for rel in (plan["model_c_external_predictions"], plan["model_b_boc_predictions"]):
        if inv["pinned_files"].get(rel) != sha256(root / rel):
            raise ExternalIntegrityError(f"{rel} does not match its candidate-inventory pin: refusing to decode")
    ref = {"tb_olid": EA.load("tb_olid").ext_id.astype(str).tolist(), "boc": EB.load_boc().ext_id.astype(str).tolist()}
    audit_c = json.loads((root / "artifacts/model_c/phase2/external/overlap_audit.json").read_text(encoding="utf-8"))
    counts = {"tb_olid": audit_c["tb_olid"]["n"] - audit_c["tb_olid"]["excluded"], "boc": audit_c["boc"]["n"] - audit_c["boc"]["any_internal_overlap"]}
    rec = build_compat(root, plan, COMPAT_DIR_REL, F.REVISION, ref, counts)
    rec["source_pins"] = {"candidate_inventory": {k: inv["pinned_files"][plan[k]] for k in ("model_c_external_predictions", "model_b_boc_predictions")}}
    p = F.CONFIGS / F.EXTERNAL_COMPAT_NAME
    p.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    lc, lb = load_model_c_compat(root, rec["model_c_external_predictions"]), load_model_b_compat(root, rec["model_b_boc_predictions"])
    ev_c = rec["model_c_external_predictions"]["members"]
    out = {"ok": True, "config": p.relative_to(root).as_posix(), "config_sha256": sha256(p),
           "model_c": {k: rec["model_c_external_predictions"][k] for k in ("source", "source_sha256", "compat", "compat_sha256")},
           "model_b": {k: rec["model_b_boc_predictions"][k] for k in ("source", "source_sha256", "compat", "compat_sha256")},
           "n_object_members_converted": sum(1 for v in ev_c.values() if v["source_dtype"].startswith("object")),
           "n_members_copied_unchanged": sum(1 for v in ev_c.values() if v.get("copied_unchanged")),
           "id_contract": rec["id_contract"], "evaluation_time_loaders_ok": bool(len(lc) == len(ev_c) and len(lb["ext_id"]) == rec["id_contract"]["model_b"]["n"])}
    (F.EVIDENCE / "external_compat_build_rev2.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out
