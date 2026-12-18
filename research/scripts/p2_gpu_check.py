"""Phase 2 - real GPU verification of the complete training stack (not just a tensor op).

Writes artifacts/phase2/logs/gpu_verification.json. Exits non-zero if any check fails.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "phase2" / "logs" / "gpu_verification.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

res: dict = {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__}
checks: dict = {}


def check(name, fn):
    try:
        val = fn()
        checks[name] = {"passed": True, "detail": val}
    except Exception as e:  # noqa: BLE001 - we record every failure explicitly
        checks[name] = {"passed": False, "detail": repr(e)}


check("cuda_available", lambda: bool(torch.cuda.is_available()) or (_ for _ in ()).throw(RuntimeError("CUDA not available")))
res["cuda_runtime"] = torch.version.cuda
res["cudnn"] = torch.backends.cudnn.version()
if torch.cuda.is_available():
    dev = torch.device("cuda")
    p = torch.cuda.get_device_properties(0)
    res["device_name"] = p.name
    res["compute_capability"] = f"{p.major}.{p.minor}"
    res["total_memory_mib"] = p.total_memory // 2**20
    res["bf16_supported"] = torch.cuda.is_bf16_supported()
    res["fp16_supported"] = True  # all CUDA devices with cc >= 5.3

    def tensor_op():
        x = torch.randn(2048, 2048, device=dev)
        y = (x @ x).sum().item()
        assert x.is_cuda
        return f"matmul ok, sum={y:.2f}"
    check("tensor_operation", tensor_op)

    def mlp_train():
        torch.manual_seed(0)
        m = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10)).to(dev)
        assert all(p.is_cuda for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        x = torch.randn(256, 64, device=dev)
        y = (x[:, :10] > 0).float()
        lossf = torch.nn.BCEWithLogitsLoss()
        losses = []
        for _ in range(50):
            opt.zero_grad()
            loss = lossf(m(x), y)            # forward
            loss.backward()                  # backward
            assert m[0].weight.grad is not None and m[0].weight.grad.is_cuda
            opt.step()                       # optimiser step
            losses.append(loss.item())
        assert losses[-1] < losses[0]
        return {"loss_first": losses[0], "loss_last": losses[-1]}
    check("forward_backward_optimizer_step", mlp_train)

    def amp_bf16():
        m = torch.nn.Linear(256, 9).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x = torch.randn(64, 256, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x)
            assert out.dtype == torch.bfloat16
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), torch.zeros_like(out.float()))
        loss.backward()
        opt.step()
        return f"bf16 autocast ok, loss={loss.item():.4f}"
    check("bf16_autocast_training_step", amp_bf16)

    def tiny_transformer():
        from transformers import BertConfig, BertModel
        torch.manual_seed(0)
        cfg = BertConfig(vocab_size=500, hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=128, max_position_embeddings=64)
        enc = BertModel(cfg).to(dev)
        head = torch.nn.Linear(64, 10).to(dev)
        params = list(enc.parameters()) + list(head.parameters())
        assert all(p.is_cuda for p in params)
        opt = torch.optim.AdamW(params, lr=1e-3)
        ids = torch.randint(5, 500, (32, 24), device=dev)
        mask = torch.ones_like(ids)
        mask[:, 18:] = 0
        y = torch.randint(0, 2, (32, 10), device=dev).float()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        losses = []
        for _ in range(30):
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
                logits = head(h)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
        assert losses[-1] < losses[0], "transformer did not learn on a memorisable batch"
        return {"loss_first": losses[0], "loss_last": losses[-1], "seconds": time.perf_counter() - t0,
                "peak_mem_mib": torch.cuda.max_memory_allocated() / 2**20,
                "logits_device": str(logits.device)}
    check("tiny_transformer_training_smoke_test", tiny_transformer)

res["checks"] = checks
res["all_passed"] = all(c["passed"] for c in checks.values())
OUT.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
print(json.dumps(res, indent=2, default=str))
sys.exit(0 if res["all_passed"] else 1)
