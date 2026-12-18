"""Model B GPU verification (section 14). Writes artifacts/model_b/phase1/logs/gpu_verification.json.

    .venv\\Scripts\\python.exe scripts\\model_b_gpu_check.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from toxiscan.model_b import mb_config as C  # noqa: E402


def main():
    r = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.executable, "torch": torch.__version__,
         "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
         "cudnn": torch.backends.cudnn.version()}
    if not torch.cuda.is_available():
        r["blocker"] = "CUDA not available"
        print(json.dumps(r, indent=1)); sys.exit(1)
    dev = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    r.update({"gpu": torch.cuda.get_device_name(0), "capability": torch.cuda.get_device_capability(0),
              "vram_total_mib": total / 2**20, "vram_free_mib": free / 2**20,
              "bf16_supported": torch.cuda.is_bf16_supported()})
    a = torch.randn(1024, 1024, device=dev); b = torch.randn(1024, 1024, device=dev)
    c = a @ b
    r["matmul_ok"] = bool(torch.allclose(c.cpu(), a.cpu() @ b.cpu(), atol=1e-2))
    m = torch.nn.Sequential(torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 10)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x, y = torch.randn(16, 64, device=dev), torch.randint(0, 2, (16, 10), device=dev).float()
    w0 = m[0].weight.detach().clone()
    for amp in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = m(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y)
        loss.backward(); opt.step(); opt.zero_grad()
        r[f"forward_backward_step_ok{'_bf16' if amp else '_fp32'}"] = bool(torch.isfinite(loss).item())
    r["weights_changed_after_step"] = bool(not torch.equal(w0, m[0].weight.detach()))
    r["param_device"] = str(next(m.parameters()).device); r["input_device"] = str(x.device)
    r["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    C.LOGS.mkdir(parents=True, exist_ok=True)
    (C.LOGS / "gpu_verification.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
