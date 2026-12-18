r"""Model C GPU / environment verification (section 12). Writes artifacts/model_c/phase1/logs/gpu_verification.json.

    .venv\Scripts\python.exe scripts\model_c_gpu_check.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import psutil  # noqa: E402
import torch  # noqa: E402

from toxiscan.model_c import cfg as C  # noqa: E402


def main():
    vm = psutil.virtual_memory()
    r = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "interpreter": sys.executable, "torch": torch.__version__,
         "cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
         "cudnn": torch.backends.cudnn.version(), "ram_total_gb": round(vm.total / 2**30, 1),
         "ram_available_gb": round(vm.available / 2**30, 1),
         "disk_free_gb_D": round(shutil.disk_usage(str(ROOT)).free / 2**30, 1)}
    if not torch.cuda.is_available():
        r["blocker"] = "CUDA not available - neural training refused (no CPU fallback)"
        print(json.dumps(r, indent=1)); sys.exit(1)
    dev = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    r.update({"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
              "vram_total_mib": round(total / 2**20), "vram_free_mib": round(free / 2**20),
              "bf16_supported": torch.cuda.is_bf16_supported()})
    torch.backends.cuda.matmul.allow_tf32 = False
    a = torch.randn(1024, 1024, device=dev, dtype=torch.float64)
    b = torch.randn(1024, 1024, device=dev, dtype=torch.float64)
    r["matmul_matches_cpu"] = bool(torch.allclose((a @ b).cpu(), a.cpu() @ b.cpu(), atol=1e-8))
    m = torch.nn.Sequential(torch.nn.Embedding(100, 32), torch.nn.Flatten(), torch.nn.Linear(32 * 8, 10)).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x, y = torch.randint(0, 100, (16, 8), device=dev), torch.randint(0, 2, (16, 10), device=dev).float()
    w0 = m[2].weight.detach().clone()
    for amp in (False, True):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = m(x)
        r[f"autocast_output_dtype_{'bf16' if amp else 'fp32'}"] = str(out.dtype)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out.float(), y)
        loss.backward(); opt.step(); opt.zero_grad()
        r[f"forward_backward_step_ok_{'bf16' if amp else 'fp32'}"] = bool(torch.isfinite(loss).item())
    r["weights_changed_after_step"] = bool(not torch.equal(w0, m[2].weight.detach()))
    r["param_device"] = str(next(m.parameters()).device)
    r["input_device"] = str(x.device)
    r["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    r["note"] = "existing .venv reused; PyTorch/CUDA not reinstalled; no system CUDA toolkit required for the wheel runtime"
    C.LOGS.mkdir(parents=True, exist_ok=True)
    (C.LOGS / "gpu_verification.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
