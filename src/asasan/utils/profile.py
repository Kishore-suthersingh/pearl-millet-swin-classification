"""Parameter count, FLOPs and batch-1 inference latency for the attention comparison."""
import time

import torch


def count_params(model) -> float:
    """Millions of parameters."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def count_flops(model, img_size, device="cpu") -> float:
    """GFLOPs (2 x multiply-accumulates) of one forward pass."""
    try:
        from ptflops import get_model_complexity_info
        m = model.to(device).eval()
        with torch.no_grad():
            macs, _ = get_model_complexity_info(m, (3, img_size, img_size), as_strings=False,
                                                print_per_layer_stat=False, verbose=False,
                                                backend="aten")
        return float(macs) * 2 / 1e9
    except Exception:
        return float("nan")


@torch.no_grad()
def measure_latency(model, img_size, device="cuda", warmup=20, iters=100):
    model = model.to(device).eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000 / iters
    return {"latency_ms": ms, "fps": 1000.0 / ms}
