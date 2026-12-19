"""CUDA benchmark: math SDPA vs PyTorch reference vs Triton forward kernel.

Run on a CUDA Colab runtime:
    python benchmarks/benchmark.py --lengths 128 256 512 1024 --repeats 50

The math SDPA backend is forced to avoid silently benchmarking PyTorch's own
FlashAttention kernel. Timings are hardware/runtime-specific and are not
claimed to match the paper's reported speedups.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.attention import blockwise_attention
from src.triton_attention import triton_flash_attention


def timed_ms(fn, warmup: int, repeats: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def peak_memory_mb(fn) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512, 1024])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required. Select a GPU runtime in Colab.")
    if args.repeats <= 0 or args.warmup < 0:
        raise SystemExit("--repeats must be positive and --warmup cannot be negative")
    if args.batch <= 0 or args.heads <= 0 or args.head_dim <= 0:
        raise SystemExit("--batch, --heads and --head-dim must be positive")
    if any(n <= 0 for n in args.lengths):
        raise SystemExit("All sequence lengths must be positive")

    device = "cuda"
    dtype = torch.float16
    gpu = torch.cuda.get_device_name(0)
    triton_version = __import__("triton").__version__
    print("GPU:", gpu)
    print("PyTorch:", torch.__version__, "| CUDA:", torch.version.cuda, "| Triton:", triton_version)
    rows = []

    for n in args.lengths:
        torch.manual_seed(0)
        shape = (args.batch, args.heads, n, args.head_dim)
        q = torch.randn(shape, device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)

        def math_sdpa():
            with sdpa_kernel(SDPBackend.MATH):
                return F.scaled_dot_product_attention(q, k, v)

        candidates = {
            "PyTorch blockwise reference": lambda: blockwise_attention(q, k, v, block_size=64),
            "PyTorch SDPA (math backend)": math_sdpa,
            "Triton fused forward": lambda: triton_flash_attention(q, k, v),
        }

        reference = math_sdpa()
        for name, fn in candidates.items():
            output = fn()
            torch.cuda.synchronize()
            max_error = (output.float() - reference.float()).abs().max().item()
            latency = timed_ms(fn, args.warmup, args.repeats)
            memory = peak_memory_mb(fn)
            rows.append({
                "sequence_length": n,
                "implementation": name,
                "latency_ms": round(latency, 4),
                "peak_allocated_MB": round(memory, 2),
                "max_abs_error_vs_math_SDPA": max_error,
            })
            print(rows[-1])

    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv("results/benchmark.csv", index=False)
    environment = {
        "gpu": gpu,
        "pytorch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "triton": triton_version,
        "dtype": str(dtype),
        "batch": args.batch,
        "heads": args.heads,
        "head_dim": args.head_dim,
        "sequence_lengths": args.lengths,
        "warmup_iterations": args.warmup,
        "timed_iterations": args.repeats,
        "causal": False,
    }
    with open("results/environment.json", "w", encoding="utf-8") as f:
        json.dump(environment, f, indent=2)
        f.write("\\n")
    print("\\nSaved results/benchmark.csv and results/environment.json")
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
