"""Verify PyTorch CUDA, Hugging Face cache routing, and RTX 3070 compute/bandwidth."""

import os
import time
import torch
import transformers
import peft
import trl
from huggingface_hub import constants as hf_constants


def bench_matmul(dtype: torch.dtype, n: int = 4096, iters: int = 40) -> float:
    a = torch.randn((n, n), device="cuda", dtype=dtype)
    b = torch.randn((n, n), device="cuda", dtype=dtype)
    # Warmup
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = (2.0 * n * n * n) / dt / 1e12
    del a, b
    torch.cuda.empty_cache()
    return tflops


def bench_bandwidth(mb: int = 256, iters: int = 50) -> float:
    numel = (mb * 1024 * 1024) // 4
    x = torch.empty(numel, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    for _ in range(10):
        y.copy_(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y.copy_(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    # Read + write = 2 * mb
    gb_s = (2.0 * mb / 1024.0) / dt
    del x, y
    torch.cuda.empty_cache()
    return gb_s


def main() -> None:
    print("=== Environment ===")
    print(f"PyTorch:      {torch.__version__} (CUDA built: {torch.version.cuda})")
    print(f"Transformers: {transformers.__version__}")
    print(f"PEFT:         {peft.__version__}")
    print(f"TRL:          {trl.__version__}")
    print(f"HF_HOME:      {os.environ.get('HF_HOME', '<unset>')}")
    print(f"HF Hub Cache: {hf_constants.HF_HUB_CACHE}")

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA is not available in PyTorch!")

    props = torch.cuda.get_device_properties(0)
    free_b, total_b = torch.cuda.mem_get_info(0)
    print("\n=== GPU ===")
    print(f"Device:       {props.name} (SM {props.major}.{props.minor})")
    print(f"VRAM:         {free_b / 1e9:.2f} GB free / {total_b / 1e9:.2f} GB total")
    print(f"BF16 native:  {torch.cuda.is_bf16_supported()}")

    torch.backends.cuda.matmul.allow_tf32 = True
    print("\n=== RTX 3070 Micro-Benchmarks ===")
    fp16_tflops = bench_matmul(torch.float16)
    bf16_tflops = bench_matmul(torch.bfloat16)
    tf32_tflops = bench_matmul(torch.float32)
    bw_gbs = bench_bandwidth(256)
    print(f"GEMM 4096x4096 FP16: {fp16_tflops:6.1f} TFLOPS")
    print(f"GEMM 4096x4096 BF16: {bf16_tflops:6.1f} TFLOPS")
    print(f"GEMM 4096x4096 TF32: {tf32_tflops:6.1f} TFLOPS")
    print(f"VRAM Copy Bandwidth: {bw_gbs:6.1f} GB/s  (RTX 3070 theoretical peak: 448 GB/s)")


if __name__ == "__main__":
    main()
