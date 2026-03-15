"""
Demo 1 — GPU Wins: Matrix Multiplication
C = A @ B on two 4096x4096 float32 matrices

CPU: NumPy (OpenBLAS)
GPU: CuPy (cuBLAS + Tensor Cores)

Why GPU wins: All output elements are independent — embarrassingly parallel.
RTX 5060 Ti Tensor Cores reach 10s of TFLOPS vs ~200 GFLOPS CPU.
Expected: ~50-80x GPU speedup.
"""

import time
import numpy as np
import cupy as cp

N = 4096

# ── Allocate arrays ──────────────────────────────────────────────────────────
print(f"Allocating {N}x{N} float32 matrices...")
A_np = np.random.randn(N, N).astype(np.float32)
B_np = np.random.randn(N, N).astype(np.float32)

# Transfer to GPU before timing
A_cp = cp.asarray(A_np)
B_cp = cp.asarray(B_np)
cp.cuda.Device().synchronize()

# ── Warmup ───────────────────────────────────────────────────────────────────
print("Warming up...")
# CPU warmup
_ = np.matmul(np.ones((128, 128), dtype=np.float32), np.ones((128, 128), dtype=np.float32))
# GPU warmup
_ = cp.matmul(cp.ones((128, 128), dtype=cp.float32), cp.ones((128, 128), dtype=cp.float32))
cp.cuda.Device().synchronize()

# ── CPU timing ───────────────────────────────────────────────────────────────
print("Running CPU trials...")
cpu_times = []
for i in range(4):
    t0 = time.perf_counter()
    C_cpu = np.matmul(A_np, B_np)
    t1 = time.perf_counter()
    cpu_times.append(t1 - t0)
    print(f"  CPU trial {i+1}: {cpu_times[-1]*1000:.1f} ms")

cpu_median = float(np.median(cpu_times))

# ── GPU timing ───────────────────────────────────────────────────────────────
print("Running GPU trials...")
gpu_times = []
for i in range(4):
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    C_gpu = cp.matmul(A_cp, B_cp)
    cp.cuda.Device().synchronize()  # wait for async GPU op
    t1 = time.perf_counter()
    gpu_times.append(t1 - t0)
    print(f"  GPU trial {i+1}: {gpu_times[-1]*1000:.1f} ms")

gpu_median = float(np.median(gpu_times))

# ── Correctness check ────────────────────────────────────────────────────────
ok = np.allclose(cp.asnumpy(C_gpu), C_cpu, atol=1e-3)
print(f"\nCorrectness check (np.allclose atol=1e-3): {'PASS' if ok else 'FAIL'}")

# ── Results table ─────────────────────────────────────────────────────────────
speedup = cpu_median / gpu_median
print("\n" + "="*50)
print(f"  Matrix size : {N}x{N} float32")
print(f"  CPU (NumPy) : {cpu_median*1000:.1f} ms  (median of 4 trials)")
print(f"  GPU (CuPy)  : {gpu_median*1000:.1f} ms  (median of 4 trials)")
print(f"  Speedup     : {speedup:.1f}x  (GPU wins)")
print("="*50)

