"""
Demo 2 — CPU Wins: Random Pointer Chasing (Serial Dependency + Cache Hierarchy)

24 independent chains each follow 5M sequential hops through a random
permutation table of 8M int32 entries (32 MB).

Each step: pos = table[pos]  — serial dependency, next address depends on
current value, so no instruction-level parallelism is possible.

CPU: Numba @njit(parallel=True) with prange over 24 chains
GPU: Numba @cuda.jit, 1 block x 32 threads (24 active, 8 idle)

Why CPU wins (two compounding reasons):
  1. Cache hierarchy: 32 MB table fits in Ryzen's 64 MB L3 → ~10 ns/hop after
     warmup.  RTX 5060 Ti L2 is ~6 MB → nearly every hop is a GDDR6X miss →
     ~200 ns/hop.  That's a 20x latency advantage per step.
  2. GPU under-utilization: only 24 chains → GPU uses 24 of 4096 cores.
     The massive parallelism advantage disappears entirely.

Combined: CPU wins by ~10-20x.
"""

import time
import numpy as np
from numba import njit, prange, cuda

N_CHAINS        = 24
TABLE_SIZE      = 8 * 1024 * 1024   # 8M entries = 32 MB as int32
STEPS_PER_CHAIN = 5_000_000

# ── Kernels ───────────────────────────────────────────────────────────────────

@njit(parallel=True)
def pointer_chase_cpu(table, starts, outputs, steps):
    for i in prange(N_CHAINS):
        pos = starts[i]
        for _ in range(steps):
            pos = table[pos]
        outputs[i] = pos


@cuda.jit
def pointer_chase_gpu(table, starts, outputs):
    i = cuda.grid(1)
    if i < starts.shape[0]:
        pos = starts[i]
        for _ in range(STEPS_PER_CHAIN):
            pos = table[pos]
        outputs[i] = pos


# ── Build table and starting positions ───────────────────────────────────────
print(f"Building random permutation table ({TABLE_SIZE // (1024*1024)}M entries, "
      f"{TABLE_SIZE * 4 // (1024*1024)} MB)...")
table  = np.random.permutation(TABLE_SIZE).astype(np.int32)
starts = np.arange(N_CHAINS, dtype=np.int32)

# Transfer to GPU outside timed section
d_table  = cuda.to_device(table)
d_starts = cuda.to_device(starts)
d_outputs = cuda.device_array(N_CHAINS, dtype=np.int32)

# ── Warmup both JIT paths ─────────────────────────────────────────────────────
print("Warming up JIT compilers (may take a moment)...")
cpu_warmup_out = np.zeros(N_CHAINS, dtype=np.int32)
pointer_chase_cpu(table, starts, cpu_warmup_out, 1000)   # compile CPU kernel

pointer_chase_gpu[1, 32](d_table, d_starts, d_outputs)  # compile GPU kernel
cuda.synchronize()
print("Warmup done.")

# ── CPU timing ────────────────────────────────────────────────────────────────
print("\nRunning CPU trials...")
cpu_out   = np.zeros(N_CHAINS, dtype=np.int32)
cpu_times = []
for i in range(4):
    t0 = time.perf_counter()
    pointer_chase_cpu(table, starts, cpu_out, STEPS_PER_CHAIN)
    t1 = time.perf_counter()
    cpu_times.append(t1 - t0)
    print(f"  CPU trial {i+1}: {cpu_times[-1]*1000:.1f} ms")

cpu_median = float(np.median(cpu_times))

# ── GPU timing ────────────────────────────────────────────────────────────────
print("\nRunning GPU trials...")
gpu_times = []
for i in range(4):
    cuda.synchronize()
    t0 = time.perf_counter()
    pointer_chase_gpu[1, 32](d_table, d_starts, d_outputs)
    cuda.synchronize()   # wait for async GPU op
    t1 = time.perf_counter()
    gpu_times.append(t1 - t0)
    print(f"  GPU trial {i+1}: {gpu_times[-1]*1000:.1f} ms")

gpu_median = float(np.median(gpu_times))
gpu_out = d_outputs.copy_to_host()

# ── Correctness check ─────────────────────────────────────────────────────────
match = np.all(cpu_out == gpu_out)
print(f"\nCorrectness check (all {N_CHAINS} chain endpoints match): "
      f"{'PASS' if match else 'FAIL'}")
if not match:
    diff = np.where(cpu_out != gpu_out)[0]
    print(f"  Mismatches at chain indices: {diff}")

# ── Results table ─────────────────────────────────────────────────────────────
speedup = gpu_median / cpu_median
winner  = "CPU" if speedup > 1 else "GPU"
print("\n" + "="*60)
print(f"  Chains          : {N_CHAINS}  (1 per CPU thread / 1 per GPU thread)")
print(f"  Table size      : {TABLE_SIZE // (1024*1024)}M int32 entries  "
      f"({TABLE_SIZE * 4 // (1024*1024)} MB)")
print(f"  Steps per chain : {STEPS_PER_CHAIN:,}")
print(f"  CPU (Numba)     : {cpu_median*1000:.1f} ms  (median of 4 trials)")
print(f"  GPU (CUDA)      : {gpu_median*1000:.1f} ms  (median of 4 trials)")
print(f"  CPU/GPU ratio   : {speedup:.2f}x  ({winner} wins)")
print("="*60)
print()
