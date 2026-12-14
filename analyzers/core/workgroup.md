# Workgroup Grid, Wave Splitting & Quantization (`analyzers/core/workgroup.md`)

This module analyzes how workgroups (WGs / PIDs) map onto CUs and XCDs, how waves inside a WG split the $`B_M \times B_N`$ output tile, and how **Split-K** and **wave quantization** impact utilization.

## Key Concepts

### 1. Workgroups vs. Waves
- A **workgroup (PID)** computes one $`B_M \times B_N`$ output tile (or a $K / \text{ksplit}$ slice of it).
- Inside each WG, `waves_m × waves_n` wavefronts (64 lanes each on CDNA) partition the output tile so each wave owns a `(B_M / waves_m) × (B_N / waves_n)` sub-tile.
- **Total waves per CU** = `wgs_per_cu × (waves_m × waves_n)`.
  - Example: `1 WG/CU × (2×4 = 8 waves/WG) = 8 waves/CU` enables **ping-pong scheduling** and maximizes LDS reuse per WG.
  - Example: `2 WGs/CU × (2×2 = 4 waves/WG) = 8 waves/CU` uses two independent WGs with independent `s_barrier`s and lower per-WG LDS footprint.

### 2. Wave M/N Split Trade-off
- **LDS Read Amplification**: Each wave reads its slice of A (`B_M / waves_m`) and B (`B_N / waves_n`). Across the whole WG:
  - Total A read from LDS = `waves_n × (B_M × B_K)`
  - Total B read from LDS = `waves_m × (B_N × B_K)`
  - Keeping `waves_m` and `waves_n` balanced (e.g., `2×2`, `2×4`, `4×2`) minimizes total LDS→VGPR traffic! Skewed splits like `1×8` read A **8×** from LDS.
- **Divisibility**: `B_M / waves_m` and `B_N / waves_n` must be multiples of the MFMA instruction's `m` and `n` (typically 16 or 32).

### 3. Wave Quantization (Tail Effect)
Requested occupancy limits resource feasibility. Execution uses at most `ceil(total_wgs / num_cus)` WGs per CU, with a separate final round if it is smaller. Grid quantization measures unused slots in the last layer of WGs across $C$ CUs, not unused residency capacity:

```math
\eta_{\text{quant}} = \frac{W}{\lceil W/C \rceil \cdot C}
```

- On `gfx950` (256 CUs, 1 WG/CU): 256 WGs → **100%**, 257 WGs → **50.2%**!
- Mitigations: adjust `block_m`/`block_n`, increase `ksplit`, or use **Stream-K**.

### 4. Split-K Trade-off
- **When it helps**: Small $M \times N$ with large $K$ (`total_wgs < num_cus`), or memory-bound workloads that need more concurrent WGs to saturate all HBM channels.
- **Costs**:
  1. Extra HBM traffic: writing `ksplit` FP32 partial outputs + a reduction pass.
  2. Shorter K-loop (`num_k_iters = ceil(K / (ksplit * BK))`): if `num_k_iters` drops below ~4–8, pipeline prologue/epilogue overhead reduces efficiency.

### 5. Heterogeneous MoE Tail Synchronization (Shared + Routed Experts)
When fusing heterogeneous workloads in one grid (e.g., slower MXFP4 routed experts + faster FP8 shared experts), order identical slow→fast slots on every XCD (e.g., `routed 0..k-1 → shared`) so all XCDs hit the fast tail simultaneously with zero straggler CUs.
