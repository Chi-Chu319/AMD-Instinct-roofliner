# Roofline & Regime Classification (`analyzers/core/roofline.md`)

This module classifies whether a GEMM or MoE workload is **memory-bound**, **compute-bound**, or **balanced**, and evaluates tile-level arithmetic intensity and padding waste.

## Key Formulas

### 1. Problem-Level Arithmetic Intensity
For dense GEMM and MoE, let `R = M * (top_k + shared_experts)` count all token-expert assignments. Dense GEMM has `R = M` and one active expert.

- **Useful matrix FLOPs**: $2 R N K$. Fused activation and reduction operations are not included in this FLOP count.
- **Compulsory Memory Traffic**:
  ```math
  B_{\text{ideal}} = (M \cdot K) b_A + (E_{\text{active}} \cdot N \cdot K) b_B + (R \cdot N) b_{\text{out}}
  ```
  This is the standard case. `gate_up_swiglu` writes `R * N/2` elements. Both down projections read `R * K` distinct intermediate elements. Use `down` for `R * N` outputs before a separate reduction (not included here), or `down_reduce` for `M * N` outputs after a fused reduction. Each active expert owns an independent weight matrix. MX storage counts one extra scale byte per 32 elements.
- **Split reductions**: The ideal bound excludes workspace. Extra traffic is twice the partial buffer size (write then read); the final output is written just once. Split-KV partials include an FP32 normalizer per query row per split.
- **Problem AI**: $`\text{AI}_{\text{problem}} = \frac{\text{Total FLOPs}}{B_{\text{ideal}}}`$

### 2. Hardware Ridge Points
```math
\text{Ridge}_{\text{HBM}} = \frac{\text{Achievable TFLOPS}}{\text{Achievable HBM BW}}
```

For example, on `gfx950` (MI355X):
- **BF16** (~2,500 TFLOPS / 8 TB/s): peak ridge $\approx 312.5\text{ FLOPs/B}$.
- **FP8** (~5,000 TFLOPS / 8 TB/s): peak ridge $\approx 625\text{ FLOPs/B}$.
- **FP4** (~10,000 TFLOPS / 8 TB/s): peak ridge $\approx 1250\text{ FLOPs/B}$ — meaning even fairly large GEMMs require strong L2/L3 reuse and large tiles to stay compute-bound!

### 3. Tile-Level Arithmetic Intensity
A single workgroup computing a $`B_M \times B_N`$ output tile performs $`2 B_M B_N B_K`$ FLOPs per K-step while reading $`(B_M b_A + B_N b_B) B_K`$ bytes:

```math
\text{AI}_{\text{tile}} = \frac{2 B_M B_N}{B_M b_A + B_N b_B}
```

- Larger, squarer tiles maximize $`\text{AI}_{\text{tile}}`$ (e.g., $256 \times 256$ in FP4 gives $`\text{AI}_{\text{tile}} = 512\text{ FLOPs/B}`$, which still needs $\ge 2.5\times$ L2/L3 reuse to reach `gfx950`'s FP4 ridge!).
- If $`\text{AI}_{\text{tile}} < \text{Ridge}_{\text{HBM}}`$, **L2/L3 reuse via PID swizzling is mandatory** to avoid turning a compute-bound problem into a memory-bound kernel.

### 4. MoE & Edge Padding Efficiency
Each active expert contributes `ceil(tokens / BM)` workgroups per N tile and K split.
Sorted prefill MoE (including `--expert-counts`) always rounds each nonempty
tail **up to the next 16 rows**, capped at BM, for both A loads and compute.
Zero rows issue no work. A 24-row expert with BM128 issues 32 rows: its
`padding_efficiency.m` is 24/32, while `m_grid` is 24/128. A 65-row expert
with BM64 issues one full tile and one 16-row tail, with two B passes.
Shared experts follow the same rule independently.

`workgroup.grid.m_tile_histogram` counts tiles by issued height before N and
K replication. Tile AI and pipeline demand use the mean issued height, but
the launch geometry and register limits still use BM. Useful FLOPs, output
elements and the ideal compulsory-byte roof do not include padding.
Dense and unsorted paths retain full-tile compute and masked activation loads.

## Tuning Guidance for Agents

| Regime | Primary Levers |
|---|---|
| `memory_bound` | Minimize wasted padding ($`B_M \approx M_{\text{eff}}`$), use **Split-K** to saturate HBM channels, optimize **XCD-chunked PID traversal** for L2/L3 hits, avoid oversized tiles that cause tail waste. |
| `compute_bound` | Maximize $`\text{AI}_{\text{tile}}`$ (large square tiles like $256\times256$ or $128\times256$), balance **MFMA / VMEM / LDS / VALU** pipelines, maximize MFMA utilization via wave splitting and ping-pong. |
| `cu_underutilized` | Increase **Split-K** (`ksplit > 1`) or shrink `block_m` / `block_n` until `total_wgs >= num_cus` (ideally a clean multiple of `num_cus`). |
