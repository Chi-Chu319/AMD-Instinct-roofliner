# Roofline & Regime Classification (`analyzers/core/roofline.md`)

This module classifies whether a GEMM or MoE workload is **memory-bound**, **compute-bound**, or **balanced**, and evaluates tile-level arithmetic intensity and padding waste.

## Key Formulas

### 1. Problem-Level Arithmetic Intensity
For dense GEMM ($E = 1$, `top_k` $= 1$) and MoE ($E$ experts, `top_k` routed experts per token, $M$ input tokens):

- **Total FLOPs**: $2 \cdot (M \cdot \text{top-}k) \cdot N \cdot K$
- **Compulsory Memory Traffic**:
  ```math
  B_{\text{ideal}} = (M \cdot K) b_{\text{in}} + (E_{\text{active}} \cdot N \cdot K) b_{\text{in}} + (M \cdot \text{top-}k \cdot N) b_{\text{out}}
  ```
  Notice that in MoE, each active expert owns an independent $N \times K$ weight matrix, so low token counts per expert quickly push the workload into the **memory-bound** regime.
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
In MoE, average tokens per active expert $`M_{\text{eff}} = \frac{M \cdot \text{top-}k}{E_{\text{active}}}`$ is often small (e.g., 16–64). Choosing $`B_M = 128`$ when $`M_{\text{eff}} = 24`$ wastes **81%** of compute and A-tile bandwidth.

## Tuning Guidance for Agents

| Regime | Primary Levers |
|---|---|
| `memory_bound` | Minimize wasted padding ($`B_M \approx M_{\text{eff}}`$), use **Split-K** to saturate HBM channels, optimize **XCD-chunked PID traversal** for L2/L3 hits, avoid oversized tiles that cause tail waste. |
| `compute_bound` | Maximize $`\text{AI}_{\text{tile}}`$ (large square tiles like $256\times256$ or $128\times256$), balance **MFMA / VMEM / LDS / VALU** pipelines, maximize MFMA utilization via wave splitting and ping-pong. |
| `cu_underutilized` | Increase **Split-K** (`ksplit > 1`) or shrink `block_m` / `block_n` until `total_wgs >= num_cus` (ideally a clean multiple of `num_cus`). |
