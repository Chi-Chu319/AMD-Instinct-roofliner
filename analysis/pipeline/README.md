# Sorted 4-Pipe Model (MFMA / VMEM / LDS / VALU) (`analysis/pipeline/`)

This module computes per-CU execution cycles for all four hardware pipes per K-tile iteration, **sorts them from #1 to #4 as percentages of #1**, and recommends the optimal CDNA scheduling pattern.

## The 4 Execution Pipes (Per CU, Per K-Tile)

1. **MFMA (Matrix Core)**: $O(B_M B_N B_K)$ cycles based on the hardware MFMA instruction shape & issue latency.
2. **VMEM (Unified Compulsory + Duplicated Global Memory)**: Driven by the additive effective bandwidth from `analysis/cache/` (`compulsory HBM + HBM cache spills + L3 hits + L2 hits`).
3. **DS / LDS**: Driven by `analysis/lds/`, reflecting tile-size stress ($O((B_M + B_N) B_K)$), wave-split read amplification, CDNA4 32-bank write vs. 64-bank read asymmetry, and **automatic bypass (`0` cycles)** when operands have no inter-wave sharing.
4. **VALU**: Accepts a **user-inputted** `valu_cycles_per_k_tile` (per wave) for fused dequant/scaling/activations in both compute-bound and memory-bound workloads, with an analytical fallback.

## Sorted Percentage Breakdown & HipKittens Scheduling Rule

Instead of assuming a fixed pair of overlapping pipes, `ranked_pipes` sorts all four pipes descending and reports each pipe's percentage of `#1`:

```text
#1 mfma (100.0%, 2048 cyc) > #2 vmem (76.2%, 1560 cyc) > #3 lds (56.2%, 1152 cyc) > #4 valu (5.5%, 112 cyc)
```

This immediately reveals 2-way vs. 3-way contention and maps directly to **HipKittens Section 3.3.2**:
- **Balanced (`#2 >= 55%` of `#1`) → `8_wave_ping_pong`**: Two 4-wave groups alternate compute (MFMA) and memory (VMEM/LDS) on each SIMD, minimizing barrier stalls.
- **Imbalanced (`#2 < 55%` of `#1`) → `4_wave_interleave`**: 1 wave per SIMD interleaves instructions dynamically to saturate the single dominant unit with lower register/barrier overhead.

## Tuning Guidance for Agents

- **VMEM is #1**: Increase tile size ($B_M, B_N$), tune HipKittens `(W, C)` to eliminate HBM cache spills, or use Split-K if CU-starved.
- **LDS is #1 or close to #1**: Verify `lds_mode="auto"` bypasses non-shared operands, enable `lds_swizzle`, balance `waves_m × waves_n`, or grow `block_m`/`block_n`.
- **VALU is #1**: Vectorize/fuse VALU ops or increase tile size so MFMA work ($O(B_M B_N B_K)$) outgrows VALU work.
- **VMEM latency exposed**: Increase `num_stages` (within LDS limits) or `wgs_per_cu`.

