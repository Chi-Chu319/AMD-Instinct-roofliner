# Sorted 4-Pipe Model (MFMA / VMEM / LDS / VALU) (`analyzers/core/pipeline.md`)

This module computes per-CU execution cycles for all four hardware pipes per K-tile iteration, **sorts them from #1 to #4 as percentages of #1**, and recommends the optimal CDNA scheduling pattern.

## The 4 Execution Pipes (Per CU, Per K-Tile)

1. **MFMA (Matrix Core)**: $`O(B_M B_N B_K)`$ cycles based on the hardware MFMA instruction shape & issue latency.
2. **VMEM (Unified Compulsory + Duplicated Global Memory)**: Driven by the additive effective bandwidth from [`cache.md`](cache.md) (`compulsory HBM + HBM cache spills + L3 hits + L2 hits`).
3. **DS / LDS**: Driven by [`lds.md`](lds.md), reflecting tile-size stress ($`O((B_M + B_N) B_K)`$), wave-split read amplification, CDNA4 32-bank write vs. 64-bank read asymmetry, and **automatic bypass (`0` cycles)** when operands have no inter-wave sharing.
4. **VALU (Tile-Responsive Hot-Loop Model)**:
   - Hardware peak VALU throughput is **64 32-bit VALU ops/cycle/CU** (4 SIMDs × 16 lanes/cycle on CDNA3 & CDNA4).
   - Accepts per-element hot-loop VALU op counts across the three tile domains:
     - `--valu-ops-mk`: ops per element of `BM × BK` A-tile (e.g., activation quant/scale; hidden by growing `block_n`).
     - `--valu-ops-nk`: ops per element of `BN × BK` B-tile (e.g., weight dequant/unpack; hidden by growing `block_m`).
     - `--valu-ops-mn`: ops per element of `BM × BN` accumulator tile per K-tile (e.g., per-K block scaling; hidden by growing `block_k`).
   - Automatically accounts for per-wave dequantization replication when a packed operand is read out of LDS (`waves_m×` for B, `waves_n×` for A) and `waves_k×` for partial MN accumulators.

## Sorted Percentage Breakdown & HipKittens Scheduling Rule

Instead of assuming a fixed pair of overlapping pipes, `ranked_pipes` sorts all four pipes descending and reports each pipe's percentage of `#1`:

```text
#1 mfma (100.0%, 2048 cyc) > #2 vmem (76.2%, 1560 cyc) > #3 lds (56.2%, 1152 cyc) > #4 valu (5.5%, 112 cyc)
```

This immediately reveals 2-way vs. 3-way contention and maps directly to **HipKittens Section 3.3.2**:
- For at least eight waves and `#2 >= 55%` of `#1`, suggest ping-pong. Otherwise suggest interleaving at the configured wave count. These are scheduling heuristics, not hardware guarantees.
- `structural_cycles_per_iteration` sums raw dominant-pipe cycles across dispatch rounds. `scheduled_cycles_per_iteration` adds the modeled overlap, contention and startup effects. The last round is charged only for available WGs, rounding MFMA work to whole SIMD batches.

## Tuning Guidance for Agents

- **VMEM is #1**: Increase tile size ($`B_M, B_N`$), tune HipKittens `(W, C)` to eliminate HBM cache spills, or use Split-K if CU-starved.
- **LDS is #1 or close to #1**: Verify `lds_mode="auto"` bypasses non-shared operands, enable `lds_swizzle`, balance `waves_m × waves_n`, or grow `block_m`/`block_n`.
- **VALU is #1**: Vectorize/fuse VALU ops or increase tile size so MFMA work ($`O(B_M B_N B_K)`$) outgrows VALU work.
- **VMEM latency exposed (Little's Law)**: `in_flight_slots = active_wgs_per_cu × useful_num_stages - 1`. The configured depth still costs storage. `required_num_stages` is a steady-state estimate; `recommended_num_stages` is bounded by the loop length. `loop_limited` means prefetch depth alone cannot hide latency.

