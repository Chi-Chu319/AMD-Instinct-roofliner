# Unified Memory Reuse Hierarchy & HipKittens `(W, C)` XCD Swizzling (`analysis/cache/`)

This module unifies **HBM**, **L3 (MALL/LLC)**, and **L2** under a single **compulsory + duplicated traffic** model calibrated against the **HipKittens** paper (*Hu et al., arXiv:2511.08083*, Section 3.4, Algorithm 1 & Table 4).

## Sharing Scopes = Memory Hierarchy

Every unique byte of $A$ and $B$ must cross HBM at least once (**compulsory load** at $\le 8\text{ TB/s}$ on MI355X, $\le 5.3\text{ TB/s}$ on MI300X). Everything beyond that is **duplicated demand** from parallel WGs/waves, absorbed by successively faster tiers:

1. **Compulsory HBM**: Unique $A + B$ bytes fetched once from HBM.
2. **Cross-XCD Sharing → L3 / MALL (`256 MB`, ~9.5 TB/s on MI355X, ~300 ns L2-miss latency)**: Absorbs duplicated loads shared across the 8 XCDs. Misses here **spill to HBM** (~500 ns latency).
3. **Cross-CU Sharing (Intra-XCD) → Private L2 (`4 MB / XCD`, ~28 TB/s aggregate on MI355X, ~3× L3 BW)**: Absorbs duplicated loads shared across the 32–38 CUs on the same XCD.

## Additive VMEM Transfer Time Model

Total global demand $`D_{\text{vmem}} = D_{\text{compulsory}} + D_{\text{dup}}`$ splits into 4 disjoint byte buckets:

```math
T_{\text{vmem}} = \underbrace{\frac{D_{\text{compulsory}}}{\text{BW}_{\text{HBM}}}}_{\text{compulsory floor}} + \underbrace{\frac{D_{\text{HBM spill}}}{\text{BW}_{\text{HBM,miss}}}}_{\text{avoidable cache misses}} + \underbrace{\frac{D_{\text{L3 hit}}}{\text{BW}_{\text{L3}}}}_{\text{L3/MALL hits}} + \underbrace{\frac{D_{\text{L2 hit}}}{\text{BW}_{\text{L2}}}}_{\text{L2 hits}}
```

And $`\text{BW}_{\text{eff}} = D_{\text{vmem}} / T_{\text{vmem}}`$. With good L2+L3 hit rates on MI355X, $`\text{BW}_{\text{eff}}`$ reaches **16–20+ TB/s** (2×+ above raw HBM speed) because duplicated loads stay on-package!

## HipKittens Algorithm 1: Two-Knob XCD Swizzling (`W`, `C`)

Because the hardware scheduler round-robins PIDs across the 8 XCDs, HipKittens remaps PIDs in two steps:

1. **Chunk Size `C` (`chunk_size`) — XCD Grouping (L2 vs. L3 Trade-off)**:
   - Assigns chunks of `C` contiguous logical PIDs to the same XCD.
   - **Too small (`C < 16`)**: fragments L2 tiles across XCDs.
   - **Too large (`C >> 64`, e.g. 216 or 542)**: L2 hit rate stays high (~79%), **but each XCD reads a disjoint matrix band**, causing LLC hit rate to collapse (7%–24%) and spilling duplicated loads to HBM!
   - **Sweet spot (`C ≈ 16–64`, ~1–2× CUs/XCD)**: keeps all 8 XCDs advancing across the same horizontal band → **both** high L2 (75–78%) and high LLC (55–93%).
2. **Window Height `W` (`group_size_m` / `window_m`) — Per-XCD L2 Tile Shape**:
   - Folds each XCD's chunk into vertical windows of height `W` (on 32-CU XCDs, `8×4` or `4×8` tiles maximize reuse while fitting in 4 MB L2).

## Separate `A` and `B` Reuse Pools (Dense GEMM & MoE)

`A` (activations) and `B` (weights) are tracked in **separate compulsory + duplicated pools** with masked tile loads (masked-out padding rows do not fetch from HBM):

- **Pool `A`**: Compulsory = $`M \cdot K \cdot b_{\text{in}}`$ (unique tokens read once from HBM). Reused across `num_pid_n` N-tiles (L2 via `g_n`) and `top_k` routed experts (L3/L2).
- **Pool `B`**: Compulsory = $`E_{\text{active}} \cdot N \cdot K \cdot b_{\text{in}}`$ (each active expert owns an independent weight matrix). Duplicated demand is `(num_pid_m - 1) × b_compulsory`:
  - **Decode MoE / skinny-M (`avg_m <= BM` → `num_pid_m == 1`)**: `b_dup = 0` automatically — weights stream 100% from compulsory HBM with zero L2/L3 reuse pool (`in_reuse_pool = false`).
  - **Long-context sorted MoE & dense GEMM (`num_pid_m > 1`)**: `B` naturally enters the L2/L3 reuse pool for intra-expert M-tile sharing (driven by `g_m`), while keeping zero cross-expert weight sharing.


