# Unified Memory Reuse Hierarchy & HipKittens `(W, C)` XCD Swizzling (`analyzers/core/cache.md`)

This module unifies **HBM**, **L3 (MALL/LLC)**, and **L2** under a single **compulsory + duplicated traffic** model calibrated against the **HipKittens** paper (*Hu et al., arXiv:2511.08083*, Section 3.4, Algorithm 1 & Table 4).

## Sharing Scopes = Memory Hierarchy

Every unique byte of $A$ and $B$ must cross HBM at least once (**compulsory load** at $\le 8\text{ TB/s}$ on MI355X, $\le 5.3\text{ TB/s}$ on MI300X). Everything beyond that is **duplicated demand** from parallel WGs/waves, absorbed by successively faster tiers:

1. **Compulsory HBM**: Unique $A + B$ bytes fetched once from HBM.
2. **Cross-XCD Sharing → L3 / MALL (`256 MB`, ~9.5 TB/s on MI355X, ~300 ns L2-miss latency)**: Absorbs duplicated loads shared across the 8 XCDs. Misses here **spill to HBM** (~500 ns latency).
3. **Cross-CU Sharing (Intra-XCD) → Private L2 (`4 MB / XCD`, ~28 TB/s aggregate on MI355X, ~3× L3 BW)**: Absorbs duplicated loads shared across the 32–38 CUs on the same XCD.

## Additive VMEM Transfer Time Model

LDS bypass uses one independent load per consuming wave. The extra requests enter the duplicate pool, not the compulsory HBM count. When the sampled dispatch window touches a tile on several XCDs, each extra private L2 copy needs a fill from L3 or HBM, even if the whole tensor fits. This is a lower bound on cold misses from a bounded window, not a full cache trace.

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

`A` (activations) and `B` (weights) are tracked in **separate compulsory + duplicated pools**.
Sorted prefill requests A in 16-row groups. Padding within the last group
adds duplicate requests, not unique compulsory bytes. B still makes a pass
per nonempty M tile. Dense and unsorted workloads mask padded activation rows.

- **Pool `A`**: Compulsory = $`M \cdot K \cdot b_{\text{in}}`$ (unique tokens read once from HBM). Unified L2 reuse fan-out is `g_n × tok_exp_on_xcd` (for dense GEMM `tok_exp_on_xcd = 1` → `g_n`; for token-local MoE on an XCD, `x[t]` stays ~95–99% L2-resident across all `top_k + shared_experts` experts).
- **Pool `B` (Routed + Shared Experts)**:
  - **Routed experts** (`avg_m_routed`): Compulsory = $`E_{\text{active}} \cdot N \cdot K \cdot b_{\text{in}}`$, duplicated = `(num_pid_m_routed - 1) × b_routed_compulsory`. In decode MoE (`avg_m_routed <= BM` → `num_pid_m_routed == 1`), `b_routed_dup = 0` automatically (`routed_in_reuse_pool = false`). In long-context sorted MoE (`num_pid_m_routed > 1`), routed weights enter the L2/L3 reuse pool for intra-expert sharing (`g_m`).
  - **Shared experts** (`shared_experts > 0`, DeepSeek/Qwen-style): Always process all `M` tokens (`num_pid_m_shared = ceil(M / BM)`), so shared weights enter the L2/L3 reuse pool (`shared_in_reuse_pool = true`) as soon as `M > BM`, even while routed weights stay cold in HBM.

## Non-Cache Traversal & Aliasing Notes

- **`row_major` XCD Aliasing**: Under hardware round-robin (`xcd = (m * num_pid_n + n) % num_xcds`), vertical column pinning scales with `gcd(num_pid_n, num_xcds) / num_xcds` (e.g., `num_pid_n = 36` on 4-XCD MI308X gives exact pinning, whereas `18` aliases by 2× and `57` on 8 XCDs gives worst-case scattering).
- **DRAM Row-Buffer Streaming When `b_dup == 0`**: In MoE decode with zero weight reuse, sweep `N` contiguously inside each expert (`(expert, N)`) rather than interleaving `(N, expert)` across concurrent experts on an XCD; sequential weight bursts preserve HBM channel/row-buffer efficiency even when L2 hit rate is unchanged.


