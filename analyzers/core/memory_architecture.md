# Memory Architecture & Latency Hiding Model

This document is the consolidated high-level guide to how `AMD-Instinct-roofliner` models the AMD CDNA3 (`gfx942`) and CDNA4 (`gfx950`) memory hierarchy—from **HBM** through **L3 (MALL/LLC)**, **L2**, **LDS**, and **VGPRs**—and how **Little's Law** governs concurrency (`wgs_per_cu`) and prefetch depth (`num_stages`).

> For per-component hardware formulas, see:
> [`cache.md`](cache.md) · [`lds.md`](lds.md) · [`registers.md`](registers.md) · [`pipeline.md`](pipeline.md)

---

## 1. Layered Memory Model: Catching Duplicated Reads Before They Hit Lower Layers

For a cold GEMM or MoE kernel, every unique byte of $A$ and $B$ must cross HBM **at least once** (the **compulsory HBM floor**, capped by off-chip HBM bandwidth: 5.3 TB/s on MI300X, 8.0 TB/s on MI355X).

Parallel execution across **waves**, **CUs**, and **XCDs** creates massive **duplicated read demand** (often 30×–64× the compulsory bytes in large GEMMs). Each layer of the memory hierarchy exists to **catch duplication at its sharing scope** so those repeated reads never reach slower layers below:

```text
  ============================================================================
  TOTAL OPERAND DEMAND FROM PARALLEL WAVES  (A: M x K,  B: E x N x K)
  ============================================================================
                                       |
                                       v
  +--------------------------------------------------------------------------+
  | LAYER 0: WAVE / SIMD  --  VGPR + AGPR File  (512 regs / SIMD)            |
  |  * Scope : Private to 1 wave64 (no sharing)                              |
  |  * Holds : Live FP32/FP64 accumulators (AGPR), active MFMA fragments     |
  |            sized at max(input_bytes, mfma_bytes), AND multi-stage VGPR   |
  |            prefetch queues (num_stages) for LDS-bypassed operands.       |
  +------------------------------------+-------------------------------------+
                                       |  Operand requests (per wave)
          +----------------------------+----------------------------+
          | Inter-wave sharing > 1x                                 | Sharing == 1x
          | (waves_n > 1 for A, waves_m > 1 for B)                  | (e.g. B in decode MoE)
          v                                                         |
  +--------------------------------------------------+              | BYPASS LDS
  | LAYER 1: INTRA-CU (CROSS-WAVE) -- LDS            |              | (straight VMEM -> VGPR,
  |  64 KB / 32B-banks (gfx942)                      |              |  0 LDS bytes, 0 DS cyc,
  |  160 KB / 64R+32W banks (gfx950)                 |              |  prefetch lives in VGPR)
  |  * CATCHES: intra-WG wave duplication            |              |
  |    (A read waves_n x, B read waves_m x)          |              |
  |  * Static single buffer for small decode xq      |              |
  |  * Disjoint-lifetime epilogue reduction for Wk>1 |              |
  +-------------------------+------------------------+              |
                            |  1x WG VMEM load (masked to           |
                            |  valid rows eff_bm / cols eff_bn)     |
                            +-------------------+-------------------+
                                                v
  +--------------------------------------------------------------------------+
  | LAYER 2: INTRA-XCD (CROSS-CU)  --  Private L2 Slice  (4 MB / XCD)        |
  |  ~22 TB/s (gfx942) / ~28 TB/s (gfx950)  |  Latency: ~90-100 ns           |
  |  * CATCHES: duplicated loads across the 32-38 CUs on the SAME XCD        |
  |    (A shared across g_n N-tiles, B shared across g_m M-tiles)            |
  |  * Controlled by: HipKittens window height W (group_size_m)              |
  +------------------------------------+-------------------------------------+
                                       |  L2 Misses  (D_dup - D_L2_hit)
                                       v
  +--------------------------------------------------------------------------+
  | LAYER 3: CROSS-XCD (CHIP-WIDE)  --  Shared L3 / MALL  (256 MB)           |
  |  ~7.5 TB/s (gfx942) / ~9.5 TB/s (gfx950) |  Latency: ~300 ns             |
  |  * CATCHES: duplicated loads shared ACROSS the 8 XCDs                    |
  |  * Controlled by: HipKittens chunk size C (keeps XCDs on same band;      |
  |    huge C causes XCDs to diverge -> LLC hit collapses!)                  |
  +------------------------------------+-------------------------------------+
                                       |  L3 Misses  (Avoidable HBM Spills)
                                       |  + Compulsory First-Touch Reads
                                       v
  +==========================================================================+
  | LAYER 4: OFF-CHIP  --  HBM3 / HBM3E  (5.3 TB/s MI300X, 8.0 TB/s MI355X)  |
  |  Latency: ~500 ns  (~1,050-1,200 shader cycles)                          |
  |  * Serves:  (1) Compulsory unique A + B bytes  (unavoidable floor)       |
  |           + (2) HBM Spills from L2/L3 misses   (avoidable penalty!)      |
  +==========================================================================+
```


---

## 2. Separate `A` & `B` Pools and the Additive VMEM Time Model

### Separate Operand Pools (Why Dense GEMM, Decode MoE, and Long-Context MoE Behave Differently)

`A` (activations) and `B` (weights) are tracked independently. Sorted MoE
prefill issues A requests in 16-row groups, while dense GEMM and unsorted
MoE mask individual padding rows. See [operand pools](cache.md).

| Workload | Pool `A` (Activations) | Pool `B` (Weights) |
|---|---|---|
| **Dense GEMM** (`E=1`) | Reused `num_pid_n×` across N-tiles (L2 via `g_n`, L3 via `C`). | Reused `num_pid_m×` across M-tiles (L2 via `g_m`, L3 via `C`). |
| **Decode MoE** (`M=1..16`, `avg_m_routed <= BM`) | Reused `(top_k + shared) × num_pid_n×` (~95–99% L2-resident when token-local on XCD; masked to `eff_bm` rows). | Routed: `num_pid_m_routed == 1` → **`b_routed_dup = 0`** (100% HBM; sweep `(expert, N)` for DRAM row-buffer streaming). Shared (`shared_experts > 0`): processes all `M` tokens (`num_pid_m_shared = ceil(M / BM)`), entering L2/L3 reuse once `M > BM`. |
| **Long-Context Sorted MoE** (`avg_m_routed >> BM`) | Reused `(top_k + shared) × num_pid_n×` across N-tiles and experts. | Both routed (`num_pid_m_routed > 1`) and shared weights enter the L2/L3 reuse pool for intra-expert M-tile sharing (`g_m`), with zero cross-expert weight sharing. |

### Additive VMEM Transfer Time

Every global byte requested by workgroups ($`D_{\text{vmem}} = D_{\text{compulsory}} + D_{\text{dup}}`$) falls into exactly one of four mutually exclusive buckets, giving total VMEM transfer time:

```math
T_{\text{vmem}} = \underbrace{\frac{D_{\text{compulsory}}}{\text{BW}_{\text{HBM}}}}_{\text{compulsory HBM floor}} + \underbrace{\frac{D_{\text{HBM spill}}}{\text{BW}_{\text{HBM,miss}}}}_{\text{avoidable cache misses}} + \underbrace{\frac{D_{\text{L3 hit}}}{\text{BW}_{\text{L3}}}}_{\text{L3/MALL hits}} + \underbrace{\frac{D_{\text{L2 hit}}}{\text{BW}_{\text{L2}}}}_{\text{L2 hits}}
```

And realized effective bandwidth is $`\text{BW}_{\text{eff}} = D_{\text{vmem}} / T_{\text{vmem}}`$:
- **Cold decode MoE**: $`D_{\text{dup}} \approx 0`$ → $`\text{BW}_{\text{eff}} \approx \text{BW}_{\text{HBM}}`$ (~6.4 TB/s achievable on MI355X).
- **Large compute-bound GEMM with HipKittens `(W, C)`**: L2 absorbs ~75–80% and L3 absorbs ~15–20% of duplicated loads → $`\text{BW}_{\text{eff}}`$ reaches **16–20+ TB/s** (2×–3× above raw HBM speed!).
- **Bad `C` (e.g., `C = 542` on 8 XCDs)**: XCDs read disjoint matrix bands → L3 hits collapse, $`D_{\text{HBM spill}}`$ explodes, and $`T_{\text{vmem}}`$ degrades sharply.

VMEM execution cycles per CU also check **instruction-issue width**: `vmem_cycles = max(vmem_bw_cycles, vmem_issue_cycles)`, capturing CDNA3 (`gfx942`) `direct_to_lds` at **4 B/lane** (`buffer_load_dword`, 256 B/inst) vs. CDNA4 (`gfx950`) at **16 B/lane** (`buffer_load_dwordx4`, 1024 B/inst).

---

## 3. Little's Law: How `wgs_per_cu` and `num_stages` Control In-Flight Memory

To keep a CU's memory pipe saturated at effective bandwidth $`\text{BW}_{\text{CU}}`$ across round-trip latency $`L_{\text{eff}}`$ (weighted across L2 ~90–100 ns, L3 ~300 ns, and HBM ~500 ns), **Little's Law** requires a minimum **Bandwidth-Delay Product (BDP)** of bytes simultaneously in flight:

```math
\text{BDP}_{\text{CU}} = \text{BW}_{\text{CU}} \times L_{\text{eff}}
```

*Example (`gfx950` MI355X, 256 CUs, HBM-bound decode)*: $`\text{BW}_{\text{CU}} \approx 25\text{ GB/s}`$ and $L \approx 500\text{ ns}$ → $`\text{BDP}_{\text{CU}} \approx 12.5\text{ KB}`$ in flight per CU.

### How Occupancy, Prefetch Stages, and Tile Size Multiply Together

On a CU, **one** tile slot is actively being consumed by compute, while all remaining concurrent tile slots can hold in-flight VMEM loads:

```text
  CU In-Flight Slots  =  ( active_wgs_per_cu  x  useful_num_stages )  -  1

  In-Flight Bytes/CU  =  In-Flight Slots  x  tile_vmem_bytes_1wg
  Hidden Latency (cyc)=  In-Flight Slots  x  cycles_per_wg

       +----------------------+----------------------+----------------------+
       |  Lever 1: wgs_per_cu | Lever 2: num_stages  |  Lever 3: Tile Size  |
       |  (CU Concurrency)    | (Prefetch Depth, PF) |  (BM, BN, BK)        |
       +----------------------+----------------------+----------------------+
       | More resident WGs    | Deeper ring buffer   | Larger bytes per     |
       | interleave while     | issues loads ahead   | VMEM load transaction|
       | another WG waits     | within each WG       |                      |
       +----------------------+----------------------+----------------------+
       | Cost: splits CU      | Cost: consumes LDS   | Cost: reduces grid   |
       | VGPR/AGPR & LDS pool | (if LDS-buffered) OR | WGs (tail risk) and  |
       | across resident WGs  | VGPRs (if bypassed!) | MoE M-padding waste  |
       +----------------------+----------------------+----------------------+

  Saturation Condition (no VMEM latency stall):
      In-Flight Bytes/CU  >=  BDP_CU    <==>    Hidden Latency  >=  L_eff
```

### Concrete Scenarios

| Configuration (`wgs_per_cu × num_stages`) | In-Flight Slots | Behavior |
|---|---|---|
| `1 WG/CU × 1 stage` | **0** | Zero overlap (`load(k)` → `s_waitcnt` → `MFMA(k)` serially) — full VMEM latency exposed. |
| `1 WG/CU × 2 stages` | **1** | Double-buffering. Plenty for large tiles (`256×256×256` FP4 = 64 KB >> 12.5 KB BDP). |
| `1 WG/CU × 4 stages` (`PF=4`) | **3** | Hides HBM latency on small decode tiles (`16×32×256`), **at the cost of 4× prefetch VGPRs** when B bypasses LDS. |
| `4 WGs/CU × 1 stage` | **3** | **Identical 3 in-flight slots** as `1 WG × PF=4`, using CU occupancy instead of VGPR prefetch buffers — ideal for tiny decode tiles with small register footprints! |
| `2 WGs/CU × 2 stages` | **3** | Balanced middle ground: 3 in-flight slots with modest per-WG registers and LDS. |

### Takeaway for Kernel Tuning

- **Large compute-bound GEMM**: `tile_vmem_bytes >> BDP_CU`, so `1 WG/CU × 2 stages` (with 8-wave ping-pong) already hides 100% of VMEM latency. Adding more stages just wastes LDS.
- **Small memory-bound decode / MoE**: `tile_vmem_bytes < BDP_CU`. Either raise **`wgs_per_cu`** (keeping `num_stages = 1..2` and VGPRs low) or deepen **`num_stages` (`PF = 3..6`)** in VGPRs until `in_flight_bytes_per_cu >= bdp_required_bytes_per_cu` — whichever hits the register/grid sweet spot first!

