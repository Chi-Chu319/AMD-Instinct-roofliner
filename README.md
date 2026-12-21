# AMD-Instinct-roofliner

ASM-level roofline analysis and multi-factor hyperparameter optimization engine for **AMD Instinct™** CDNA3 (`gfx942`) and CDNA4 (`gfx950`) GPUs — covering **GEMM, MoE, and Forward Attention** (MHA, GQA, Cross-Attention, Causal, and MLA).

Designed with a **JSON-first architecture** to guide AI agents and kernel engineers during hyperparameter tuning across any stack (ASM, HIP/CK, Triton).

## Architecture

```text
+------------------------------------------------------------------------------+
|                            AMD-INSTINCT-ROOFLINER                            |
|       ASM-Level Analytical Engine & Optimizer for AMD CDNA3/4 GPUs           |
+------------------------------------------------------------------------------+

  +-------------------------+    +-------------------------+    +-------------+
  |       ProblemSpec       |    |    Hardware Specs       |    | KernelConfig|
  | Dense GEMM or MoE       |    | specs/ (JSON + extends) |    | (ASM-level) |
  | M, N, K, A/B/MFMA/Out   |    | - gfx942 (MI300X)       |    | BM, BN, BK  |
  | E, top_k, imbalance     |    |   +- gfx942_mi308x      |    | Wm x Wn x Wk|
  | valu_ops (mk, nk, mn)   |    | - gfx950 (MI355X)       |    | WGs/CU, K-sp|
  +------------+------------+    |   +- gfx950_mi350x      |    | W, C, LDS   |
               |                 +------------+------------+    +------+------+
               +----------------------+-------+------------------------+
                                      |
                                      v
+==============================================================================+
|                  PURE JSON ANALYSIS ENGINE  (analyzers/)                      |
|         Deterministic calculator -- each module has its own README.md        |
|                                                                              |
|  [1. roofline/]   Problem & Tile AI, HBM/L3/L2 ridge, MoE M-padding, regime  |
|  [2. workgroup/]  Grid, (Wm x Wn x Wk) split, CU util, quant eff, Split-K    |
|  [3. registers/]  Unified 512 VGPR+AGPR pool, VGPR prefetch, quant/dequant   |
|  [4. lds/]        Selective bypass, static decode LDS, 32W/64R banks, Wk epi |
|  [5. cache/]      Separate A/B pools, Compulsory HBM + Duplicated (L2/L3/Sp) |
|                   Masked loads + HipKittens (W, C) XCD swizzle -> Eff BW     |
|  [6. pipeline/]   Sorted 4-pipe % of #1: MFMA / VMEM (BW+issue) / LDS / VALU |
|                   Tile-responsive VALU ops & 8-wave PP vs 4-wave interleave  |
+=====================================+========================================+
                                      |
                                      |  Structured JSON Report
                      +---------------+---------------+
                      |                               |
                      v                               v
+----------------------------------------+   +---------------------------------+
|   REGIME-GUIDED OPTIMIZER (optimizers/) |   |      DIRECT CONSUMERS           |
|   Consumes ONLY analysis JSON          |   |                                 |
|                                        |   |  * gemm_cli.py / attn_cli.py +  |
|   1. Classify regime (mem vs compute)  |   |    renderers/ (text reports)    |
|   2. Phase A: Pruned tile, (Wm,Wn,Wk), |   |                                 |
|      un-capped WGs/CU, Split-K -> Top20|   |  * AI Agents / Kernel Tuners    |
|   3. Phase B: Refine stages (PF 1..6), |   |    Raw JSON (--format json)     |
|      ping-pong, XCD (W, C)             |   |    for config diagnosis &       |
|   4. Output Top-K distinct structures  |   |    autotune space pruning       |
|      configs + autotune bounds + tips  |   |                                 |
+-------------------+--------------------+   +---------------------------------+
                    |                                         ^
                    +-----------------------------------------+
                         Top-K Configs + Search Space JSON
```

## Subsystems & Docs

- **Shared Hardware Primitives & Reference Docs (`analyzers/core/`)**: Workload-agnostic CDNA3/CDNA4 primitives (`mfma.py`, `lds_model.py`, `memory_model.py`, `pipe_ranker.py`) and hardware reference docs:
  - [`analyzers/core/memory_architecture.md`](analyzers/core/memory_architecture.md) — Layered diagram of VGPR / LDS / L2 / L3 / HBM duplicate-catching, separate operand pools, additive VMEM time, and Little's Law (`wgs_per_cu × num_stages`).
  - [`analyzers/core/roofline.md`](analyzers/core/roofline.md) — Problem/tile AI, HBM/L3/L2 ridge points, mixed-precision dtypes, padding waste, regime classification.
  - [`analyzers/core/workgroup.md`](analyzers/core/workgroup.md) — Grid sizing, wave splits, un-capped `wgs_per_cu`, wave quantization, Split-K overhead & Stream-K hint.
  - [`analyzers/core/registers.md`](analyzers/core/registers.md) — Unified 512 VGPR+AGPR pool, live accumulators, `max(input_bytes, mfma_bytes)` operand sizing, **VGPR prefetch queues** (`num_stages`), spill detection & occupancy cap.
  - [`analyzers/core/lds.md`](analyzers/core/lds.md) — Selective LDS bypass, static decode LDS buffer, disjoint-lifetime epilogue reduction buffer, CDNA4 32W/64R bank asymmetry, bank conflicts & XOR swizzle.
  - [`analyzers/core/cache.md`](analyzers/core/cache.md) — Separate compulsory + duplicated operand pools, masked VMEM loads, additive VMEM time (`compulsory HBM + HBM spills + L3 hits + L2 hits`), and HipKittens `(W, C)` XCD swizzling.
  - [`analyzers/core/pipeline.md`](analyzers/core/pipeline.md) — Sorted 4-pipe `% of #1` model (**MFMA / VMEM / LDS / VALU**), CDNA3 (4 B/lane) vs. CDNA4 (16 B/lane) `direct_to_lds` VMEM issue cycles, hot-loop per-element VALU ops (64 ops/cyc/CU), and HipKittens `8_wave_ping_pong` vs. `4_wave_interleave` scheduling.
- **Workload Analytical Engines (`analyzers/gemm/` & `analyzers/attention/`)**: Zero search logic; mirror layout (`types.py`, `roofline.py`, `workgroup.py`, `registers.py`, `lds.py`, `cache.py`, `pipeline.py`, `analyzer.py`):
  - [`analyzers/gemm/README.md`](analyzers/gemm/README.md) — Dense GEMM, mixed-precision (`W4A16`, `W8A16`), and MoE (`E` routed + `shared_experts`).
  - [`analyzers/attention/README.md`](analyzers/attention/README.md) — Forward Attention (MHA/GQA, cross-attention `Sq != Skv`, causal XCD-per-head load balancing, `v_dtype="none"` for MLA/shared KV, FlashDecoding `split_kv`, and CDNA3/CDNA4 `v_exp_f32` online softmax VALU).
- **`optimizers/` (Regime-Guided Multi-Factor Optimizers)**:
  - `optimizers/gemm_optimizer.py` (GEMM/MoE) & `optimizers/attn_optimizer.py` (Attention) — rank distinct structures, narrow autotune search bounds and explain the resource trade-offs ([`optimizers/README.md`](optimizers/README.md)).
- **`specs/` (Extensible Hardware Specs)**: Base architectures (`gfx942`, `gfx950`) + variant SKUs (`gfx942_mi308x`, `gfx950_mi350x`) using `"extends"` inheritance ([`specs/schema.md`](specs/schema.md)).
- **`gemm_cli.py` / `attn_cli.py` & `renderers/`**: Thin CLI entrypoints and terminal renderers (`renderers/gemm.py`, `renderers/attention.py`) that emit raw JSON (`--format json`) or human-readable reports (`--format text`).

### Documentation Layout
All Markdown documentation is **co-located with the code it explains** (no separate `docs/` directory):
- `README.md` — Repo overview, architecture diagram, CLI quick start, and Python API.
- `specs/schema.md` — Hardware specification schema and SKU inheritance guide.
- `analyzers/core/*.md` — Shared CDNA3/CDNA4 hardware component docs (`memory_architecture.md`, `roofline.md`, `workgroup.md`, `registers.md`, `lds.md`, `cache.md`, `pipeline.md`).
- `analyzers/gemm/README.md` & `analyzers/attention/README.md` — Workload-specific analytical engine overviews.
- `optimizers/README.md` — Regime-guided 4-step search and scoring strategy.

## Quick Start

Zero third-party dependencies (Python 3.10+ standard library only).

### List available hardware specs
```bash
python3 gemm_cli.py list-specs
```

### Optimize a dense GEMM (Compute-Bound FP4 on `gfx950`)
```bash
python3 gemm_cli.py optimize -M 16384 -N 16384 -K 16384 --dtype fp4 --arch gfx950
```

### Optimize a memory-bound / skinny-M GEMM (with Split-K & hot-loop VALU ops)
```bash
python3 gemm_cli.py optimize -M 32 -N 8192 -K 8192 --dtype bf16 --arch gfx942 --valu-ops-nk 4
```

### Optimize a mixed-precision W4A16 GEMM (in-kernel dequant with per-element VALU ops)
```bash
python3 gemm_cli.py optimize -M 32 -N 4096 -K 8192 --a-dtype bf16 --b-dtype int4 \
  --mfma-dtype bf16 --out-dtype bf16 --valu-ops-nk 6 --arch gfx942
```

### Optimize an MoE workload (`E=64`, `top_k=8`)
```bash
# Decode MoE (M=1 token, weights stream from HBM, LDS bypass active)
python3 gemm_cli.py optimize -M 1 -N 4096 -K 5120 --dtype fp8 --arch gfx950 -E 64 --top-k 8

# Long-context sorted MoE (M=4096 tokens, B weights share L2/L3 within each expert)
python3 gemm_cli.py optimize -M 4096 -N 4096 -K 4096 --dtype fp8 --arch gfx950 -E 64 --top-k 8
```

### Optimize a scaled MXFP8 × MXFP4 prefill projection
```bash
python3 gemm_cli.py optimize -M 1024 -N 1152 -K 5120 --arch gfx950 \
  --a-dtype mxfp8 --b-dtype mxfp4 --mfma-dtype fp8 --out-dtype mxfp8 \
  -E 384 --top-k 6 --shared-experts 1 --moe-sorted --moe-stage gate_up_swiglu
```

MX inputs automatically select [scaled MFMA shapes](specs/schema.md#mx-instruction-selection)
for both `optimize` and `analyze`. Here `fp8` sets the throughput class, not
the ordinary FP8 instruction list. Add `--expert-counts "$COUNTS"` to use
recorded routing instead of the default balanced distribution.

### Analyze a specific kernel config (JSON or text)
```bash
# Compute-bound FP4 with HipKittens (W=8, C=32) XCD swizzling & ping-pong
python3 gemm_cli.py analyze -M 16384 -N 16384 -K 16384 --dtype fp4 --arch gfx950 \
  --block-m 256 --block-n 256 --block-k 256 \
  --waves-m 2 --waves-n 4 --wgs-per-cu 1 --num-stages 2 \
  --pid-traversal xcd_chunked --window-m 8 --chunk-size 32 --lds-mode auto --ping-pong --format json

# MoE decode with in-WG wave Split-K (waves=1x2x2) & VGPR prefetch (stages=4)
python3 gemm_cli.py analyze -M 1 -N 4096 -K 5120 --dtype fp8 --arch gfx950 -E 64 --top-k 8 \
  --block-m 16 --block-n 32 --block-k 256 --waves-m 1 --waves-n 2 --waves-k 2 --num-stages 4
```

### Key CLI Flags

| Category | Flags |
|---|---|
| **Problem** | `-M`, `-N`, `-K`, `--arch` (`gfx942`, `gfx942_mi308x`, `gfx950`, `gfx950_mi350x`, or JSON path) |
| **Dtypes** | `--dtype` (homogeneous shorthand), `--a-dtype`, `--b-dtype`, `--mfma-dtype`, `--out-dtype` |
| **MoE** | `-E / --num-experts`, `--top-k`, `--shared-experts`, `--load-imbalance`, `--moe-stage` (`standard`, `gate_up_swiglu`, `down`, `down_reduce`) |
| **Hot-Loop VALU** | `--valu-ops-mk` (A tile), `--valu-ops-nk` (B tile), `--valu-ops-mn` (acc tile per K-tile) |
| **Kernel Config (`analyze`)** | `--block-m/n/k`, `--waves-m/n/k`, `--wgs-per-cu`, `--num-stages`, `--k-unroll`, `--ksplit`, `--pid-traversal`, `--window-m`, `--chunk-size`, `--lds-mode`, `--ping-pong`, `--no-direct-to-lds`, `--no-lds-swizzle`, `--mfma-m` |
| **Output** | `--format text\|json`, `--top-k-configs`, `--compact-json` |

### Attention Forward (`attn_cli.py`: GQA, Cross-Attention, Causal, MLA)
```bash
# Causal GQA prefill (XCD-per-head load balancing eliminates causal tail stragglers)
python3 attn_cli.py optimize -B 4 --hq 64 --hkv 8 --sq 8192 --skv 8192 -D 128 --causal --dtype bf16 --arch gfx950

# Cross-attention (Sq != Skv)
python3 attn_cli.py optimize -B 2 --hq 32 --hkv 8 --sq 512 --skv 4096 -D 128 --dtype fp8 --arch gfx950

# MLA decode simulation (GQA=128x, shared KV via --v-dtype none -> 0 bytes for V)
python3 attn_cli.py optimize -B 1 --hq 128 --hkv 1 --sq 1 --skv 16384 -D 576 --dtype bf16 --v-dtype none --arch gfx950
```

## Python API (for Agents & Automation)

```python
from analyzers import KernelConfig, ProblemSpec, analyze
from optimizers import optimize

problem = ProblemSpec(
    M=4096, N=4096, K=4096,
    a_dtype="bf16", b_dtype="int4", mfma_dtype="bf16", out_dtype="bf16",
    valu_ops_nk=6.0,
)
opt_json = optimize(problem, arch="gfx942", top_k=5)

best_cfg = KernelConfig.from_dict(opt_json["top_configs"][0]["config"])
report_json = analyze(problem, best_cfg, arch="gfx942")
```

## Interpreting and checking predictions

Use the shortlist to choose what to benchmark. Phase A probes one global stage, one LDS fragment buffer and no ping-pong. `summary.structural_tflops` ranks raw pipe demand with grid tails, compulsory bounds and split costs, without charging stalls or pipeline startup for that minimum-resource probe. Phase B ranks the refined configurations by `summary.estimated_tflops`. Neither value is a measured speed.

`num_stages` controls global prefetch: staged tiles occupy LDS; bypassed operands use VGPR queues. Only useful stages count toward latency hiding. `registers.fragment_buffering` separately reports the VGPR cost and selection of single/double LDS-to-MFMA fragments. The default is automatic (`k_unroll=null`); `--k-unroll` is a deprecated manual override (1 = single, ≥2 = double where another fragment exists). The optimizer no longer sweeps unroll factors. This is not a compiler loop-unrolling simulator.

For MoE, `uniform` is perfectly balanced. `coupon_collector` uses a deterministic representative histogram for independent uniform top-k choices, not an even split across active experts. `--expert-counts` preserves the order of the supplied active experts. Histogram assumptions can change the preferred tile at padding boundaries.

For a down projection, pass the original token count as `-M`. Both modes read `M * (top_k + shared_experts)` intermediate rows. Use `--moe-stage down` when the GEMM writes one row per assignment and a separate kernel reduces them. Use `--moe-stage down_reduce` when the GEMM writes only `M` reduced rows.

`ideal_roofline` is a lower bound on time for useful matrix FLOPs and compulsory cold HBM traffic at nameplate rates. `problem_regime` compares arithmetic intensity to the achievable HBM ridge (within 15% is balanced). A particular configuration can have a different bottleneck. Check `summary.feasible` before using any timing.

`summary.estimated_time_us` uses the largest of the scheduled pipeline time, modeled transfer time and peak compute floor, plus any split reduction. The pipeline already includes VMEM, so **do not add** the transfer time to it. Cache reuse, scheduling stalls, occupancy and the reduction launch cost are estimates, not hardware counters. The main kernel's launch cost is not included.

For a hardware check, use the same shapes, dtypes, tile, wave layout and routing histogram (`--expert-counts`, excluding shared experts) as the measured kernel. Warm up first, control cache state, time repeated launches with GPU events, then compare the median to the prediction. Report signed error as `100 * (estimated_us / measured_us - 1)` on held-out shapes. Use independent streaming measurements for `mem.sustained_bw_ratio` in a [variant spec](specs/schema.md); no blanket derating is assumed. The unit tests verify arithmetic and sensitivity, not on-device accuracy.

## Roadmap

- **Backward Attention / Additional Kernel Families (Future)**: Add optional fused backward-pass / sparse-attention extensions on top of `analyzers/core/`.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

