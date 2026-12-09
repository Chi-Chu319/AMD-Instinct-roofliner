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
|                  PURE JSON ANALYSIS ENGINE  (analysis/)                      |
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
|   REGIME-GUIDED OPTIMIZER (optimizer/) |   |      DIRECT CONSUMERS           |
|   Consumes ONLY analysis JSON          |   |                                 |
|                                        |   |  * gemm_cli.py / attn_cli.py +  |
|   1. Classify regime (mem vs compute)  |   |    renderers/ (text reports)    |
|   2. Phase A: Pruned tile, (Wm,Wn,Wk), |   |                                 |
|      un-capped WGs/CU, Split-K -> Top20|   |  * AI Agents / Kernel Tuners    |
|   3. Phase B: Refine stages (PF 1..6), |   |    Raw JSON (--format json)     |
|      unroll, ping-pong, XCD (W, C)     |   |    for config diagnosis &       |
|   4. Output Top-K diverse Pareto       |   |    autotune space pruning       |
|      configs + autotune bounds + tips  |   |                                 |
+-------------------+--------------------+   +---------------------------------+
                    |                                         ^
                    +-----------------------------------------+
                         Top-K Configs + Search Space JSON
```

## Subsystems & Docs

- **Consolidated Memory Architecture & Little's Law Guide**: [`analysis/memory_architecture.md`](analysis/memory_architecture.md) — Layered diagram of VGPR / LDS / L2 / L3 / HBM duplicate-catching, separate `A`/`B` pools, additive VMEM time, and Little's Law (`wgs_per_cu × num_stages`).
- **`analysis/` (Pure JSON Calculation Engine)**: Zero search logic. Given `(ProblemSpec, KernelConfig, HardwareSpec)`, returns structured JSON covering every hardware constraint, with dedicated READMEs:
  - [`analysis/roofline/README.md`](analysis/roofline/README.md) — Problem/tile AI, HBM/L3/L2 ridge points, mixed-precision `(A, B, MFMA, Out)` dtypes, MoE padding waste, regime classification.
  - [`analysis/workgroup/README.md`](analysis/workgroup/README.md) — Grid sizing, `(waves_m × waves_n × waves_k)` splits (including in-WG LDS wave Split-K with zero HBM traffic), un-capped `wgs_per_cu`, wave quantization, Split-K overhead & Stream-K hint.
  - [`analysis/registers/README.md`](analysis/registers/README.md) — Unified 512 VGPR+AGPR pool, live FP32/FP64 accumulators, `max(input_bytes, mfma_bytes)` operand sizing for quant/dequant, **VGPR prefetch queues** (`num_stages`) for LDS-bypassed operands, spill detection & occupancy cap.
  - [`analysis/lds/README.md`](analysis/lds/README.md) — Selective LDS bypass (`auto` / `a_only` / `b_only` / `none`), static decode LDS buffer, disjoint-lifetime `waves_k` epilogue reduction buffer, CDNA4 32W/64R bank asymmetry, bank conflicts & XOR swizzle.
  - [`analysis/cache/README.md`](analysis/cache/README.md) — Separate `A` & `B` compulsory + duplicated pools (decode MoE vs. long-context sorted MoE), masked VMEM loads, additive VMEM time (`compulsory HBM + HBM spills + L3 hits + L2 hits`), and HipKittens `(W, C)` XCD swizzling.
  - [`analysis/pipeline/README.md`](analysis/pipeline/README.md) — Sorted 4-pipe `% of #1` model (**MFMA / VMEM / LDS / VALU**), CDNA3 (4 B/lane) vs. CDNA4 (16 B/lane) `direct_to_lds` VMEM issue cycles, hot-loop per-element `--valu-ops-mk/nk/mn` (64 ops/cyc/CU), and HipKittens `8_wave_ping_pong` vs. `4_wave_interleave` scheduling.
  - [`analysis/attention/README.md`](analysis/attention/README.md) — Forward Attention engine (MHA/GQA, cross-attention `Sq != Skv`, causal XCD-per-head load balancing, `v_dtype="none"` for MLA/shared KV, FlashDecoding `split_kv`, and CDNA3/CDNA4 `v_exp_f32` online softmax VALU).
- **`optimizer/` (Regime-Guided Multi-Factor Optimizers)**:
  - `optimizer/gemm_optimizer.py` (GEMM/MoE) & `optimizer/attn_optimizer.py` (Attention) — consume `analysis/` JSON directly to find Top-K Pareto configs, narrowed autotune search bounds, and agent guidance ([`optimizer/README.md`](optimizer/README.md)).
- **`specs/` (Extensible Hardware Specs)**: Base architectures (`gfx942`, `gfx950`) + variant SKUs (`gfx942_mi308x`, `gfx950_mi350x`) using `"extends"` inheritance ([`specs/schema.md`](specs/schema.md)).
- **`gemm_cli.py` / `attn_cli.py` & `renderers/`**: Thin CLI entrypoints and terminal renderers (`renderers/gemm.py`, `renderers/attention.py`) that emit raw JSON (`--format json`) or human-readable reports (`--format text`).

### Documentation Layout
All Markdown documentation is **co-located with the code it explains** (no separate `docs/` directory):
- `README.md` — Repo overview, architecture diagram, CLI quick start, and Python API.
- `specs/schema.md` — Hardware specification schema and SKU inheritance guide.
- `analysis/memory_architecture.md` — High-level memory hierarchy & Little's Law reference spanning VMEM, L3/L2, LDS, and VGPRs.
- `analysis/<module>/README.md` — Focused formulas, failure modes, and agent tuning tips for each sub-analyzer.
- `optimizer/README.md` — Regime-guided 4-step search and scoring strategy.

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

### Analyze a specific kernel config (JSON or text)
```bash
# Compute-bound FP4 with HipKittens (W=8, C=32) XCD swizzling & ping-pong
python3 gemm_cli.py analyze -M 16384 -N 16384 -K 16384 --dtype fp4 --arch gfx950 \
  --block-m 256 --block-n 256 --block-k 256 \
  --waves-m 2 --waves-n 4 --wgs-per-cu 1 --num-stages 2 --k-unroll 2 \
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
| **MoE** | `-E / --num-experts`, `--top-k`, `--shared-experts`, `--load-imbalance` |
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
from analysis import KernelConfig, ProblemSpec, analyze
from optimizer import optimize

problem = ProblemSpec(
    M=4096, N=4096, K=4096,
    a_dtype="bf16", b_dtype="int4", mfma_dtype="bf16", out_dtype="bf16",
    valu_ops_nk=6.0,
)
opt_json = optimize(problem, arch="gfx942", top_k=5)

best_cfg = KernelConfig.from_dict(opt_json["top_configs"][0]["config"])
report_json = analyze(problem, best_cfg, arch="gfx942")
```

## Roadmap

- **Backward Attention / Additional Kernel Families (Future)**: Add optional fused backward-pass / sparse-attention extensions on top of `analysis/core/`.

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

