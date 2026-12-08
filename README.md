# gemm_roofline_analysis

ASM-level ROCm GEMM & MoE roofline analysis and multi-factor hyperparameter optimization engine for AMD CDNA3 (`gfx942`) and CDNA4 (`gfx950`) GPUs.

Designed with a **JSON-first architecture** to guide AI agents and kernel engineers during hyperparameter tuning across any stack (ASM, HIP/CK, Triton).

## Architecture

```text
+------------------------------------------------------------------------------+
|                         GEMM / MoE ROOFLINE ANALYSIS                         |
|           ASM-Level Analytical Engine & Optimizer for AMD CDNA3/4            |
+------------------------------------------------------------------------------+

  +-------------------------+    +-------------------------+    +-------------+
  |       ProblemSpec       |    |    Hardware Specs       |    | KernelConfig|
  | Dense GEMM or MoE       |    | specs/ (JSON + extends) |    | (ASM-level) |
  | M, N, K, dtype          |    | - gfx942 (MI300X)       |    | BM, BN, BK  |
  | E, top_k, imbalance     |    |   +- gfx942_mi308x      |    | Wm x Wn     |
  | optional valu_cycles    |    | - gfx950 (MI355X)       |    | WGs/CU, K-sp|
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
|  [2. workgroup/]  Grid, wave split, CU util, wave quantization, Split-K cost |
|  [3. registers/]  Unified 512 VGPR+AGPR pool, live FP32 accs, direct_to_lds  |
|  [4. lds/]        Selective LDS bypass (auto/a_only/none), 32W/64R banks     |
|  [5. cache/]      Unified Compulsory HBM + Duplicated (L2 / L3 / HBM spill)  |
|                   HipKittens (W, C) XCD swizzling -> T_vmem & Effective BW   |
|  [6. pipeline/]   Sorted 4-pipe % of #1: MFMA / VMEM / LDS / VALU            |
|                   8-wave ping-pong vs 4-wave interleave scheduling advice    |
+=====================================+========================================+
                                      |
                                      |  Structured JSON Report
                      +---------------+---------------+
                      |                               |
                      v                               v
+----------------------------------------+   +---------------------------------+
|   REGIME-GUIDED OPTIMIZER (optimizer/) |   |      DIRECT CONSUMERS           |
|   Consumes ONLY analysis JSON          |   |                                 |
|                                        |   |  * cli.py + renderer.py         |
|   1. Classify regime (mem vs compute)  |   |    Human-readable reports       |
|   2. Phase A: Pruned tile/wave/Split-K |   |                                 |
|      sweep -> Top-20 core seeds        |   |  * AI Agents / Kernel Tuners    |
|   3. Phase B: Refine stages, unroll,   |   |    Raw JSON (--format json)     |
|      ping-pong, XCD (W, C), LDS bypass |   |    for config diagnosis &       |
|   4. Output Top-K diverse Pareto       |   |    autotune space pruning       |
|      configs + autotune bounds + tips  |   |                                 |
+-------------------+--------------------+   +---------------------------------+
                    |                                         ^
                    +-----------------------------------------+
                         Top-K Configs + Search Space JSON
```

- **`analysis/` (Pure JSON Calculation Engine)**: Zero search logic. Given `(ProblemSpec, KernelConfig, HardwareSpec)`, returns structured JSON covering every hardware constraint, with dedicated READMEs for each subsystem:
  - [`analysis/roofline/README.md`](analysis/roofline/README.md) — Problem/tile arithmetic intensity, HBM/L3/L2 ridge points, MoE padding waste, regime classification.
  - [`analysis/workgroup/README.md`](analysis/workgroup/README.md) — Grid sizing, `waves_m × waves_n` splits, `wgs_per_cu`, wave quantization (tail effect), Split-K overhead & Stream-K hint.
  - [`analysis/registers/README.md`](analysis/registers/README.md) — Unified CDNA VGPR + AGPR pool, FP32 accumulators, operand double-buffering, `direct_to_lds`, spill detection & occupancy cap.
  - [`analysis/lds/README.md`](analysis/lds/README.md) — Selective LDS bypass (`auto` / `a_only` / `b_only` / `none`), CDNA4 32W/64R bank asymmetry, bank conflicts & XOR swizzle, wave-split read amplification.
  - [`analysis/cache/README.md`](analysis/cache/README.md) — Unified compulsory HBM + duplicated (L2 / L3 / HBM spill) VMEM time model & HipKittens `(W, C)` XCD swizzling.
  - [`analysis/pipeline/README.md`](analysis/pipeline/README.md) — Sorted 4-pipe `% of #1` model (**MFMA / VMEM / LDS / VALU** with optional `--valu-cycles`) & HipKittens 8-wave ping-pong vs. 4-wave interleave scheduling.
- **`optimizer/` (Regime-Guided Multi-Factor Optimizer)**: Consumes JSON outputs from `analysis/` directly to find top-K Pareto configurations, narrowed autotune search bounds, and actionable agent guidance ([`optimizer/README.md`](optimizer/README.md)).
- **`specs/` (Extensible Hardware Specs)**: Base architectures (`gfx942`, `gfx950`) + variant SKUs (`gfx942_mi308x`, `gfx950_mi350x`) using `"extends"` inheritance ([`specs/schema.md`](specs/schema.md)).
- **`renderer.py` & `cli.py`**: Shell invocations grab the JSON from `analysis/` or `optimizer/` and either emit raw JSON (`--format json`) or render readable reports (`--format text`).

## Quick Start

Zero third-party dependencies (Python 3.10+ standard library only).

### List available hardware specs
```bash
python3 cli.py list-specs
```

### Optimize a dense GEMM (Compute-Bound FP4 on `gfx950`)
```bash
python3 cli.py optimize -M 16384 -N 16384 -K 16384 --dtype fp4 --arch gfx950
```

### Optimize a memory-bound / skinny-M GEMM (with Split-K & custom VALU cycles)
```bash
python3 cli.py optimize -M 32 -N 8192 -K 8192 --dtype bf16 --arch gfx942 --valu-cycles 80
```

### Optimize a mixed-precision W4A16 GEMM (in-kernel dequant with custom VALU cycles)
```bash
python3 cli.py optimize -M 32 -N 4096 -K 8192 --a-dtype bf16 --b-dtype int4 \
  --mfma-dtype bf16 --out-dtype bf16 --valu-cycles 120 --arch gfx942
```

### Optimize an MoE workload (`E=64`, `top_k=8`)
```bash
python3 cli.py optimize -M 256 -N 4096 -K 4096 --dtype fp8 --arch gfx950 -E 64 --top-k 8
```

### Analyze a specific kernel config (JSON output for agents)
```bash
python3 cli.py analyze -M 16384 -N 16384 -K 16384 --dtype fp4 --arch gfx950 \
  --block-m 256 --block-n 256 --block-k 256 \
  --waves-m 2 --waves-n 4 --wgs-per-cu 1 --num-stages 2 --k-unroll 2 \
  --pid-traversal xcd_chunked --window-m 8 --chunk-size 32 --lds-mode auto --ping-pong --format json
```

### Backward-compatible legacy command
```bash
python3 gemm_roofline_analysis.py -M 16384 -N 16384 -K 16384 \
  --BLOCK_SIZE_M 256 --BLOCK_SIZE_N 256 --BLOCK_SIZE_K 256 --dtype fp4
```

## Python API (for Agents & Automation)

```python
from analysis import KernelConfig, ProblemSpec, analyze
from optimizer import optimize

problem = ProblemSpec(M=1024, N=8192, K=8192, dtype="fp8", num_experts=8, top_k=2)
opt_json = optimize(problem, arch="gfx950", top_k=5)

best_cfg = KernelConfig.from_dict(opt_json["top_configs"][0]["config"])
report_json = analyze(problem, best_cfg, arch="gfx950")
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

