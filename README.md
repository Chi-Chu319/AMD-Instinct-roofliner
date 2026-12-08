# gemm_roofline_analysis

ASM-level ROCm GEMM & MoE roofline analysis and multi-factor hyperparameter optimization engine for AMD CDNA3 (`gfx942`) and CDNA4 (`gfx950`) GPUs.

Designed with a **JSON-first architecture** to guide AI agents and kernel engineers during hyperparameter tuning across any stack (ASM, HIP/CK, Triton).

## Architecture

- **`analysis/` (Pure JSON Calculation Engine)**: Zero search logic. Given `(ProblemSpec, KernelConfig, HardwareSpec)`, returns structured JSON covering every hardware constraint, with dedicated READMEs for each subsystem:
  - [`analysis/roofline/README.md`](analysis/roofline/README.md) — Problem/tile arithmetic intensity, HBM/L3/L2 ridge points, MoE padding waste, regime classification.
  - [`analysis/workgroup/README.md`](analysis/workgroup/README.md) — Grid sizing, `waves_m × waves_n` splits, `wgs_per_cu`, wave quantization (tail effect), Split-K overhead & Stream-K hint.
  - [`analysis/registers/README.md`](analysis/registers/README.md) — Unified CDNA VGPR + AGPR pool, FP32 accumulators, operand double-buffering, `direct_to_lds`, spill detection & occupancy cap.
  - [`analysis/lds/README.md`](analysis/lds/README.md) — Multi-stage ring buffers, 32/64-bank conflict modeling & XOR swizzle, wave-split LDS read amplification.
  - [`analysis/cache/README.md`](analysis/cache/README.md) — Per-XCD 4 MB L2 + chip-wide 256 MB L3/MALL, XCD-chunked PID traversal & `GROUP_SIZE_M` super-tile reuse.
  - [`analysis/pipeline/README.md`](analysis/pipeline/README.md) — 4-pipe cycle model (**MFMA / VMEM / LDS / VALU** with optional user-inputted `--valu-cycles`), hiding-pair identification, stage/unroll depth & 2-wavegroup ping-pong.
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

### Optimize an MoE workload (`E=64`, `top_k=8`)
```bash
python3 cli.py optimize -M 256 -N 4096 -K 4096 --dtype fp8 --arch gfx950 -E 64 --top-k 8
```

### Analyze a specific kernel config (JSON output for agents)
```bash
python3 cli.py analyze -M 16384 -N 16384 -K 16384 --dtype fp4 --arch gfx950 \
  --block-m 256 --block-n 256 --block-k 256 \
  --waves-m 2 --waves-n 4 --wgs-per-cu 1 --num-stages 2 --k-unroll 2 \
  --pid-traversal xcd_chunked --group-size-m 8 --ping-pong --format json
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

