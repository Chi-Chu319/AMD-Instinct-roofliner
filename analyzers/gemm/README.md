# GEMM & MoE Analytical Engine (`analyzers/gemm/`)

Pure JSON-first analytical roofline engine for dense GEMM, mixed-precision GEMM (`W4A16`, `W8A16`, in-kernel quant/dequant), and Mixture-of-Experts (`E` routed + `shared_experts`) on AMD Instinct CDNA3 (`gfx942`) and CDNA4 (`gfx950`).

## Modules (Mirrors `analyzers/attention/`)

- `types.py`: `ProblemSpec` (dense/MoE, mixed dtypes, hot-loop `--valu-ops-mk/nk/mn`) and `KernelConfig` (tile, `(waves_m, waves_n, waves_k)`, `wgs_per_cu`, `lds_mode`, `num_stages`, `ksplit`, HipKittens `(W, C)` XCD swizzle, `ping_pong`).
- `roofline.py`: Dense/MoE arithmetic intensity, HBM/L3/L2 ridge points, padding efficiency, and regime classification.
- `workgroup.py`: CU/XCD grid mapping, in-WG wave Split-K (`waves_k`), cross-WG Split-K overhead, wave quantization, Stream-K hints, and `shared_experts`.
- `registers.py`: Unified 512 VGPR+AGPR pool per SIMD, `max(input_bytes, mfma_bytes)` operand sizing, and VGPR prefetch queues for LDS-bypassed operands.
- `lds.py`: Selective `A`/`B` LDS bypass (`auto|both|a_only|b_only|none`), static decode `A` preload, disjoint-lifetime `waves_k` epilogue buffer, and CDNA4 32W/64R bank cycles.
- `cache.py`: Separate `A` and `B` (routed + shared) compulsory+duplicated pools, masked VMEM loads, cross-expert token L2 reuse, and HipKittens `(W, C)` XCD swizzling.
- `pipeline.py`: Sorted 4-pipe (`MFMA / VMEM / LDS / VALU`), VMEM `max(bw, issue)` cycles, hot-loop VALU ops, and Little's Law `(wgs_per_cu * num_stages - 1)` latency hiding.
- `analyzer.py`: Orchestrator returning the complete JSON report.

## Hardware Reference Docs

Shared CDNA3/CDNA4 hardware models and formulas live in [`analyzers/core/`](../core/):
- [`memory_architecture.md`](../core/memory_architecture.md)
- [`roofline.md`](../core/roofline.md), [`workgroup.md`](../core/workgroup.md), [`registers.md`](../core/registers.md), [`lds.md`](../core/lds.md), [`cache.md`](../core/cache.md), [`pipeline.md`](../core/pipeline.md)
