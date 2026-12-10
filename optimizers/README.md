# Regime-Guided Multi-Factor Optimizer (`optimizers/`)

`optimizers/` is strictly decoupled from `analyzers/`: it contains **no duplicated hardware math**. Instead, it generates candidate `KernelConfig`s, invokes `analysis.analyze(...)` to obtain structured JSON reports, and ranks feasible configurations using a 4-step workflow.

## 4-Step Optimization Workflow

1. **Step 1 — Regime Classification**:
   - Evaluates problem-level Arithmetic Intensity against the GPU's achievable HBM ridge point (`memory_bound`, `balanced`, `compute_bound`), along with MoE active-expert token counts and user-supplied hot-loop `valu_ops_(mk, nk, mn)`.
2. **Step 2 — Memory-Bound Strategy** *(when memory-bound or CU-underutilized)*:
   - Expands the **Split-K** search range (`1..16`) to saturate all CUs and HBM channels while penalizing FP32 partial-reduction traffic.
   - Prioritizes small-padding tiles (`block_m` matched to `avg_m_per_active_expert` for MoE/skinny-M), XCD-chunked PID traversal, and L2/L3 hit rate.
3. **Step 3 — Compute-Bound Strategy** *(when compute-bound or balanced)*:
   - Evaluates the 4-pipe cycle balance (**MFMA / VMEM / LDS / VALU**) from `analyzers/gemm/pipeline.py` (see [`analyzers/core/pipeline.md`](../analyzers/core/pipeline.md)).
   - Identifies the dominant pipe and **which two pipes overlap to hide the others**, then tunes tile dimensions, `waves_m × waves_n`, `wgs_per_cu`, `num_stages`, `k_unroll`, and **2-wavegroup ping-pong** to maximize MFMA utilization while respecting VGPR/AGPR and LDS limits.
4. **Step 4 — Diverse Top-K Selection & Agent Guidance**:
   - Returns JSON containing:
     - `top_configs`: Top-K distinct Pareto configurations with full analysis JSON and concise rationales.
     - `search_space_guidance`: Narrowed hyperparameter ranges an AI agent can plug directly into an autotuner.
     - `agent_guidance`: Plain-English tuning recommendations and bottleneck diagnostics.

## Two-Phase Search for Speed

- **Phase A (Coarse Sweep)**: Sweeps `(block_m, block_n, block_k, waves_m, waves_n, wgs_per_cu, ksplit)` with hardware-feasible pruning (MFMA divisibility, AGPR ≤ 256, single-stage LDS fit) and keeps the top 20 distinct core shapes.
- **Phase B (Pipeline & Cache Refinement)**: Around those 20 core shapes, sweeps `num_stages`, `k_unroll`, `ping_pong`, `pid_traversal`, and `group_size_m` to find the true hardware-optimal schedule.
