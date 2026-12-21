# Regime-Guided Multi-Factor Optimizer (`optimizers/`)

The optimizer proposes candidates using inexpensive resource lower bounds. The analyzers are the authority on feasibility, pipe demand and resource allocation. The optimizer consumes their reports and does not simulate a specific kernel implementation.

## 4-Step Optimization Workflow

1. **Step 1 — Regime Classification**:
   - Evaluates problem-level Arithmetic Intensity against the GPU's achievable HBM ridge point (`memory_bound`, `balanced`, `compute_bound`), along with MoE active-expert token counts and user-supplied hot-loop `valu_ops_(mk, nk, mn)`.
2. **Step 2 — Memory-Bound Strategy** *(when memory-bound or CU-underutilized)*:
   - Expands the **Split-K** search range (`1..16`) to increase grid coverage while accounting for partial-reduction traffic. Grid coverage is not evidence of HBM saturation.
   - Sorted prefill MoE searches `block_m` up to **4 × assignments per active expert** (including shared experts), capped at 256 with a minimum of one MFMA tile. This accounts for [16-row partial tiles](../analyzers/core/roofline.md#4-moe--edge-padding-efficiency). Dense and unsorted workloads retain the 2× cap.
3. **Step 3 — Compute-Bound Strategy** *(when compute-bound or balanced)*:
   - Evaluates the 4-pipe cycle balance (**MFMA / VMEM / LDS / VALU**) from `analyzers/gemm/pipeline.py` (see [`analyzers/core/pipeline.md`](../analyzers/core/pipeline.md)).
   - Identifies the limiting pipe and explores tile dimensions, wave layout, occupancy, prefetch depth and eligible ping-pong schedules within register and LDS limits.
4. **Step 4 — Diverse Top-K Selection & Agent Guidance**:
   - Returns JSON containing:
      - `top_configs`: Highest-ranked distinct structures with full analysis JSON and concise rationales. This is not a Pareto frontier.
     - `search_space_guidance`: Narrowed hyperparameter ranges an AI agent can plug directly into an autotuner.
     - `agent_guidance`: Plain-English tuning recommendations and bottleneck diagnostics.

## Two-Phase Search for Speed

- **Phase A (structural search)**: Check complete MFMA tuples, wave layout, accumulator capacity, grid, splits and occupancy at the minimum allocation (`num_stages=1`, single fragments, no ping-pong). Rank by `structural_tflops`: the slowest raw pipe per step, scaled by loop and grid work, with transfer and compute floors and any split reduction. This omits the scheduling penalties of a one-stage implementation. Keep up to `coarse_keep` seeds (default 20).
- **Phase B (refinement)**: For each seed, compare useful `num_stages`, eligible `ping_pong`, and GEMM traversals or attention schedules. Both engines derive LDS fragment buffers automatically. Keep the best feasible refinement per seed; rank by `estimated_tflops` with locality, resource headroom and smaller allocations as tie-breakers, not extra throughput bonuses. Search is bounded and heuristic, not a guarantee of the fastest implementation.
