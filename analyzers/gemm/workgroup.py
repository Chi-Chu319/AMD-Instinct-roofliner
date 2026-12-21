"""Workgroup grid, wave M/N splitting, CU utilization, wave quantization, and Split-K."""

from __future__ import annotations

from typing import Any, Dict, List

from analyzers.core.roofline import split_reduction
from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import max_waves_per_wg, resolve_problem_dtypes
from utils import cdiv


def analyze_workgroup(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Calculate grid layout, wave split, occupancy bounds, quantization, and Split-K."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    acc_bytes = dt["acc_bytes"]
    out_bytes = dt["out_bytes"]

    num_cus = int(hw_spec["num_cus"])
    num_xcds = int(hw_spec["num_xcds"])
    simds_per_cu = int(hw_spec["simds_per_cu"])
    reg_spec = hw_spec["registers"]
    max_waves_per_cu_hw = int(reg_spec["max_waves_per_simd"]) * simds_per_cu
    max_wgs_per_cu_hw = int(reg_spec["max_wgs_per_cu"])

    active_routed = problem.active_routed_experts
    shared_experts = problem.shared_experts
    active_experts = problem.active_experts

    work = problem.m_tile_work(config.block_m)
    num_pid_m_routed = cdiv(problem.avg_m_per_routed_expert, config.block_m)
    num_pid_m_shared = cdiv(problem.M, config.block_m) if shared_experts > 0 else 0
    num_pid_n = cdiv(problem.N, config.block_n)

    wgs_per_routed_expert = num_pid_m_routed * num_pid_n * config.ksplit
    wgs_per_shared_expert = num_pid_m_shared * num_pid_n * config.ksplit
    total_wgs = work.tiles * num_pid_n * config.ksplit
    # Keep num_pid_m as routed M-tiles (equals dense M-tiles when shared_experts == 0)
    num_pid_m = num_pid_m_routed
    wgs_per_expert = wgs_per_routed_expert

    waves_per_wg = config.waves_per_wg
    total_waves = total_wgs * waves_per_wg

    max_wgs_per_cu_by_slots = min(max_wgs_per_cu_hw, max_waves_per_cu_hw // waves_per_wg)
    if waves_per_wg > max_waves_per_wg(hw_spec):
        max_wgs_per_cu_by_slots = 0
    slots_feasible = (
        waves_per_wg <= max_waves_per_cu_hw
        and config.wgs_per_cu <= max_wgs_per_cu_by_slots
    )
    eff_wgs_per_cu = min(config.wgs_per_cu, max(1, max_wgs_per_cu_by_slots), cdiv(total_wgs, num_cus))
    waves_per_cu_target = config.wgs_per_cu * waves_per_wg

    concurrent_wgs_chip = num_cus * eff_wgs_per_cu
    dispatch_rounds = cdiv(total_wgs, concurrent_wgs_chip)
    last_wgs = cdiv(total_wgs - (dispatch_rounds - 1) * concurrent_wgs_chip, num_cus)
    wave_quant_eff = total_wgs / (cdiv(total_wgs, num_cus) * num_cus)
    cu_utilization = min(1.0, total_wgs / num_cus)

    k_per_split = cdiv(problem.K, config.ksplit)
    num_k_iters = cdiv(k_per_split, config.block_k)

    splitk_write_bytes = config.ksplit * problem.total_routed_tokens * problem.N * acc_bytes if config.ksplit > 1 else 0.0

    imbalance_factor = problem.load_imbalance if problem.is_moe else 1.0
    hottest_pid_m = cdiv(problem.hottest_m_per_expert, config.block_m)
    streamk_recommended = wave_quant_eff < 0.85 and total_wgs > num_cus and config.ksplit == 1

    warnings: List[str] = []
    if not slots_feasible:
        warnings.append(
            f"Requested {config.wgs_per_cu} WGs/CU x {waves_per_wg} waves/WG exceeds "
            f"hardware limit ({max_waves_per_wg(hw_spec)} waves/WG, {max_waves_per_cu_hw} waves/CU, {max_wgs_per_cu_hw} WGs/CU)."
        )
    if total_wgs < num_cus:
        warnings.append(
            f"CU underutilization: {total_wgs} WGs for {num_cus} CUs ({cu_utilization * 100:.1f}%)."
        )
    elif wave_quant_eff < 0.80:
        warnings.append(
            f"Wave quantization tail effect: {total_wgs} WGs / {concurrent_wgs_chip} slots "
            f"({dispatch_rounds} rounds, {wave_quant_eff * 100:.1f}% eff)."
        )
    if num_k_iters < config.num_stages:
        warnings.append(
            f"Short K-loop ({num_k_iters} iters) < num_stages ({config.num_stages})."
        )

    return {
        "feasible": slots_feasible,
        "grid": {
            "active_experts": active_experts,
            "active_routed_experts": active_routed,
            "shared_experts": shared_experts,
            "num_pid_m": num_pid_m,
            "num_pid_m_shared": num_pid_m_shared,
            "num_pid_n": num_pid_n,
            "total_m_tiles": work.tiles,
            "valid_m_rows": problem.total_routed_tokens,
            "issued_m_rows": work.issued_rows,
            "loaded_m_rows": work.loaded_rows,
            "m_tile_histogram": {str(height): count for height, count in work.histogram},
            "hottest_pid_m": hottest_pid_m,
            "ksplit": config.ksplit,
            "wgs_per_expert": wgs_per_expert,
            "wgs_per_shared_expert": wgs_per_shared_expert,
            "total_wgs": total_wgs,
        },
        "waves": {
            "waves_m": config.waves_m,
            "waves_n": config.waves_n,
            "waves_k": config.waves_k,
            "waves_per_wg": waves_per_wg,
            "threads_per_wg": waves_per_wg * int(hw_spec["wavefront_size"]),
            "total_waves": total_waves,
            "wave_tile_m": config.block_m / config.waves_m,
            "wave_tile_n": config.block_n / config.waves_n,
            "wave_tile_k": config.block_k / config.waves_k,
        },
        "cu_mapping": {
            "num_cus": num_cus,
            "num_xcds": num_xcds,
            "target_wgs_per_cu": config.wgs_per_cu,
            "active_wgs_per_cu": eff_wgs_per_cu,
            "last_round_wgs_per_cu": last_wgs,
            "max_wgs_per_cu_by_slots": max_wgs_per_cu_by_slots,
            "waves_per_cu_target": waves_per_cu_target,
            "concurrent_wgs_chip": concurrent_wgs_chip,
            "dispatch_rounds": dispatch_rounds,
            "wgs_per_cu_avg": round(total_wgs / num_cus, 2),
            "wgs_per_xcd_avg": round(total_wgs / num_xcds, 2),
            "cu_utilization": round(cu_utilization, 4),
            "wave_quantization_efficiency": round(wave_quant_eff, 4),
        },
        "k_loop": {
            "k_per_split": k_per_split,
            "num_k_iters": num_k_iters,
        },
        "splitk": {
            "ksplit": config.ksplit,
            "partial_write_bytes": splitk_write_bytes,
            **split_reduction(splitk_write_bytes, problem.output_elements * out_bytes, hw_spec),
            "streamk_recommended": streamk_recommended,
        },
        "moe_load_imbalance": imbalance_factor,
        "warnings": warnings,
    }
