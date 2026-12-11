"""Roofline, arithmetic intensity, MoE padding, and regime classification."""

from __future__ import annotations

from typing import Any, Dict

from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes
from utils import cdiv


def analyze_roofline(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute problem-level & tile-level roofline metrics and regime classification."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    acc_bytes = dt["acc_bytes"]
    out_bytes = dt["out_bytes"]
    dtype_spec = dt["mfma_spec"]

    peak_tflops = float(dtype_spec["tflops"])
    hbm_bw = float(hw_spec["mem"]["bandwidth_bytes_per_sec"])
    l3_bw = float(hw_spec["cache"]["l3_bandwidth_bytes_per_sec"])
    l2_bw = float(hw_spec["cache"]["l2_bandwidth_bytes_per_sec"])

    ridge_hbm_peak = (peak_tflops * 1e12) / hbm_bw
    ridge_l3 = (peak_tflops * 1e12) / l3_bw
    ridge_l2 = (peak_tflops * 1e12) / l2_bw

    routed_tokens = problem.total_routed_tokens
    active_experts = problem.active_experts
    total_flops = 2.0 * routed_tokens * problem.N * problem.K

    # Ideal compulsory HBM bytes: unique input tokens M (reused across top_k experts in cache)
    # + independent weight matrix per active expert + stage-aware output bytes
    a_total_bytes = problem.M * problem.K * a_bytes
    b_total_bytes = active_experts * problem.N * problem.K * b_bytes
    if problem.moe_stage == "gate_up_swiglu":
        # Gate+Up computes N = 2*I, fuses SiLU(gate)*up -> writes N/2 intermediate elements per routed token
        c_total_bytes = routed_tokens * (problem.N / 2.0) * out_bytes
    elif problem.moe_stage == "down_reduce":
        # Down-proj weighted reduction writes [M, N] reduced outputs (not M*(top_k+shared))
        c_total_bytes = problem.M * problem.N * out_bytes
    else:
        c_total_bytes = routed_tokens * problem.N * out_bytes
    ideal_total_bytes = a_total_bytes + b_total_bytes + c_total_bytes

    splitk_extra_bytes = (
        (config.ksplit * acc_bytes + out_bytes) * routed_tokens * problem.N
        if config.ksplit > 1
        else 0.0
    )

    ai_problem = total_flops / ideal_total_bytes
    ai_problem_splitk = total_flops / (ideal_total_bytes + splitk_extra_bytes)

    tile_flops = 2.0 * config.block_m * config.block_n * config.block_k
    tile_bytes = (config.block_m * a_bytes + config.block_n * b_bytes) * config.block_k
    ai_tile = tile_flops / tile_bytes

    # Exact M-tile padding efficiency across routed experts (histogram-aware) and shared experts (m = M)
    routed_m_tiles_total = sum(problem.routed_m_tile_counts(config.block_m))
    num_pid_m_shared = cdiv(problem.M, config.block_m) if problem.shared_experts > 0 else 0
    total_m_tiles = routed_m_tiles_total + problem.shared_experts * num_pid_m_shared
    m_pad_eff = routed_tokens / (total_m_tiles * config.block_m)
    n_pad_eff = problem.N / (cdiv(problem.N, config.block_n) * config.block_n)
    k_padded = cdiv(cdiv(problem.K, config.ksplit), config.block_k) * config.block_k * config.ksplit
    k_pad_eff = problem.K / k_padded
    total_pad_eff = m_pad_eff * n_pad_eff * k_pad_eff

    t_compute_us = (total_flops / (peak_tflops * 1e12)) * 1e6
    t_mem_us = (ideal_total_bytes / hbm_bw) * 1e6
    t_roofline_us = max(t_compute_us, t_mem_us)
    roofline_tflops = (total_flops / (t_roofline_us * 1e-6)) / 1e12

    if ai_problem < 0.85 * ridge_hbm_peak:
        problem_regime = "memory_bound"
    elif ai_problem > 1.15 * ridge_hbm_peak:
        problem_regime = "compute_bound"
    else:
        problem_regime = "balanced"

    if ai_tile < ridge_hbm_peak:
        tile_regime = "memory_bound_without_reuse"
    elif ai_tile < ridge_l3:
        tile_regime = "l3_bound_without_reuse"
    elif ai_tile < ridge_l2:
        tile_regime = "l2_bound_without_reuse"
    else:
        tile_regime = "compute_bound"

    est_wgs = total_m_tiles * cdiv(problem.N, config.block_n) * config.ksplit
    cu_underutilized = est_wgs < int(hw_spec["num_cus"])

    return {
        "problem_regime": problem_regime,
        "tile_regime": tile_regime,
        "cu_underutilized": cu_underutilized,
        "is_moe": problem.is_moe,
        "dtype": dt["mfma_dtype"],
        "a_dtype": dt["a_dtype"],
        "b_dtype": dt["b_dtype"],
        "mfma_dtype": dt["mfma_dtype"],
        "out_dtype": dt["out_dtype"],
        "is_mixed_precision": dt["is_mixed_precision"],
        "a_bytes_per_elem": a_bytes,
        "b_bytes_per_elem": b_bytes,
        "mfma_bytes_per_elem": dt["mfma_bytes"],
        "out_bytes_per_elem": out_bytes,
        "acc_bytes": acc_bytes,
        "total_flops": total_flops,
        "bytes": {
            "a_bytes": a_total_bytes,
            "b_bytes": b_total_bytes,
            "c_bytes": c_total_bytes,
            "ideal_total_bytes": ideal_total_bytes,
            "splitk_extra_bytes": splitk_extra_bytes,
        },
        "arithmetic_intensity": {
            "problem_flops_per_byte": round(ai_problem, 2),
            "problem_with_splitk_flops_per_byte": round(ai_problem_splitk, 2),
            "tile_flops_per_byte": round(ai_tile, 2),
        },
        "ridge_points": {
            "hbm_peak": round(ridge_hbm_peak, 2),
            "hbm_achievable": round(ridge_hbm_peak, 2),
            "l3_mall": round(ridge_l3, 2),
            "l2": round(ridge_l2, 2),
        },
        "hardware_ceilings": {
            "peak_tflops": peak_tflops,
            "achievable_tflops": round(peak_tflops, 2),
            "hbm_peak_bw_bytes_per_sec": hbm_bw,
            "hbm_achievable_bw_bytes_per_sec": hbm_bw,
        },
        "padding_efficiency": {
            "m": round(m_pad_eff, 4),
            "n": round(n_pad_eff, 4),
            "k": round(k_pad_eff, 4),
            "total": round(total_pad_eff, 4),
        },
        "ideal_roofline": {
            "compute_time_us": round(t_compute_us, 3),
            "memory_time_us": round(t_mem_us, 3),
            "roofline_time_us": round(t_roofline_us, 3),
            "roofline_tflops": round(roofline_tflops, 2),
        },
    }
