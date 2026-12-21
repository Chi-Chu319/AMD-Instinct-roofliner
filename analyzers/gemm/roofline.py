"""Roofline, arithmetic intensity, MoE padding, and regime classification."""

from __future__ import annotations

from typing import Any, Dict

from analyzers.core.roofline import roofline_bounds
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

    routed_tokens = problem.total_routed_tokens
    active_experts = problem.active_experts
    total_flops = 2.0 * routed_tokens * problem.N * problem.K

    a_total_bytes = problem.input_rows * problem.K * a_bytes
    b_total_bytes = active_experts * problem.N * problem.K * b_bytes
    c_total_bytes = problem.output_elements * out_bytes
    ideal_total_bytes = a_total_bytes + b_total_bytes + c_total_bytes

    splitk_extra_bytes = (
        2 * config.ksplit * acc_bytes * routed_tokens * problem.N
        if config.ksplit > 1
        else 0.0
    )

    ai_problem = total_flops / ideal_total_bytes
    ai_problem_splitk = total_flops / (ideal_total_bytes + splitk_extra_bytes)

    # The ideal roof is useful work. Tile AI describes issued work: a short
    # prefill tile consumes fewer A rows but still needs the full B tile.
    work = problem.m_tile_work(config.block_m)
    tile_flops = 2.0 * work.mean_issued * config.block_n * config.block_k
    tile_bytes = (work.mean_issued * a_bytes + config.block_n * b_bytes) * config.block_k
    ai_tile = tile_flops / tile_bytes

    m_pad_eff = routed_tokens / work.issued_rows
    n_pad_eff = problem.N / (cdiv(problem.N, config.block_n) * config.block_n)
    k_padded = cdiv(cdiv(problem.K, config.ksplit), config.block_k) * config.block_k * config.ksplit
    k_pad_eff = problem.K / k_padded
    total_pad_eff = m_pad_eff * n_pad_eff * k_pad_eff

    bounds = roofline_bounds(total_flops, ideal_total_bytes, dt["mfma_spec"]["tflops"], hw_spec)
    # Report the fastest memory tier that would still limit the tile.
    ridges = bounds["ridge_points"]
    if ai_tile < ridges["l2"]:
        tile_regime = "l2_bound_without_reuse"
    elif ai_tile < ridges["l3_mall"]:
        tile_regime = "l3_bound_without_reuse"
    elif ai_tile < ridges["hbm_achievable"]:
        tile_regime = "memory_bound_without_reuse"
    else:
        tile_regime = "compute_bound"

    est_wgs = work.tiles * cdiv(problem.N, config.block_n) * config.ksplit
    cu_underutilized = est_wgs < int(hw_spec["num_cus"])

    return {
        **bounds,
        "tile_regime": tile_regime,
        "cu_underutilized": cu_underutilized,
        "is_moe": problem.is_moe,
        "dtype": dt["mfma_dtype"],
        "a_dtype": dt["a_dtype"],
        "b_dtype": dt["b_dtype"],
        "mfma_dtype": dt["mfma_dtype"],
        "scaled_mfma": dt["mfma_spec"]["is_scaled"],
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
        "padding_efficiency": {
            "m": round(m_pad_eff, 4),
            "m_grid": round(routed_tokens / (work.tiles * config.block_m), 4),
            "n": round(n_pad_eff, 4),
            "k": round(k_pad_eff, 4),
            "total": round(total_pad_eff, 4),
        },
    }
