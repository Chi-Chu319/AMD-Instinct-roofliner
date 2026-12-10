"""Attention forward-pass roofline, causal FLOPs, GQA/MLA AI, and regime classification."""

from __future__ import annotations

from typing import Any, Dict

from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from specs.loader import resolve_attention_dtypes
from utils import cdiv


def resolve_gqa_pack_heads(problem: AttentionProblemSpec, config: AttentionKernelConfig) -> int:
    """Return number of Q-heads packed into one block_m tile (1 = no packing)."""
    if problem.gqa_ratio <= 1 or config.gqa_pack == "off":
        return 1
    if config.gqa_pack == "auto" and problem.seqlen_q >= config.block_m:
        return 1
    target = max(1, config.block_m // max(1, problem.seqlen_q))
    best = 1
    for h in range(1, min(problem.gqa_ratio, target) + 1):
        if problem.gqa_ratio % h == 0:
            best = h
    return best


def analyze_attention_roofline(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute Attention problem/tile arithmetic intensity, causal FLOPs, and regime."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    q_b, k_b, v_b = dt["q_bytes"], dt["k_bytes"], dt["v_bytes"]
    out_b, acc_b = dt["out_bytes"], dt["acc_bytes"]

    peak_tflops = float(dt["mfma_spec"]["tflops"])
    achievable_tflops = peak_tflops * float(hw_spec.get("compute", {}).get("achievable_mfma_ratio", 0.85))
    hbm_bw = float(hw_spec["mem"]["bandwidth_bytes_per_sec"])
    achievable_hbm_bw = hbm_bw * float(hw_spec["mem"].get("achievable_bw_ratio", 0.80))
    l3_bw = float(hw_spec["cache"]["l3_bandwidth_bytes_per_sec"])
    l2_bw = float(hw_spec["cache"]["l2_bandwidth_bytes_per_sec"])

    ridge_hbm_peak = (peak_tflops * 1e12) / hbm_bw
    ridge_hbm_achievable = (achievable_tflops * 1e12) / achievable_hbm_bw
    ridge_l3 = (peak_tflops * 1e12) / l3_bw
    ridge_l2 = (peak_tflops * 1e12) / l2_bw

    causal_frac = problem.causal_active_fraction
    qk_flops = 2.0 * problem.batch * problem.num_q_heads * problem.seqlen_q * problem.seqlen_kv * problem.head_dim * causal_frac
    total_flops = 2.0 * qk_flops

    q_total = problem.batch * problem.num_q_heads * problem.seqlen_q * problem.head_dim * q_b
    k_total = problem.batch * problem.num_kv_heads * problem.seqlen_kv * problem.head_dim * k_b
    v_total = problem.batch * problem.num_kv_heads * problem.seqlen_kv * problem.head_dim * v_b
    o_total = problem.batch * problem.num_q_heads * problem.seqlen_q * problem.head_dim * out_b
    ideal_total_bytes = q_total + k_total + v_total + o_total

    split_kv_extra_bytes = (
        problem.batch * problem.num_q_heads * problem.seqlen_q
        * (config.split_kv * (problem.head_dim * acc_b + 4.0) + problem.head_dim * out_b)
        if config.split_kv > 1
        else 0.0
    )

    ai_problem = total_flops / ideal_total_bytes if ideal_total_bytes > 0 else 0.0
    kv_step_bytes = config.block_n * problem.head_dim * (k_b + v_b)
    ai_tile = (4.0 * config.block_m * config.block_n * problem.head_dim) / kv_step_bytes if kv_step_bytes > 0 else 0.0

    pack_h = resolve_gqa_pack_heads(problem, config)
    eff_q = problem.seqlen_q * pack_h
    m_pad_eff = eff_q / (cdiv(eff_q, config.block_m) * config.block_m)
    kv_split = cdiv(problem.seqlen_kv, config.split_kv)
    n_pad_eff = problem.seqlen_kv / (cdiv(kv_split, config.block_n) * config.block_n * config.split_kv)

    t_comp_us = (total_flops / (achievable_tflops * 1e12)) * 1e6
    t_mem_us = (ideal_total_bytes / achievable_hbm_bw) * 1e6
    t_roof_us = max(t_comp_us, t_mem_us)
    roof_tflops = (total_flops / (t_roof_us * 1e-6)) / 1e12 if t_roof_us > 0 else 0.0

    if ai_problem < 0.85 * ridge_hbm_achievable:
        regime = "memory_bound"
    elif ai_problem > 1.15 * ridge_hbm_achievable:
        regime = "compute_bound"
    else:
        regime = "balanced"

    return {
        "problem_regime": regime,
        "gqa_ratio": problem.gqa_ratio,
        "gqa_packed_heads": pack_h,
        "is_cross_attention": problem.is_cross_attention,
        "causal": problem.causal,
        "causal_active_fraction": round(causal_frac, 4),
        "q_dtype": dt["q_dtype"],
        "k_dtype": dt["k_dtype"],
        "v_dtype": dt["v_dtype"],
        "mfma_dtype": dt["mfma_dtype"],
        "out_dtype": dt["out_dtype"],
        "is_mixed_precision": dt["is_mixed_precision"],
        "v_shared_no_reload": dt["v_dtype"] == "none",
        "total_flops": total_flops,
        "qk_flops": qk_flops,
        "pv_flops": qk_flops,
        "bytes": {
            "q_bytes": q_total,
            "k_bytes": k_total,
            "v_bytes": v_total,
            "o_bytes": o_total,
            "ideal_total_bytes": ideal_total_bytes,
            "split_kv_extra_bytes": split_kv_extra_bytes,
        },
        "arithmetic_intensity": {
            "problem_flops_per_byte": round(ai_problem, 2),
            "tile_flops_per_byte": round(ai_tile, 2),
        },
        "ridge_points": {
            "hbm_peak": round(ridge_hbm_peak, 2),
            "hbm_achievable": round(ridge_hbm_achievable, 2),
            "l3_mall": round(ridge_l3, 2),
            "l2": round(ridge_l2, 2),
        },
        "hardware_ceilings": {
            "peak_tflops": peak_tflops,
            "achievable_tflops": round(achievable_tflops, 2),
            "hbm_peak_bw_bytes_per_sec": hbm_bw,
            "hbm_achievable_bw_bytes_per_sec": achievable_hbm_bw,
        },
        "padding_efficiency": {
            "m": round(m_pad_eff, 4),
            "n": round(n_pad_eff, 4),
            "total": round(m_pad_eff * n_pad_eff, 4),
        },
        "ideal_roofline": {
            "compute_time_us": round(t_comp_us, 3),
            "memory_time_us": round(t_mem_us, 3),
            "roofline_time_us": round(t_roof_us, 3),
            "roofline_tflops": round(roof_tflops, 2),
        },
    }
