"""Shared problem bounds and timing for a tiled kernel and optional reduction."""

from __future__ import annotations

from typing import Any, Dict

from specs.loader import hbm_bandwidth


def roofline_bounds(flops: float, compulsory_bytes: float, peak: float, hw_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the ideal roof at nameplate rates even when predicting with measured HBM BW."""
    hbm = hw_spec["mem"]["bandwidth_bytes_per_sec"]
    cache = hw_spec["cache"]
    sustained = hbm_bandwidth(hw_spec)
    ridge = peak * 1e12 / sustained
    ai = flops / compulsory_bytes
    regime = "balanced"
    if ai < 0.85 * ridge:
        regime = "memory_bound"
    elif ai > 1.15 * ridge:
        regime = "compute_bound"
    compute_us = flops / (peak * 1e6)
    memory_us = compulsory_bytes * 1e6 / hbm
    return {
        "problem_regime": regime,
        "ridge_points": {
            "hbm_peak": round(peak * 1e12 / hbm, 2),
            "hbm_achievable": round(ridge, 2),
            "l3_mall": round(peak * 1e12 / cache["l3_bandwidth_bytes_per_sec"], 2),
            "l2": round(peak * 1e12 / cache["l2_bandwidth_bytes_per_sec"], 2),
        },
        "hardware_ceilings": {
            "peak_tflops": peak,
            "achievable_tflops": peak,
            "hbm_peak_bw_bytes_per_sec": hbm,
            "hbm_achievable_bw_bytes_per_sec": sustained,
        },
        "ideal_roofline": {
            "compute_time_us": compute_us,
            "memory_time_us": memory_us,
            "roofline_time_us": max(compute_us, memory_us),
            "roofline_tflops": flops / (max(compute_us, memory_us) * 1e6),
        },
    }


def split_reduction(partials: float, output: float, hw_spec: Dict[str, Any]) -> Dict[str, float]:
    """Reduction reads every partial once and writes the final output once."""
    reduction = partials + output if partials else 0.0
    launch = hw_spec.get("reduction_launch_us", 3.0) if partials else 0.0
    return {
        "reduction_bytes": reduction,
        "estimated_overhead_us": (partials + reduction) * 1e6 / hbm_bandwidth(hw_spec) + launch,
    }


def estimate_performance(
    roofline: Dict[str, Any], cache: Dict[str, Any], pipeline: Dict[str, Any],
    iterations: float, clock_ghz: float, output_bytes: float, split_us: float,
) -> Dict[str, float]:
    """Enforce nameplate compute and modeled memory floors before computing efficiency."""
    ceilings = roofline["hardware_ceilings"]
    ideal = roofline["ideal_roofline"]
    flops = roofline["total_flops"]
    # A split reduction already includes the final output write.
    transfer_us = cache["vmem_decomposition"]["total_vmem_time_us"]
    if not split_us:
        transfer_us += output_bytes * 1e6 / ceilings["hbm_achievable_bw_bytes_per_sec"]
    schedule = pipeline["scheduling"]
    scale = iterations / (clock_ghz * 1e3)
    kernel_us = scale * schedule["scheduled_cycles_per_iteration"]
    structural_us = scale * schedule["structural_cycles_per_iteration"]
    floor_us = max(transfer_us, ideal["compute_time_us"])
    # Phase A uses raw pipe demand, not penalties for the minimum-buffer probe.
    structural_us = max(max(structural_us, floor_us) + split_us, ideal["roofline_time_us"])
    time_us = max(max(kernel_us, floor_us) + split_us, ideal["roofline_time_us"])
    # Keep JSON metrics unrounded: rounding tiny positive rates to zero also breaks ranking.
    return {
        "pipeline_time_us": kernel_us,
        "structural_time_us": structural_us,
        "structural_tflops": flops / (structural_us * 1e6),
        "transfer_time_us": transfer_us,
        "estimated_time_us": time_us,
        "estimated_tflops": flops / (time_us * 1e6),
        "ideal_roofline_tflops": ideal["roofline_tflops"],
        "roofline_efficiency": ideal["roofline_time_us"] / time_us,
        "peak_compute_efficiency": ideal["compute_time_us"] / time_us,
    }