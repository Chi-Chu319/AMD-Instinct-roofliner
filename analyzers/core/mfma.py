"""Shared CDNA3/CDNA4 MFMA instruction selection primitive."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from utils import align_up, cdiv


def select_mfma_shape(
    dtype_spec: Dict[str, Any],
    wave_m: float,
    wave_n: float,
    wave_k: float,
    preferred_m: Optional[int] = None,
) -> Tuple[Dict[str, int], bool]:
    """Select the highest-throughput MFMA shape cleanly dividing (wave_m, wave_n, wave_k)."""
    candidates: List[Dict[str, int]] = dtype_spec["mfma"]
    if preferred_m is not None:
        filtered = [c for c in candidates if c["m"] == preferred_m]
        if not filtered:
            return dict(candidates[0]), False
        candidates = filtered

    valid = [
        c
        for c in candidates
        if wave_m >= c["m"]
        and wave_n >= c["n"]
        and wave_k >= c["k"]
        and int(wave_m) == wave_m
        and int(wave_m) % c["m"] == 0
        and int(wave_n) == wave_n
        and int(wave_n) % c["n"] == 0
        and int(wave_k) == wave_k
        and int(wave_k) % c["k"] == 0
    ]
    if valid:
        valid.sort(
            key=lambda c: ((2 * c["m"] * c["n"] * c["k"]) / c["cycles"], c["k"], -c["m"]),
            reverse=True,
        )
        return dict(valid[0]), True

    fallback = min(candidates, key=lambda c: (c["m"] * c["n"], c["k"]))
    return dict(fallback), False


def fragment_plan(
    hw_spec: Dict[str, Any], *, waves_wg: int, wgs_cu: int, agprs: int,
    single_vgprs: int, operands: Dict[str, Tuple[float, float, int]],
    override: Optional[int], active_wgs: Optional[int] = None,
) -> Dict[str, Any]:
    """Choose LDS fragment buffers independently of global prefetch depth.

    Each product supplies (K steps, MFMA cycles per step per wave, LDS fragment
    VGPRs). Bypassed operands are already in the global prefetch queue. Use a
    single policy for the eligible fragments of both attention products.
    """
    reg = hw_spec["registers"]
    gran = reg.get("allocation_granularity", 4)
    waves = cdiv(waves_wg * wgs_cu, hw_spec["simds_per_cu"])
    active_batches = cdiv(waves_wg * (active_wgs or wgs_cu), hw_spec["simds_per_cu"])
    budget = reg["vgpr_per_simd"] // waves
    acc = agprs if reg.get("unified_vgpr_agpr_pool", True) else 0
    eligible = {name: cost for name, (steps, _, cost) in operands.items() if steps > 1 and cost}
    # Retain the existing quarter-step LDS exposure heuristic, but only when
    # another fragment exists and the operand is really read from LDS.
    exposed = any(hw_spec["lds"]["latency_cycles"] > 0.25 * active_batches * operands[name][1] for name in eligible)
    single = align_up(single_vgprs, gran)
    double = align_up(single_vgprs + sum(eligible.values()), gran)
    fits = bool(eligible) and (
        double <= min(reg["max_vgpr_per_wave"], budget - acc)
        and agprs <= min(reg["max_agpr_per_wave"], budget)
        and waves <= reg["max_waves_per_simd"]
    )
    recommended = 2 if fits and exposed else 1
    selected = recommended if override is None else (2 if override >= 2 and eligible else 1)
    return {
        "mode": "auto" if override is None else "manual",
        "mfma_k_steps": {name: int(steps) for name, (steps, _, _) in operands.items()},
        "buffers_per_product": {name: selected if name in eligible else 1 for name in operands},
        "single_buffer_vgprs": single,
        "double_buffer_vgprs": double,
        "double_buffer_feasible": fits,
        "recommended_buffers": recommended,
        "selected_buffers": selected,
        "lds_latency_exposed": exposed and selected == 1,
    }
