"""Shared 4-bucket additive VMEM time and Little's Law latency-hiding primitives."""

from __future__ import annotations

from typing import Any, Dict

from utils import cdiv


def compute_additive_vmem_time(
    compulsory_hbm_bytes: float,
    hbm_spill_bytes: float,
    l3_hit_bytes: float,
    l2_hit_bytes: float,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute 4-bucket additive VMEM transfer time, fractions, effective BW, and latency."""
    cache = hw_spec["cache"]
    l2_bw = float(cache["l2_bandwidth_bytes_per_sec"])
    l3_bw = float(cache["l3_bandwidth_bytes_per_sec"])
    hbm_peak = float(hw_spec["mem"]["bandwidth_bytes_per_sec"])
    hbm_bw = hbm_peak * float(hw_spec["mem"].get("achievable_bw_ratio", 0.80))
    hbm_miss_bw = hbm_peak * float(hw_spec["mem"].get("miss_bw_ratio", 0.625))

    l2_lat = float(cache["l2_latency_cycles"])
    l3_lat = float(cache["l3_latency_cycles"])
    hbm_lat = float(hw_spec["mem"]["latency_cycles"])

    total_bytes = compulsory_hbm_bytes + hbm_spill_bytes + l3_hit_bytes + l2_hit_bytes
    dup_bytes = hbm_spill_bytes + l3_hit_bytes + l2_hit_bytes
    dup_factor = total_bytes / compulsory_hbm_bytes if compulsory_hbm_bytes > 0 else 1.0

    t_comp_us = (compulsory_hbm_bytes / hbm_bw) * 1e6
    t_spill_us = (hbm_spill_bytes / hbm_miss_bw) * 1e6
    t_l3_us = (l3_hit_bytes / l3_bw) * 1e6
    t_l2_us = (l2_hit_bytes / l2_bw) * 1e6
    total_us = t_comp_us + t_spill_us + t_l3_us + t_l2_us

    eff_bw = (total_bytes / (total_us * 1e-6)) if total_us > 0 else hbm_bw
    frac_l2 = l2_hit_bytes / total_bytes if total_bytes > 0 else 0.0
    frac_l3 = l3_hit_bytes / total_bytes if total_bytes > 0 else 0.0
    frac_hbm = (compulsory_hbm_bytes + hbm_spill_bytes) / total_bytes if total_bytes > 0 else 1.0
    hbm_floor = compulsory_hbm_bytes / total_bytes if total_bytes > 0 else 1.0
    eff_lat = frac_l2 * l2_lat + frac_l3 * l3_lat + frac_hbm * hbm_lat

    return {
        "vmem_decomposition": {
            "total_wg_vmem_bytes": round(total_bytes, 1),
            "compulsory_hbm_bytes": round(compulsory_hbm_bytes, 1),
            "duplicated_bytes": round(dup_bytes, 1),
            "duplication_factor": round(dup_factor, 2),
            "l2_hit_bytes": round(l2_hit_bytes, 1),
            "l3_hit_bytes": round(l3_hit_bytes, 1),
            "hbm_spill_bytes": round(hbm_spill_bytes, 1),
            "compulsory_hbm_time_us": round(t_comp_us, 3),
            "hbm_spill_miss_time_us": round(t_spill_us, 3),
            "l3_hit_time_us": round(t_l3_us, 3),
            "l2_hit_time_us": round(t_l2_us, 3),
            "total_vmem_time_us": round(total_us, 3),
        },
        "memory_hierarchy": {
            "frac_l2": round(frac_l2, 4),
            "frac_l3": round(frac_l3, 4),
            "frac_hbm": round(frac_hbm, 4),
            "compulsory_hbm_floor_frac": round(hbm_floor, 4),
            "effective_bw_bytes_per_sec": round(eff_bw, 1),
            "effective_bw_tb_per_sec": round(eff_bw / 1e12, 2),
            "effective_vmem_latency_cycles": round(eff_lat, 1),
            "total_wg_vmem_bytes": total_bytes,
            "estimated_hbm_bytes": round(compulsory_hbm_bytes + hbm_spill_bytes, 1),
        },
    }


def compute_littles_law_hiding(
    dom_cyc: float,
    wgs_per_cu: int,
    num_stages: int,
    vmem_lat_cyc: float,
    tile_vmem_bytes_1wg: float,
    cu_bytes_per_cyc: float,
) -> Dict[str, Any]:
    """Compute Little's Law in-flight VMEM hiding from occupancy x prefetch depth."""
    cyc_per_wg = dom_cyc / max(1, wgs_per_cu)
    in_flight_slots = max(0, wgs_per_cu * num_stages - 1)
    hidden_vmem_cyc = in_flight_slots * cyc_per_wg
    min_stages_floor = 1 if wgs_per_cu >= 2 else 2
    rec_stages = max(min_stages_floor, cdiv(vmem_lat_cyc + cyc_per_wg, max(1.0, wgs_per_cu * cyc_per_wg)))
    vmem_hidden = hidden_vmem_cyc >= vmem_lat_cyc
    unhidden_ratio = (
        0.0 if vmem_hidden else max(0.0, (vmem_lat_cyc - hidden_vmem_cyc) / max(1.0, dom_cyc))
    )
    return {
        "in_flight_slots_per_cu": in_flight_slots,
        "in_flight_bytes_per_cu": round(in_flight_slots * tile_vmem_bytes_1wg, 1),
        "bdp_required_bytes_per_cu": round(cu_bytes_per_cyc * vmem_lat_cyc, 1),
        "hidden_vmem_cycles": round(hidden_vmem_cyc, 1),
        "recommended_num_stages": rec_stages,
        "vmem_latency_hidden": vmem_hidden,
        "unhidden_ratio": unhidden_ratio,
    }
