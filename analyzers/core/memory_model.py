"""Shared set-based cache hit calculator, 4-bucket additive VMEM time, and Little's Law hiding."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from analyzers.core.dispatch_sim import simulate_gemm_dispatch
from analyzers.core.remappers import resolve_gemm_wc
from specs.loader import hbm_bandwidth
from utils import cdiv


def resolve_wc_params(
    traversal: str,
    group_size_m: int,
    chunk_size: int,
    num_pid_m: int,
) -> Tuple[int, int]:
    """Alias to `analyzers.core.remappers.resolve_gemm_wc` for backwards compatibility."""
    return resolve_gemm_wc(traversal, group_size_m, chunk_size, num_pid_m)


def simulate_wc_wave(
    num_pid_m: int,
    num_pid_n: int,
    window_m: int,
    chunk_size: int,
    num_xcds: int,
    slots_per_xcd: int,
    serpentine: bool = False,
) -> Dict[str, Any]:
    """Alias to 2-round `analyzers.core.dispatch_sim.simulate_gemm_dispatch`."""
    return simulate_gemm_dispatch(
        num_pid_m=num_pid_m,
        num_pid_n=num_pid_n,
        window_m=window_m,
        chunk_size=chunk_size,
        num_xcds=num_xcds,
        slots_per_xcd=slots_per_xcd,
        num_rounds=2,
        serpentine=serpentine,
    )


def compute_operand_cache_splits(
    dup_bytes: float,
    compulsory_bytes: float,
    spatial_l2: float,
    l2_carry: float,
    spatial_l3: float,
    l3_carry: float,
    l2_fit: float,
    l3_wave_fit: float,
    l2_bytes_per_xcd: float,
    l3_bytes: float,
    total_rounds: int = 1,
    l2_round_fit: float = 0.0,
    l3_round_fit: float = 0.0,
    total_reused_compulsory_bytes: float = 0.0,
    l2_ws_xcd: float = 0.0,
    extra_xcd_copy_bytes: float = 0.0,
) -> Tuple[float, float, float]:
    """Set-based L2 / L3 / HBM-spill split for one operand's duplicated bytes (zero magic constants).

    Separates the three physical residency timescales cleanly:
      1. Intra-round spatial reuse (`spatial_l2`, `spatial_l3`) at the same k-step,
         gated by K-window capacity (`l2_fit`, `l3_wave_fit`).
      2. Inter-round Round 0 -> Round 1 temporal carryover (`l2_carry`, `l3_carry`),
         gated by full-K round capacity (`l2_round_fit`, `l3_round_fit`) because a tile
         from k=0 only survives into Round 1 if Round 0's full K-loop fits in cache.
      3. Full-tensor temporal residency: requires all concurrently reused operands
         (`total_reused_compulsory_bytes`, e.g., A+B or K+V) to fit jointly in cache
         — or, in L2, the single hot operand plus the streaming K-window (`compulsory + l2_ws_xcd <= L2`).
    """
    if dup_bytes <= 0.0:
        return 0.0, 0.0, 0.0

    wg_vmem_bytes = compulsory_bytes + dup_bytes
    joint_comp = total_reused_compulsory_bytes if total_reused_compulsory_bytes > 0.0 else compulsory_bytes
    later_round_frac = (total_rounds - 1.0) / total_rounds if total_rounds > 1 else 0.0

    # `spatial_l2 = 1 - u_xcd / slots` is the hit fraction on TOTAL WG fetches (`compulsory + dup`),
    # capped at `dup_bytes` (the first fetch is always compulsory).
    l2_spatial_bytes = min(dup_bytes, wg_vmem_bytes * min(1.0, spatial_l2 * l2_fit))
    l2_carry_bytes = (dup_bytes - l2_spatial_bytes) * min(1.0, l2_carry * l2_round_fit * later_round_frac)
    if compulsory_bytes > 0.0 and (
        joint_comp <= l2_bytes_per_xcd or (compulsory_bytes + l2_ws_xcd) <= l2_bytes_per_xcd
    ):
        l2_hit_bytes = dup_bytes
    else:
        l2_hit_bytes = min(dup_bytes, l2_spatial_bytes + l2_carry_bytes)

    # A data set fitting in L2 does not remove the first miss in each private slice.
    l2_hit_bytes = min(l2_hit_bytes, max(0.0, dup_bytes - extra_xcd_copy_bytes))
    # `spatial_l3 = 1 - u_chip / sum_u_xcd` is the hit fraction on TOTAL L2 misses (`compulsory + rem_dup`),
    # capped at `rem_dup = dup_bytes - l2_hit_bytes`.
    rem_dup = dup_bytes - l2_hit_bytes
    l2_miss_total = compulsory_bytes + rem_dup
    l3_spatial_bytes = min(rem_dup, l2_miss_total * min(1.0, spatial_l3 * l3_wave_fit))
    l3_carry_bytes = (rem_dup - l3_spatial_bytes) * min(1.0, l3_carry * l3_round_fit * later_round_frac)
    if compulsory_bytes > 0.0 and joint_comp <= l3_bytes:
        l3_hit_bytes = rem_dup
    else:
        l3_hit_bytes = min(rem_dup, l3_spatial_bytes + l3_carry_bytes)

    hbm_spill_bytes = rem_dup - l3_hit_bytes
    return l2_hit_bytes, l3_hit_bytes, hbm_spill_bytes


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
    hbm_bw = hbm_bandwidth(hw_spec)
    hbm_miss_bw = hbm_bw * float(hw_spec["mem"].get("miss_bw_ratio", 1.0))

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
            "compulsory_hbm_time_us": t_comp_us,
            "hbm_spill_miss_time_us": t_spill_us,
            "l3_hit_time_us": t_l3_us,
            "l2_hit_time_us": t_l2_us,
            "total_vmem_time_us": total_us,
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
    loop_iterations: int | None = None,
) -> Dict[str, Any]:
    """Compute Little's Law in-flight VMEM hiding from occupancy x prefetch depth."""
    cyc_per_wg = dom_cyc / max(1, wgs_per_cu)
    useful_stages = min(num_stages, loop_iterations) if loop_iterations is not None else num_stages
    in_flight_slots = max(0, wgs_per_cu * useful_stages - 1)
    hidden_vmem_cyc = in_flight_slots * cyc_per_wg
    required = max(1, cdiv(vmem_lat_cyc + cyc_per_wg, max(1.0, wgs_per_cu * cyc_per_wg)))
    rec_stages = min(required, loop_iterations) if loop_iterations is not None else required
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
        "required_num_stages": required,
        "useful_num_stages": useful_stages,
        "loop_limited": required > rec_stages,
        "vmem_latency_hidden": vmem_hidden,
        "unhidden_ratio": unhidden_ratio,
    }
