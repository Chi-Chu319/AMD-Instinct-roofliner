"""LDS capacity, multi-stage buffering, bank conflicts, and bandwidth analysis."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from analysis.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes


def _estimate_bank_conflict_factor(
    block_k: int, in_bytes: float, banks: int, bank_width: int, lds_swizzle: bool
) -> float:
    """Estimate LDS bank conflict multiplier (1.0 = conflict-free)."""
    if lds_swizzle:
        return 1.0
    row_bytes = int(round(block_k * in_bytes))
    bank_span = banks * bank_width
    if row_bytes <= 0:
        return 1.0
    g = math.gcd(row_bytes, bank_span)
    if row_bytes % bank_span == 0:
        return 2.0
    if g >= bank_span // 2:
        return 1.5
    if g >= bank_span // 4:
        return 1.25
    return 1.0


def analyze_lds(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute selective-LDS footprint, occupancy cap, bank conflicts, and DS cycles."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    lds = hw_spec["lds"]
    lds_size = int(lds["size_bytes"])
    read_banks = int(lds.get("read_banks", lds["banks"]))
    write_banks = int(lds.get("write_banks", lds["banks"]))
    bank_width = int(lds["bank_width_bytes"])
    read_bw_cyc = float(lds["bytes_per_cycle_per_cu"])
    write_bw_cyc = float(lds.get("write_bytes_per_cycle_per_cu", read_bw_cyc))
    lds_latency = int(lds["latency_cycles"])
    supports_d2lds = bool(lds.get("supports_direct_to_lds", False))
    max_wgs_hw = int(hw_spec["registers"]["max_wgs_per_cu"])

    # Operands are stored in LDS in their compact storage dtype (quant/dequant happens in VGPRs)
    a_lds, b_lds, resolved_mode = config.resolve_lds_operands()
    tile_a = config.block_m * config.block_k * a_bytes if a_lds else 0.0
    tile_b = config.block_n * config.block_k * b_bytes if b_lds else 0.0
    stage_bytes = tile_a + tile_b

    if stage_bytes == 0.0:
        wg_lds = cu_lds = lds_util = 0.0
        max_stages, max_wgs_cu, feasible, conflict = 99, max_wgs_hw, True, 1.0
        write_bytes = read_a = read_b = read_bytes = total_bytes = read_amp = 0.0
        write_cyc_cu = read_cyc_cu = total_cyc_cu = 0.0
    else:
        wg_lds = stage_bytes * config.num_stages
        cu_lds = wg_lds * config.wgs_per_cu
        max_stages = int(lds_size // stage_bytes)
        max_wgs_cu = int(lds_size // wg_lds)
        lds_util = cu_lds / lds_size if lds_size > 0 else 0.0
        feasible = (wg_lds <= lds_size) and (max_wgs_cu >= config.wgs_per_cu)

        conflict = max(
            _estimate_bank_conflict_factor(config.block_k, a_bytes, read_banks, bank_width, config.lds_swizzle)
            if a_lds
            else 1.0,
            _estimate_bank_conflict_factor(config.block_k, b_bytes, read_banks, bank_width, config.lds_swizzle)
            if b_lds
            else 1.0,
        )
        write_bytes = stage_bytes
        read_a = tile_a * config.waves_n
        read_b = tile_b * config.waves_m
        read_bytes = read_a + read_b
        total_bytes = write_bytes + read_bytes
        read_amp = read_bytes / stage_bytes

        # CDNA4 ds_write_b64 uses 32 banks (128 B/cyc) while ds_read_b128 uses 64 banks (256 B/cyc)
        write_cyc_cu = ((write_bytes * config.wgs_per_cu) / write_bw_cyc) * conflict
        read_cyc_cu = ((read_bytes * config.wgs_per_cu) / read_bw_cyc) * conflict
        total_cyc_cu = write_cyc_cu + read_cyc_cu

    warnings: List[str] = []
    if wg_lds > lds_size:
        warnings.append(f"LDS overflow: WG needs {wg_lds:.0f} B > {lds_size} B (max {max_stages} stages).")
    elif max_wgs_cu < config.wgs_per_cu:
        warnings.append(f"LDS-limited occupancy: max {max_wgs_cu} WG/CU < requested {config.wgs_per_cu}.")
    if conflict > 1.0:
        warnings.append(f"LDS bank conflict risk ({conflict:.2f}x): enable XOR swizzle or padding.")
    if read_amp > 3.5:
        warnings.append(f"High LDS read amplification ({read_amp:.2f}x) from wave split {config.waves_m}x{config.waves_n}.")
    if a_lds and config.waves_n == 1:
        warnings.append("Operand A routed through LDS with waves_n=1 (0x reuse); lds_mode='auto' bypasses it.")
    if b_lds and config.waves_m == 1:
        warnings.append("Operand B routed through LDS with waves_m=1 (0x reuse); lds_mode='auto' bypasses it.")

    return {
        "feasible": feasible,
        "bypass": {
            "requested_mode": config.lds_mode,
            "resolved_mode": resolved_mode,
            "a_uses_lds": a_lds,
            "b_uses_lds": b_lds,
            "a_inter_wave_sharing": config.waves_n,
            "b_inter_wave_sharing": config.waves_m,
        },
        "capacity": {
            "lds_size_bytes": lds_size,
            "tile_a_bytes": tile_a,
            "tile_b_bytes": tile_b,
            "single_stage_bytes": stage_bytes,
            "num_stages": config.num_stages,
            "per_wg_lds_bytes": wg_lds,
            "total_cu_lds_bytes": cu_lds,
            "max_stages_single_wg": max_stages,
            "max_wgs_per_cu_by_lds": max_wgs_cu,
            "lds_utilization_ratio": round(lds_util, 4),
        },
        "banks": {
            "num_banks": read_banks,
            "read_banks": read_banks,
            "write_banks": write_banks,
            "bank_width_bytes": bank_width,
            "bytes_per_cycle_per_cu": read_bw_cyc,
            "write_bytes_per_cycle_per_cu": write_bw_cyc,
            "latency_cycles": lds_latency,
            "lds_swizzle": config.lds_swizzle,
            "bank_conflict_factor": round(conflict, 2),
            "supports_direct_to_lds": supports_d2lds,
        },
        "traffic_per_k_tile": {
            "write_bytes_per_wg": write_bytes,
            "read_bytes_a_per_wg": read_a,
            "read_bytes_b_per_wg": read_b,
            "read_bytes_total_per_wg": read_bytes,
            "total_bytes_per_wg": total_bytes,
            "read_amplification": round(read_amp, 2),
            "write_cycles_per_cu": round(write_cyc_cu, 2),
            "read_cycles_per_cu": round(read_cyc_cu, 2),
            "total_cycles_per_cu": round(total_cyc_cu, 2),
        },
        "warnings": warnings,
    }
