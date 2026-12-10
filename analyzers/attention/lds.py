"""Attention LDS capacity, selective KV bypass, optional static Q, and bank conflicts."""

from __future__ import annotations

from typing import Any, Dict, List

from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.lds_model import estimate_bank_conflict_factor
from specs.loader import resolve_attention_dtypes


def analyze_attention_lds(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute Attention LDS footprint (K + V + optional static Q + waves_n reduction) and DS cycles."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    q_b, k_b, v_b, acc_b = dt["q_bytes"], dt["k_bytes"], dt["v_bytes"], dt["acc_bytes"]

    lds = hw_spec["lds"]
    lds_size = int(lds["size_bytes"])
    read_banks = int(lds.get("read_banks", lds["banks"]))
    write_banks = int(lds.get("write_banks", lds["banks"]))
    bank_width = int(lds["bank_width_bytes"])
    read_bw_cyc = float(lds["bytes_per_cycle_per_cu"])
    write_bw_cyc = float(lds.get("write_bytes_per_cycle_per_cu", read_bw_cyc))
    max_wgs_hw = int(hw_spec["registers"]["max_wgs_per_cu"])

    k_lds, v_lds, resolved_mode = config.resolve_kv_lds(k_b, v_b)
    tile_k = config.block_n * problem.head_dim * k_b if k_lds else 0.0
    tile_v = config.block_n * problem.head_dim * v_b if v_lds else 0.0
    kv_stage_bytes = tile_k + tile_v

    # Static Q in LDS when q_in_vgpr is False (useful for large head_dim like MLA 576)
    static_q_lds = (config.block_m * problem.head_dim * q_b) if (not config.q_in_vgpr and q_b > 0) else 0.0
    main_lds = static_q_lds + kv_stage_bytes * config.num_stages

    # Epilogue reduction buffer in LDS when waves_n > 1 (in-WG KV split)
    epilogue_lds = (
        config.block_m * problem.head_dim * acc_b * config.waves_n
        if config.waves_n > 1
        else 0.0
    )
    wg_lds = max(main_lds, epilogue_lds)
    cu_lds = wg_lds * config.wgs_per_cu
    max_wgs_cu = int(lds_size // wg_lds) if wg_lds > 0 else max_wgs_hw
    lds_util = cu_lds / lds_size if lds_size > 0 else 0.0
    feasible = (wg_lds <= lds_size) and (max_wgs_cu >= config.wgs_per_cu)

    conflict = max(
        estimate_bank_conflict_factor(problem.head_dim, k_b, read_banks, bank_width, config.lds_swizzle) if k_lds else 1.0,
        estimate_bank_conflict_factor(problem.head_dim, v_b, read_banks, bank_width, config.lds_swizzle) if v_lds else 1.0,
        estimate_bank_conflict_factor(problem.head_dim, q_b, read_banks, bank_width, config.lds_swizzle) if static_q_lds > 0 else 1.0,
    )

    # Per KV step LDS traffic:
    # Write: K + V written once per KV step (static Q amortized in prologue)
    # Read: K read by waves_m * waves_d waves (shared across M, split across N);
    #       V read by waves_m waves (shared across M, split across D & N);
    #       Q (if in LDS) read by waves_n * waves_d waves.
    write_bytes = kv_stage_bytes
    read_k = tile_k * config.waves_m * config.waves_d
    read_v = tile_v * config.waves_m
    read_q = static_q_lds * config.waves_n * config.waves_d
    read_bytes = read_k + read_v + read_q
    total_bytes = write_bytes + read_bytes

    write_cyc_cu = ((write_bytes * config.wgs_per_cu) / write_bw_cyc) * conflict if write_bytes > 0 else 0.0
    read_cyc_cu = ((read_bytes * config.wgs_per_cu) / read_bw_cyc) * conflict if read_bytes > 0 else 0.0
    total_cyc_cu = write_cyc_cu + read_cyc_cu

    warnings: List[str] = []
    if wg_lds > lds_size:
        warnings.append(f"LDS overflow: WG needs {wg_lds:.0f} B > {lds_size} B (reduce num_stages, block_n, or set q_in_vgpr=True).")
    elif max_wgs_cu < config.wgs_per_cu:
        warnings.append(f"LDS-limited occupancy: max {max_wgs_cu} WG/CU < requested {config.wgs_per_cu}.")
    if conflict > 1.0:
        warnings.append(f"LDS bank conflict risk ({conflict:.2f}x): enable XOR swizzle.")

    return {
        "feasible": feasible,
        "bypass": {
            "requested_mode": config.lds_mode,
            "resolved_mode": resolved_mode,
            "k_uses_lds": k_lds,
            "v_uses_lds": v_lds,
            "q_in_lds": static_q_lds > 0.0,
        },
        "capacity": {
            "lds_size_bytes": lds_size,
            "tile_k_bytes": tile_k,
            "tile_v_bytes": tile_v,
            "kv_stage_bytes": kv_stage_bytes,
            "static_q_lds_bytes": static_q_lds,
            "num_stages": config.num_stages,
            "per_wg_lds_bytes": wg_lds,
            "total_cu_lds_bytes": cu_lds,
            "max_wgs_per_cu_by_lds": max_wgs_cu,
            "lds_utilization_ratio": round(lds_util, 4),
        },
        "banks": {
            "read_banks": read_banks,
            "write_banks": write_banks,
            "bank_conflict_factor": round(conflict, 2),
        },
        "traffic_per_kv_step": {
            "write_bytes_per_wg": write_bytes,
            "read_bytes_per_wg": read_bytes,
            "total_bytes_per_wg": total_bytes,
            "write_cycles_per_cu": round(write_cyc_cu, 2),
            "read_cycles_per_cu": round(read_cyc_cu, 2),
            "total_cycles_per_cu": round(total_cyc_cu, 2),
        },
        "warnings": warnings,
    }
