"""CDNA3/CDNA4 VGPR and AGPR register pressure & occupancy analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from analysis.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes
from utils import align_up, cdiv


def select_mfma_shape(
    dtype_spec: Dict[str, Any],
    wave_m: float,
    wave_n: float,
    wave_k: float,
    preferred_m: Optional[int] = None,
) -> Tuple[Dict[str, int], bool]:
    """Select the best hardware MFMA shape for (wave_m, wave_n, wave_k)."""
    candidates: List[Dict[str, int]] = dtype_spec["mfma"]
    if preferred_m is not None:
        filtered = [c for c in candidates if c["m"] == preferred_m]
        if filtered:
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


def analyze_registers(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Model CDNA3/CDNA4 AGPR accumulators, operand/staging VGPRs, and occupancy."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    dtype_spec = dt["mfma_spec"]
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    mfma_bytes = dt["mfma_bytes"]
    acc_bytes = dt["acc_bytes"]

    wave_size = int(hw_spec["wavefront_size"])
    simds_per_cu = int(hw_spec["simds_per_cu"])
    reg = hw_spec["registers"]
    vgpr_per_simd = int(reg["vgpr_per_simd"])
    max_vgpr = int(reg["max_vgpr_per_wave"])
    max_agpr = int(reg["max_agpr_per_wave"])
    unified_pool = bool(reg.get("unified_vgpr_agpr_pool", True))
    max_waves_simd_hw = int(reg["max_waves_per_simd"])
    gran = int(reg.get("allocation_granularity", 4))

    wave_m = config.block_m / config.waves_m
    wave_n = config.block_n / config.waves_n
    wave_k = config.block_k / config.waves_k
    mfma, mfma_ok = select_mfma_shape(dtype_spec, wave_m, wave_n, wave_k, config.mfma_m)
    bytes_per_reg = wave_size * 4  # 256 B per VGPR/AGPR across 64 lanes

    agprs = align_up(cdiv(wave_m * wave_n * acc_bytes, bytes_per_reg), gran)

    # Operand VGPRs:
    # - When an operand uses LDS, VGPRs hold MFMA K-slices (double-buffered if k_unroll >= 2)
    #   sized at max(input_bytes, mfma_bytes) for quant/dequant peak pressure.
    # - When an operand BYPASSES LDS (e.g., B in lds_mode='a_only' or 'none'), its multi-stage
    #   prefetch queue (`num_stages`) lives directly in VGPRs!
    a_lds, b_lds, _ = config.resolve_lds_operands()
    # Only double-buffer MFMA K-slices when wave_k contains > 1 MFMA K-step
    reg_bufs = 2 if (config.k_unroll >= 2 and wave_k > mfma["k"]) else 1
    a_reg_bytes = max(a_bytes, mfma_bytes)
    b_reg_bytes = max(b_bytes, mfma_bytes)

    if a_lds:
        a_vgprs = cdiv(wave_m * mfma["k"] * a_reg_bytes, bytes_per_reg) * reg_bufs
    else:
        a_vgprs = (
            cdiv(wave_m * wave_k * a_bytes, bytes_per_reg) * max(0, config.num_stages - 1)
            + cdiv(wave_m * wave_k * a_reg_bytes, bytes_per_reg)
        )

    if b_lds:
        b_vgprs = cdiv(wave_n * mfma["k"] * b_reg_bytes, bytes_per_reg) * reg_bufs
    else:
        b_vgprs = (
            cdiv(wave_n * wave_k * b_bytes, bytes_per_reg) * max(0, config.num_stages - 1)
            + cdiv(wave_n * wave_k * b_reg_bytes, bytes_per_reg)
        )

    # 3. Global->LDS staging VGPRs (uses compact storage dtypes when direct_to_lds is off)
    d2lds = bool(config.direct_to_lds and hw_spec["lds"].get("supports_direct_to_lds", False))
    if d2lds or (not a_lds and not b_lds):
        staging_vgprs = 0
    else:
        lds_stage_bytes = (
            (config.block_m * config.block_k * a_bytes if a_lds else 0.0)
            + (config.block_n * config.block_k * b_bytes if b_lds else 0.0)
        )
        staging_vgprs = cdiv(lds_stage_bytes / config.waves_per_wg, bytes_per_reg)

    vgprs = align_up(a_vgprs + b_vgprs + staging_vgprs, gran)

    total_regs = (vgprs + agprs) if unified_pool else max(vgprs, agprs)
    max_waves_simd = min(max_waves_simd_hw, vgpr_per_simd // total_regs) if total_regs > 0 else 0
    max_waves_cu = max_waves_simd * simds_per_cu
    max_wgs_cu = max_waves_cu // config.waves_per_wg

    vgpr_spill = vgprs > max_vgpr
    agpr_spill = agprs > max_agpr
    pool_overflow = unified_pool and total_regs > vgpr_per_simd
    feasible = mfma_ok and not vgpr_spill and not agpr_spill and not pool_overflow and max_wgs_cu >= config.wgs_per_cu

    warnings: List[str] = []
    if not mfma_ok:
        warnings.append(
            f"Wave tile ({wave_m}x{wave_n}x{wave_k}) not divisible by "
            f"MFMA {mfma['m']}x{mfma['n']}x{mfma['k']}."
        )
    if agpr_spill:
        warnings.append(f"AGPR overflow: {agprs} > {max_agpr}/wave.")
    if vgpr_spill:
        warnings.append(f"VGPR spill risk: {vgprs} > {max_vgpr}/wave.")
    if pool_overflow:
        warnings.append(f"Unified reg pool overflow: {total_regs} > {vgpr_per_simd}/SIMD.")
    if not (vgpr_spill or agpr_spill or pool_overflow) and max_wgs_cu < config.wgs_per_cu:
        req_waves_simd = cdiv(config.wgs_per_cu * config.waves_per_wg, simds_per_cu)
        reg_budget = vgpr_per_simd // max(1, req_waves_simd)
        warnings.append(
            f"Reg-limited occupancy: {total_regs} regs/wave ({vgprs}V+{agprs}A) allows {max_waves_simd} wave/SIMD "
            f"(max {max_wgs_cu} WG/CU), but {config.wgs_per_cu} WG x {config.waves_per_wg} waves needs "
            f"{req_waves_simd} waves/SIMD (<= {reg_budget} regs/wave)."
        )

    reg_util = min(1.0, (total_regs * (config.waves_per_wg * config.wgs_per_cu / simds_per_cu)) / vgpr_per_simd)
    return {
        "feasible": feasible,
        "mfma_shape": mfma,
        "mfma_divisible": mfma_ok,
        "uses_direct_to_lds": d2lds,
        "prefetch_in_vgpr": {"a": not a_lds, "b": not b_lds, "num_stages": config.num_stages},
        "per_wave": {
            "agprs_acc": agprs,
            "vgprs_a_operand": a_vgprs,
            "vgprs_b_operand": b_vgprs,
            "vgprs_gmem_staging": staging_vgprs,
            "vgprs_total": vgprs,
            "total_regs_unified": total_regs,
        },
        "limits": {
            "max_vgpr_per_wave": max_vgpr,
            "max_agpr_per_wave": max_agpr,
            "vgpr_pool_per_simd": vgpr_per_simd,
            "unified_pool": unified_pool,
        },
        "spill_risk": {"vgpr_spill": vgpr_spill, "agpr_spill": agpr_spill, "pool_overflow": pool_overflow},
        "occupancy": {
            "max_waves_per_simd_by_regs": max_waves_simd,
            "max_waves_per_cu_by_regs": max_waves_cu,
            "max_wgs_per_cu_by_regs": max_wgs_cu,
            "register_utilization_ratio": round(reg_util, 4),
        },
        "dominant_consumer": "agpr_accumulators" if agprs >= vgprs else "vgpr_operands_and_staging",
        "warnings": warnings,
    }
