"""Attention VGPR / AGPR register pressure (O acc, S/P scores, Q, KV prefetch, softmax)."""

from __future__ import annotations

from typing import Any, Dict, List

from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.mfma import fragment_plan, select_mfma_shape
from specs.loader import resolve_attention_dtypes
from utils import align_up, cdiv


def analyze_attention_registers(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    hw_spec: Dict[str, Any],
    active_wgs: int | None = None,
) -> Dict[str, Any]:
    """Model CDNA3/CDNA4 Attention register file pressure and occupancy cap."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    q_b, k_b, v_b = dt["q_bytes"], dt["k_bytes"], dt["v_bytes"]
    mfma_b, acc_b = dt["mfma_bytes"], dt["acc_bytes"]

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
    wave_d = problem.head_dim / config.waves_d
    b_per_reg = wave_size * 4  # 256 B per VGPR/AGPR

    mfma_qk, ok_qk = select_mfma_shape(dt["mfma_spec"], wave_m, wave_n, problem.head_dim, config.mfma_m)
    mfma_pv, ok_pv = select_mfma_shape(dt["mfma_spec"], wave_m, wave_d, wave_n, config.mfma_m)
    mfma_ok = ok_qk and ok_pv

    # 1. O accumulator AGPRs (wave_m x wave_d FP32, live across entire KV loop)
    o_agprs = align_up(cdiv(wave_m * wave_d * acc_b, b_per_reg), gran)

    # 2. S/P score tile VGPRs (wave_m x wave_n FP32 for online softmax)
    s_vgprs = cdiv(wave_m * wave_n * acc_b, b_per_reg)

    # 3. Q tile VGPRs (pinned across KV loop if q_in_vgpr, else MFMA K-slice from LDS)
    q_reg_b = max(q_b, mfma_b) if q_b > 0 else mfma_b
    q_vgprs = (
        cdiv(wave_m * problem.head_dim * q_reg_b, b_per_reg)
        if config.q_in_vgpr
        else cdiv(wave_m * mfma_qk["k"] * q_reg_b, b_per_reg)
    )

    # 4. K & V operand/prefetch VGPRs (V == 0 when v_dtype == 'none')
    # Only double-buffer along reduction dim when multiple MFMA K-steps exist!
    k_lds, v_lds, _ = config.resolve_kv_lds(k_b, v_b)
    if k_b == 0.0:
        k_vgprs = 0
    elif k_lds:
        k_vgprs = cdiv(wave_n * mfma_qk["k"] * max(k_b, mfma_b), b_per_reg)
    else:
        k_vgprs = (
            cdiv(wave_n * problem.head_dim * k_b, b_per_reg) * max(0, config.num_stages - 1)
            + cdiv(wave_n * problem.head_dim * max(k_b, mfma_b), b_per_reg)
        )

    if v_b == 0.0:
        v_vgprs = 0
    elif v_lds:
        v_vgprs = cdiv(wave_d * mfma_pv["k"] * max(v_b, mfma_b), b_per_reg)
    else:
        v_vgprs = (
            cdiv(wave_n * wave_d * v_b, b_per_reg) * max(0, config.num_stages - 1)
            + cdiv(wave_n * wave_d * max(v_b, mfma_b), b_per_reg)
        )

    d2lds = bool(config.direct_to_lds and hw_spec["lds"].get("supports_direct_to_lds", False))
    if d2lds or (not k_lds and not v_lds):
        staging_vgprs = 0
    else:
        kv_stage = config.block_n * problem.head_dim * ((k_b if k_lds else 0.0) + (v_b if v_lds else 0.0))
        staging_vgprs = cdiv(kv_stage / config.waves_per_wg, b_per_reg)

    # 5. L (FP32 row normalizer / logsumexp): 1 FP32 per M-tile per lane in MFMA layout
    l_vgprs = cdiv(wave_m, mfma_qk["m"])
    q_lds = not config.q_in_vgpr and q_b > 0
    qk_regs = (q_vgprs if q_lds else 0) + (k_vgprs if k_lds else 0)
    qk_step = (wave_m / mfma_qk["m"]) * (wave_n / mfma_qk["n"]) * mfma_qk["cycles"]
    pv_step = (wave_m / mfma_pv["m"]) * (wave_d / mfma_pv["n"]) * mfma_pv["cycles"]
    plan = fragment_plan(
        hw_spec, waves_wg=config.waves_per_wg, wgs_cu=config.wgs_per_cu, agprs=o_agprs,
        single_vgprs=s_vgprs + q_vgprs + k_vgprs + v_vgprs + l_vgprs + staging_vgprs,
        operands={"qk": (problem.head_dim / mfma_qk["k"], qk_step, qk_regs),
                  "pv": (wave_n / mfma_pv["k"], pv_step, v_vgprs if v_lds else 0)},
        override=config.k_unroll, active_wgs=active_wgs,
    )
    if q_lds:
        q_vgprs *= plan["buffers_per_product"]["qk"]
    if k_lds:
        k_vgprs *= plan["buffers_per_product"]["qk"]
    if v_lds:
        v_vgprs *= plan["buffers_per_product"]["pv"]
    vgprs = align_up(s_vgprs + q_vgprs + k_vgprs + v_vgprs + l_vgprs + staging_vgprs, gran)
    total_regs = (vgprs + o_agprs) if unified_pool else max(vgprs, o_agprs)

    max_waves_simd = min(max_waves_simd_hw, vgpr_per_simd // total_regs) if total_regs > 0 else 0
    max_waves_cu = max_waves_simd * simds_per_cu
    max_wgs_cu = max_waves_cu // config.waves_per_wg

    vgpr_spill, agpr_spill = vgprs > max_vgpr, o_agprs > max_agpr
    pool_overflow = unified_pool and total_regs > vgpr_per_simd
    feasible = mfma_ok and not vgpr_spill and not agpr_spill and not pool_overflow and max_wgs_cu >= config.wgs_per_cu

    warnings: List[str] = []
    if not ok_qk:
        warnings.append(f"No supported MFMA (requested M={config.mfma_m}) divides QK tile ({wave_m}x{wave_n}x{problem.head_dim}).")
    if not ok_pv:
        warnings.append(f"No supported MFMA (requested M={config.mfma_m}) divides PV tile ({wave_m}x{wave_d}x{wave_n}).")
    if agpr_spill:
        warnings.append(f"O acc AGPR overflow: {o_agprs} > {max_agpr}/wave (try higher waves_m or waves_d).")
    if vgpr_spill:
        warnings.append(f"VGPR spill: {vgprs} > {max_vgpr}/wave (try q_in_vgpr=False or smaller block_n).")
    if pool_overflow:
        warnings.append(f"Unified reg pool overflow: {total_regs} > {vgpr_per_simd}/SIMD.")
    if not (vgpr_spill or agpr_spill or pool_overflow) and max_wgs_cu < config.wgs_per_cu:
        req_waves_simd = cdiv(config.wgs_per_cu * config.waves_per_wg, simds_per_cu)
        reg_budget = vgpr_per_simd // max(1, req_waves_simd)
        warnings.append(
            f"Reg-limited occupancy: {total_regs} regs/wave ({vgprs}V+{o_agprs}A) allows {max_waves_simd} wave/SIMD "
            f"(max {max_wgs_cu} WG/CU), but {config.wgs_per_cu} WG x {config.waves_per_wg} waves needs "
            f"{req_waves_simd} waves/SIMD (<= {reg_budget} regs/wave)."
        )

    return {
        "feasible": feasible,
        "mfma_qk": mfma_qk,
        "mfma_pv": mfma_pv,
        "mfma_divisible": mfma_ok,
        "fragment_buffering": plan,
        "uses_direct_to_lds": d2lds,
        "q_in_vgpr": config.q_in_vgpr,
        "per_wave": {
            "agprs_o_acc": o_agprs,
            "vgprs_s_scores": s_vgprs,
            "vgprs_q": q_vgprs,
            "vgprs_k": k_vgprs,
            "vgprs_v": v_vgprs,
            "vgprs_l": l_vgprs,
            "vgprs_gmem_staging": staging_vgprs,
            "vgprs_total": vgprs,
            "total_regs_unified": total_regs,
        },
        "limits": {"max_vgpr_per_wave": max_vgpr, "max_agpr_per_wave": max_agpr, "vgpr_pool_per_simd": vgpr_per_simd},
        "spill_risk": {"vgpr_spill": vgpr_spill, "agpr_spill": agpr_spill, "pool_overflow": pool_overflow},
        "occupancy": {
            "max_waves_per_simd_by_regs": max_waves_simd,
            "max_waves_per_cu_by_regs": max_waves_cu,
            "max_wgs_per_cu_by_regs": max_wgs_cu,
        },
        "warnings": warnings,
    }
