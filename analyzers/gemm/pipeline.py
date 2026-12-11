"""4-pipe (MFMA / VMEM / LDS / VALU) cycle model, pipeline hiding, and latency analysis."""

from __future__ import annotations

from typing import Any, Dict, List

from analyzers.core.lds_model import compute_vmem_issue_cycles
from analyzers.core.memory_model import compute_littles_law_hiding
from analyzers.core.pipe_ranker import rank_four_pipes
from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes


def analyze_pipeline(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
    lds_report: Dict[str, Any],
    cache_report: Dict[str, Any],
    reg_report: Dict[str, Any],
    wg_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute per-CU cycles for MFMA, VMEM, LDS, and VALU pipes and overlap balance."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    num_cus = int(hw_spec["num_cus"])
    simds_per_cu = int(hw_spec["simds_per_cu"])
    clock_ghz = float(hw_spec["clock_ghz"])

    wgs_cu = config.wgs_per_cu
    waves_wg = config.waves_per_wg
    mfma = reg_report["mfma_shape"]
    wave_m = config.block_m / config.waves_m
    wave_n = config.block_n / config.waves_n
    wave_k = config.block_k / config.waves_k

    # 1. MFMA cycles per CU per K-tile
    mfmas_wave = (wave_m / mfma["m"]) * (wave_n / mfma["n"]) * (wave_k / mfma["k"])
    mfma_cyc = (wgs_cu * waves_wg * mfmas_wave * mfma["cycles"]) / simds_per_cu

    # 2. VMEM cycles per CU per K-tile: max(bandwidth time, VMEM instruction-issue time)
    # CDNA3 (gfx942) direct_to_lds is 4 B/lane (256 B/inst) vs CDNA4 (gfx950) 16 B/lane (1024 B/inst)!
    eff_bw = float(cache_report["memory_hierarchy"]["effective_bw_bytes_per_sec"])
    cu_b_per_cyc = (eff_bw / num_cus) / (clock_ghz * 1e9)
    total_m_tiles = int(wg_report["grid"]["total_m_tiles"])
    num_pid_n = int(wg_report["grid"]["num_pid_n"])
    eff_bm = problem.total_routed_tokens / max(1, total_m_tiles)
    eff_bn = problem.N / max(1, num_pid_n)
    a_vmem_wg = eff_bm * config.block_k * a_bytes
    b_vmem_wg = eff_bn * config.block_k * b_bytes
    cu_vmem_bytes = wgs_cu * (a_vmem_wg + b_vmem_wg)
    vmem_bw_cyc = cu_vmem_bytes / cu_b_per_cyc if cu_b_per_cyc > 0 else 0.0

    d2lds_active = bool(reg_report["uses_direct_to_lds"])
    a_lds = bool(lds_report["bypass"]["a_uses_lds"])
    b_lds = bool(lds_report["bypass"]["b_uses_lds"])
    d2lds_bytes_wg = (a_vmem_wg if (d2lds_active and a_lds) else 0.0) + (
        b_vmem_wg if (d2lds_active and b_lds) else 0.0
    )
    vgpr_bytes_wg = (a_vmem_wg + b_vmem_wg) - d2lds_bytes_wg
    vmem_issue_cyc, d2lds_b_per_lane = compute_vmem_issue_cycles(
        d2lds_bytes_wg, vgpr_bytes_wg, wgs_cu, hw_spec
    )
    vmem_cyc = max(vmem_bw_cyc, vmem_issue_cyc)

    # 3. LDS cycles per CU per K-tile (plus amortized waves_k epilogue reduction when waves_k > 1)
    lds_cyc = float(lds_report["traffic_per_k_tile"]["total_cycles_per_cu"])
    k_iters_for_epi = max(1, int(wg_report["k_loop"]["num_k_iters"]))
    if config.waves_k > 1:
        epi_bytes = config.block_m * config.block_n * dt["acc_bytes"] * config.waves_k * wgs_cu
        lds_bw = float(hw_spec["lds"]["bytes_per_cycle_per_cu"])
        lds_cyc += (2.0 * epi_bytes / lds_bw) / k_iters_for_epi

    # 4. Hot-loop VALU cycles per CU per K-tile (tile-responsive per-element ops across mk, nk, mn)
    valu_spec = hw_spec.get("valu", {})
    valu_ops_per_cyc_cu = float(valu_spec.get("ops_per_cycle_per_cu", 64.0))
    base_valu_wave = float(valu_spec.get("default_overhead_cycles_per_k_tile", 32.0))
    base_valu_cyc = (wgs_cu * waves_wg * base_valu_wave) / simds_per_cu

    has_user_valu = (problem.valu_ops_mk > 0.0) or (problem.valu_ops_nk > 0.0) or (problem.valu_ops_mn > 0.0)
    if has_user_valu:
        # Post-LDS dequant (packed storage < mfma) runs per consumer wave; pre-LDS quant / bypassed LDS runs 1x
        a_rep = config.waves_n if (a_lds and a_bytes < dt["mfma_bytes"]) else 1
        b_rep = config.waves_m if (b_lds and b_bytes < dt["mfma_bytes"]) else 1
        mn_rep = config.waves_k

        # Masked pre-LDS quant / direct loads only process valid unmasked rows/cols (eff_bm / eff_bn);
        # post-LDS per-wave MFMA fragment dequant operates on full padded wave fragments.
        m_for_mk = eff_bm if a_rep == 1 else config.block_m
        n_for_nk = eff_bn if b_rep == 1 else config.block_n

        ops_mk = a_rep * m_for_mk * config.block_k * problem.valu_ops_mk
        ops_nk = b_rep * n_for_nk * config.block_k * problem.valu_ops_nk
        ops_mn = mn_rep * config.block_m * config.block_n * problem.valu_ops_mn

        valu_cyc_mk = (wgs_cu * ops_mk) / valu_ops_per_cyc_cu
        valu_cyc_nk = (wgs_cu * ops_nk) / valu_ops_per_cyc_cu
        valu_cyc_mn = (wgs_cu * ops_mn) / valu_ops_per_cyc_cu
        valu_cyc = base_valu_cyc + valu_cyc_mk + valu_cyc_nk + valu_cyc_mn
        valu_src = "per_element_ops"
    else:
        quant_extra = (
            24.0
            if (
                not dt.get("native_mixed_mfma", False)
                and (
                    dt["is_mixed_precision"]
                    or dt["a_dtype"] in ("fp4", "mxfp4", "fp6", "mxfp6", "int4")
                    or dt["b_dtype"] in ("fp4", "mxfp4", "fp6", "mxfp6", "int4")
                )
            )
            else 0.0
        )
        valu_cyc_mk = valu_cyc_nk = valu_cyc_mn = 0.0
        valu_cyc = (wgs_cu * waves_wg * (base_valu_wave + quant_extra)) / simds_per_cu
        valu_src = "inferred"

    rank_info = rank_four_pipes(mfma_cyc, vmem_cyc, lds_cyc, valu_cyc)
    pipes = rank_info["pipes"]
    ranked_pipes = rank_info["ranked_pipes"]
    dom_pipe, dom_cyc = rank_info["dominant_pipe"], rank_info["dominant_cycles"]
    sec_pipe, sec_cyc = rank_info["secondary_pipe"], rank_info["secondary_cycles"]
    ratios_mfma = rank_info["ratios_to_mfma"]
    pipe_share = rank_info["pipe_share"]
    schedule_pattern = rank_info["recommended_schedule_pattern"]

    # Latency hiding checks via shared Little's Law primitive
    uses_lds = lds_report["bypass"]["resolved_mode"] != "none"
    vmem_lat = float(cache_report["memory_hierarchy"]["effective_vmem_latency_cycles"])
    lds_lat = float(hw_spec["lds"]["latency_cycles"]) if uses_lds else 0.0
    ll = compute_littles_law_hiding(
        dom_cyc=dom_cyc,
        wgs_per_cu=wgs_cu,
        num_stages=config.num_stages,
        vmem_lat_cyc=vmem_lat,
        tile_vmem_bytes_1wg=a_vmem_wg + b_vmem_wg,
        cu_bytes_per_cyc=cu_b_per_cyc,
    )
    in_flight_slots = ll["in_flight_slots_per_cu"]
    in_flight_bytes_cu = ll["in_flight_bytes_per_cu"]
    bdp_bytes_cu = ll["bdp_required_bytes_per_cu"]
    hidden_vmem_cyc = ll["hidden_vmem_cycles"]
    rec_stages = ll["recommended_num_stages"]
    vmem_hidden = ll["vmem_latency_hidden"]

    mfma_k_step = mfma_cyc / max(1.0, config.block_k / mfma["k"])
    rec_unroll = 2 if (uses_lds and lds_lat > 0.25 * mfma_k_step) else 1
    lds_hidden = (not uses_lds) or (config.k_unroll >= rec_unroll)

    pp_eligible = waves_wg >= 8
    pp_active = bool(config.ping_pong and pp_eligible)

    stall = 1.0
    if not vmem_hidden:
        stall += min(0.35, 0.5 * ll["unhidden_ratio"])
    if not lds_hidden:
        stall += 0.08
    # Barrier/issue contention is lower when LDS is bypassed (no WG s_barrier sync needed)
    base_contention = 0.03 if not uses_lds else 0.06
    contention = base_contention * (sec_cyc / max(1.0, dom_cyc))
    if pp_active:
        contention *= 0.35
    elif wgs_cu >= 2:
        contention *= 0.65
    stall += contention

    k_iters = int(wg_report["k_loop"]["num_k_iters"])
    prologue = (k_iters + 0.5 * max(0, config.num_stages - 1)) / max(1, k_iters)
    eff_cyc = dom_cyc * stall * prologue
    mfma_util = min(1.0, mfma_cyc / eff_cyc) if eff_cyc > 0 else 0.0

    warnings: List[str] = []
    if config.ping_pong and not pp_eligible:
        warnings.append(f"ping_pong requires >= 8 waves/WG (got {waves_wg}).")
    if not vmem_hidden:
        warnings.append(f"VMEM latency ({vmem_lat:.0f} cyc) exposed with {config.num_stages} stages (rec >= {rec_stages}).")
    if not lds_hidden:
        warnings.append("LDS read latency exposed: increase k_unroll to >= 2.")
    if dom_pipe != "mfma":
        warnings.append(f"Bottleneck pipe is '{dom_pipe}' ({dom_cyc:.0f} cyc) vs 'mfma' ({mfma_cyc:.0f} cyc).")

    return {
        "cycles_per_cu_per_k_tile": pipes,
        "vmem_breakdown": {
            "vmem_bw_cycles": round(vmem_bw_cyc, 2),
            "vmem_issue_cycles": round(vmem_issue_cyc, 2),
            "vmem_issue_bound": vmem_issue_cyc > vmem_bw_cyc,
            "direct_to_lds_bytes_per_lane": d2lds_b_per_lane,
        },
        "ranked_pipes": ranked_pipes,
        "valu_source": valu_src,
        "valu_breakdown": {
            "ops_per_cycle_per_cu": valu_ops_per_cyc_cu,
            "valu_ops_mk": problem.valu_ops_mk,
            "valu_ops_nk": problem.valu_ops_nk,
            "valu_ops_mn": problem.valu_ops_mn,
            "cycles_base": round(base_valu_cyc, 2),
            "cycles_mk": round(valu_cyc_mk, 2),
            "cycles_nk": round(valu_cyc_nk, 2),
            "cycles_mn": round(valu_cyc_mn, 2),
        },
        "ratios_to_mfma": ratios_mfma,
        "pipe_share": pipe_share,
        "dominant_pipe": dom_pipe,
        "secondary_pipe": sec_pipe,
        "recommended_schedule_pattern": schedule_pattern,
        "latency_hiding": {
            "effective_vmem_latency_cycles": round(vmem_lat, 1),
            "in_flight_slots_per_cu": in_flight_slots,
            "in_flight_bytes_per_cu": round(in_flight_bytes_cu, 1),
            "bdp_required_bytes_per_cu": round(bdp_bytes_cu, 1),
            "hidden_vmem_cycles": round(hidden_vmem_cyc, 1),
            "num_stages": config.num_stages,
            "recommended_num_stages": rec_stages,
            "vmem_latency_hidden": vmem_hidden,
            "k_unroll": config.k_unroll,
            "recommended_k_unroll": rec_unroll,
            "lds_latency_hidden": lds_hidden,
        },
        "scheduling": {
            "ping_pong_requested": config.ping_pong,
            "ping_pong_eligible": pp_eligible,
            "ping_pong_active": pp_active,
            "stall_factor": round(stall, 4),
            "prologue_factor": round(prologue, 4),
            "effective_cycles_per_cu_per_k_tile": round(eff_cyc, 2),
            "mfma_utilization": round(mfma_util, 4),
        },
        "warnings": warnings,
    }
