"""4-pipe (MFMA / VMEM / LDS / VALU) cycle model, pipeline hiding, and latency analysis."""

from __future__ import annotations

from typing import Any, Dict

from analyzers.core.lds_model import compute_vmem_issue_cycles, reduction_cycles
from analyzers.core.pipe_ranker import rank_four_pipes, schedule_pipes
from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes
from utils import cdiv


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

    mapping = wg_report["cu_mapping"]
    wgs_cu = mapping["active_wgs_per_cu"]
    waves_wg = config.waves_per_wg
    mfma = reg_report["mfma_shape"]
    wave_n = config.block_n / config.waves_n
    wave_k = config.block_k / config.waves_k

    # 1. Average executed M fragments over the live tiles. The wave grid
    # and register allocation still describe the maximum tile.
    work = problem.m_tile_work(config.block_m)
    wave_m = work.mean_issued / config.waves_m
    mfmas_wave = (wave_m / mfma["m"]) * (wave_n / mfma["n"]) * (wave_k / mfma["k"])
    mfma_cyc = cdiv(wgs_cu * waves_wg, simds_per_cu) * mfmas_wave * mfma["cycles"]

    # 2. VMEM cycles per CU per K-tile: max(bandwidth time, VMEM instruction-issue time)
    # CDNA3 (gfx942) direct_to_lds is 4 B/lane (256 B/inst) vs CDNA4 (gfx950) 16 B/lane (1024 B/inst)!
    eff_bw = float(cache_report["memory_hierarchy"]["effective_bw_bytes_per_sec"])
    cu_b_per_cyc = (eff_bw / num_cus) / (clock_ghz * 1e9)
    num_pid_n = int(wg_report["grid"]["num_pid_n"])
    eff_bm = work.mean_loaded
    eff_bn = problem.N / max(1, num_pid_n)
    k_iters = int(wg_report["k_loop"]["num_k_iters"])
    # N and K tails still use masked loads.
    eff_bk = problem.K / (config.ksplit * k_iters)
    loads = cache_report["wave_loads"]
    a_vmem_wg = eff_bm * eff_bk * a_bytes * loads["a"]
    b_vmem_wg = eff_bn * eff_bk * b_bytes * loads["b"]
    cu_vmem_bytes = wgs_cu * (a_vmem_wg + b_vmem_wg)
    vmem_bw_cyc = cu_vmem_bytes / cu_b_per_cyc if cu_b_per_cyc > 0 else 0.0

    d2lds_active = bool(reg_report["uses_direct_to_lds"])
    a_lds = bool(lds_report["bypass"]["a_uses_lds"])
    b_lds = bool(lds_report["bypass"]["b_uses_lds"])
    # Round VMEM instructions per body before averaging, not on a fractional row count.
    heights = work.histogram if problem.is_sorted_moe else ((eff_bm, work.tiles),)
    vmem_issue_cyc = 0.0
    for height, count in heights:
        a_request = height * eff_bk * a_bytes * loads["a"]
        direct = (a_request if d2lds_active and a_lds else 0.0) + (
            b_vmem_wg if d2lds_active and b_lds else 0.0
        )
        cycles, d2lds_b_per_lane = compute_vmem_issue_cycles(
            direct, a_request + b_vmem_wg - direct, wgs_cu, hw_spec
        )
        vmem_issue_cyc += cycles * count / work.tiles
    vmem_cyc = max(vmem_bw_cyc, vmem_issue_cyc)

    # 3. LDS cycles per CU per K-tile (plus amortized waves_k epilogue reduction when waves_k > 1)
    lds_cyc = lds_report["traffic_per_k_tile"]["total_cycles_per_cu"] * wgs_cu / config.wgs_per_cu
    if config.waves_k > 1:
        epi_bytes = work.mean_issued * config.block_n * dt["acc_bytes"] * config.waves_k * wgs_cu
        lds_cyc += reduction_cycles(epi_bytes, hw_spec) / k_iters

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

        # Pre-LDS ops follow loads; post-LDS ops follow issued fragments.
        m_for_mk = eff_bm if a_rep == 1 else work.mean_issued
        n_for_nk = eff_bn if b_rep == 1 else config.block_n

        ops_mk = a_rep * m_for_mk * config.block_k * problem.valu_ops_mk
        ops_nk = b_rep * n_for_nk * config.block_k * problem.valu_ops_nk
        ops_mn = mn_rep * work.mean_issued * config.block_n * problem.valu_ops_mn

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

    rank_info = rank_four_pipes(mfma_cyc, vmem_cyc, lds_cyc, valu_cyc, waves_wg)
    pipes = rank_info["pipes"]
    ranked_pipes = rank_info["ranked_pipes"]
    dom_pipe, dom_cyc = rank_info["dominant_pipe"], rank_info["dominant_cycles"]
    sec_pipe = rank_info["secondary_pipe"]
    ratios_mfma = rank_info["ratios_to_mfma"]
    pipe_share = rank_info["pipe_share"]
    schedule_pattern = rank_info["recommended_schedule_pattern"]

    scheduling, hiding, warnings = schedule_pipes(
        rank_info, mapping, config, hw_spec, reg_report["fragment_buffering"], a_lds or b_lds,
        k_iters, cache_report["memory_hierarchy"]["effective_vmem_latency_cycles"],
        a_vmem_wg + b_vmem_wg, cu_b_per_cyc,
    )
    scheduling["effective_cycles_per_cu_per_k_tile"] = scheduling["scheduled_cycles_per_iteration"] / mapping["dispatch_rounds"]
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
        "latency_hiding": hiding,
        "scheduling": scheduling,
        "warnings": warnings,
    }
