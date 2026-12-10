"""Attention 4-pipe cycle model: MFMA(QK+PV), VMEM(BW+issue), LDS, VALU(exp2 softmax)."""

from __future__ import annotations

from typing import Any, Dict, List

from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.lds_model import compute_vmem_issue_cycles
from analyzers.core.memory_model import compute_littles_law_hiding
from analyzers.core.pipe_ranker import rank_four_pipes
from specs.loader import resolve_attention_dtypes


def analyze_attention_pipeline(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    hw_spec: Dict[str, Any],
    lds_report: Dict[str, Any],
    cache_report: Dict[str, Any],
    reg_report: Dict[str, Any],
    wg_report: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute per-CU hot-loop cycles per KV step across MFMA, VMEM, LDS, and VALU."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    k_b, v_b = dt["k_bytes"], dt["v_bytes"]
    num_cus, simds = int(hw_spec["num_cus"]), int(hw_spec["simds_per_cu"])
    clock_ghz = float(hw_spec["clock_ghz"])

    wgs_cu, waves_wg = config.wgs_per_cu, config.waves_per_wg
    mqk, mpv = reg_report["mfma_qk"], reg_report["mfma_pv"]
    wm = config.block_m / config.waves_m
    wn = config.block_n / config.waves_n
    wd = problem.head_dim / config.waves_d

    # 1. MFMA: GEMM1 (Q@K^T) + GEMM2 (P@V)
    qk_ops = (wm / mqk["m"]) * (wn / mqk["n"]) * (problem.head_dim / mqk["k"])
    pv_ops = (wm / mpv["m"]) * (wd / mpv["n"]) * (wn / mpv["k"])
    mqk_c = (wgs_cu * (config.waves_m * config.waves_n) * qk_ops * mqk["cycles"]) / simds
    mpv_c = (wgs_cu * waves_wg * pv_ops * mpv["cycles"]) / simds
    mfma_c = mqk_c + mpv_c

    # 2. VMEM: K + V (V == 0 if v_dtype == 'none') -> max(bw, issue)
    eff_bw = float(cache_report["memory_hierarchy"]["effective_bw_bytes_per_sec"])
    cu_b_c = (eff_bw / num_cus) / (clock_ghz * 1e9)
    k_vm, v_vm = config.block_n * problem.head_dim * k_b, config.block_n * problem.head_dim * v_b
    kv_vm = k_vm + v_vm
    vmem_bw_c = (wgs_cu * kv_vm) / cu_b_c if cu_b_c > 0 else 0.0

    d2lds_on = bool(reg_report["uses_direct_to_lds"])
    k_lds, v_lds = bool(lds_report["bypass"]["k_uses_lds"]), bool(lds_report["bypass"]["v_uses_lds"])
    d2lds_wg = (k_vm if (d2lds_on and k_lds) else 0.0) + (v_vm if (d2lds_on and v_lds) else 0.0)
    vmem_iss_c, d2lds_lane = compute_vmem_issue_cycles(d2lds_wg, kv_vm - d2lds_wg, wgs_cu, hw_spec)
    vmem_c = max(vmem_bw_c, vmem_iss_c)

    # 3. LDS (+ amortized waves_n epilogue reduction)
    lds_c = float(lds_report["traffic_per_kv_step"]["total_cycles_per_cu"])
    avg_kv = max(1.0, float(wg_report["kv_loop"]["avg_kv_iters"]))
    if config.waves_n > 1:
        epi_b = config.block_m * problem.head_dim * dt["acc_bytes"] * config.waves_n * wgs_cu
        lds_c += (2.0 * epi_b / float(hw_spec["lds"]["bytes_per_cycle_per_cu"])) / avg_kv

    # 4. VALU: softmax_exp='on' uses hw 1/4-rate v_exp_f32 (16 ops/cyc/CU) + packed-FP32 softmax
    #    (2.5 ops/score + 0.5 ops/O-elem at 64 ops/cyc/CU); 'off' uses pure user VALU ops (e.g. Schraudolph).
    vspec = hw_spec.get("valu", {})
    valu_c = float(vspec.get("ops_per_cycle_per_cu", 64.0))
    exp_c = float(vspec.get("exp_ops_per_cycle_per_cu", 16.0))
    base_c = (wgs_cu * waves_wg * float(vspec.get("default_overhead_cycles_per_k_tile", 32.0))) / simds

    scores = config.block_m * config.block_n
    if problem.softmax_exp == "on":
        exp_cyc = (wgs_cu * scores) / exp_c
        preset_qk, preset_o = 2.5, 0.5
    else:
        exp_cyc = 0.0
        preset_qk, preset_o = 0.0, 0.0

    sm_ops = scores * (preset_qk + problem.valu_ops_qk) + (config.block_m * problem.head_dim * (preset_o + problem.valu_ops_o))
    kv_ops = (config.block_n * problem.head_dim * problem.valu_ops_pv) * (config.waves_m if (k_lds or v_lds) else 1)
    vec_cyc = (wgs_cu * (sm_ops + kv_ops)) / valu_c
    tot_valu = base_c + exp_cyc + vec_cyc

    rank = rank_four_pipes(mfma_c, vmem_c, lds_c, tot_valu)
    dom_p, dom_c, sec_c = rank["dominant_pipe"], rank["dominant_cycles"], rank["secondary_cycles"]
    uses_lds = (lds_report["bypass"]["resolved_mode"] != "none") or lds_report["bypass"]["q_in_lds"]
    vmem_lat = float(cache_report["memory_hierarchy"]["effective_vmem_latency_cycles"])
    hiding = compute_littles_law_hiding(dom_c, wgs_cu, config.num_stages, vmem_lat, kv_vm, cu_b_c)

    pp_on = bool(config.ping_pong and waves_wg >= 8)
    stall = 1.0 + (min(0.35, 0.5 * hiding["unhidden_ratio"]) if not hiding["vmem_latency_hidden"] else 0.0)
    stall += (0.03 if not uses_lds else 0.06) * (sec_c / max(1.0, dom_c)) * (0.35 if pp_on else (0.65 if wgs_cu >= 2 else 1.0))

    prologue = (avg_kv + 0.5 * max(0, config.num_stages - 1)) / avg_kv
    eff_c = dom_c * stall * prologue
    mfma_util = min(1.0, mfma_c / eff_c) if eff_c > 0 else 0.0

    warns: List[str] = []
    if config.ping_pong and waves_wg < 8:
        warns.append(f"ping_pong requires >= 8 waves/WG (got {waves_wg}).")
    if not hiding["vmem_latency_hidden"]:
        warns.append(f"VMEM latency ({vmem_lat:.0f} cyc) exposed (rec_stages >= {hiding['recommended_num_stages']}).")
    if dom_p == "valu":
        warns.append(f"Online softmax VALU-bound ({tot_valu:.0f} cyc, exp2={exp_cyc:.0f} cyc) vs MFMA ({mfma_c:.0f} cyc).")

    return {
        "cycles_per_cu_per_kv_step": rank["pipes"],
        "mfma_breakdown": {"qk_cycles": round(mqk_c, 2), "pv_cycles": round(mpv_c, 2)},
        "vmem_breakdown": {"vmem_bw_cycles": round(vmem_bw_c, 2), "vmem_issue_cycles": round(vmem_iss_c, 2), "direct_to_lds_bytes_per_lane": d2lds_lane},
        "valu_breakdown": {"exp2_cycles": round(exp_cyc, 2), "softmax_and_extra_vec_cycles": round(vec_cyc, 2), "base_cycles": round(base_c, 2)},
        "ranked_pipes": rank["ranked_pipes"],
        "ratios_to_mfma": rank["ratios_to_mfma"],
        "dominant_pipe": dom_p,
        "secondary_pipe": rank["secondary_pipe"],
        "recommended_schedule_pattern": rank["recommended_schedule_pattern"],
        "latency_hiding": {"effective_vmem_latency_cycles": round(vmem_lat, 1), **{k: v for k, v in hiding.items() if k != "unhidden_ratio"}, "num_stages": config.num_stages},
        "scheduling": {"ping_pong_active": pp_on, "stall_factor": round(stall, 4), "prologue_factor": round(prologue, 4), "effective_cycles_per_cu_per_kv_step": round(eff_c, 2), "mfma_utilization": round(mfma_util, 4)},
        "warnings": warns,
    }

