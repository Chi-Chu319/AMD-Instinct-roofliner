"""Attention 4-pipe cycle model: MFMA(QK+PV), VMEM(BW+issue), LDS, VALU(exp2 softmax)."""

from __future__ import annotations

from typing import Any, Dict

from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.lds_model import compute_vmem_issue_cycles, reduction_cycles
from analyzers.core.pipe_ranker import rank_four_pipes, schedule_pipes
from specs.loader import resolve_attention_dtypes
from utils import cdiv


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

    mapping = wg_report["cu_mapping"]
    wgs_cu, waves_wg = mapping["active_wgs_per_cu"], config.waves_per_wg
    mqk, mpv = reg_report["mfma_qk"], reg_report["mfma_pv"]
    wm = config.block_m / config.waves_m
    wn = config.block_n / config.waves_n
    wd = problem.head_dim / config.waves_d

    # 1. MFMA: GEMM1 (Q@K^T) + GEMM2 (P@V)
    qk_ops = (wm / mqk["m"]) * (wn / mqk["n"]) * (problem.head_dim / mqk["k"])
    pv_ops = (wm / mpv["m"]) * (wd / mpv["n"]) * (wn / mpv["k"])
    # Each D partition owns its own score registers and recomputes QK and softmax.
    wave_batches = cdiv(wgs_cu * waves_wg, simds)
    mqk_c = wave_batches * qk_ops * mqk["cycles"]
    mpv_c = wave_batches * pv_ops * mpv["cycles"]
    mfma_c = mqk_c + mpv_c

    # 2. VMEM: K + V (V == 0 if v_dtype == 'none') -> max(bw, issue)
    eff_bw = float(cache_report["memory_hierarchy"]["effective_bw_bytes_per_sec"])
    cu_b_c = (eff_bw / num_cus) / (clock_ghz * 1e9)
    loop = wg_report["kv_loop"]
    avg_kv = loop["avg_kv_iters"]
    rows = loop["kv_rows_per_q_group"] / (wg_report["grid"]["num_q_blocks"] * config.split_kv * avg_kv)
    loads = cache_report["wave_loads"]
    k_vm = rows * problem.head_dim * k_b * loads["k"]
    v_vm = rows * problem.head_dim * v_b * loads["v"]
    kv_vm = k_vm + v_vm
    vmem_bw_c = (wgs_cu * kv_vm) / cu_b_c if cu_b_c > 0 else 0.0

    d2lds_on = bool(reg_report["uses_direct_to_lds"])
    k_lds, v_lds = bool(lds_report["bypass"]["k_uses_lds"]), bool(lds_report["bypass"]["v_uses_lds"])
    d2lds_wg = (k_vm if (d2lds_on and k_lds) else 0.0) + (v_vm if (d2lds_on and v_lds) else 0.0)
    vmem_iss_c, d2lds_lane = compute_vmem_issue_cycles(d2lds_wg, kv_vm - d2lds_wg, wgs_cu, hw_spec)
    vmem_c = max(vmem_bw_c, vmem_iss_c)

    # 3. LDS (+ amortized waves_n epilogue reduction)
    lds_c = lds_report["traffic_per_kv_step"]["total_cycles_per_cu"] * wgs_cu / config.wgs_per_cu
    if lds_report["bypass"]["q_in_lds"]:
        q_bytes = lds_report["capacity"]["static_q_lds_bytes"] * wgs_cu
        lds = hw_spec["lds"]
        lds_c += q_bytes / lds.get("write_bytes_per_cycle_per_cu", lds["bytes_per_cycle_per_cu"]) / avg_kv
    if config.waves_n > 1:
        epi_b = config.block_m * problem.head_dim * dt["acc_bytes"] * config.waves_n * wgs_cu
        lds_c += reduction_cycles(epi_b, hw_spec) / avg_kv

    # 4. VALU: softmax_exp='on' uses hw 1/4-rate v_exp_f32 (16 ops/cyc/CU) + packed-FP32 softmax
    #    (2.5 ops/score + 0.5 ops/O-elem at 64 ops/cyc/CU); 'off' uses pure user VALU ops (e.g. Schraudolph).
    vspec = hw_spec.get("valu", {})
    valu_c = float(vspec.get("ops_per_cycle_per_cu", 64.0))
    exp_c = float(vspec.get("exp_ops_per_cycle_per_cu", 16.0))
    base_c = (wgs_cu * waves_wg * float(vspec.get("default_overhead_cycles_per_k_tile", 32.0))) / simds

    scores = config.block_m * config.block_n * config.waves_d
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

    rank = rank_four_pipes(mfma_c, vmem_c, lds_c, tot_valu, waves_wg)
    dom_p = rank["dominant_pipe"]
    uses_lds = (lds_report["bypass"]["resolved_mode"] != "none") or lds_report["bypass"]["q_in_lds"]
    vmem_lat = float(cache_report["memory_hierarchy"]["effective_vmem_latency_cycles"])
    scheduling, hiding, warns = schedule_pipes(
        rank, mapping, config, hw_spec, reg_report["fragment_buffering"], uses_lds,
        avg_kv, vmem_lat, kv_vm, cu_b_c,
    )
    scheduling["effective_cycles_per_cu_per_kv_step"] = scheduling["scheduled_cycles_per_iteration"] / mapping["dispatch_rounds"]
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
        "latency_hiding": hiding,
        "scheduling": scheduling,
        "warnings": warns,
    }

