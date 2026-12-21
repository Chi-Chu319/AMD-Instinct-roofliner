"""Human-readable terminal renderer consuming analyzer & optimizer JSON reports."""

from __future__ import annotations

from typing import Any, Dict, List

from utils import format_bw, format_bytes


def render_analysis(report: Dict[str, Any]) -> str:
    """Render an `analysis.analyze()` JSON report into readable text."""
    arch, prob, cfg, summ = report["arch"], report["problem"], report["config"], report["summary"]
    roof, wg, reg = report["roofline"], report["workgroup"], report["registers"]
    lds, cache, pipe = report["lds"], report["cache"], report["pipeline"]
    sep = "-" * 68
    sh_tag = f", shared={prob['shared_experts']}" if prob.get("shared_experts", 0) > 0 else ""
    mode = (
        f"MoE (E={prob['num_experts']}, top_k={prob['top_k']}{sh_tag}, avg_M/exp={prob['avg_m_per_active_expert']})"
        if prob["is_moe"]
        else "Dense GEMM"
    )
    ai, rp, pad = roof["arithmetic_intensity"], roof["ridge_points"], roof["padding_efficiency"]
    cm, pw, cap = wg["cu_mapping"], reg["per_wave"], lds["capacity"]
    mh, vd, cyc = cache["memory_hierarchy"], cache["vmem_decomposition"], pipe["cycles_per_cu_per_k_tile"]
    pipe_rank_str = " > ".join(
        f"#{p['rank']} {p['pipe']}({p['pct_of_first']:.1f}%, {p['cycles']:.0f}c)"
        for p in pipe["ranked_pipes"]
    )

    dtype_str = (
        f"A={roof['a_dtype']}, B={roof['b_dtype']} -> MFMA={roof['mfma_dtype']} -> out={roof['out_dtype']}"
        if roof.get("scaled_mfma") or roof.get("is_mixed_precision") or roof["out_dtype"] != roof["mfma_dtype"]
        else f"dtype={roof['mfma_dtype']}"
    )
    if roof.get("scaled_mfma"):
        dtype_str += " (scaled MFMA)"

    wave_str = (
        f"{cfg['waves_m']}x{cfg['waves_n']}x{cfg['waves_k']}"
        if cfg.get("waves_k", 1) > 1
        else f"{cfg['waves_m']}x{cfg['waves_n']}"
    )
    lds_tag = f"static {format_bytes(cap['main_loop_lds_bytes'])}" if cap.get("static_lds_operand") else f"{format_bytes(cap['single_stage_bytes'])}x{cap['lds_stages']}"
    vb = pipe["vmem_breakdown"]
    m_work = []
    if prob["is_moe"] and prob["moe_sorted"]:
        grid = wg["grid"]
        bodies = ", ".join(f"{height} rows x {count}" for height, count in grid["m_tile_histogram"].items())
        m_work.append(
            f"   M bodies  : {bodies} | valid={grid['valid_m_rows']}, "
            f"issued={grid['issued_m_rows']}, grid={grid['total_m_tiles'] * cfg['block_m']} rows"
        )

    lines: List[str] = [
        f"=== GEMM / MoE Roofline Analysis ({arch['name']} / {arch['sku']}, {arch['arch_family']}) ===",
        f"Workload : {mode} | M={prob['M']}, N={prob['N']}, K={prob['K']}, {dtype_str}",
        (
            f"Config   : tile={cfg['block_m']}x{cfg['block_n']}x{cfg['block_k']}, "
            f"waves={wave_str} ({cfg['waves_per_wg']}/WG), WGs/CU={cfg['wgs_per_cu']}, "
            f"lds={summ['resolved_lds_mode']}, stages={cfg['num_stages']}, fragment_buffers={reg['fragment_buffering']['selected_buffers']}, "
            f"ksplit={cfg['ksplit']}, trav={cfg['pid_traversal']}(W={cfg['group_size_m']},C={cfg['chunk_size']})"
            f"{', ping-pong' if cfg['ping_pong'] else ''}"
        ),
        sep,
        f"Summary  : feasible={summ['feasible']} | regime={summ['problem_regime']} | bottleneck={summ['primary_bottleneck']}",
        (
            f"Perf     : {summ['estimated_tflops']:.2f} TFLOPS "
            f"({summ['roofline_efficiency'] * 100:.1f}% of {summ['ideal_roofline_tflops']:.2f} TFLOPS roofline, "
            f"{summ['peak_compute_efficiency'] * 100:.1f}% peak) | {summ['estimated_time_us']:.2f} us"
        ),
        f"Occupancy: max {summ['max_wgs_per_cu']} WGs/CU ({summ['effective_waves_per_cu']} waves/CU, limiter={summ['occupancy_limiter']})",
        f"Pipes    : {pipe_rank_str} | rec={summ['recommended_schedule_pattern']}",
        sep,
        f"1. Roofline  : AI(prob/tile)={ai['problem_flops_per_byte']}/{ai['tile_flops_per_byte']} FLOPs/B | Ridge(HBM/L3/L2)={rp['hbm_achievable']}/{rp['l3_mall']}/{rp['l2']}",
        f"   Traffic   : {format_bytes(roof['bytes']['ideal_total_bytes'])} | PadEff={pad['total'] * 100:.1f}% (M={pad['m'] * 100:.0f}%, N={pad['n'] * 100:.0f}%, K={pad['k'] * 100:.0f}%)",
        (
            f"2. Workgroup : {wg['grid']['total_wgs']} WGs ({wg['grid']['total_m_tiles']} M tiles x "
            f"{wg['grid']['num_pid_n']} N tiles x {wg['grid']['ksplit']} K splits; active experts={wg['grid']['active_experts']}) "
            f"| CU_util={cm['cu_utilization'] * 100:.1f}%, rounds={cm['dispatch_rounds']}, "
            f"quant_eff={cm['wave_quantization_efficiency'] * 100:.1f}%"
        ),
        *m_work,
        f"   K-Loop    : {wg['k_loop']['num_k_iters']} iters | useful stages={pipe['latency_hiding']['useful_num_stages']} | splitK_oh={wg['splitk']['estimated_overhead_us']:.2f} us | streamk_hint={wg['splitk']['streamk_recommended']}",
        f"3. Registers : MFMA {reg['mfma_shape']['m']}x{reg['mfma_shape']['n']}x{reg['mfma_shape']['k']} ({reg['mfma_shape']['cycles']} cyc) | {pw['vgprs_total']}V+{pw['agprs_acc']}A={pw['total_regs_unified']}/{reg['limits']['vgpr_pool_per_simd']} | max {reg['occupancy']['max_wgs_per_cu_by_regs']} WG/CU | d2lds={reg['uses_direct_to_lds']}",
        f"4. LDS       : mode={lds['bypass']['resolved_mode']} (req={lds['bypass']['requested_mode']}) | {lds_tag}={format_bytes(cap['per_wg_lds_bytes'])}/WG ({cap['lds_utilization_ratio'] * 100:.1f}% of {format_bytes(cap['lds_size_bytes'])}, max {cap['max_wgs_per_cu_by_lds']} WG/CU) | conflict={lds['banks']['bank_conflict_factor']}x, read_amp={lds['traffic_per_k_tile']['read_amplification']}x",
        f"5. Cache/Mem : {cache['traversal']['policy']}(W={cache['traversal']['window_m']},C={cache['traversal']['chunk_size']}), XCD tile={cache['traversal']['supertile_m_per_xcd']}x{cache['traversal']['supertile_n_per_xcd']}, LLC_coh={cache['traversal']['llc_coherence_factor']} | L2={mh['frac_l2'] * 100:.1f}%, L3={mh['frac_l3'] * 100:.1f}%, HBM={mh['frac_hbm'] * 100:.1f}% | EffBW={format_bw(mh['effective_bw_bytes_per_sec'])}",
        f"   VMEM Time : {vd['total_vmem_time_us']:.2f} us = comp_HBM({vd['compulsory_hbm_time_us']:.2f}) + HBM_spill({vd['hbm_spill_miss_time_us']:.2f}) + L3_hit({vd['l3_hit_time_us']:.2f}) + L2_hit({vd['l2_hit_time_us']:.2f}) | dup={vd['duplication_factor']}x",
        f"6. Pipeline  : MFMA={cyc['mfma']:.0f}, VMEM={cyc['vmem']:.0f}(bw={vb['vmem_bw_cycles']:.0f}/iss={vb['vmem_issue_cycles']:.0f}), LDS={cyc['lds']:.0f}, VALU={cyc['valu']:.0f} cyc ({pipe['valu_source']}) | MFMA_util={pipe['scheduling']['mfma_utilization'] * 100:.1f}% | rec_stages={pipe['latency_hiding']['recommended_num_stages']}, ping_pong={pipe['scheduling']['ping_pong_active']}",
    ]
    if summ["warnings"]:
        lines.append(sep)
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in summ["warnings"])
    lines.append(sep)
    return "\n".join(lines)



def render_optimization(result: Dict[str, Any]) -> str:
    """Render an `optimizer.optimize()` JSON result into readable text."""
    arch, prob = result["arch"], result["problem"]
    s1, s2 = result["step1_regime"], result["step2_strategy"]
    sep = "=" * 72
    sh_tag = f", shared={prob['shared_experts']}" if prob.get("shared_experts", 0) > 0 else ""
    mode = (
        f"MoE (E={prob['num_experts']}, top_k={prob['top_k']}{sh_tag}, avg_M/exp={prob['avg_m_per_active_expert']})"
        if prob["is_moe"]
        else "Dense GEMM"
    )
    dtype_str = (
        f"A={s1['a_dtype']}, B={s1['b_dtype']} -> MFMA={s1['mfma_dtype']} -> out={s1['out_dtype']}"
        if s1.get("scaled_mfma") or s1.get("is_mixed_precision") or s1["out_dtype"] != s1["mfma_dtype"]
        else f"dtype={s1['mfma_dtype']}"
    )
    lines: List[str] = [
        sep,
        f"GEMM / MoE Multi-Factor Optimization ({arch['name']} / {arch['sku']}, {arch['arch_family']})",
        f"Workload : {mode} | M={prob['M']}, N={prob['N']}, K={prob['K']}, {dtype_str}",
        f"Evaluated: {result['candidates_evaluated']} configs ({result['feasible_coarse_candidates']} feasible coarse)",
        sep,
        (
            f"Step 1 (Regime)   : {s1['problem_regime']} | AI={s1['problem_ai']} vs "
            f"HBM ridge={s1['ridge_hbm_achievable']} FLOPs/B | "
            f"Ideal={s1['ideal_roofline_tflops']:.2f} TFLOPS ({s1['ideal_roofline_time_us']:.3f} us)"
        ),
        (
            f"Step 2 (Strategy) : focus={s2['focus']} | ksplit={s2['best_ksplit']}, "
            f"trav={s2['best_pid_traversal']}(W={s2['best_window_m']},C={s2['best_chunk_size']}), "
            f"lds={s2['best_resolved_lds_mode']}, sched={s2['best_schedule_pattern']}"
        ),
        "-" * 72,
        "Top Configurations:",
    ]
    for entry in result["top_configs"]:
        lines.append(f"  #{entry['rank']}: {entry['rationale']}")

    lines.append("-" * 72)
    lines.append("Recommended Autotune Search Space:")
    for key, val in result["search_space_guidance"].items():
        lines.append(f"  {key:<16}: {val}")

    lines.append("-" * 72)
    lines.append("Agent Guidance:")
    for tip in result["agent_guidance"]:
        lines.append(f"  * {tip}")
    lines.append(sep)
    return "\n".join(lines)

