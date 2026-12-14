"""Human-readable terminal renderer consuming Attention analyzer & optimizer JSON."""

from __future__ import annotations

from typing import Any, Dict, List

from utils import format_bw, format_bytes


def render_attention_analysis(report: Dict[str, Any]) -> str:
    """Render an `analyze_attention()` JSON report into readable text."""
    arch, prob, cfg, summ = report["arch"], report["problem"], report["config"], report["summary"]
    roof, wg, reg = report["roofline"], report["workgroup"], report["registers"]
    lds, cache, pipe = report["lds"], report["cache"], report["pipeline"]
    sep = "-" * 70

    pipe_str = " > ".join(
        f"#{p['rank']} {p['pipe']}({p['pct_of_first']:.1f}%, {p['cycles']:.0f}c)"
        for p in pipe["ranked_pipes"]
    )
    dtype_str = (
        f"Q={roof['q_dtype']}, K={roof['k_dtype']}, V={roof['v_dtype']} -> MFMA={roof['mfma_dtype']} -> out={roof['out_dtype']}"
        if roof["is_mixed_precision"]
        else f"dtype={roof['mfma_dtype']}"
    )
    ai, rp = roof["arithmetic_intensity"], roof["ridge_points"]
    cm, pw, cap = wg["cu_mapping"], reg["per_wave"], lds["capacity"]
    mh, vd = cache["memory_hierarchy"], cache["vmem_decomposition"]
    cyc, vb, valb = pipe["cycles_per_cu_per_kv_step"], pipe["vmem_breakdown"], pipe["valu_breakdown"]
    fragments = reg["fragment_buffering"]["buffers_per_product"]

    lines: List[str] = [
        f"=== Attention Forward Roofline Analysis ({arch['name']} / {arch['sku']}, {arch['arch_family']}) ===",
        f"Workload : B={prob['batch']}, Hq={prob['num_q_heads']}, Hkv={prob['num_kv_heads']} (GQA={prob['gqa_ratio']}x), Sq={prob['seqlen_q']}, Skv={prob['seqlen_kv']}, D={prob['head_dim']}, causal={prob['causal']} | {dtype_str}",
        f"Config   : BM={cfg['block_m']}xBN={cfg['block_n']}, waves={cfg['waves_m']}x{cfg['waves_n']}x{cfg['waves_d']} ({cfg['waves_per_wg']}/WG), WGs/CU={cfg['wgs_per_cu']}, lds={summ['resolved_lds_mode']}, q_vgpr={cfg['q_in_vgpr']}, stages={cfg['num_stages']}, fragment_buffers(QK/PV)={fragments['qk']}/{fragments['pv']}, split_kv={cfg['split_kv']}, sched={cfg['causal_schedule']}{', ping-pong' if cfg['ping_pong'] else ''}",
        sep,
        f"Summary  : feasible={summ['feasible']} | regime={summ['problem_regime']} | bottleneck={summ['primary_bottleneck']}",
        f"Perf     : {summ['estimated_tflops']:.2f} TFLOPS ({summ['roofline_efficiency'] * 100:.1f}% of {summ['ideal_roofline_tflops']:.2f} TFLOPS roofline, {summ['peak_compute_efficiency'] * 100:.1f}% peak) | {summ['estimated_time_us']:.2f} us",
        f"Occupancy: max {summ['max_wgs_per_cu']} WGs/CU ({summ['effective_waves_per_cu']} waves/CU, limiter={summ['occupancy_limiter']}) | causal_imb={summ['causal_imbalance_factor']}x",
        f"Pipes    : {pipe_str} | rec={summ['recommended_schedule_pattern']}",
        sep,
        f"1. Roofline  : AI(prob/tile)={ai['problem_flops_per_byte']}/{ai['tile_flops_per_byte']} FLOPs/B | Ridge(HBM/L3/L2)={rp['hbm_achievable']}/{rp['l3_mall']}/{rp['l2']} | causal_frac={roof['causal_active_fraction']}",
        f"   Traffic   : {format_bytes(roof['bytes']['ideal_total_bytes'])} (Q={format_bytes(roof['bytes']['q_bytes'])}, K={format_bytes(roof['bytes']['k_bytes'])}, V={format_bytes(roof['bytes']['v_bytes'])}, O={format_bytes(roof['bytes']['o_bytes'])})",
        f"2. Workgroup : {wg['grid']['total_wgs']} WGs (gqa_pack={wg['grid']['gqa_packed_heads']}, q_blks={wg['grid']['num_q_blocks']}, split_kv={wg['grid']['split_kv']}) | CU_util={cm['cu_utilization'] * 100:.1f}%, rounds={cm['dispatch_rounds']}, avg_kv_iters={wg['kv_loop']['avg_kv_iters']}",
        f"   XCD Remap : {wg['kv_loop']['xcd_remapping_scheme']} | XCD load min/max={wg['kv_loop']['min_xcd_work_ratio']:.2f}x/{wg['kv_loop']['max_xcd_work_ratio']:.2f}x",
        f"3. Registers : {pw['vgprs_total']}V (S={pw['vgprs_s_scores']}, Q={pw['vgprs_q']}, K={pw['vgprs_k']}, V={pw['vgprs_v']}, L={pw['vgprs_l']}) + {pw['agprs_o_acc']}A(O) = {pw['total_regs_unified']}/{reg['limits']['vgpr_pool_per_simd']} | max {reg['occupancy']['max_wgs_per_cu_by_regs']} WG/CU",
        f"4. LDS       : mode={lds['bypass']['resolved_mode']} (q_lds={lds['bypass']['q_in_lds']}) | {format_bytes(cap['per_wg_lds_bytes'])}/WG ({cap['lds_utilization_ratio'] * 100:.1f}% of {format_bytes(cap['lds_size_bytes'])}, max {cap['max_wgs_per_cu_by_lds']} WG/CU)",
        f"5. Cache/Mem : sched={cache['xcd_mapping']['causal_schedule']} (loc={cache['xcd_mapping']['xcd_kv_locality']}) | L2={mh['frac_l2'] * 100:.1f}%, L3={mh['frac_l3'] * 100:.1f}%, HBM={mh['frac_hbm'] * 100:.1f}% | EffBW={format_bw(mh['effective_bw_bytes_per_sec'])}",
        f"   VMEM Time : {vd['total_vmem_time_us']:.2f} us = comp({vd['compulsory_hbm_time_us']:.2f}) + spill({vd['hbm_spill_miss_time_us']:.2f}) + L3({vd['l3_hit_time_us']:.2f}) + L2({vd['l2_hit_time_us']:.2f})",
        f"6. Pipeline  : MFMA={cyc['mfma']:.0f}(QK={pipe['mfma_breakdown']['qk_cycles']:.0f}+PV={pipe['mfma_breakdown']['pv_cycles']:.0f}), VMEM={cyc['vmem']:.0f}(bw={vb['vmem_bw_cycles']:.0f}/iss={vb['vmem_issue_cycles']:.0f}), LDS={cyc['lds']:.0f}, VALU={cyc['valu']:.0f}(exp2={valb['exp2_cycles']:.0f})",
    ]
    if summ["warnings"]:
        lines.append(sep)
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in summ["warnings"])
    lines.append(sep)
    return "\n".join(lines)


def render_attention_optimization(result: Dict[str, Any]) -> str:
    """Render an `optimize_attention()` JSON result into readable text."""
    arch, prob = result["arch"], result["problem"]
    s1, s2 = result["step1_regime"], result["step2_strategy"]
    sep = "=" * 72
    lines: List[str] = [
        sep,
        f"Attention Forward Multi-Factor Optimization ({arch['name']} / {arch['sku']}, {arch['arch_family']})",
        f"Workload : B={prob['batch']}, Hq={prob['num_q_heads']}, Hkv={prob['num_kv_heads']} (GQA={prob['gqa_ratio']}x), Sq={prob['seqlen_q']}, Skv={prob['seqlen_kv']}, D={prob['head_dim']}, causal={prob['causal']} | Q={s1['q_dtype']}, K={s1['k_dtype']}, V={s1['v_dtype']} -> MFMA={s1['mfma_dtype']}",
        f"Evaluated: {result['candidates_evaluated']} configs ({result['feasible_coarse_candidates']} feasible coarse)",
        sep,
        f"Step 1 (Regime)   : {s1['problem_regime']} | AI={s1['problem_ai']} vs HBM ridge={s1['ridge_hbm_achievable']} FLOPs/B | Ideal={s1['ideal_roofline_tflops']:.2f} TFLOPS ({s1['ideal_roofline_time_us']:.3f} us)",
        f"Step 2 (Strategy) : focus={s2['focus']} | split_kv={s2['best_split_kv']}, sched={s2['best_causal_schedule']}, lds={s2['best_resolved_lds_mode']}, pattern={s2['best_schedule_pattern']}",
        "-" * 72,
        "Top Configurations:",
    ]
    for entry in result["top_configs"]:
        lines.append(f"  #{entry['rank']}: {entry['rationale']}")
    lines.append("-" * 72)
    lines.append("Recommended Autotune Search Space:")
    for k, v in result["search_space_guidance"].items():
        lines.append(f"  {k:<16}: {v}")
    lines.append("-" * 72)
    lines.append("Agent Guidance:")
    for tip in result["agent_guidance"]:
        lines.append(f"  * {tip}")
    lines.append(sep)
    return "\n".join(lines)

