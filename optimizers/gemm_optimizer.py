"""Regime-guided multi-factor GEMM/MoE optimizer consuming analysis JSON."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from analyzers.gemm.analyzer import analyze
from analyzers.gemm.roofline import analyze_roofline
from analyzers.gemm.types import KernelConfig, ProblemSpec
from optimizers.gemm_search_space import (
    generate_coarse_candidates,
    generate_refined_candidates,
)
from specs.loader import load_spec, resolve_problem_dtypes


def _score_report(report: Dict[str, Any], problem_regime: str) -> float:
    """Compute a unified optimization score (higher is better) from an analysis JSON report."""
    summary = report["summary"]
    if not summary["feasible"]:
        return -1e9

    est_tflops = float(summary["estimated_tflops"])
    roof_eff = float(summary["roofline_efficiency"])
    quant_eff = float(report["workgroup"]["cu_mapping"]["wave_quantization_efficiency"])
    cu_util = float(report["workgroup"]["cu_mapping"]["cu_utilization"])
    l2_hit = float(report["cache"]["l2"]["hit_rate"])
    mfma_util = float(report["pipeline"]["scheduling"]["mfma_utilization"])
    pad_eff = float(report["roofline"]["padding_efficiency"]["total"])

    if problem_regime == "memory_bound":
        bonus = 1.0 + 0.04 * l2_hit + 0.03 * cu_util + 0.02 * pad_eff + 0.02 * quant_eff
    else:
        bonus = 1.0 + 0.05 * mfma_util + 0.03 * l2_hit + 0.02 * quant_eff + 0.01 * roof_eff
    return est_tflops * bonus


def _format_ranked_pipes(ranked_pipes: List[Dict[str, Any]]) -> str:
    return " > ".join(
        f"#{p['rank']} {p['pipe']}({p['pct_of_first']:.0f}%)" for p in ranked_pipes
    )


def _build_rationale(report: Dict[str, Any]) -> str:
    cfg = report["config"]
    summ = report["summary"]
    pipe = report["pipeline"]
    cache = report["cache"]
    wg = report["workgroup"]
    reg = report["registers"]

    pipe_str = _format_ranked_pipes(pipe["ranked_pipes"])
    trav_str = (
        f"{cfg['pid_traversal']}[W={cfg['group_size_m']},C={cfg['chunk_size']}]"
        if cfg["pid_traversal"] == "xcd_chunked"
        else f"{cfg['pid_traversal']}[W={cfg['group_size_m']}]"
    )
    wave_str = (
        f"{cfg['waves_m']}x{cfg['waves_n']}x{cfg['waves_k']}"
        if cfg.get("waves_k", 1) > 1
        else f"{cfg['waves_m']}x{cfg['waves_n']}"
    )
    return (
        f"Tile {cfg['block_m']}x{cfg['block_n']}x{cfg['block_k']} "
        f"({wave_str} waves, {cfg['wgs_per_cu']} WG/CU, "
        f"lds={summ['resolved_lds_mode']}, stages={cfg['num_stages']}, unroll={cfg['k_unroll']}, "
        f"ksplit={cfg['ksplit']}, {trav_str}"
        f"{', ping-pong' if cfg['ping_pong'] else ''}) -> "
        f"{summ['estimated_tflops']:.1f} TFLOPS ({summ['roofline_efficiency'] * 100:.1f}% roofline), "
        f"pipes: {pipe_str}, L2={cache['memory_hierarchy']['frac_l2'] * 100:.0f}% "
        f"L3={cache['memory_hierarchy']['frac_l3'] * 100:.0f}% "
        f"({cache['memory_hierarchy']['effective_bw_tb_per_sec']:.1f} TB/s), "
        f"regs={reg['per_wave']['vgprs_total']}V+{reg['per_wave']['agprs_acc']}A."
    )


def _derive_search_bounds(top_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not top_reports:
        return {}
    cfgs = [r["config"] for r in top_reports]
    return {
        "block_m": sorted({c["block_m"] for c in cfgs}),
        "block_n": sorted({c["block_n"] for c in cfgs}),
        "block_k": sorted({c["block_k"] for c in cfgs}),
        "wave_splits": sorted({
            f"{c['waves_m']}x{c['waves_n']}x{c['waves_k']}" if c.get("waves_k", 1) > 1 else f"{c['waves_m']}x{c['waves_n']}"
            for c in cfgs
        }),
        "wgs_per_cu": sorted({c["wgs_per_cu"] for c in cfgs}),
        "lds_mode": sorted({r["summary"]["resolved_lds_mode"] for r in top_reports}),
        "num_stages": sorted({c["num_stages"] for c in cfgs}),
        "k_unroll": sorted({c["k_unroll"] for c in cfgs}),
        "ksplit": sorted({c["ksplit"] for c in cfgs}),
        "pid_traversal": sorted({c["pid_traversal"] for c in cfgs}),
        "window_m": sorted({c["group_size_m"] for c in cfgs}),
        "chunk_size": sorted({c["chunk_size"] for c in cfgs}),
        "ping_pong": sorted({c["ping_pong"] for c in cfgs}),
    }


def _build_agent_guidance(step1: Dict[str, Any], top_reports: List[Dict[str, Any]]) -> List[str]:
    guidance: List[str] = []
    regime = step1["problem_regime"]
    guidance.append(
        f"Regime: {regime} (Problem AI={step1['problem_ai']:.1f} vs HBM ridge={step1['ridge_hbm_achievable']:.1f} FLOPs/B)."
    )
    if not top_reports:
        guidance.append("No feasible configuration found in default search space.")
        return guidance

    best = top_reports[0]
    cfg, pipe, cache, wg = best["config"], best["pipeline"], best["cache"], best["workgroup"]
    vd = cache["vmem_decomposition"]

    guidance.append(
        f"Sorted pipe balance: {_format_ranked_pipes(pipe['ranked_pipes'])} "
        f"(recommended schedule: {pipe['recommended_schedule_pattern']})."
    )
    if regime == "memory_bound":
        if cfg["ksplit"] > 1:
            guidance.append(
                f"Split-K={cfg['ksplit']} saturates CUs/HBM channels (CU util={wg['cu_mapping']['cu_utilization'] * 100:.0f}%)."
            )
        else:
            guidance.append("Split-K=1 already saturates CUs without FP32 partial-reduction HBM overhead.")
    guidance.append(
        f"Cache/XCD: '{cfg['pid_traversal']}' (W={cfg['group_size_m']}, C={cfg['chunk_size']}) -> "
        f"EffBW={cache['memory_hierarchy']['effective_bw_tb_per_sec']:.1f} TB/s "
        f"(VMEM time: comp_HBM={vd['compulsory_hbm_time_us']:.1f}us + spill={vd['hbm_spill_miss_time_us']:.1f}us "
        f"+ L3={vd['l3_hit_time_us']:.1f}us + L2={vd['l2_hit_time_us']:.1f}us)."
    )
    if best["summary"]["resolved_lds_mode"] != "both":
        guidance.append(
            f"LDS bypass active (resolved_lds_mode='{best['summary']['resolved_lds_mode']}'): "
            f"operands with zero inter-wave sharing load straight VMEM->VGPR."
        )
    if step1["is_moe"]:
        pad_m = best["roofline"]["padding_efficiency"]["m"]
        guidance.append(
            f"MoE (E={step1['num_experts']}, top_k={step1['top_k']}, avg M/exp={step1['avg_m_per_active_expert']:.1f}): "
            f"block_m={cfg['block_m']} achieves {pad_m * 100:.1f}% M-tile padding efficiency."
        )
    if wg["splitk"]["streamk_recommended"]:
        guidance.append(
            f"Wave quantization eff is {wg['cu_mapping']['wave_quantization_efficiency'] * 100:.1f}%; consider Stream-K."
        )
    return guidance


def optimize(
    problem: ProblemSpec,
    arch: str = "gfx950",
    top_k: int = 5,
    coarse_keep: int = 20,
    hw_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the 4-step regime-guided multi-factor optimizer using analysis JSON."""
    spec = hw_spec if hw_spec is not None else load_spec(arch)
    dt = resolve_problem_dtypes(problem, spec)
    dtype_spec = dt["mfma_spec"]

    # Step 1: Problem-level regime classification
    probe_cfg = KernelConfig(block_m=128, block_n=128, block_k=max(c["k"] for c in dtype_spec["mfma"]))
    probe_roof = analyze_roofline(problem, probe_cfg, spec)
    regime = probe_roof["problem_regime"]

    step1 = {
        "problem_regime": regime,
        "is_moe": problem.is_moe,
        "num_experts": problem.num_experts,
        "top_k": problem.top_k,
        "shared_experts": problem.shared_experts,
        "avg_m_per_active_expert": round(problem.avg_m_per_active_expert, 2),
        "a_dtype": dt["a_dtype"],
        "b_dtype": dt["b_dtype"],
        "mfma_dtype": dt["mfma_dtype"],
        "out_dtype": dt["out_dtype"],
        "is_mixed_precision": dt["is_mixed_precision"],
        "problem_ai": probe_roof["arithmetic_intensity"]["problem_flops_per_byte"],
        "ridge_hbm_achievable": probe_roof["ridge_points"]["hbm_achievable"],
        "ideal_roofline_tflops": probe_roof["ideal_roofline"]["roofline_tflops"],
        "ideal_roofline_time_us": probe_roof["ideal_roofline"]["roofline_time_us"],
        "valu_ops_per_elem": {
            "mk": problem.valu_ops_mk,
            "nk": problem.valu_ops_nk,
            "mn": problem.valu_ops_mn,
        },
    }

    # Step 2 & 3: Regime-guided search consuming analysis JSON outputs
    coarse_configs = generate_coarse_candidates(problem, spec, regime)
    coarse_scored: List[Tuple[float, KernelConfig, Dict[str, Any]]] = []
    for cfg in coarse_configs:
        rep = analyze(problem, cfg, hw_spec=spec)
        if rep["summary"]["feasible"]:
            coarse_scored.append((_score_report(rep, regime), cfg, rep))
    coarse_scored.sort(key=lambda item: item[0], reverse=True)

    seeds: List[KernelConfig] = []
    seen_core = set()
    for _, cfg, _ in coarse_scored:
        key = (cfg.block_m, cfg.block_n, cfg.block_k, cfg.waves_m, cfg.waves_n, cfg.waves_k, cfg.wgs_per_cu, cfg.ksplit)
        if key not in seen_core:
            seen_core.add(key)
            seeds.append(cfg)
            if len(seeds) >= coarse_keep:
                break

    refined_scored: List[Tuple[float, Dict[str, Any]]] = []
    a_bytes, b_bytes = dt["a_bytes"], dt["b_bytes"]
    for seed in seeds:
        for rcfg in generate_refined_candidates(seed, spec, a_bytes, b_bytes):
            rep = analyze(problem, rcfg, hw_spec=spec)
            if rep["summary"]["feasible"]:
                refined_scored.append((_score_report(rep, regime), rep))
    refined_scored.sort(key=lambda item: item[0], reverse=True)

    # Step 4: Select Top-K diverse configurations
    top_reports: List[Dict[str, Any]] = []
    seen_div = set()
    for _, rep in refined_scored:
        c = rep["config"]
        div_key = (
            c["block_m"], c["block_n"], c["block_k"],
            c["waves_m"], c["waves_n"], c["waves_k"], c["wgs_per_cu"], c["ksplit"],
        )
        if div_key in seen_div:
            continue
        seen_div.add(div_key)
        top_reports.append(rep)
        if len(top_reports) >= top_k:
            break

    top_entries = [
        {
            "rank": idx + 1,
            "rationale": _build_rationale(rep),
            "config": rep["config"],
            "summary": rep["summary"],
            "analysis": rep,
        }
        for idx, rep in enumerate(top_reports)
    ]

    best_pipe = top_reports[0]["pipeline"] if top_reports else None
    step2_strategy = {
        "focus": "memory_hierarchy_and_splitk" if regime == "memory_bound" else "pipeline_overlap_and_mfma_saturation",
        "best_ksplit": top_reports[0]["config"]["ksplit"] if top_reports else None,
        "best_pid_traversal": top_reports[0]["config"]["pid_traversal"] if top_reports else None,
        "best_window_m": top_reports[0]["config"]["group_size_m"] if top_reports else None,
        "best_chunk_size": top_reports[0]["config"]["chunk_size"] if top_reports else None,
        "best_resolved_lds_mode": top_reports[0]["summary"]["resolved_lds_mode"] if top_reports else None,
        "best_ranked_pipes": best_pipe["ranked_pipes"] if best_pipe else None,
        "best_schedule_pattern": best_pipe["recommended_schedule_pattern"] if best_pipe else None,
    }

    return {
        "schema_version": "1.1",
        "arch": {
            "name": spec["name"],
            "sku": spec.get("sku", spec["name"]),
            "arch_family": spec.get("arch_family", "unknown"),
            "num_cus": spec["num_cus"],
            "num_xcds": spec["num_xcds"],
        },
        "problem": problem.to_dict(),
        "candidates_evaluated": len(coarse_configs) + len(refined_scored),
        "feasible_coarse_candidates": len(coarse_scored),
        "step1_regime": step1,
        "step2_strategy": step2_strategy,
        "top_configs": top_entries,
        "search_space_guidance": _derive_search_bounds(top_reports),
        "agent_guidance": _build_agent_guidance(step1, top_reports),
    }


