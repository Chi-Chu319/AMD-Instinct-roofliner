"""Regime-guided multi-factor Attention optimizer consuming analysis/attention JSON."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from analyzers.attention.analyzer import analyze_attention
from analyzers.attention.roofline import analyze_attention_roofline
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from optimizers.attn_search_space import (
    generate_attention_coarse_candidates,
    generate_attention_refined_candidates,
)
from specs.loader import load_spec, resolve_attention_dtypes


def _score_report(report: Dict[str, Any], regime: str) -> float:
    summ = report["summary"]
    if not summ["feasible"]:
        return -1e9
    tflops = float(summ["estimated_tflops"])
    cu_util = float(report["workgroup"]["cu_mapping"]["cu_utilization"])
    quant = float(report["workgroup"]["cu_mapping"]["wave_quantization_efficiency"])
    mfma_util = float(report["pipeline"]["scheduling"]["mfma_utilization"])
    l2_hit = float(report["cache"]["memory_hierarchy"]["frac_l2"])
    if regime == "memory_bound":
        return tflops * (1.0 + 0.04 * l2_hit + 0.03 * cu_util + 0.02 * quant)
    return tflops * (1.0 + 0.05 * mfma_util + 0.03 * l2_hit + 0.02 * quant)


def _format_pipes(ranked_pipes: List[Dict[str, Any]]) -> str:
    return " > ".join(f"#{p['rank']} {p['pipe']}({p['pct_of_first']:.0f}%)" for p in ranked_pipes)


def _build_rationale(rep: Dict[str, Any]) -> str:
    c, s, p, ca, r = rep["config"], rep["summary"], rep["pipeline"], rep["cache"], rep["registers"]
    waves = f"{c['waves_m']}x{c['waves_n']}x{c['waves_d']}"
    return (
        f"Tile BM={c['block_m']}xBN={c['block_n']} (waves={waves}, {c['wgs_per_cu']} WG/CU, "
        f"lds={s['resolved_lds_mode']}, q_vgpr={c['q_in_vgpr']}, stages={c['num_stages']}, "
        f"split_kv={c['split_kv']}, sched={c['causal_schedule']}"
        f"{', ping-pong' if c['ping_pong'] else ''}) -> "
        f"{s['estimated_tflops']:.1f} TFLOPS ({s['roofline_efficiency'] * 100:.1f}% roofline), "
        f"pipes: {_format_pipes(p['ranked_pipes'])}, "
        f"EffBW={ca['memory_hierarchy']['effective_bw_tb_per_sec']:.1f} TB/s, "
        f"regs={r['per_wave']['vgprs_total']}V+{r['per_wave']['agprs_o_acc']}A."
    )


def _derive_bounds(top_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not top_reports:
        return {}
    cfgs = [r["config"] for r in top_reports]
    return {
        "block_m": sorted({c["block_m"] for c in cfgs}),
        "block_n": sorted({c["block_n"] for c in cfgs}),
        "wave_splits": sorted({f"{c['waves_m']}x{c['waves_n']}x{c['waves_d']}" for c in cfgs}),
        "wgs_per_cu": sorted({c["wgs_per_cu"] for c in cfgs}),
        "q_in_vgpr": sorted({c["q_in_vgpr"] for c in cfgs}),
        "lds_mode": sorted({r["summary"]["resolved_lds_mode"] for r in top_reports}),
        "num_stages": sorted({c["num_stages"] for c in cfgs}),
        "split_kv": sorted({c["split_kv"] for c in cfgs}),
        "causal_schedule": sorted({c["causal_schedule"] for c in cfgs}),
        "ping_pong": sorted({c["ping_pong"] for c in cfgs}),
    }


def _build_guidance(step1: Dict[str, Any], top_reports: List[Dict[str, Any]]) -> List[str]:
    tips = [
        f"Regime: {step1['problem_regime']} (Problem AI={step1['problem_ai']:.1f} vs HBM ridge={step1['ridge_hbm_achievable']:.1f} FLOPs/B, GQA={step1['gqa_ratio']}x)."
    ]
    if not top_reports:
        tips.append("No feasible Attention config found; try smaller block_m/block_n or q_in_vgpr=False.")
        return tips
    best = top_reports[0]
    c, p, wg = best["config"], best["pipeline"], best["workgroup"]
    tips.append(
        f"Sorted pipe balance: {_format_pipes(p['ranked_pipes'])} "
        f"(exp2={p['valu_breakdown']['exp2_cycles']:.0f} cyc, rec={p['recommended_schedule_pattern']})."
    )
    if step1["v_shared_no_reload"]:
        tips.append("MLA / shared-KV mode active (v_dtype='none'): V contributes 0 bytes to HBM/L2/LDS/VMEM.")
    if wg["grid"]["gqa_packed_heads"] > 1:
        tips.append(f"GQA packing packs {wg['grid']['gqa_packed_heads']} Q-heads into block_m={c['block_m']} to amortize KV loads.")
    if c["split_kv"] > 1:
        tips.append(f"FlashDecoding split_kv={c['split_kv']} saturates CUs (CU util={wg['cu_mapping']['cu_utilization'] * 100:.0f}%).")
    if step1["causal"]:
        tips.append(f"Causal schedule '{c['causal_schedule']}': imbalance factor = {wg['kv_loop']['causal_imbalance_factor']:.2f}x.")
    return tips



def optimize_attention(
    problem: AttentionProblemSpec,
    arch: str = "gfx950",
    top_k: int = 5,
    coarse_keep: int = 20,
    hw_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the 4-step regime-guided multi-factor Attention optimizer using analysis JSON."""
    spec = hw_spec if hw_spec is not None else load_spec(arch)
    dt = resolve_attention_dtypes(problem, spec)

    probe = AttentionKernelConfig(block_m=64, block_n=64)
    probe_roof = analyze_attention_roofline(problem, probe, spec)
    regime = probe_roof["problem_regime"]

    step1 = {
        "problem_regime": regime,
        "gqa_ratio": problem.gqa_ratio,
        "is_cross_attention": problem.is_cross_attention,
        "causal": problem.causal,
        "causal_active_fraction": probe_roof["causal_active_fraction"],
        "q_dtype": dt["q_dtype"],
        "k_dtype": dt["k_dtype"],
        "v_dtype": dt["v_dtype"],
        "mfma_dtype": dt["mfma_dtype"],
        "out_dtype": dt["out_dtype"],
        "v_shared_no_reload": dt["v_dtype"] == "none",
        "problem_ai": probe_roof["arithmetic_intensity"]["problem_flops_per_byte"],
        "ridge_hbm_achievable": probe_roof["ridge_points"]["hbm_achievable"],
        "ideal_roofline_tflops": probe_roof["ideal_roofline"]["roofline_tflops"],
        "ideal_roofline_time_us": probe_roof["ideal_roofline"]["roofline_time_us"],
    }

    coarse_cfgs = generate_attention_coarse_candidates(problem, spec, regime)
    coarse_scored: List[Tuple[float, AttentionKernelConfig, Dict[str, Any]]] = []
    for cfg in coarse_cfgs:
        rep = analyze_attention(problem, cfg, hw_spec=spec)
        if rep["summary"]["feasible"]:
            coarse_scored.append((_score_report(rep, regime), cfg, rep))
    coarse_scored.sort(key=lambda item: item[0], reverse=True)

    seeds: List[AttentionKernelConfig] = []
    seen = set()
    for _, cfg, _ in coarse_scored:
        key = (cfg.block_m, cfg.block_n, cfg.waves_m, cfg.waves_n, cfg.waves_d, cfg.wgs_per_cu, cfg.split_kv, cfg.q_in_vgpr)
        if key not in seen:
            seen.add(key)
            seeds.append(cfg)
            if len(seeds) >= coarse_keep:
                break

    refined_scored: List[Tuple[float, Dict[str, Any]]] = []
    for seed in seeds:
        for rcfg in generate_attention_refined_candidates(seed, problem, spec, dt["q_bytes"], dt["k_bytes"], dt["v_bytes"]):
            rep = analyze_attention(problem, rcfg, hw_spec=spec)
            if rep["summary"]["feasible"]:
                refined_scored.append((_score_report(rep, regime), rep))
    refined_scored.sort(key=lambda item: item[0], reverse=True)

    top_reports: List[Dict[str, Any]] = []
    seen_div = set()
    for _, rep in refined_scored:
        c = rep["config"]
        dkey = (c["block_m"], c["block_n"], c["waves_m"], c["waves_n"], c["waves_d"], c["wgs_per_cu"], c["split_kv"], c["q_in_vgpr"])
        if dkey in seen_div:
            continue
        seen_div.add(dkey)
        top_reports.append(rep)
        if len(top_reports) >= top_k:
            break

    top_entries = [
        {"rank": i + 1, "rationale": _build_rationale(r), "config": r["config"], "summary": r["summary"], "analysis": r}
        for i, r in enumerate(top_reports)
    ]

    best_pipe = top_reports[0]["pipeline"] if top_reports else None
    step2 = {
        "focus": "kv_bandwidth_and_split_kv" if regime == "memory_bound" else "mfma_vs_softmax_exp2_overlap",
        "best_split_kv": top_reports[0]["config"]["split_kv"] if top_reports else None,
        "best_causal_schedule": top_reports[0]["config"]["causal_schedule"] if top_reports else None,
        "best_resolved_lds_mode": top_reports[0]["summary"]["resolved_lds_mode"] if top_reports else None,
        "best_ranked_pipes": best_pipe["ranked_pipes"] if best_pipe else None,
        "best_schedule_pattern": best_pipe["recommended_schedule_pattern"] if best_pipe else None,
    }

    return {
        "schema_version": "1.1",
        "workload_type": "attention_fwd",
        "arch": {"name": spec["name"], "sku": spec.get("sku", spec["name"]), "arch_family": spec.get("arch_family", "unknown"), "num_cus": spec["num_cus"], "num_xcds": spec["num_xcds"]},
        "problem": problem.to_dict(),
        "candidates_evaluated": len(coarse_cfgs) + len(refined_scored),
        "feasible_coarse_candidates": len(coarse_scored),
        "step1_regime": step1,
        "step2_strategy": step2,
        "top_configs": top_entries,
        "search_space_guidance": _derive_bounds(top_reports),
        "agent_guidance": _build_guidance(step1, top_reports),
    }

