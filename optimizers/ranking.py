"""Common, throughput-first selection from analyzer reports."""

from dataclasses import replace
from typing import Any, Dict


def rank_key(report: Dict[str, Any], *, structural: bool = False) -> tuple:
    """Use resource metrics only to break ties, not as extra throughput bonuses."""
    summary = report["summary"]
    throughput = summary["structural_tflops" if structural else "estimated_tflops"]
    return (throughput, report["cache"]["memory_hierarchy"]["frac_l2"],
            summary["max_wgs_per_cu"], -report["registers"]["per_wave"]["vgprs_total"],
            -report["config"]["num_stages"], -report["config"]["wgs_per_cu"])


def pipeline_guidance(report: Dict[str, Any]) -> str:
    mapping = report["workgroup"]["cu_mapping"]
    hiding = report["pipeline"]["latency_hiding"]
    plan = report["registers"]["fragment_buffering"]
    fragments = ", ".join(f"{name.upper()}={count}" for name, count in plan["buffers_per_product"].items())
    return (
        f"Grid covers {mapping['cu_utilization']:.1%} of CUs; up to {mapping['active_wgs_per_cu']} active WG/CU. "
        f"Bottleneck: {report['summary']['primary_bottleneck']}. "
        f"Global prefetch: {hiding['useful_num_stages']} useful stage(s); "
        f"LDS fragment buffers: {fragments} "
        f"({plan['single_buffer_vgprs']} VGPRs single, {plan['double_buffer_vgprs']} with eligible fragments doubled)."
    )


def search(coarse, analyze, refine, coarse_keep: int, top_k: int):
    """Keep one refinement per structure; never use minimum-buffer stalls to prune."""
    if top_k < 1 or coarse_keep < 1:
        raise ValueError("top_k and coarse_keep must be positive")
    seeds = []
    evaluated = feasible = 0
    for cfg in coarse:
        report = analyze(cfg)
        evaluated += 1
        if not report["summary"]["feasible"]:
            continue
        feasible += 1
        # A higher occupancy target cannot create work. Keep the lowest
        # enumerated target that reaches each active occupancy.
        active = report["workgroup"]["cu_mapping"]["active_wgs_per_cu"]
        seeds.append((rank_key(report, structural=True), cfg, active))
    seeds.sort(key=lambda item: item[0], reverse=True)

    seen = set()
    winners = []
    for _, seed, active in seeds:
        seed = replace(seed, wgs_per_cu=active)
        key = tuple(vars(seed).items())
        if key in seen:
            continue
        seen.add(key)
        best = None
        for cfg in refine(seed):
            report = analyze(cfg)
            evaluated += 1
            if report["summary"]["feasible"] and (best is None or rank_key(report) > rank_key(best)):
                best = report
        if best is not None:
            winners.append(best)
        if len(winners) == coarse_keep:
            break
    return sorted(winners, key=rank_key, reverse=True)[:top_k], evaluated, feasible


def compare_stages(best: Dict[str, Any], neighbor: Dict[str, Any]) -> str:
    """Explain a controlled change in global prefetch depth, using actual reports."""
    stages = best["config"]["num_stages"]
    other = neighbor["config"]["num_stages"]
    if not neighbor["summary"]["feasible"]:
        failed = [name for name in ("registers", "lds", "workgroup") if not neighbor[name]["feasible"]]
        return f"At the same tile and occupancy, {other} stages exceed the {', '.join(failed)} budget."
    ratio = neighbor["summary"]["estimated_tflops"] / best["summary"]["estimated_tflops"]
    regs = [r["registers"]["per_wave"]["vgprs_total"] for r in (best, neighbor)]
    lds = [r["lds"]["capacity"]["per_wg_lds_bytes"] / 1024 for r in (best, neighbor)]
    return (f"Changing only num_stages {stages} -> {other}: {ratio - 1:+.1%} modeled throughput, "
            f"{regs[0]} -> {regs[1]} VGPRs/wave, {lds[0]:g} -> {lds[1]:g} KiB LDS/WG.")