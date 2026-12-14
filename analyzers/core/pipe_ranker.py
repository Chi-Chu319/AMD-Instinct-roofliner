"""Shared sorted 4-pipe ranking and HipKittens scheduling-pattern selector."""

from __future__ import annotations

from typing import Any, Dict, List

from analyzers.core.memory_model import compute_littles_law_hiding
from utils import cdiv


def schedule_pipes(
    rank: Dict[str, Any], mapping: Dict[str, Any], config: Any, hw_spec: Dict[str, Any],
    fragments: Dict[str, Any], uses_lds: bool, iterations: float, latency: float,
    tile_bytes: float, cu_bytes_per_cycle: float,
) -> tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    """Model overlap separately from raw pipe pressure, including a partial last round."""
    wgs = mapping["active_wgs_per_cu"]
    waves = config.waves_per_wg
    simds = hw_spec["simds_per_cu"]
    eligible = waves >= 8
    ping_pong = config.ping_pong and eligible
    loop_limit = max(1, cdiv(iterations, 1))

    def cost(active: int, dominant: float, secondary: float):
        hiding = compute_littles_law_hiding(dominant, active, config.num_stages, latency,
                                             tile_bytes, cu_bytes_per_cycle, loop_limit)
        stall = 1 + min(0.35, 0.5 * hiding.pop("unhidden_ratio"))
        if fragments["lds_latency_exposed"]:
            stall += 0.08
        contention = (0.06 if uses_lds else 0.03) * secondary / max(1.0, dominant)
        # Only credit ping-pong when there is a second substantial pipe to overlap.
        use_overlap = ping_pong and secondary >= 0.55 * dominant
        stall += contention * (0.35 if use_overlap else (0.65 if active >= 2 else 1.0))
        prologue = 1 + 0.5 * (hiding["useful_num_stages"] - 1) / max(1, iterations)
        return dominant * stall * prologue, hiding, stall, prologue

    dom = rank["dominant_cycles"]
    effective, hiding, stall, prologue = cost(wgs, dom, rank["secondary_cycles"])
    # Non-matrix work scales with WG count. MFMA runs in whole SIMD batches.
    tail = mapping["last_round_wgs_per_cu"]
    rounds = mapping["dispatch_rounds"]
    structural = dom * rounds
    scheduled = effective * rounds
    if tail < wgs:
        batches = cdiv(tail * waves, simds) / cdiv(wgs * waves, simds)
        tail_pipes = sorted((v * (batches if k == "mfma" else tail / wgs)
                             for k, v in rank["pipes"].items()), reverse=True)
        structural += tail_pipes[0] - dom
        scheduled += cost(tail, *tail_pipes[:2])[0] - effective

    warnings = []
    if config.ping_pong and not eligible:
        warnings.append(f"ping_pong requires >= 8 waves/WG (got {waves}).")
    if not hiding["vmem_latency_hidden"]:
        if hiding["loop_limited"]:
            warnings.append(f"VMEM latency exposed: only {loop_limit} useful stages; deeper prefetch cannot hide it.")
        else:
            warnings.append(f"VMEM latency ({latency:.0f} cyc) exposed; try {hiding['recommended_num_stages']} stages if resources permit.")
    if fragments["lds_latency_exposed"]:
        warnings.append("LDS read latency exposed: " + ("try double-buffering fragments."
                        if fragments["double_buffer_feasible"] else "a second fragment exceeds the register budget."))
    hiding.update(effective_vmem_latency_cycles=latency, num_stages=config.num_stages,
                  lds_latency_hidden=not fragments["lds_latency_exposed"])
    return {
        "ping_pong_requested": config.ping_pong, "ping_pong_eligible": eligible,
        "ping_pong_active": ping_pong, "stall_factor": round(stall, 4),
        "prologue_factor": round(prologue, 4),
        "structural_cycles_per_iteration": structural,
        "scheduled_cycles_per_iteration": scheduled,
        "mfma_utilization": round(rank["pipes"]["mfma"] / effective, 4) if effective else 0.0,
    }, hiding, warnings


def rank_four_pipes(
    mfma_cyc: float,
    vmem_cyc: float,
    lds_cyc: float,
    valu_cyc: float,
    waves_per_wg: int = 8,
) -> Dict[str, Any]:
    """Sort [mfma, vmem, lds, valu] descending and compute % of #1 and scheduling advice."""
    pipes = {
        "mfma": round(mfma_cyc, 2),
        "vmem": round(vmem_cyc, 2),
        "lds": round(lds_cyc, 2),
        "valu": round(valu_cyc, 2),
    }
    ranked = sorted(pipes.items(), key=lambda kv: kv[1], reverse=True)
    dom_pipe, dom_cyc = ranked[0]
    sec_pipe, sec_cyc = ranked[1]

    ranked_pipes: List[Dict[str, Any]] = [
        {
            "rank": idx + 1,
            "pipe": name,
            "cycles": cyc,
            "pct_of_first": round((cyc / dom_cyc) * 100.0, 1) if dom_cyc > 0 else 0.0,
        }
        for idx, (name, cyc) in enumerate(ranked)
    ]
    ratios_mfma = {k: round(v / mfma_cyc, 3) if mfma_cyc > 0 else 0.0 for k, v in pipes.items()}
    pipe_sum = max(1e-9, sum(pipes.values()))
    pipe_share = {k: round(v / pipe_sum, 3) for k, v in pipes.items()}

    sec_pct = ranked_pipes[1]["pct_of_first"]
    ping_pong = waves_per_wg >= 8 and sec_pct >= 55.0
    schedule_pattern = f"{waves_per_wg}_wave_{'ping_pong' if ping_pong else 'interleave'}"

    return {
        "pipes": pipes,
        "ranked_pipes": ranked_pipes,
        "dominant_pipe": dom_pipe,
        "dominant_cycles": dom_cyc,
        "secondary_pipe": sec_pipe,
        "secondary_cycles": sec_cyc,
        "ratios_to_mfma": ratios_mfma,
        "pipe_share": pipe_share,
        "recommended_schedule_pattern": schedule_pattern,
    }
