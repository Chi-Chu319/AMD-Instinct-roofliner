"""Shared sorted 4-pipe ranking and HipKittens scheduling-pattern selector."""

from __future__ import annotations

from typing import Any, Dict, List


def rank_four_pipes(
    mfma_cyc: float,
    vmem_cyc: float,
    lds_cyc: float,
    valu_cyc: float,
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
    schedule_pattern = "8_wave_ping_pong" if sec_pct >= 55.0 else "4_wave_interleave"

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
