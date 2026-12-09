"""Shared CDNA3/CDNA4 MFMA instruction selection primitive."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def select_mfma_shape(
    dtype_spec: Dict[str, Any],
    wave_m: float,
    wave_n: float,
    wave_k: float,
    preferred_m: Optional[int] = None,
) -> Tuple[Dict[str, int], bool]:
    """Select the highest-throughput MFMA shape cleanly dividing (wave_m, wave_n, wave_k)."""
    candidates: List[Dict[str, int]] = dtype_spec["mfma"]
    if preferred_m is not None:
        filtered = [c for c in candidates if c["m"] == preferred_m]
        if filtered:
            candidates = filtered

    valid = [
        c
        for c in candidates
        if wave_m >= c["m"]
        and wave_n >= c["n"]
        and wave_k >= c["k"]
        and int(wave_m) == wave_m
        and int(wave_m) % c["m"] == 0
        and int(wave_n) == wave_n
        and int(wave_n) % c["n"] == 0
        and int(wave_k) == wave_k
        and int(wave_k) % c["k"] == 0
    ]
    if valid:
        valid.sort(
            key=lambda c: ((2 * c["m"] * c["n"] * c["k"]) / c["cycles"], c["k"], -c["m"]),
            reverse=True,
        )
        return dict(valid[0]), True

    fallback = min(candidates, key=lambda c: (c["m"] * c["n"], c["k"]))
    return dict(fallback), False
