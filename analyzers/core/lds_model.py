"""Shared LDS bank-conflict and direct-to-LDS VMEM issue primitives."""

from __future__ import annotations

import math
from typing import Any, Dict


def estimate_bank_conflict_factor(
    inner_dim: int,
    elem_bytes: float,
    banks: int,
    bank_width: int,
    lds_swizzle: bool,
) -> float:
    """Estimate LDS bank conflict multiplier (1.0 = conflict-free)."""
    if lds_swizzle or elem_bytes <= 0.0:
        return 1.0
    row_bytes = int(round(inner_dim * elem_bytes))
    bank_span = banks * bank_width
    if row_bytes <= 0:
        return 1.0
    g = math.gcd(row_bytes, bank_span)
    if row_bytes % bank_span == 0:
        return 2.0
    if g >= bank_span // 2:
        return 1.5
    if g >= bank_span // 4:
        return 1.25
    return 1.0


def compute_vmem_issue_cycles(
    d2lds_bytes_per_wg: float,
    vgpr_load_bytes_per_wg: float,
    wgs_per_cu: int,
    hw_spec: Dict[str, Any],
) -> tuple[float, int]:
    """Return (vmem_issue_cycles_per_cu, direct_to_lds_bytes_per_lane).

    CDNA3 (gfx942) buffer_load_dword ... lds moves 4 B/lane (256 B/inst),
    whereas CDNA4 (gfx950) buffer_load_dwordx4 ... lds moves 16 B/lane (1024 B/inst).
    """
    wave_size = int(hw_spec["wavefront_size"])
    simds_per_cu = int(hw_spec["simds_per_cu"])
    d2lds_b_lane = int(hw_spec["lds"].get("direct_to_lds_bytes_per_lane", 16))
    d2lds_b_inst = wave_size * d2lds_b_lane
    mem = hw_spec["mem"]
    vgpr_b_inst = wave_size * mem.get("vgpr_load_bytes_per_lane", 16)

    insts_cu = wgs_per_cu * (
        math.ceil(d2lds_bytes_per_wg / d2lds_b_inst) + math.ceil(vgpr_load_bytes_per_wg / vgpr_b_inst)
    )
    return (insts_cu * mem.get("issue_cycles_per_wave", 4)) / simds_per_cu, d2lds_b_lane


def reduction_cycles(partial_bytes: float, hw_spec: Dict[str, Any]) -> float:
    """Each partial is written to LDS and read once, potentially at different rates."""
    lds = hw_spec["lds"]
    read_bw = lds["bytes_per_cycle_per_cu"]
    return partial_bytes / read_bw + partial_bytes / lds.get("write_bytes_per_cycle_per_cu", read_bw)
