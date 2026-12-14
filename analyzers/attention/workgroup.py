"""Attention workgroup grid, GQA packing, Split-KV, and causal XCD-per-head balancing."""

from __future__ import annotations

from functools import lru_cache
from math import gcd
from typing import Any, Dict, List, Tuple

from analyzers.attention.roofline import resolve_gqa_pack_heads
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.remappers import zigzag_pairs
from analyzers.core.roofline import split_reduction
from specs.loader import max_waves_per_wg, resolve_attention_dtypes
from utils import cdiv


@lru_cache(maxsize=1024)
def kv_tile_profile(sq: int, skv: int, bm: int, bn: int, splits: int, causal: bool) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """KV iterations and unpadded row coverage per (split, Q block)."""
    width = cdiv(skv, splits)
    visits = []
    rows = []
    for start in range(0, width * splits, width):
        size = max(0, min(width, skv - start))
        for q in range(0, sq, bm):
            # Bottom-right alignment; the last query determines the last visited KV tile.
            end = min(sq, q + bm) + skv - sq if causal else skv
            tiles = cdiv(max(0, min(size, end - start)), bn)
            visits.append(tiles)
            rows.append(min(size, tiles * bn))
    return tuple(visits), tuple(rows)


@lru_cache(maxsize=4096)
def _simulate_causal_xcd_balance(
    total_kv_heads: int,
    q_groups_per_kv: int,
    num_q_blocks: int,
    visits: Tuple[int, ...],
    causal_schedule: str,
    num_xcds: int,
    spi_chunk: int,
) -> Tuple[Tuple[float, ...], float, str]:
    """Memoized exact per-XCD causal KV-tile workload simulation across `num_xcds` XCDs."""
    # Whole heads have equal work; distribute only the remainder by PID.
    pinned = total_kv_heads // num_xcds if causal_schedule == "xcd_head_balanced" else 0
    xcd_work = [pinned * q_groups_per_kv * sum(visits)] * num_xcds
    groups = (total_kv_heads - pinned * num_xcds) * q_groups_per_kv
    if causal_schedule == "naive":
        remap_desc = f"none (SPI default: xcd = (pid // {spi_chunk}) % {num_xcds})"
        weights = visits
    else:
        spi_chunk = 1
        remap_desc = "zig-zag: symmetric Q pairs assigned round-robin to XCDs"
        if pinned:
            remap_desc = f"{pinned} whole KV heads per XCD (reverse_Q)" + (f"; remainder {remap_desc}" if groups else "")
        # One weight per assignment unit, not one per WG. Restart pairing at
        # each split boundary but continue the round-robin across streams.
        weights = tuple(
            sum(visits[start + q] for q in pair)
            for start in range(0, len(visits), num_q_blocks)
            for pair in zigzag_pairs(num_q_blocks)
        ) if groups else ()

    cycle = spi_chunk * num_xcds
    period = cycle // gcd(len(weights), cycle)
    copies, extra = divmod(groups, period)
    for group in range(min(groups, period)):
        base = group * len(weights)
        count = copies + (group < extra)
        for idx, weight in enumerate(weights):
            xcd_work[((base + idx) // spi_chunk) % num_xcds] += count * weight

    mean_xcd = sum(xcd_work) / max(1, num_xcds)
    ratios = tuple(round(w / mean_xcd, 3) if mean_xcd > 0 else 1.0 for w in xcd_work)
    xcd_imb = max(ratios) if ratios else 1.0
    return ratios, xcd_imb, remap_desc


def analyze_attention_workgroup(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    hw_spec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute Attention WG grid, GQA packing, Split-KV overhead, and causal load balance."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    acc_b, out_b = dt["acc_bytes"], dt["out_bytes"]

    num_cus = int(hw_spec["num_cus"])
    num_xcds = int(hw_spec["num_xcds"])
    simds_per_cu = int(hw_spec["simds_per_cu"])
    reg = hw_spec["registers"]
    max_waves_cu_hw = int(reg["max_waves_per_simd"]) * simds_per_cu
    max_wgs_cu_hw = int(reg["max_wgs_per_cu"])

    pack_h = resolve_gqa_pack_heads(problem, config)
    q_groups_per_kv = problem.gqa_ratio // pack_h
    num_q_blocks = cdiv(problem.seqlen_q * pack_h, config.block_m)

    total_kv_heads = problem.batch * problem.num_kv_heads
    wgs_per_kv = q_groups_per_kv * num_q_blocks * config.split_kv
    total_wgs = total_kv_heads * wgs_per_kv

    waves_wg = config.waves_per_wg
    max_wgs_slots = min(max_wgs_cu_hw, max_waves_cu_hw // waves_wg)
    if waves_wg > max_waves_per_wg(hw_spec):
        max_wgs_slots = 0
    slots_ok = (waves_wg <= max_waves_cu_hw) and (config.wgs_per_cu <= max_wgs_slots)
    eff_wgs_cu = min(config.wgs_per_cu, max(1, max_wgs_slots), cdiv(total_wgs, num_cus))

    concurrent_wgs = num_cus * eff_wgs_cu
    rounds = cdiv(total_wgs, concurrent_wgs)
    last_wgs = cdiv(total_wgs - (rounds - 1) * concurrent_wgs, num_cus)
    quant_eff = total_wgs / (cdiv(total_wgs, num_cus) * num_cus)
    cu_util = min(1.0, total_wgs / num_cus)

    kv_per_split = cdiv(problem.seqlen_kv, config.split_kv)
    full_kv_iters = cdiv(kv_per_split, config.block_n)
    visits, rows = kv_tile_profile(problem.seqlen_q, problem.seqlen_kv, config.block_m,
                                   config.block_n, config.split_kv, problem.causal)
    avg_kv_iters = sum(visits) / len(visits)
    kv_rows = sum(rows)

    # Exact per-XCD causal KV-tile workload simulation across `num_xcds` XCDs.
    # Each Q-block q in [0, Q-1] does causal work proportional to its active KV tiles w(q).
    xcd_head_ok = total_kv_heads >= num_xcds
    cus_per_xcd = int(hw_spec.get("cus_per_xcd", max(1, num_cus // max(1, num_xcds))))
    spi_chunk = max(1, cus_per_xcd * eff_wgs_cu)
    if not problem.causal or problem.seqlen_q == 1:
        xcd_work_ratios = [1.0] * num_xcds
        causal_imb = 1.0
        remap_desc = "uniform work"
    else:
        ratios_tup, xcd_imb, remap_desc = _simulate_causal_xcd_balance(
            total_kv_heads=total_kv_heads,
            q_groups_per_kv=q_groups_per_kv,
            num_q_blocks=num_q_blocks,
            visits=visits,
            causal_schedule=config.causal_schedule,
            num_xcds=num_xcds,
            spi_chunk=spi_chunk,
        )
        xcd_work_ratios = list(ratios_tup)
        # Do not penalize idle XCDs twice: rounds already account for partial grids.
        longest = max(visits) / avg_kv_iters
        tail_imb = 1 + (longest - 1) / max(1, rounds * 0.5) if config.causal_schedule == "naive" else 1.0
        causal_imb = max(xcd_imb * quant_eff, tail_imb, longest / rounds)

    q_elems = problem.batch * problem.num_q_heads * problem.seqlen_q
    part_bytes = q_elems * config.split_kv * (problem.head_dim * acc_b + 4.0) if config.split_kv > 1 else 0.0

    warnings: List[str] = []
    if not slots_ok:
        warnings.append(f"Requested {config.wgs_per_cu} WGs/CU x {waves_wg} waves/WG exceeds CU or WG limit.")
    if total_wgs < num_cus:
        warnings.append(f"CU underutilization: {total_wgs} WGs for {num_cus} CUs ({cu_util * 100:.1f}%). Try split_kv > 1.")
    if problem.causal and config.causal_schedule == "naive" and causal_imb > 1.10:
        warnings.append(
            f"Causal straggler imbalance ({causal_imb:.2f}x) under 'naive'; "
            "compare 'zig_zag' for balance and 'xcd_head_balanced' for KV locality."
        )
    if config.causal_schedule == "xcd_head_balanced" and not xcd_head_ok and total_wgs < num_cus:
        warnings.append(f"B*Hkv={total_kv_heads} < {num_xcds} XCDs and {total_wgs} WGs < {num_cus} CUs: use split_kv.")

    return {
        "feasible": slots_ok,
        "grid": {
            "batch": problem.batch,
            "num_q_heads": problem.num_q_heads,
            "num_kv_heads": problem.num_kv_heads,
            "total_kv_heads": total_kv_heads,
            "gqa_packed_heads": pack_h,
            "q_groups_per_kv_head": q_groups_per_kv,
            "num_q_blocks": num_q_blocks,
            "split_kv": config.split_kv,
            "wgs_per_kv_head": wgs_per_kv,
            "total_wgs": total_wgs,
        },
        "waves": {
            "waves_m": config.waves_m,
            "waves_n": config.waves_n,
            "waves_d": config.waves_d,
            "waves_per_wg": waves_wg,
            "threads_per_wg": waves_wg * int(hw_spec["wavefront_size"]),
            "wave_tile_m": config.block_m / config.waves_m,
            "wave_tile_n": config.block_n / config.waves_n,
            "wave_tile_d": problem.head_dim / config.waves_d,
        },
        "cu_mapping": {
            "num_cus": num_cus,
            "num_xcds": num_xcds,
            "target_wgs_per_cu": config.wgs_per_cu,
            "active_wgs_per_cu": eff_wgs_cu,
            "last_round_wgs_per_cu": last_wgs,
            "max_wgs_per_cu_by_slots": max_wgs_slots,
            "concurrent_wgs_chip": concurrent_wgs,
            "dispatch_rounds": rounds,
            "cu_utilization": round(cu_util, 4),
            "wave_quantization_efficiency": round(quant_eff, 4),
        },
        "kv_loop": {
            "kv_per_split": kv_per_split,
            "full_kv_iters": full_kv_iters,
            "avg_kv_iters": avg_kv_iters,
            "kv_rows_per_q_group": kv_rows,
            "causal_schedule": config.causal_schedule,
            "xcd_remapping_scheme": remap_desc,
            "xcd_head_assignable": xcd_head_ok,
            "xcd_work_ratios": xcd_work_ratios,
            "min_xcd_work_ratio": min(xcd_work_ratios),
            "max_xcd_work_ratio": max(xcd_work_ratios),
            "causal_imbalance_factor": round(causal_imb, 3),
        },
        "split_kv": {
            "split_kv": config.split_kv,
            "partial_bytes": part_bytes,
            **split_reduction(part_bytes, q_elems * problem.head_dim * out_b, hw_spec),
        },
        "warnings": warnings,
    }
