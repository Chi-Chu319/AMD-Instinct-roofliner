"""Attention workgroup grid, GQA packing, Split-KV, and causal XCD-per-head balancing."""

from __future__ import annotations

from functools import lru_cache
from math import gcd
from typing import Any, Dict, List, Tuple

from analyzers.attention.roofline import resolve_gqa_pack_heads
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from specs.loader import resolve_attention_dtypes
from utils import cdiv


def _accumulate_cyclic_pairs(
    xcd_work: List[float],
    pair_weights: List[float],
    h_count: int,
    num_xcds: int,
) -> None:
    """Distribute `h_count` identical copies of `pair_weights` cyclically across `num_xcds` in O(period)."""
    num_pairs = len(pair_weights)
    if h_count <= 0 or num_pairs <= 0:
        return
    period_h = num_xcds // gcd(num_pairs, num_xcds)
    full_cycles, rem_h = divmod(h_count, period_h)
    if full_cycles > 0:
        cyc_work = [0.0] * num_xcds
        for h in range(period_h):
            base = h * num_pairs
            for idx, pw in enumerate(pair_weights):
                cyc_work[(base + idx) % num_xcds] += pw
        for x in range(num_xcds):
            xcd_work[x] += cyc_work[x] * full_cycles
    for h in range(rem_h):
        base = h * num_pairs
        for idx, pw in enumerate(pair_weights):
            xcd_work[(base + idx) % num_xcds] += pw


@lru_cache(maxsize=4096)
def _simulate_causal_xcd_balance(
    total_kv_heads: int,
    q_groups_per_kv: int,
    num_q_blocks: int,
    split_kv: int,
    seqlen_q: int,
    q_offset: int,
    bm_seq: int,
    block_n: int,
    full_kv_iters: int,
    causal_schedule: str,
    num_xcds: int,
    spi_chunk: int,
) -> Tuple[Tuple[float, ...], float, str]:
    """Memoized exact per-XCD causal KV-tile workload simulation across `num_xcds` XCDs."""
    q_weights = [
        float(min(full_kv_iters, max(1, cdiv(min(seqlen_q, (q + 1) * bm_seq) + q_offset, block_n))))
        for q in range(num_q_blocks)
    ]
    h_total = total_kv_heads * q_groups_per_kv * split_kv
    xcd_work = [0.0] * num_xcds

    if causal_schedule == "naive":
        remap_desc = f"none (SPI default: xcd = (pid // {spi_chunk}) % {num_xcds})"
        cycle_wgs = spi_chunk * num_xcds
        period_h = cycle_wgs // gcd(num_q_blocks, cycle_wgs)
        full_cycles, rem_h = divmod(h_total, period_h)
        if full_cycles > 0:
            cyc_work = [0.0] * num_xcds
            for h in range(period_h):
                base = h * num_q_blocks
                for q, w in enumerate(q_weights):
                    cyc_work[((base + q) // spi_chunk) % num_xcds] += w
            for x in range(num_xcds):
                xcd_work[x] += cyc_work[x] * full_cycles
        for h in range(rem_h):
            base = h * num_q_blocks
            for q, w in enumerate(q_weights):
                xcd_work[((base + q) // spi_chunk) % num_xcds] += w

    elif causal_schedule == "zig_zag":
        remap_desc = f"symmetric_q_pair (pair q with Q-1-q across {num_xcds} XCDs)"
        pair_weights = [
            q_weights[i] + (q_weights[num_q_blocks - 1 - i] if i != num_q_blocks - 1 - i else 0.0)
            for i in range(cdiv(num_q_blocks, 2))
        ]
        _accumulate_cyclic_pairs(xcd_work, pair_weights, h_total, num_xcds)

    else:  # "xcd_head_balanced"
        whole_kv = (total_kv_heads // num_xcds) * num_xcds
        rem_kv = total_kv_heads - whole_kv
        tri_sum = sum(q_weights)
        per_kv_groups = q_groups_per_kv * split_kv
        if whole_kv > 0:
            per_xcd_whole = (whole_kv // num_xcds) * per_kv_groups * tri_sum
            for x in range(num_xcds):
                xcd_work[x] += per_xcd_whole
        if rem_kv > 0:
            pair_weights = [
                q_weights[i] + (q_weights[num_q_blocks - 1 - i] if i != num_q_blocks - 1 - i else 0.0)
                for i in range(cdiv(num_q_blocks, 2))
            ]
            _accumulate_cyclic_pairs(xcd_work, pair_weights, rem_kv * per_kv_groups, num_xcds)
        if rem_kv == 0:
            remap_desc = f"xcd = kv_head % {num_xcds} + reverse_Q (heavy-first per XCD)"
        elif whole_kv == 0:
            remap_desc = f"symmetric_q_fold (B*Hkv={total_kv_heads} < {num_xcds} XCDs: pair q & Q-1-q across XCDs)"
        else:
            remap_desc = (
                f"hybrid: {whole_kv} KV heads pinned (xcd=kv_head%{num_xcds}) + "
                f"{rem_kv} remainder head(s) symmetric_q_fold"
            )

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
    slots_ok = (waves_wg <= max_waves_cu_hw) and (config.wgs_per_cu <= max_wgs_slots)
    eff_wgs_cu = min(config.wgs_per_cu, max(1, max_wgs_slots))

    concurrent_wgs = num_cus * eff_wgs_cu
    rounds = cdiv(total_wgs, concurrent_wgs)
    quant_eff = total_wgs / (rounds * concurrent_wgs)
    cu_util = min(1.0, total_wgs / num_cus)

    kv_per_split = cdiv(problem.seqlen_kv, config.split_kv)
    full_kv_iters = cdiv(kv_per_split, config.block_n)
    causal_frac = problem.causal_active_fraction
    avg_kv_iters = max(1.0, full_kv_iters * causal_frac)

    # Exact per-XCD causal KV-tile workload simulation across `num_xcds` XCDs.
    # Each Q-block q in [0, Q-1] does causal work proportional to its active KV tiles w(q).
    xcd_head_ok = total_kv_heads >= num_xcds
    cus_per_xcd = int(hw_spec.get("cus_per_xcd", max(1, num_cus // max(1, num_xcds))))
    spi_chunk = max(1, cus_per_xcd * eff_wgs_cu)
    q_offset = max(0, problem.seqlen_kv - problem.seqlen_q)
    bm_seq = max(1, cdiv(config.block_m, pack_h))

    if not problem.causal or num_q_blocks <= 1 or causal_frac >= 0.95:
        xcd_work_ratios = [1.0] * num_xcds
        xcd_imb = 1.0
        causal_imb = 1.0
        remap_desc = "non_causal_or_single_q_block (uniform work)"
    else:
        ratios_tup, xcd_imb, remap_desc = _simulate_causal_xcd_balance(
            total_kv_heads=total_kv_heads,
            q_groups_per_kv=q_groups_per_kv,
            num_q_blocks=num_q_blocks,
            split_kv=config.split_kv,
            seqlen_q=problem.seqlen_q,
            q_offset=q_offset,
            bm_seq=bm_seq,
            block_n=config.block_n,
            full_kv_iters=full_kv_iters,
            causal_schedule=config.causal_schedule,
            num_xcds=num_xcds,
            spi_chunk=spi_chunk,
        )
        xcd_work_ratios = list(ratios_tup)
        # Forward-Q naive dispatch also suffers wave-front tail-round stragglers
        tail_imb = (
            1.0 + (1.0 / max(0.25, causal_frac) - 1.0) / max(1.0, rounds * 0.5)
            if config.causal_schedule == "naive"
            else 1.0
        )
        causal_imb = max(xcd_imb, tail_imb)

    hbm_bw = float(hw_spec["mem"]["bandwidth_bytes_per_sec"]) * float(
        hw_spec["mem"].get("achievable_bw_ratio", 0.80)
    )
    if config.split_kv > 1:
        q_elems = problem.batch * problem.num_q_heads * problem.seqlen_q
        part_bytes = q_elems * config.split_kv * (problem.head_dim * acc_b + 4.0)
        red_bytes = part_bytes + q_elems * problem.head_dim * out_b
        split_kv_us = ((part_bytes + red_bytes) / hbm_bw) * 1e6 + 3.0
    else:
        part_bytes = red_bytes = split_kv_us = 0.0

    warnings: List[str] = []
    if not slots_ok:
        warnings.append(f"Requested {config.wgs_per_cu} WGs/CU x {waves_wg} waves/WG exceeds CU limit.")
    if total_wgs < num_cus:
        warnings.append(f"CU underutilization: {total_wgs} WGs for {num_cus} CUs ({cu_util * 100:.1f}%). Try split_kv > 1.")
    if problem.causal and config.causal_schedule == "naive" and causal_imb > 1.10:
        warnings.append(
            f"Causal straggler imbalance ({causal_imb:.2f}x) under 'naive'; "
            f"use 'xcd_head_balanced' (assign head(s) per XCD) to eliminate causal load imbalance."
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
            "max_wgs_per_cu_by_slots": max_wgs_slots,
            "concurrent_wgs_chip": concurrent_wgs,
            "dispatch_rounds": rounds,
            "cu_utilization": round(cu_util, 4),
            "wave_quantization_efficiency": round(quant_eff, 4),
        },
        "kv_loop": {
            "kv_per_split": kv_per_split,
            "full_kv_iters": full_kv_iters,
            "avg_kv_iters": round(avg_kv_iters, 2),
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
            "reduction_bytes": red_bytes,
            "estimated_overhead_us": round(split_kv_us, 3),
        },
        "warnings": warnings,
    }
