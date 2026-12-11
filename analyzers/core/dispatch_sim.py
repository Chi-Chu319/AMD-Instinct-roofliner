"""Windowed multi-round XCD hardware dispatch simulator with @lru_cache memoization.

Calls pure remappers from `analyzers.core.remappers` to build `rounds[r][xcd]` sub-arrays
for consecutive dispatch rounds (default 2 rounds: Round 0 + Round 1) and computes exact
set-based spatial (intra-round) and temporal (Round 0 -> Round 1 carryover) statistics.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List

from analyzers.core.remappers import remap_attn_hw_slot, remap_gemm_hw_slot


@lru_cache(maxsize=4096)
def simulate_gemm_dispatch(
    num_pid_m: int,
    num_pid_n: int,
    window_m: int,
    chunk_size: int,
    num_xcds: int,
    slots_per_xcd: int,
    num_rounds: int = 2,
    serpentine: bool = False,
) -> Dict[str, Any]:
    """Simulate up to `num_rounds` consecutive GEMM dispatch waves across `num_xcds` XCDs.

    Cached by pure integer grid + (W, C) + XCD geometry (~80-140 unique keys across a
    2,000-config grid search -> >90% cache hit rate).
    """
    nm = max(1, num_pid_m)
    nn = max(1, num_pid_n)
    w = max(1, min(window_m, nm))
    c = max(1, chunk_size)
    nx = max(1, num_xcds)
    slots = max(1, slots_per_xcd)
    n_rnd = max(1, num_rounds)

    rounds_m_sets: List[List[set[int]]] = []
    rounds_n_sets: List[List[set[int]]] = []
    rounds_wgs: List[List[int]] = []

    for r in range(n_rnd):
        r_ms: List[set[int]] = []
        r_ns: List[set[int]] = []
        r_cnts: List[int] = []
        base_slot = r * slots
        for x in range(nx):
            ms: set[int] = set()
            ns: set[int] = set()
            cnt = 0
            for off in range(slots):
                coord = remap_gemm_hw_slot(
                    x, base_slot + off, nm, nn, w, c, nx, serpentine=serpentine
                )
                if coord is None:
                    break
                ms.add(coord[0])
                ns.add(coord[1])
                cnt += 1
            r_ms.append(ms)
            r_ns.append(ns)
            r_cnts.append(cnt)
        if sum(r_cnts) == 0:
            break
        rounds_m_sets.append(r_ms)
        rounds_n_sets.append(r_ns)
        rounds_wgs.append(r_cnts)

    if not rounds_wgs:
        return {
            "window_m": w, "chunk_size": c, "rounds_simulated": 0,
            "avg_u_m_per_xcd": 1.0, "avg_u_n_per_xcd": 1.0,
            "u_m_chip": 1, "u_n_chip": 1,
            "spatial_l2_a": 0.0, "spatial_l2_b": 0.0,
            "spatial_l3_a": 0.0, "spatial_l3_b": 0.0,
            "l2_carry_a": 0.0, "l2_carry_b": 0.0,
            "l3_carry_a": 0.0, "l3_carry_b": 0.0,
            "xcd_locality_avg": 0.0, "llc_coherence_avg": 0.0,
        }

    m0_sets, n0_sets, w0_cnts = rounds_m_sets[0], rounds_n_sets[0], rounds_wgs[0]
    active_xcds = sum(1 for k in w0_cnts if k > 0) or 1
    sum_w0 = sum(w0_cnts)
    sum_um0 = sum(len(s) for s in m0_sets)
    sum_un0 = sum(len(s) for s in n0_sets)
    chip_m0: set[int] = set().union(*m0_sets)
    chip_n0: set[int] = set().union(*n0_sets)

    spatial_l2_a = max(0.0, 1.0 - sum_um0 / sum_w0) if sum_w0 > 0 else 0.0
    spatial_l2_b = max(0.0, 1.0 - sum_un0 / sum_w0) if sum_w0 > 0 else 0.0
    spatial_l3_a = max(0.0, 1.0 - len(chip_m0) / sum_um0) if sum_um0 > 0 else 0.0
    spatial_l3_b = max(0.0, 1.0 - len(chip_n0) / sum_un0) if sum_un0 > 0 else 0.0

    l2_carry_a = l2_carry_b = l3_carry_a = l3_carry_b = 0.0
    if len(rounds_wgs) >= 2:
        m1_sets, n1_sets = rounds_m_sets[1], rounds_n_sets[1]
        sum_um1 = sum(len(s) for s in m1_sets)
        sum_un1 = sum(len(s) for s in n1_sets)
        if sum_um1 > 0:
            l2_carry_a = sum(len(m0_sets[x] & m1_sets[x]) for x in range(nx)) / sum_um1
        if sum_un1 > 0:
            l2_carry_b = sum(len(n0_sets[x] & n1_sets[x]) for x in range(nx)) / sum_un1
        chip_m1: set[int] = set().union(*m1_sets)
        chip_n1: set[int] = set().union(*n1_sets)
        if chip_m1:
            l3_carry_a = len(chip_m0 & chip_m1) / len(chip_m1)
        if chip_n1:
            l3_carry_b = len(chip_n0 & chip_n1) / len(chip_n1)

    xcd_loc_avg = max(0.0, 1.0 - ((sum_um0 + sum_un0) / (2.0 * sum_w0))) if sum_w0 > 0 else 0.0
    llc_coh_avg = (
        max(0.0, 1.0 - ((len(chip_m0) + len(chip_n0)) / (sum_um0 + sum_un0)))
        if (sum_um0 + sum_un0) > 0
        else 0.0
    )

    return {
        "window_m": w,
        "chunk_size": c,
        "rounds_simulated": len(rounds_wgs),
        "avg_u_m_per_xcd": sum_um0 / active_xcds,
        "avg_u_n_per_xcd": sum_un0 / active_xcds,
        "u_m_chip": len(chip_m0),
        "u_n_chip": len(chip_n0),
        "spatial_l2_a": spatial_l2_a,
        "spatial_l2_b": spatial_l2_b,
        "spatial_l3_a": spatial_l3_a,
        "spatial_l3_b": spatial_l3_b,
        "l2_carry_a": l2_carry_a,
        "l2_carry_b": l2_carry_b,
        "l3_carry_a": l3_carry_a,
        "l3_carry_b": l3_carry_b,
        "xcd_locality_avg": xcd_loc_avg,
        "llc_coherence_avg": llc_coh_avg,
    }
@lru_cache(maxsize=4096)
def simulate_attention_dispatch(
    total_kv_heads: int,
    q_groups_per_kv: int,
    num_q_blocks: int,
    split_kv: int,
    schedule: str,
    num_xcds: int,
    slots_per_xcd: int,
    num_rounds: int = 2,
) -> Dict[str, Any]:
    """Simulate consecutive Attention dispatch waves and count exact per-XCD KV-head reuse."""
    nx = max(1, num_xcds)
    slots = max(1, slots_per_xcd)
    n_rnd = max(1, num_rounds)

    rounds_kv_sets: List[List[set[int]]] = []
    rounds_wgs: List[List[int]] = []

    for r in range(n_rnd):
        r_kvs: List[set[int]] = []
        r_cnts: List[int] = []
        base_slot = r * slots
        for x in range(nx):
            kvs: set[int] = set()
            cnt = 0
            for off in range(slots):
                coord = remap_attn_hw_slot(
                    x,
                    base_slot + off,
                    total_kv_heads,
                    q_groups_per_kv,
                    num_q_blocks,
                    split_kv,
                    schedule,
                    nx,
                    slots,
                )
                if coord is None:
                    break
                kvs.add(coord[0])
                cnt += 1
            r_kvs.append(kvs)
            r_cnts.append(cnt)
        if sum(r_cnts) == 0:
            break
        rounds_kv_sets.append(r_kvs)
        rounds_wgs.append(r_cnts)

    if not rounds_wgs:
        return {
            "rounds_simulated": 0,
            "avg_kv_heads_per_xcd": 1.0,
            "u_kv_chip": 1,
            "q_blocks_per_kv_on_xcd": 1.0,
            "spatial_l2_kv": 0.0,
            "spatial_l3_kv": 0.0,
            "l2_carry_kv": 0.0,
            "l3_carry_kv": 0.0,
            "xcd_kv_locality": 1.0,
        }

    kv0_sets, w0_cnts = rounds_kv_sets[0], rounds_wgs[0]
    active_xcds = sum(1 for k in w0_cnts if k > 0) or 1
    sum_w0 = sum(w0_cnts)
    sum_ukv0 = sum(len(s) for s in kv0_sets)
    chip_kv0: set[int] = set().union(*kv0_sets)

    # Spatial L2 reuse: fraction of WGs on an XCD sharing an already-fetched KV head on that XCD
    spatial_l2_kv = max(0.0, 1.0 - sum_ukv0 / sum_w0) if sum_w0 > 0 else 0.0
    # Cross-XCD L3 reuse: fraction of per-XCD KV-head fetches that overlap across XCDs
    spatial_l3_kv = max(0.0, 1.0 - len(chip_kv0) / sum_ukv0) if sum_ukv0 > 0 else 0.0
    # Exact KV locality: 1.0 when each KV head lives on 1 XCD (len(chip_kv0) == sum_ukv0),
    # drops cleanly to 1/k when each KV head is fragmented across k XCDs!
    xcd_kv_loc = (len(chip_kv0) / sum_ukv0) if sum_ukv0 > 0 else 1.0

    l2_carry_kv = 0.0
    l3_carry_kv = 0.0
    if len(rounds_wgs) >= 2:
        kv1_sets = rounds_kv_sets[1]
        sum_ukv1 = sum(len(s) for s in kv1_sets)
        if sum_ukv1 > 0:
            l2_carry_kv = sum(len(kv0_sets[x] & kv1_sets[x]) for x in range(nx)) / sum_ukv1
        chip_kv1: set[int] = set().union(*kv1_sets)
        if chip_kv1:
            l3_carry_kv = len(chip_kv0 & chip_kv1) / len(chip_kv1)

    return {
        "rounds_simulated": len(rounds_wgs),
        "avg_kv_heads_per_xcd": sum_ukv0 / active_xcds,
        "u_kv_chip": len(chip_kv0),
        "q_blocks_per_kv_on_xcd": sum_w0 / max(1, sum_ukv0),
        "spatial_l2_kv": spatial_l2_kv,
        "spatial_l3_kv": spatial_l3_kv,
        "l2_carry_kv": l2_carry_kv,
        "l3_carry_kv": l3_carry_kv,
        "xcd_kv_locality": xcd_kv_loc,
    }
