"""Windowed multi-round XCD hardware dispatch simulator with @lru_cache memoization.

Computes bit-exact per-XCD spatial (intra-round) and temporal (Round 0 -> Round 1 carryover)
statistics equivalent to calling `remap_gemm_hw_slot` / `remap_attn_hw_slot` on every slot,
accelerated with O(num_chunks) interval geometry and Python integer bitmasks (`.bit_count()`).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Tuple


def _gemm_interval_masks(
    p_lo: int,
    p_hi: int,
    nm: int,
    nn: int,
    w: int,
    band_w: int,
    serpentine: bool,
) -> Tuple[int, int]:
    """Return bitmasks (m_mask, n_mask) for contiguous swizzled PIDs [p_lo, p_hi)."""
    m_mask = 0
    n_mask = 0
    p = p_lo
    while p < p_hi:
        band = p // band_w
        band_start = band * band_w
        m0 = band * w
        bh = nm - m0
        if bh > w:
            bh = w
        band_end = band_start + bh * nn
        seg_end = p_hi if p_hi < band_end else band_end

        u0 = p - band_start
        u1 = seg_end - 1 - band_start
        c0, r0 = divmod(u0, bh)
        c1, r1 = divmod(u1, bh)

        nc = c1 - c0 + 1
        if serpentine and (band & 1):
            n_mask |= ((1 << nc) - 1) << (nn - 1 - c1)
        else:
            n_mask |= ((1 << nc) - 1) << c0

        if c1 == c0:
            m_mask |= ((1 << (r1 - r0 + 1)) - 1) << (m0 + r0)
        elif c1 == c0 + 1 and (r1 + 1) < r0:
            m_mask |= (((1 << (bh - r0)) - 1) << (m0 + r0)) | (((1 << (r1 + 1)) - 1) << m0)
        else:
            m_mask |= ((1 << bh) - 1) << m0

        p = seg_end
    return m_mask, n_mask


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

    total = nm * nn
    band_w = w * nn

    rounds_m_masks: List[List[int]] = []
    rounds_n_masks: List[List[int]] = []
    rounds_wgs: List[List[int]] = []

    for r in range(n_rnd):
        r_ms: List[int] = []
        r_ns: List[int] = []
        r_cnts: List[int] = []
        base_slot = r * slots
        end_slot = base_slot + slots

        if c == 1:
            for x in range(nx):
                p_start = base_slot * nx + x
                if p_start >= total:
                    r_ms.append(0)
                    r_ns.append(0)
                    r_cnts.append(0)
                    continue
                p_stop = end_slot * nx + x
                if p_stop > total:
                    p_stop = total
                ms = 0
                ns = 0
                cnt = 0
                p = p_start
                while p < p_stop:
                    band = p // band_w
                    band_start = band * band_w
                    m0 = band * w
                    bh = nm - m0
                    if bh > w:
                        bh = w
                    band_end = band_start + bh * nn
                    seg_stop = p_stop if p_stop < band_end else band_end
                    rev = serpentine and ((band & 1) == 1)
                    while p < seg_stop:
                        in_band = p - band_start
                        col = in_band // bh
                        n_idx = (nn - 1 - col) if rev else col
                        m_idx = m0 + (in_band - col * bh)
                        ms |= 1 << m_idx
                        ns |= 1 << n_idx
                        cnt += 1
                        p += nx
                r_ms.append(ms)
                r_ns.append(ns)
                r_cnts.append(cnt)
        else:
            for x in range(nx):
                ms = 0
                ns = 0
                cnt = 0
                s = base_slot
                while s < end_slot:
                    chunk_idx, in_chunk = divmod(s, c)
                    rem_in_chunk = c - in_chunk
                    step = end_slot - s
                    if rem_in_chunk < step:
                        step = rem_in_chunk
                    p_lo = (chunk_idx * nx + x) * c + in_chunk
                    if p_lo >= total:
                        break
                    p_hi = p_lo + step
                    if p_hi > total:
                        p_hi = total
                    dm, dn = _gemm_interval_masks(p_lo, p_hi, nm, nn, w, band_w, serpentine)
                    ms |= dm
                    ns |= dn
                    cnt += p_hi - p_lo
                    if p_hi == total:
                        break
                    s += step
                r_ms.append(ms)
                r_ns.append(ns)
                r_cnts.append(cnt)

        if sum(r_cnts) == 0:
            break
        rounds_m_masks.append(r_ms)
        rounds_n_masks.append(r_ns)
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

    m0_masks, n0_masks, w0_cnts = rounds_m_masks[0], rounds_n_masks[0], rounds_wgs[0]
    active_xcds = sum(1 for k in w0_cnts if k > 0) or 1
    sum_w0 = sum(w0_cnts)
    sum_um0 = sum(m.bit_count() for m in m0_masks)
    sum_un0 = sum(n.bit_count() for n in n0_masks)
    chip_m0 = 0
    chip_n0 = 0
    for x in range(nx):
        chip_m0 |= m0_masks[x]
        chip_n0 |= n0_masks[x]
    u_m_chip = chip_m0.bit_count()
    u_n_chip = chip_n0.bit_count()

    spatial_l2_a = max(0.0, 1.0 - sum_um0 / sum_w0) if sum_w0 > 0 else 0.0
    spatial_l2_b = max(0.0, 1.0 - sum_un0 / sum_w0) if sum_w0 > 0 else 0.0
    spatial_l3_a = max(0.0, 1.0 - u_m_chip / sum_um0) if sum_um0 > 0 else 0.0
    spatial_l3_b = max(0.0, 1.0 - u_n_chip / sum_un0) if sum_un0 > 0 else 0.0

    l2_carry_a = l2_carry_b = l3_carry_a = l3_carry_b = 0.0
    if len(rounds_wgs) >= 2:
        m1_masks, n1_masks = rounds_m_masks[1], rounds_n_masks[1]
        sum_um1 = sum(m.bit_count() for m in m1_masks)
        sum_un1 = sum(n.bit_count() for n in n1_masks)
        if sum_um1 > 0:
            l2_carry_a = sum((m0_masks[x] & m1_masks[x]).bit_count() for x in range(nx)) / sum_um1
        if sum_un1 > 0:
            l2_carry_b = sum((n0_masks[x] & n1_masks[x]).bit_count() for x in range(nx)) / sum_un1
        chip_m1 = 0
        chip_n1 = 0
        for x in range(nx):
            chip_m1 |= m1_masks[x]
            chip_n1 |= n1_masks[x]
        u_m_chip1 = chip_m1.bit_count()
        u_n_chip1 = chip_n1.bit_count()
        if u_m_chip1 > 0:
            l3_carry_a = (chip_m0 & chip_m1).bit_count() / u_m_chip1
        if u_n_chip1 > 0:
            l3_carry_b = (chip_n0 & chip_n1).bit_count() / u_n_chip1

    xcd_loc_avg = max(0.0, 1.0 - ((sum_um0 + sum_un0) / (2.0 * sum_w0))) if sum_w0 > 0 else 0.0
    llc_coh_avg = (
        max(0.0, 1.0 - ((u_m_chip + u_n_chip) / (sum_um0 + sum_un0)))
        if (sum_um0 + sum_un0) > 0
        else 0.0
    )

    return {
        "window_m": w,
        "chunk_size": c,
        "rounds_simulated": len(rounds_wgs),
        "avg_u_m_per_xcd": sum_um0 / active_xcds,
        "avg_u_n_per_xcd": sum_un0 / active_xcds,
        "u_m_chip": u_m_chip,
        "u_n_chip": u_n_chip,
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
def _strided_head_mask(
    p_lo: int,
    p_last: int,
    stride: int,
    wgs_per_kv: int,
    head_offset: int = 0,
) -> int:
    """Bitmask of `head_offset + (p // wgs_per_kv)` for p = p_lo, p_lo + stride, ..., p_last."""
    if stride <= wgs_per_kv:
        h0 = head_offset + (p_lo // wgs_per_kv)
        h1 = head_offset + (p_last // wgs_per_kv)
        return ((1 << (h1 - h0 + 1)) - 1) << h0
    mask = 0
    for p in range(p_lo, p_last + 1, stride):
        mask |= 1 << (head_offset + (p // wgs_per_kv))
    return mask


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
    """Simulate consecutive Attention dispatch waves in O(num_xcds) using monotonic KV-head intervals."""
    nx = max(1, num_xcds)
    slots = max(1, slots_per_xcd)
    n_rnd = max(1, num_rounds)
    wgs_per_kv = max(1, q_groups_per_kv * num_q_blocks * split_kv)
    total_wgs = total_kv_heads * wgs_per_kv

    whole_kv = (total_kv_heads // nx) * nx
    rem_kv = total_kv_heads - whole_kv
    whole_slots = (whole_kv // nx) * wgs_per_kv
    rem_total = rem_kv * wgs_per_kv

    rounds_kv_masks: List[List[int]] = []
    rounds_wgs: List[List[int]] = []

    for r in range(n_rnd):
        if total_wgs <= 0:
            break
        r_kvs: List[int] = []
        r_cnts: List[int] = []
        base_slot = r * slots
        end_slot = base_slot + slots

        if schedule == "naive":
            for x in range(nx):
                p_lo = (r * nx + x) * slots
                if p_lo >= total_wgs:
                    r_kvs.append(0)
                    r_cnts.append(0)
                    continue
                p_hi = p_lo + slots
                if p_hi > total_wgs:
                    p_hi = total_wgs
                h0 = p_lo // wgs_per_kv
                h1 = (p_hi - 1) // wgs_per_kv
                r_kvs.append(((1 << (h1 - h0 + 1)) - 1) << h0)
                r_cnts.append(p_hi - p_lo)
        elif schedule == "zig_zag":
            for x in range(nx):
                p_lo = base_slot * nx + x
                if p_lo >= total_wgs:
                    r_kvs.append(0)
                    r_cnts.append(0)
                    continue
                s_last = (total_wgs - 1 - x) // nx
                if s_last >= end_slot:
                    s_last = end_slot - 1
                cnt = s_last - base_slot + 1
                p_last = s_last * nx + x
                r_kvs.append(_strided_head_mask(p_lo, p_last, nx, wgs_per_kv, 0))
                r_cnts.append(cnt)
        else:
            for x in range(nx):
                mask = 0
                cnt = 0
                if base_slot < whole_slots:
                    s1 = end_slot if end_slot < whole_slots else whole_slots
                    cnt += s1 - base_slot
                    h_idx0 = base_slot // wgs_per_kv
                    h_idx1 = (s1 - 1) // wgs_per_kv
                    for hi in range(h_idx0, h_idx1 + 1):
                        mask |= 1 << (hi * nx + x)
                if rem_kv > 0 and end_slot > whole_slots:
                    s2 = base_slot if base_slot > whole_slots else whole_slots
                    p_lo = (s2 - whole_slots) * nx + x
                    if p_lo < rem_total:
                        s_last = whole_slots + (rem_total - 1 - x) // nx
                        if s_last >= end_slot:
                            s_last = end_slot - 1
                        cnt += s_last - s2 + 1
                        p_last = (s_last - whole_slots) * nx + x
                        mask |= _strided_head_mask(p_lo, p_last, nx, wgs_per_kv, whole_kv)
                r_kvs.append(mask)
                r_cnts.append(cnt)

        if sum(r_cnts) == 0:
            break
        rounds_kv_masks.append(r_kvs)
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

    kv0_masks, w0_cnts = rounds_kv_masks[0], rounds_wgs[0]
    active_xcds = sum(1 for k in w0_cnts if k > 0) or 1
    sum_w0 = sum(w0_cnts)
    sum_ukv0 = sum(m.bit_count() for m in kv0_masks)
    chip_kv0 = 0
    for x in range(nx):
        chip_kv0 |= kv0_masks[x]
    u_kv_chip = chip_kv0.bit_count()

    # Spatial L2 reuse: fraction of WGs on an XCD sharing an already-fetched KV head on that XCD
    spatial_l2_kv = max(0.0, 1.0 - sum_ukv0 / sum_w0) if sum_w0 > 0 else 0.0
    # Cross-XCD L3 reuse: fraction of per-XCD KV-head fetches that overlap across XCDs
    spatial_l3_kv = max(0.0, 1.0 - u_kv_chip / sum_ukv0) if sum_ukv0 > 0 else 0.0
    # Exact KV locality: 1.0 when each KV head lives on 1 XCD (u_kv_chip == sum_ukv0),
    # drops cleanly to 1/k when each KV head is fragmented across k XCDs!
    xcd_kv_loc = (u_kv_chip / sum_ukv0) if sum_ukv0 > 0 else 1.0

    l2_carry_kv = 0.0
    l3_carry_kv = 0.0
    if len(rounds_wgs) >= 2:
        kv1_masks = rounds_kv_masks[1]
        sum_ukv1 = sum(m.bit_count() for m in kv1_masks)
        if sum_ukv1 > 0:
            l2_carry_kv = sum((kv0_masks[x] & kv1_masks[x]).bit_count() for x in range(nx)) / sum_ukv1
        chip_kv1 = 0
        for x in range(nx):
            chip_kv1 |= kv1_masks[x]
        u_kv_chip1 = chip_kv1.bit_count()
        if u_kv_chip1 > 0:
            l3_carry_kv = (chip_kv0 & chip_kv1).bit_count() / u_kv_chip1

    return {
        "rounds_simulated": len(rounds_wgs),
        "avg_kv_heads_per_xcd": sum_ukv0 / active_xcds,
        "u_kv_chip": u_kv_chip,
        "q_blocks_per_kv_on_xcd": sum_w0 / max(1, sum_ukv0),
        "spatial_l2_kv": spatial_l2_kv,
        "spatial_l3_kv": spatial_l3_kv,
        "l2_carry_kv": l2_carry_kv,
        "l3_carry_kv": l3_carry_kv,
        "xcd_kv_locality": xcd_kv_loc,
    }


@lru_cache(maxsize=4096)
def simulate_sorted_moe_dispatch(
    tile_expert_ids: Tuple[int, ...],
    num_pid_n: int,
    window_m: int,
    chunk_size: int,
    num_xcds: int,
    slots_per_xcd: int,
    num_rounds: int = 2,
    serpentine: bool = False,
) -> Dict[str, Any]:
    """Simulate a concatenated sorted-expert MoE grid `(len(tile_expert_ids), num_pid_n)`.

    A-tile reuse is keyed by `m_tile`; B-tile reuse is keyed by `(expert_id[m_tile], n)`
    so weight reuse only occurs across M-tiles belonging to the same expert.
    """
    nm = len(tile_expert_ids)
    nn = max(1, num_pid_n)
    if nm <= 0:
        return simulate_gemm_dispatch(1, nn, window_m, chunk_size, num_xcds, slots_per_xcd, num_rounds, serpentine)

    w = max(1, min(window_m, nm))
    c = max(1, chunk_size)
    nx = max(1, num_xcds)
    slots = max(1, slots_per_xcd)
    n_rnd = max(1, num_rounds)
    total = nm * nn
    band_w = w * nn

    rm_s: List[List[set[int]]] = []
    rb_s: List[List[set[int]]] = []
    re_s: List[List[set[int]]] = []
    rw_c: List[List[int]] = []

    for r in range(n_rnd):
        r_ms: List[set[int]] = []
        r_bs: List[set[int]] = []
        r_es: List[set[int]] = []
        r_cnts: List[int] = []
        base_slot = r * slots
        end_slot = base_slot + slots
        for x in range(nx):
            ms: set[int] = set()
            bs: set[int] = set()
            es: set[int] = set()
            cnt = 0
            s = base_slot
            while s < end_slot:
                if c == 1:
                    p_lo = s * nx + x
                    if p_lo >= total:
                        break
                    p_hi = p_lo + 1
                    step = 1
                else:
                    chunk_idx, in_chunk = divmod(s, c)
                    step = min(c - in_chunk, end_slot - s)
                    p_lo = (chunk_idx * nx + x) * c + in_chunk
                    if p_lo >= total:
                        break
                    p_hi = min(total, p_lo + step)
                p = p_lo
                while p < p_hi:
                    band = p // band_w
                    band_start = band * band_w
                    m0 = band * w
                    bh = min(w, nm - m0)
                    seg_end = min(p_hi, band_start + bh * nn)
                    rev = serpentine and ((band & 1) == 1)
                    while p < seg_end:
                        in_band = p - band_start
                        col = in_band // bh
                        n_idx = (nn - 1 - col) if rev else col
                        m_idx = m0 + (in_band - col * bh)
                        exp_id = tile_expert_ids[m_idx]
                        ms.add(m_idx)
                        bs.add(exp_id * nn + n_idx)
                        es.add(exp_id)
                        cnt += 1
                        p += 1
                if p_hi == total and c > 1:
                    break
                s += step
            r_ms.append(ms)
            r_bs.append(bs)
            r_es.append(es)
            r_cnts.append(cnt)
        if sum(r_cnts) == 0:
            break
        rm_s.append(r_ms)
        rb_s.append(r_bs)
        re_s.append(r_es)
        rw_c.append(r_cnts)

    if not rw_c:
        return {
            "window_m": w, "chunk_size": c, "rounds_simulated": 0,
            "avg_u_m_per_xcd": 1.0, "avg_u_b_per_xcd": 1.0, "avg_u_e_per_xcd": 1.0,
            "u_m_chip": 1, "u_b_chip": 1, "u_e_chip": 1,
            "spatial_l2_a": 0.0, "spatial_l2_b": 0.0,
            "spatial_l3_a": 0.0, "spatial_l3_b": 0.0,
            "l2_carry_a": 0.0, "l2_carry_b": 0.0,
            "l3_carry_a": 0.0, "l3_carry_b": 0.0,
            "xcd_locality_avg": 0.0, "llc_coherence_avg": 0.0,
        }

    m0_s, b0_s, e0_s, w0_c = rm_s[0], rb_s[0], re_s[0], rw_c[0]
    ax = sum(1 for k in w0_c if k > 0) or 1
    sw0 = sum(w0_c)
    sum_um0 = sum(len(s) for s in m0_s)
    sum_ub0 = sum(len(s) for s in b0_s)
    sum_ue0 = sum(len(s) for s in e0_s)
    cm0 = set().union(*m0_s)
    cb0 = set().union(*b0_s)
    ce0 = set().union(*e0_s)

    sp_l2_a = max(0.0, 1.0 - sum_um0 / sw0) if sw0 > 0 else 0.0
    sp_l2_b = max(0.0, 1.0 - sum_ub0 / sw0) if sw0 > 0 else 0.0
    sp_l3_a = max(0.0, 1.0 - len(cm0) / sum_um0) if sum_um0 > 0 else 0.0
    sp_l3_b = max(0.0, 1.0 - len(cb0) / sum_ub0) if sum_ub0 > 0 else 0.0

    l2_ca = l2_cb = l3_ca = l3_cb = 0.0
    if len(rw_c) >= 2:
        m1_s, b1_s = rm_s[1], rb_s[1]
        sum_um1 = sum(len(s) for s in m1_s)
        sum_ub1 = sum(len(s) for s in b1_s)
        if sum_um1 > 0:
            l2_ca = sum(len(m0_s[x] & m1_s[x]) for x in range(nx)) / sum_um1
        if sum_ub1 > 0:
            l2_cb = sum(len(b0_s[x] & b1_s[x]) for x in range(nx)) / sum_ub1
        cm1 = set().union(*m1_s)
        cb1 = set().union(*b1_s)
        if cm1:
            l3_ca = len(cm0 & cm1) / len(cm1)
        if cb1:
            l3_cb = len(cb0 & cb1) / len(cb1)

    xcd_loc = max(0.0, 1.0 - ((sum_um0 + sum_ub0) / (2.0 * sw0))) if sw0 > 0 else 0.0
    llc_coh = max(0.0, 1.0 - ((len(cm0) + len(cb0)) / (sum_um0 + sum_ub0))) if (sum_um0 + sum_ub0) > 0 else 0.0

    return {
        "window_m": w, "chunk_size": c, "rounds_simulated": len(rw_c),
        "avg_u_m_per_xcd": sum_um0 / ax, "avg_u_b_per_xcd": sum_ub0 / ax, "avg_u_e_per_xcd": sum_ue0 / ax,
        "u_m_chip": len(cm0), "u_b_chip": len(cb0), "u_e_chip": len(ce0),
        "spatial_l2_a": sp_l2_a, "spatial_l2_b": sp_l2_b,
        "spatial_l3_a": sp_l3_a, "spatial_l3_b": sp_l3_b,
        "l2_carry_a": l2_ca, "l2_carry_b": l2_cb, "l3_carry_a": l3_ca, "l3_carry_b": l3_cb,
        "xcd_locality_avg": xcd_loc, "llc_coherence_avg": llc_coh,
    }
