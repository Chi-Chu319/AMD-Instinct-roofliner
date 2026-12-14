"""Pure kernel-identical PID remapping functions (hw_pid -> logical coordinates).

Each remapper mirrors the exact integer arithmetic executed inside HipKittens / Triton /
CK / ASM kernels on CDNA3/CDNA4 multi-XCD GPUs.
"""

from __future__ import annotations

from functools import lru_cache
from math import gcd
from typing import Optional, Tuple


def resolve_gemm_wc(
    policy: str,
    group_size_m: int,
    chunk_size: int,
    num_pid_m: int,
) -> Tuple[int, int]:
    """Map any GEMM traversal policy onto its exact unified (W, C) parameterization.

    - row_major   -> (W=1, C=1)
    - col_major   -> (W=num_pid_m, C=1)
    - swizzle_m   -> (W=group_size_m, C=1)
    - xcd_chunked -> (W=group_size_m, C=chunk_size)
    """
    m_max = max(1, num_pid_m)
    if policy == "row_major":
        return 1, 1
    if policy == "col_major":
        return m_max, 1
    if policy == "swizzle_m":
        return max(1, min(group_size_m, m_max)), 1
    return max(1, min(group_size_m, m_max)), max(1, chunk_size)


def remap_gemm_pid_xcd(
    xcd: int,
    local_slot: int,
    chunk_size: int,
    num_xcds: int,
) -> int:
    """HipKittens Algorithm 1 XCD chunk remapper: (xcd, local_slot) -> swizzled linear pid.

    When chunk_size == 1, reduces identically to hardware round-robin:
        swiz_pid = local_slot * num_xcds + xcd
    """
    c = max(1, chunk_size)
    return ((local_slot // c) * num_xcds + xcd) * c + (local_slot % c)


def swizzled_pid_to_mn(
    swiz_pid: int,
    num_pid_m: int,
    num_pid_n: int,
    window_m: int,
    serpentine: bool = False,
) -> Optional[Tuple[int, int]]:
    """Convert a swizzled linear PID into 2D tile coordinates (m, n) in a W-tall band walk.

    If `serpentine=True`, odd W-tall bands reverse N traversal (N-1 -> 0) to maximize
    inter-band temporal B reuse across consecutive dispatch rounds.
    """
    total = num_pid_m * num_pid_n
    if swiz_pid < 0 or swiz_pid >= total:
        return None
    w = max(1, min(window_m, num_pid_m))
    band_w = w * num_pid_n
    band = swiz_pid // band_w
    in_band = swiz_pid % band_w
    m0 = band * w
    bh = min(w, num_pid_m - m0)
    col = in_band // bh
    n = (num_pid_n - 1 - col) if (serpentine and (band & 1) == 1) else col
    m = m0 + (in_band % bh)
    return m, n


def remap_gemm_hw_slot(
    xcd: int,
    local_slot: int,
    num_pid_m: int,
    num_pid_n: int,
    window_m: int,
    chunk_size: int,
    num_xcds: int,
    serpentine: bool = False,
) -> Optional[Tuple[int, int]]:
    """Compose XCD chunk remapper + W-tall 2D band walk: (xcd, local_slot) -> (m, n)."""
    swiz_pid = remap_gemm_pid_xcd(xcd, local_slot, chunk_size, num_xcds)
    return swizzled_pid_to_mn(swiz_pid, num_pid_m, num_pid_n, window_m, serpentine=serpentine)


@lru_cache(maxsize=128)
def zigzag_pairs(num_q_blocks: int) -> Tuple[Tuple[int, ...], ...]:
    """Indivisible XCD assignment units within one query group and KV split."""
    return tuple(
        (q, num_q_blocks - 1 - q) if q != num_q_blocks - 1 - q else (q,)
        for q in range((num_q_blocks + 1) // 2)
    )


@lru_cache(maxsize=128)
def _zigzag_cycle(num_q_blocks: int, num_xcds: int) -> Tuple[int, Tuple[Tuple[int, ...], ...]]:
    """Invert the pair stripe for one repeating set of (head, group, split) streams.

    Store logical offsets in local slot order. An odd middle block occupies just
    one slot, so there are no holes even when a dispatch window spans streams.
    """
    pairs = zigzag_pairs(num_q_blocks)
    period = num_xcds // gcd(len(pairs), num_xcds)
    slots = [[] for _ in range(num_xcds)]
    for stream in range(period):
        for i, pair in enumerate(pairs):
            xcd = (stream * len(pairs) + i) % num_xcds
            for q in pair:
                slots[xcd].append(stream * num_q_blocks + q)
    return period * num_q_blocks, tuple(tuple(s) for s in slots)


def remap_attn_hw_slot(
    xcd: int,
    local_slot: int,
    total_kv_heads: int,
    q_groups_per_kv: int,
    num_q_blocks: int,
    split_kv: int,
    schedule: str,
    num_xcds: int,
    spi_chunk: int,
) -> Optional[Tuple[int, int]]:
    """Map an Attention hardware slot (xcd, local_slot) -> (kv_head, q_blk).

    - 'naive': AMD SPI default contiguous chunk dispatch across linear (kv_head, q_group, split, q_blk).
    - 'zig_zag': Stripe whole symmetric pairs, not individual WGs, across XCDs.
    - 'xcd_head_balanced': Whole KV heads pinned to xcd = kv_head % num_xcds with reverse-Q;
      remainder heads (< num_xcds or total_kv_heads % num_xcds) folded symmetrically across XCDs.
    """
    coord = remap_attn_slot(xcd, local_slot, total_kv_heads, q_groups_per_kv, num_q_blocks,
                            split_kv, schedule, num_xcds, spi_chunk)
    return (coord[0], coord[2]) if coord is not None else None


def remap_attn_slot(
    xcd: int, local_slot: int, total_kv_heads: int, q_groups_per_kv: int,
    num_q_blocks: int, split_kv: int, schedule: str, num_xcds: int, spi_chunk: int,
) -> Optional[Tuple[int, int, int]]:
    """Map a slot to (KV head, KV split, Q block) for cache coverage."""
    wgs_per_kv = q_groups_per_kv * num_q_blocks * split_kv
    if not wgs_per_kv or not total_kv_heads:
        return None

    if schedule == "naive":
        c = max(1, spi_chunk)
        pid = ((local_slot // c) * num_xcds + xcd) * c + (local_slot % c)
    else:
        pinned = total_kv_heads // num_xcds if schedule == "xcd_head_balanced" else 0
        if local_slot < pinned * wgs_per_kv:
            head, offset = divmod(local_slot, wgs_per_kv)
            stream, q = divmod(offset, num_q_blocks)
            return head * num_xcds + xcd, stream % split_kv, num_q_blocks - 1 - q

        # Pure zigzag and unpinned remainder heads use the same pair stripe.
        if pinned * num_xcds == total_kv_heads:
            return None
        stride, slots = _zigzag_cycle(num_q_blocks, num_xcds)
        cycle, slot = divmod(local_slot - pinned * wgs_per_kv, len(slots[xcd]))
        pid = pinned * num_xcds * wgs_per_kv + cycle * stride + slots[xcd][slot]

    if pid >= total_kv_heads * wgs_per_kv:
        return None
    stream, q = divmod(pid, num_q_blocks)
    return pid // wgs_per_kv, stream % split_kv, q
