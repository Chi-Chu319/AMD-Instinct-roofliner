"""Pure kernel-identical PID remapping functions (hw_pid -> logical coordinates).

Each remapper mirrors the exact integer arithmetic executed inside HipKittens / Triton /
CK / ASM kernels on CDNA3/CDNA4 multi-XCD GPUs.
"""

from __future__ import annotations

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
    - 'zig_zag': Symmetric q <-> (Q-1-q) pairs striped across XCDs.
    - 'xcd_head_balanced': Whole KV heads pinned to xcd = kv_head % num_xcds with reverse-Q;
      remainder heads (< num_xcds or total_kv_heads % num_xcds) folded symmetrically across XCDs.
    """
    wgs_per_kv = max(1, q_groups_per_kv * num_q_blocks * split_kv)
    total_wgs = total_kv_heads * wgs_per_kv
    if total_wgs <= 0:
        return None

    if schedule == "naive":
        c = max(1, spi_chunk)
        pid = ((local_slot // c) * num_xcds + xcd) * c + (local_slot % c)
        if pid >= total_wgs:
            return None
        kv_head = pid // wgs_per_kv
        q_blk = (pid % wgs_per_kv) % num_q_blocks
        return kv_head, q_blk

    if schedule == "zig_zag":
        # Pairs (q, Q-1-q) striped round-robin across XCDs (2 WGs per pair)
        pid = local_slot * num_xcds + xcd
        if pid >= total_wgs:
            return None
        kv_head = pid // wgs_per_kv
        rem = (pid % wgs_per_kv) % num_q_blocks
        q_blk = (rem // 2) if (rem % 2 == 0) else (num_q_blocks - 1 - rem // 2)
        return kv_head, q_blk

    # "xcd_head_balanced"
    whole_kv = (total_kv_heads // num_xcds) * num_xcds
    rem_kv = total_kv_heads - whole_kv
    heads_on_xcd = whole_kv // num_xcds
    whole_slots_per_xcd = heads_on_xcd * wgs_per_kv

    if local_slot < whole_slots_per_xcd:
        h_idx = local_slot // wgs_per_kv
        kv_head = h_idx * num_xcds + xcd
        q_fwd = (local_slot % wgs_per_kv) % num_q_blocks
        q_blk = num_q_blocks - 1 - q_fwd  # reverse-Q heavy-first
        return kv_head, q_blk

    if rem_kv <= 0:
        return None
    # Fold remainder heads symmetrically across all XCDs
    rem_local = local_slot - whole_slots_per_xcd
    rem_pid = rem_local * num_xcds + xcd
    if rem_pid >= rem_kv * wgs_per_kv:
        return None
    kv_head = whole_kv + (rem_pid // wgs_per_kv)
    rem = (rem_pid % wgs_per_kv) % num_q_blocks
    q_blk = (rem // 2) if (rem % 2 == 0) else (num_q_blocks - 1 - rem // 2)
    return kv_head, q_blk
