"""Feasible hyperparameter search-space generation and pruning."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes
from utils import cdiv


def _candidate_block_m(avg_m: float, min_mfma_m: int) -> List[int]:
    all_bm = [16, 32, 64, 128, 256]
    cap = max(min_mfma_m, min(256, int(avg_m * 2)))
    vals = [b for b in all_bm if b >= min_mfma_m and b <= cap]
    return vals or [min_mfma_m]


def _candidate_block_n(n: int, min_mfma_n: int) -> List[int]:
    all_bn = [32, 64, 128, 256]
    cap = max(min_mfma_n, min(256, n * 2))
    vals = [b for b in all_bn if b >= min_mfma_n and b <= cap]
    return vals or [min_mfma_n]


def _candidate_block_k(k: int, dtype_spec: Dict[str, Any]) -> List[int]:
    min_k = min(c["k"] for c in dtype_spec["mfma"])
    in_bytes = float(dtype_spec["bytes"])
    if in_bytes <= 0.75:
        raw = [128, 256, 512]
    elif in_bytes <= 1.0:
        raw = [64, 128, 256]
    elif in_bytes <= 2.0:
        raw = [32, 64, 128]
    else:
        raw = [16, 32, 64]
    vals = [bk for bk in raw if bk >= min_k and bk % min_k == 0 and bk <= max(min_k, k)]
    return vals or [min_k]


def _candidate_wave_splits(
    bm: int,
    bn: int,
    bk: int,
    min_mfma_m: int,
    min_mfma_n: int,
    min_mfma_k: int,
    acc_bytes: float,
    max_agpr: int,
) -> List[Tuple[int, int, int]]:
    mn_splits = [(1, 1), (1, 2), (2, 1), (1, 4), (4, 1), (2, 2), (2, 4), (4, 2), (4, 4)]
    valid: List[Tuple[int, int, int]] = []
    for wm, wn in mn_splits:
        if bm % wm != 0 or bn % wn != 0:
            continue
        wave_m, wave_n = bm // wm, bn // wn
        if wave_m < min_mfma_m or wave_n < min_mfma_n:
            continue
        if wave_m % min_mfma_m != 0 or wave_n % min_mfma_n != 0:
            continue
        if cdiv(wave_m * wave_n * acc_bytes, 256) > max_agpr:
            continue
        for wk in (1, 2, 4):
            total_waves = wm * wn * wk
            if total_waves < 2 or total_waves > 16:
                continue
            if bk % wk != 0 or (bk // wk) < min_mfma_k or (bk // wk) % min_mfma_k != 0:
                continue
            # Restrict waves_k > 1 to smaller M/N tiles or compact wave counts where in-WG K-split shines
            if wk > 1 and (bm * bn > 128 * 128 or wm * wn > 4):
                continue
            valid.append((wm, wn, wk))
    return valid


def _candidate_ksplits(
    problem: ProblemSpec, bm: int, bn: int, bk: int, num_cus: int, problem_regime: str
) -> List[int]:
    m_tiles = problem.active_routed_experts * cdiv(problem.avg_m_per_routed_expert, bm) + (
        problem.shared_experts * cdiv(problem.M, bm) if problem.shared_experts > 0 else 0
    )
    base_wgs = m_tiles * cdiv(problem.N, bn)
    if problem_regime == "memory_bound" or base_wgs < num_cus:
        candidates = [1, 2, 4, 8, 16]
    elif base_wgs < 2 * num_cus:
        candidates = [1, 2, 4]
    else:
        candidates = [1, 2]

    valid = [1]
    for ks in candidates:
        if ks > 1 and cdiv(problem.K, ks) >= 2 * bk:
            valid.append(ks)
    return valid



def generate_coarse_candidates(
    problem: ProblemSpec,
    hw_spec: Dict[str, Any],
    problem_regime: str,
) -> List[KernelConfig]:
    """Generate pruned Phase-A candidate configs covering tiles, waves, occupancy, Split-K."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    dtype_spec = dt["mfma_spec"]
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    acc_bytes = dt["acc_bytes"]
    min_mfma_m = min(c["m"] for c in dtype_spec["mfma"])
    min_mfma_n = min(c["n"] for c in dtype_spec["mfma"])
    min_mfma_k = min(c["k"] for c in dtype_spec["mfma"])
    lds_size = int(hw_spec["lds"]["size_bytes"])
    reg_spec = hw_spec["registers"]
    max_agpr = int(reg_spec["max_agpr_per_wave"])
    max_wgs_hw = int(reg_spec["max_wgs_per_cu"])
    max_waves_cu_hw = int(reg_spec["max_waves_per_simd"]) * int(hw_spec["simds_per_cu"])
    num_cus = int(hw_spec["num_cus"])
    supports_d2lds = bool(hw_spec["lds"].get("supports_direct_to_lds", False))

    bms = _candidate_block_m(problem.avg_m_per_active_expert, min_mfma_m)
    bns = _candidate_block_n(problem.N, min_mfma_n)
    bks = _candidate_block_k(problem.K, dtype_spec)

    configs: List[KernelConfig] = []
    for bm in bms:
        for bn in bns:
            for bk in bks:
                splits = _candidate_wave_splits(
                    bm, bn, bk, min_mfma_m, min_mfma_n, min_mfma_k, acc_bytes, max_agpr
                )
                if not splits:
                    continue
                ksplits = _candidate_ksplits(problem, bm, bn, bk, num_cus, problem_regime)
                for wm, wn, wk in splits:
                    waves = wm * wn * wk
                    # Account for automatic LDS bypass and separate A/B storage bytes
                    stage_bytes = (bm * bk * a_bytes if wn > 1 else 0.0) + (bn * bk * b_bytes if wm > 1 else 0.0)
                    epi_bytes = bm * bn * acc_bytes * wk if wk > 1 else 0.0
                    min_lds_per_wg = max(stage_bytes, epi_bytes)
                    if min_lds_per_wg > lds_size:
                        continue
                    max_by_lds = int(lds_size // min_lds_per_wg) if min_lds_per_wg > 0 else max_wgs_hw
                    # Quick lower-bound register check so we explore full feasible wgs_per_cu (up to 16) fast
                    agpr_lb = cdiv((bm // wm) * (bn // wn) * acc_bytes, 256)
                    max_by_regs_lb = (int(hw_spec["simds_per_cu"]) * (int(reg_spec["vgpr_per_simd"]) // max(1, agpr_lb + 28))) // waves
                    max_wgs_cap = min(max_wgs_hw, max_waves_cu_hw // waves, max_by_lds, max_by_regs_lb)
                    wgs_opts = [w for w in (1, 2, 3, 4, 6, 8, 12, 16) if w <= max(1, max_wgs_cap)]
                    for wgs_cu in wgs_opts:
                        max_stages = int(lds_size // (stage_bytes * wgs_cu)) if stage_bytes > 0 else 4
                        if max_stages < 1:
                            continue
                        # When an operand bypasses LDS into VGPRs, cap initial coarse stages at 3 (Phase B sweeps up to 6)
                        default_stages = min(3, max_stages) if (wm > 1 and wn > 1) else 2
                        for ks in ksplits:
                            configs.append(
                                KernelConfig(
                                    block_m=bm,
                                    block_n=bn,
                                    block_k=bk,
                                    waves_m=wm,
                                    waves_n=wn,
                                    waves_k=wk,
                                    wgs_per_cu=wgs_cu,
                                    num_stages=default_stages,
                                    k_unroll=2 if waves <= 8 else 1,
                                    ksplit=ks,
                                    pid_traversal="xcd_chunked",
                                    group_size_m=8,
                                    chunk_size=32,
                                    lds_mode="auto",
                                    direct_to_lds=supports_d2lds,
                                    lds_swizzle=True,
                                    ping_pong=(waves >= 8),
                                )
                            )
    return configs


def generate_refined_candidates(
    base: KernelConfig,
    hw_spec: Dict[str, Any],
    a_bytes: float,
    b_bytes: float,
) -> List[KernelConfig]:
    """Generate Phase-B pipeline, VGPR/LDS prefetch depth, and HipKittens (W, C) refinements."""
    lds_size = int(hw_spec["lds"]["size_bytes"])
    a_lds, b_lds, resolved = base.resolve_lds_operands()
    if resolved == "both":
        stage_bytes = (base.block_m * a_bytes + base.block_n * b_bytes) * base.block_k
        max_stages = min(4, int(lds_size // max(1.0, stage_bytes * base.wgs_per_cu)))
        stage_opts = list(range(1, max(1, max_stages) + 1))
    else:
        # Bypassed operand prefetches directly into VGPRs -> allow deeper prefetch (PF = 2, 3, 4, 6)
        stage_opts = [1, 2, 3, 4, 6]

    unroll_opts = [1, 2]
    pp_opts = [False, True] if base.waves_per_wg >= 8 else [False]
    traversals = (
        [("xcd_chunked", w, c) for w in (4, 6, 8) for c in (16, 32, 64)]
        + [("swizzle_m", 8, 32), ("row_major", 1, 1)]
    )

    refined: List[KernelConfig] = []
    for st in stage_opts:
        for ku in unroll_opts:
            for pp in pp_opts:
                for trav, w, c in traversals:
                    refined.append(
                        KernelConfig(
                            block_m=base.block_m,
                            block_n=base.block_n,
                            block_k=base.block_k,
                            waves_m=base.waves_m,
                            waves_n=base.waves_n,
                            waves_k=base.waves_k,
                            wgs_per_cu=base.wgs_per_cu,
                            num_stages=st,
                            k_unroll=ku,
                            ksplit=base.ksplit,
                            pid_traversal=trav,
                            group_size_m=w,
                            chunk_size=c,
                            lds_mode=base.lds_mode,
                            direct_to_lds=base.direct_to_lds,
                            lds_swizzle=True,
                            ping_pong=pp,
                        )
                    )
    return refined
