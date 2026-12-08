"""Feasible hyperparameter search-space generation and pruning."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from analysis.types import KernelConfig, ProblemSpec
from specs.loader import get_dtype_spec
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
    bm: int, bn: int, min_mfma_m: int, min_mfma_n: int, acc_bytes: float, max_agpr: int
) -> List[Tuple[int, int]]:
    splits = [(1, 2), (2, 1), (1, 4), (4, 1), (2, 2), (2, 4), (4, 2), (4, 4)]
    valid: List[Tuple[int, int]] = []
    for wm, wn in splits:
        if bm % wm != 0 or bn % wn != 0:
            continue
        wave_m, wave_n = bm // wm, bn // wn
        if wave_m < min_mfma_m or wave_n < min_mfma_n:
            continue
        if wave_m % min_mfma_m != 0 or wave_n % min_mfma_n != 0:
            continue
        if cdiv(wave_m * wave_n * acc_bytes, 256) <= max_agpr:
            valid.append((wm, wn))
    return valid


def _candidate_ksplits(
    problem: ProblemSpec, bm: int, bn: int, bk: int, num_cus: int, problem_regime: str
) -> List[int]:
    base_wgs = problem.active_experts * cdiv(problem.avg_m_per_active_expert, bm) * cdiv(problem.N, bn)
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
    dtype_spec = get_dtype_spec(hw_spec, problem.dtype)
    in_bytes = float(dtype_spec["bytes"])
    acc_bytes = float(dtype_spec["acc_bytes"])
    min_mfma_m = min(c["m"] for c in dtype_spec["mfma"])
    min_mfma_n = min(c["n"] for c in dtype_spec["mfma"])
    lds_size = int(hw_spec["lds"]["size_bytes"])
    max_agpr = int(hw_spec["registers"]["max_agpr_per_wave"])
    num_cus = int(hw_spec["num_cus"])
    supports_d2lds = bool(hw_spec["lds"].get("supports_direct_to_lds", False))

    bms = _candidate_block_m(problem.avg_m_per_active_expert, min_mfma_m)
    bns = _candidate_block_n(problem.N, min_mfma_n)
    bks = _candidate_block_k(problem.K, dtype_spec)

    configs: List[KernelConfig] = []
    for bm in bms:
        for bn in bns:
            splits = _candidate_wave_splits(bm, bn, min_mfma_m, min_mfma_n, acc_bytes, max_agpr)
            if not splits:
                continue
            for bk in bks:
                full_stage_bytes = (bm + bn) * bk * in_bytes
                ksplits = _candidate_ksplits(problem, bm, bn, bk, num_cus, problem_regime)
                for wm, wn in splits:
                    waves = wm * wn
                    # Account for automatic LDS bypass when waves_m == 1 or waves_n == 1
                    stage_bytes = (bm * bk * in_bytes if wn > 1 else 0.0) + (bn * bk * in_bytes if wm > 1 else 0.0)
                    if stage_bytes > lds_size:
                        continue
                    max_by_lds = int(lds_size // stage_bytes) if stage_bytes > 0 else 4
                    max_wgs_quick = min(4, 32 // waves, max_by_lds)
                    for wgs_cu in range(1, max(1, max_wgs_quick) + 1):
                        max_stages = int(lds_size // (stage_bytes * wgs_cu)) if stage_bytes > 0 else 3
                        if max_stages < 1:
                            continue
                        for ks in ksplits:
                            configs.append(
                                KernelConfig(
                                    block_m=bm,
                                    block_n=bn,
                                    block_k=bk,
                                    waves_m=wm,
                                    waves_n=wn,
                                    wgs_per_cu=wgs_cu,
                                    num_stages=min(3, max_stages),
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
    dtype_bytes: float,
) -> List[KernelConfig]:
    """Generate Phase-B pipeline, LDS-bypass, and HipKittens (W, C) cache refinements."""
    lds_size = int(hw_spec["lds"]["size_bytes"])
    a_lds, b_lds, _ = base.resolve_lds_operands()
    stage_bytes = (
        (base.block_m * base.block_k * dtype_bytes if a_lds else 0.0)
        + (base.block_n * base.block_k * dtype_bytes if b_lds else 0.0)
    )
    max_stages = (
        min(4, int(lds_size // max(1.0, stage_bytes * base.wgs_per_cu)))
        if stage_bytes > 0
        else 3
    )
    stage_opts = list(range(1, max(1, max_stages) + 1))

    unroll_opts = [1, 2]
    pp_opts = [False, True] if base.waves_per_wg >= 8 else [False]
    # HipKittens Algorithm 1: sweep window height W and chunk size C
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
