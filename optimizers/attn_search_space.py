"""Feasible Attention hyperparameter search-space generation and pruning."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from analyzers.attention.roofline import resolve_gqa_pack_heads
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from specs.loader import resolve_attention_dtypes
from utils import cdiv


def _candidate_block_m(problem: AttentionProblemSpec, min_m: int) -> List[int]:
    max_eff_m = problem.seqlen_q * problem.gqa_ratio
    raw = [16, 32, 64, 128, 256]
    cap = max(min_m, min(256, max_eff_m * 2))
    vals = [b for b in raw if b >= min_m and b <= cap]
    return vals or [min_m]


def _candidate_block_n(skv: int, min_n: int, min_k: int) -> List[int]:
    req = max(min_n, min_k)
    raw = [16, 32, 64, 128, 256]
    vals = [b for b in raw if b >= req and b % req == 0 and b <= max(req, skv)]
    return vals or [req]


def _candidate_waves(
    bm: int, bn: int, d: int, min_m: int, min_n: int, min_k: int, acc_b: float, max_agpr: int
) -> List[Tuple[int, int, int]]:
    splits = [
        (1, 1, 1), (1, 2, 1), (1, 4, 1), (1, 1, 2), (1, 1, 4), (1, 2, 2),
        (2, 1, 1), (2, 2, 1), (2, 1, 2), (2, 1, 4),
        (4, 1, 1), (4, 2, 1), (4, 1, 2), (8, 1, 1), (8, 1, 2),
    ]
    valid: List[Tuple[int, int, int]] = []
    for wm, wn, wd in splits:
        waves = wm * wn * wd
        if waves < 2 or waves > 16:
            continue
        if bm % wm != 0 or bn % wn != 0 or d % wd != 0:
            continue
        wave_m, wave_n, wave_d = bm // wm, bn // wn, d // wd
        if wave_m < min_m or wave_m % min_m != 0:
            continue
        if wave_n < max(min_n, min_k) or wave_n % min_n != 0 or wave_n % min_k != 0:
            continue
        if wave_d < min_n or wave_d % min_n != 0:
            continue
        if cdiv(wave_m * wave_d * acc_b, 256) <= max_agpr:
            valid.append((wm, wn, wd))
    return valid


def _candidate_split_kv(problem: AttentionProblemSpec, bm: int, bn: int, num_cus: int, regime: str) -> List[int]:
    probe = AttentionKernelConfig(block_m=bm, block_n=bn)
    pack_h = resolve_gqa_pack_heads(problem, probe)
    base_wgs = problem.batch * problem.num_kv_heads * (problem.gqa_ratio // pack_h) * cdiv(problem.seqlen_q * pack_h, bm)
    if regime == "memory_bound" or base_wgs < num_cus:
        opts = [1, 2, 4, 8, 16, 32, 64, 128]
    elif base_wgs < 2 * num_cus:
        opts = [1, 2, 4]
    else:
        opts = [1, 2]
    return [1] + [s for s in opts if s > 1 and cdiv(problem.seqlen_kv, s) >= 2 * bn]



def generate_attention_coarse_candidates(
    problem: AttentionProblemSpec,
    hw_spec: Dict[str, Any],
    problem_regime: str,
) -> List[AttentionKernelConfig]:
    """Generate pruned Phase-A Attention configs covering tiles, waves, q_in_vgpr, occupancy, split_kv."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    q_b, k_b, v_b, acc_b = dt["q_bytes"], dt["k_bytes"], dt["v_bytes"], dt["acc_bytes"]
    mfma_list = dt["mfma_spec"]["mfma"]
    min_m = min(c["m"] for c in mfma_list)
    min_n = min(c["n"] for c in mfma_list)
    min_k = min(c["k"] for c in mfma_list)

    lds_size = int(hw_spec["lds"]["size_bytes"])
    reg = hw_spec["registers"]
    max_agpr = int(reg["max_agpr_per_wave"])
    max_wgs_hw = int(reg["max_wgs_per_cu"])
    max_waves_cu = int(reg["max_waves_per_simd"]) * int(hw_spec["simds_per_cu"])
    num_cus = int(hw_spec["num_cus"])
    d2lds = bool(hw_spec["lds"].get("supports_direct_to_lds", False))

    bms = _candidate_block_m(problem, min_m)
    bns = _candidate_block_n(problem.seqlen_kv, min_n, min_k)
    q_pin_opts = [True, False] if problem.head_dim >= 256 else [True]

    configs: List[AttentionKernelConfig] = []
    for bm in bms:
        for bn in bns:
            splits = _candidate_waves(bm, bn, problem.head_dim, min_m, min_n, min_k, acc_b, max_agpr)
            if not splits:
                continue
            skvs = _candidate_split_kv(problem, bm, bn, num_cus, problem_regime)
            for wm, wn, wd in splits:
                waves = wm * wn * wd
                kv_stage = bn * problem.head_dim * (k_b + v_b) if wm > 1 else 0.0
                for q_pin in q_pin_opts:
                    q_lds = (bm * problem.head_dim * q_b) if (not q_pin and q_b > 0) else 0.0
                    min_lds = max(q_lds + kv_stage, bm * problem.head_dim * acc_b * wn if wn > 1 else 0.0)
                    if min_lds > lds_size:
                        continue
                    max_by_lds = int(lds_size // min_lds) if min_lds > 0 else max_wgs_hw
                    agpr_lb = cdiv((bm // wm) * (problem.head_dim // wd) * acc_b, 256)
                    max_by_regs = (int(hw_spec["simds_per_cu"]) * (int(reg["vgpr_per_simd"]) // max(1, agpr_lb + 36))) // waves
                    max_wgs = min(max_wgs_hw, max_waves_cu // waves, max_by_lds, max_by_regs)
                    wgs_opts = [w for w in (1, 2, 4, 8) if w <= max(1, max_wgs)]
                    for wgs_cu in wgs_opts:
                        max_st = int((lds_size // wgs_cu - q_lds) // kv_stage) if kv_stage > 0 else 4
                        if max_st < 1:
                            continue
                        for skv in skvs:
                            configs.append(
                                AttentionKernelConfig(
                                    block_m=bm, block_n=bn, waves_m=wm, waves_n=wn, waves_d=wd,
                                    wgs_per_cu=wgs_cu, num_stages=min(2, max_st),
                                    k_unroll=2 if waves <= 8 else 1, split_kv=skv,
                                    gqa_pack="auto", q_in_vgpr=q_pin,
                                    causal_schedule="xcd_head_balanced", lds_mode="auto",
                                    direct_to_lds=d2lds, lds_swizzle=True, ping_pong=(waves >= 8),
                                )
                            )
    return configs


def generate_attention_refined_candidates(
    base: AttentionKernelConfig,
    problem: AttentionProblemSpec,
    hw_spec: Dict[str, Any],
    q_b: float,
    k_b: float,
    v_b: float,
) -> List[AttentionKernelConfig]:
    """Generate Phase-B pipeline, causal schedule, and prefetch depth refinements."""
    lds_size = int(hw_spec["lds"]["size_bytes"])
    k_lds, v_lds, resolved = base.resolve_kv_lds(k_b, v_b)
    q_lds = (base.block_m * problem.head_dim * q_b) if (not base.q_in_vgpr and q_b > 0) else 0.0
    if resolved == "none":
        stage_opts = [1, 2, 3, 4]
    else:
        kv_stage = base.block_n * problem.head_dim * ((k_b if k_lds else 0.0) + (v_b if v_lds else 0.0))
        max_st = min(4, int((lds_size // base.wgs_per_cu - q_lds) // max(1.0, kv_stage)))
        stage_opts = list(range(1, max(1, max_st) + 1))

    pp_opts = [False, True] if base.waves_per_wg >= 8 else [False]
    sched_opts = ["xcd_head_balanced", "zig_zag", "naive"] if problem.causal else ["xcd_head_balanced"]

    refined: List[AttentionKernelConfig] = []
    for st in stage_opts:
        for ku in (1, 2):
            for pp in pp_opts:
                for sched in sched_opts:
                    refined.append(
                        AttentionKernelConfig(
                            block_m=base.block_m, block_n=base.block_n,
                            waves_m=base.waves_m, waves_n=base.waves_n, waves_d=base.waves_d,
                            wgs_per_cu=base.wgs_per_cu, num_stages=st, k_unroll=ku,
                            split_kv=base.split_kv, gqa_pack=base.gqa_pack, q_in_vgpr=base.q_in_vgpr,
                            causal_schedule=sched, lds_mode=base.lds_mode,
                            direct_to_lds=base.direct_to_lds, lds_swizzle=True, ping_pong=pp,
                        )
                    )
    return refined

