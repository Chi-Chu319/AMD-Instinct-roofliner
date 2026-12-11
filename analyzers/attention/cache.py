"""Attention memory hierarchy (separate Q/K/V pools + XCD-per-head KV L2/L3 reuse)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analyzers.attention.roofline import resolve_gqa_pack_heads
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.dispatch_sim import simulate_attention_dispatch
from analyzers.core.memory_model import compute_additive_vmem_time, compute_operand_cache_splits
from specs.loader import resolve_attention_dtypes
from utils import cdiv


def analyze_attention_cache(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    hw_spec: Dict[str, Any],
    wg_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Model Q, K, and V (0 when 'none') compulsory + duplicated pools and XCD-per-head L2 reuse."""
    dt = resolve_attention_dtypes(problem, hw_spec)
    q_b, k_b, v_b = dt["q_bytes"], dt["k_bytes"], dt["v_bytes"]

    num_xcds = int(hw_spec["num_xcds"])
    cus_per_xcd = int(hw_spec.get("cus_per_xcd", int(hw_spec["num_cus"]) // num_xcds))
    l2_xcd = int(hw_spec["cache"]["l2_bytes_per_xcd"])
    l3_bytes = int(hw_spec["cache"]["l3_bytes"])

    pack_h = resolve_gqa_pack_heads(problem, config)
    q_groups_per_kv = problem.gqa_ratio // pack_h
    num_q_blocks = wg_report["grid"]["num_q_blocks"] if wg_report else cdiv(problem.seqlen_q * pack_h, config.block_m)
    total_kv_heads = problem.batch * problem.num_kv_heads
    wgs_per_kv = q_groups_per_kv * num_q_blocks * config.split_kv
    total_wgs = total_kv_heads * wgs_per_kv

    # Effective KV-sharing fanout per KV head:
    # Each KV tile is read by `q_groups_per_kv * num_q_blocks * causal_frac` Q-blocks!
    causal_frac = problem.causal_active_fraction
    kv_reuse_wgs = max(1.0, q_groups_per_kv * num_q_blocks * causal_frac)

    # Compulsory bytes
    q_comp = problem.batch * problem.num_q_heads * problem.seqlen_q * problem.head_dim * q_b
    k_comp = total_kv_heads * problem.seqlen_kv * problem.head_dim * k_b
    v_comp = total_kv_heads * problem.seqlen_kv * problem.head_dim * v_b

    # Total WG VMEM demand:
    # Q is read split_kv times (once per split_kv WG); K and V are read kv_reuse_wgs times.
    q_wg_vmem = q_comp * config.split_kv
    k_wg_vmem = k_comp * kv_reuse_wgs
    v_wg_vmem = v_comp * kv_reuse_wgs

    q_dup = max(0.0, q_wg_vmem - q_comp)
    k_dup = max(0.0, k_wg_vmem - k_comp)
    v_dup = max(0.0, v_wg_vmem - v_comp)

    # Simulate 2 consecutive Attention dispatch rounds via shared core simulator (zero static constants)
    slots_per_xcd = max(1, cus_per_xcd * config.wgs_per_cu)
    total_rounds = cdiv(total_wgs, max(1, num_xcds * slots_per_xcd))
    sim = simulate_attention_dispatch(
        total_kv_heads=total_kv_heads,
        q_groups_per_kv=q_groups_per_kv,
        num_q_blocks=num_q_blocks,
        split_kv=config.split_kv,
        schedule=config.causal_schedule,
        num_xcds=num_xcds,
        slots_per_xcd=slots_per_xcd,
    )
    xcd_kv_loc = sim["xcd_kv_locality"]
    heads_concurrent_xcd = sim["avg_kv_heads_per_xcd"]
    q_blocks_same_head_xcd = min(kv_reuse_wgs, sim["q_blocks_per_kv_on_xcd"])

    # Active KV working set in 1 XCD's L2 and chip-wide L3
    kv_tile_bytes = config.block_n * problem.head_dim * (k_b + v_b)
    l2_ws_xcd = kv_tile_bytes * max(1, config.num_stages) * heads_concurrent_xcd
    l2_fit = min(1.0, l2_xcd / l2_ws_xcd) if l2_ws_xcd > 0 else 1.0
    chip_kv_win = kv_tile_bytes * max(1, config.num_stages) * sim["u_kv_chip"]
    l3_wave_fit = min(1.0, l3_bytes / chip_kv_win) if chip_kv_win > 0 else 1.0
    kv_per_split = cdiv(problem.seqlen_kv, max(1, config.split_kv))
    full_kv_head_bytes = kv_per_split * problem.head_dim * (k_b + v_b)
    l2_round_fit = min(1.0, l2_xcd / (full_kv_head_bytes * heads_concurrent_xcd)) if full_kv_head_bytes > 0 else 1.0
    l3_round_fit = min(1.0, l3_bytes / (full_kv_head_bytes * sim["u_kv_chip"])) if full_kv_head_bytes > 0 else 1.0

    # Combined compulsory bytes of all concurrently reused operands (competing jointly for L2/L3 capacity)
    joint_reused_comp = (
        (q_comp if q_dup > 0.0 else 0.0)
        + (k_comp if k_dup > 0.0 else 0.0)
        + (v_comp if v_dup > 0.0 else 0.0)
    )

    # Pool Q (duplicated only when split_kv > 1): shared across split_kv peers on same XCD vs across XCDs
    xcds_per_head = max(1, round(1.0 / max(1e-9, xcd_kv_loc)))
    q_peers_on_xcd = max(1, min(slots_per_xcd, cdiv(config.split_kv, xcds_per_head)))
    q_spatial_l2 = (1.0 - 1.0 / q_peers_on_xcd) if config.split_kv > 1 else 0.0
    q_spatial_l3 = (1.0 - 1.0 / min(config.split_kv, xcds_per_head)) if config.split_kv > 1 else 0.0
    q_l2, q_l3, q_spill = compute_operand_cache_splits(
        dup_bytes=q_dup,
        compulsory_bytes=q_comp,
        spatial_l2=q_spatial_l2,
        l2_carry=0.0,
        spatial_l3=q_spatial_l3,
        l3_carry=0.0,
        l2_fit=l2_fit,
        l3_wave_fit=l3_wave_fit,
        l2_bytes_per_xcd=l2_xcd,
        l3_bytes=l3_bytes,
        total_rounds=total_rounds,
        total_reused_compulsory_bytes=joint_reused_comp,
        l2_ws_xcd=l2_ws_xcd,
    )

    # Pools K and V: `spatial_l2_kv` & `l2_carry_kv` already count exact per-XCD hits/misses (no xcd_kv_loc double-penalty!)
    kv_spatial_l2 = sim["spatial_l2_kv"]
    kv_spatial_l3 = sim["spatial_l3_kv"]
    k_l2, k_l3, k_spill = compute_operand_cache_splits(
        dup_bytes=k_dup,
        compulsory_bytes=k_comp,
        spatial_l2=kv_spatial_l2,
        l2_carry=sim["l2_carry_kv"],
        spatial_l3=kv_spatial_l3,
        l3_carry=sim["l3_carry_kv"],
        l2_fit=l2_fit,
        l3_wave_fit=l3_wave_fit,
        l2_bytes_per_xcd=l2_xcd,
        l3_bytes=l3_bytes,
        total_rounds=total_rounds,
        l2_round_fit=l2_round_fit,
        l3_round_fit=l3_round_fit,
        total_reused_compulsory_bytes=joint_reused_comp,
        l2_ws_xcd=l2_ws_xcd,
    )
    v_l2, v_l3, v_spill = compute_operand_cache_splits(
        dup_bytes=v_dup,
        compulsory_bytes=v_comp,
        spatial_l2=kv_spatial_l2,
        l2_carry=sim["l2_carry_kv"],
        spatial_l3=kv_spatial_l3,
        l3_carry=sim["l3_carry_kv"],
        l2_fit=l2_fit,
        l3_wave_fit=l3_wave_fit,
        l2_bytes_per_xcd=l2_xcd,
        l3_bytes=l3_bytes,
        total_rounds=total_rounds,
        l2_round_fit=l2_round_fit,
        l3_round_fit=l3_round_fit,
        total_reused_compulsory_bytes=joint_reused_comp,
        l2_ws_xcd=l2_ws_xcd,
    )

    mem_stats = compute_additive_vmem_time(
        compulsory_hbm_bytes=q_comp + k_comp + v_comp,
        hbm_spill_bytes=q_spill + k_spill + v_spill,
        l3_hit_bytes=q_l3 + k_l3 + v_l3,
        l2_hit_bytes=q_l2 + k_l2 + v_l2,
        hw_spec=hw_spec,
    )

    warnings: List[str] = []
    if l2_ws_xcd > l2_xcd:
        warnings.append(f"Per-XCD L2 KV working set ({l2_ws_xcd / 1e6:.2f} MB) > L2 slice ({l2_xcd / 1e6:.2f} MB).")

    return {
        "xcd_mapping": {
            "causal_schedule": config.causal_schedule,
            "xcd_kv_locality": round(xcd_kv_loc, 2),
            "heads_concurrent_per_xcd": heads_concurrent_xcd,
            "q_blocks_sharing_kv_on_xcd": round(q_blocks_same_head_xcd, 2),
            "l2_working_set_per_xcd_bytes": l2_ws_xcd,
            "l2_capacity_fit_ratio": round(l2_fit, 4),
        },
        "operand_pools": {
            "q": {"compulsory_bytes": round(q_comp, 1), "duplicated_bytes": round(q_dup, 1), "l2_hit_bytes": round(q_l2, 1)},
            "k": {"compulsory_bytes": round(k_comp, 1), "duplicated_bytes": round(k_dup, 1), "l2_hit_bytes": round(k_l2, 1), "in_reuse_pool": k_dup > 0.0},
            "v": {"compulsory_bytes": round(v_comp, 1), "duplicated_bytes": round(v_dup, 1), "l2_hit_bytes": round(v_l2, 1), "in_reuse_pool": v_dup > 0.0},
        },
        "vmem_decomposition": mem_stats["vmem_decomposition"],
        "memory_hierarchy": mem_stats["memory_hierarchy"],
        "warnings": warnings,
    }
