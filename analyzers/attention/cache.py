"""Attention memory hierarchy (separate Q/K/V pools + XCD-per-head KV L2/L3 reuse)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analyzers.attention.roofline import resolve_gqa_pack_heads
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.core.memory_model import compute_additive_vmem_time
from specs.loader import resolve_attention_dtypes
from utils import cdiv, clamp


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

    # XCD locality for KV heads:
    # Under 'xcd_head_balanced', Q-blocks of the same KV head stay on the same XCD when B*Hkv >= num_xcds;
    # when B*Hkv < num_xcds, symmetric_q_fold shares each KV head across XCDs (loc=0.75) for 1.00x balance.
    if num_xcds == 1:
        xcd_kv_loc = 1.0
    elif config.causal_schedule == "xcd_head_balanced":
        xcd_kv_loc = 1.0 if total_kv_heads >= num_xcds else 0.75
    elif config.causal_schedule == "zig_zag":
        xcd_kv_loc = 0.65
    else:  # "naive"
        xcd_kv_loc = 0.45

    wgs_xcd_active = min(cus_per_xcd * config.wgs_per_cu, max(1, cdiv(total_wgs, num_xcds)))
    heads_concurrent_xcd = max(1, cdiv(wgs_xcd_active, max(1, wgs_per_kv)))
    q_blocks_same_head_xcd = min(kv_reuse_wgs, wgs_xcd_active)

    # Active KV working set in 1 XCD's L2 (1 KV tile * num_stages per concurrent head)
    kv_tile_bytes = config.block_n * problem.head_dim * (k_b + v_b)
    l2_ws_xcd = kv_tile_bytes * max(1, config.num_stages) * heads_concurrent_xcd
    l2_fit = min(1.0, l2_xcd / l2_ws_xcd) if l2_ws_xcd > 0 else 1.0

    # Pool Q: tiny compared to KV, hits L2/L3 heavily when split_kv > 1
    q_l2_hit = clamp((1.0 - 1.0 / max(1, config.split_kv)) * l2_fit * xcd_kv_loc, 0.0, 0.95) if q_dup > 0 else 0.0
    q_l3_cond = clamp(min(1.0, l3_bytes / max(1.0, q_comp)) * 0.95, 0.0, 0.95) if q_dup > 0 else 0.0
    q_l2 = q_dup * q_l2_hit
    q_l3 = (q_dup - q_l2) * q_l3_cond
    q_spill = q_dup - q_l2 - q_l3

    # Pools K and V: reuse across q_blocks_same_head_xcd on the same XCD, plus L3/MALL fit
    kv_comp = k_comp + v_comp
    kv_l2_hit = clamp((1.0 - 1.0 / max(1.0, q_blocks_same_head_xcd)) * l2_fit * xcd_kv_loc, 0.0, 0.92)
    kv_l3_fit = min(1.0, l3_bytes / kv_comp) if kv_comp > 0 else 1.0
    kv_l3_cond = clamp(max(kv_l3_fit * 0.92, 0.60 * xcd_kv_loc), 0.0, 0.92)

    k_l2 = k_dup * kv_l2_hit if k_dup > 0 else 0.0
    k_l3 = (k_dup - k_l2) * kv_l3_cond if k_dup > 0 else 0.0
    k_spill = k_dup - k_l2 - k_l3

    v_l2 = v_dup * kv_l2_hit if v_dup > 0 else 0.0
    v_l3 = (v_dup - v_l2) * kv_l3_cond if v_dup > 0 else 0.0
    v_spill = v_dup - v_l2 - v_l3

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
