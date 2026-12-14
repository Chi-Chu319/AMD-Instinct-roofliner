"""Unified compulsory + duplicated memory hierarchy model via first-principles (W, C) simulation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analyzers.core.dispatch_sim import simulate_gemm_dispatch, simulate_sorted_moe_dispatch
from analyzers.core.memory_model import (
    compute_additive_vmem_time,
    compute_operand_cache_splits,
)
from analyzers.core.remappers import resolve_gemm_wc
from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes
from utils import cdiv


def analyze_cache(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
    wg_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Model compulsory HBM + duplicated (L2 / L3 / HBM-spill) traffic via unified (W, C) wave sim."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    num_xcds = int(hw_spec["num_xcds"])
    cus_per_xcd = int(hw_spec.get("cus_per_xcd", int(hw_spec["num_cus"]) // num_xcds))
    cache = hw_spec["cache"]
    l2_xcd = int(cache["l2_bytes_per_xcd"])
    l3_bytes = int(cache["l3_bytes"])

    active_routed = problem.active_routed_experts
    shared_experts = problem.shared_experts
    routed_tile_counts = problem.routed_m_tile_counts(config.block_m)
    routed_m_tiles_total = sum(routed_tile_counts)
    num_pid_m_routed = wg_report["grid"]["num_pid_m"] if wg_report else cdiv(problem.avg_m_per_routed_expert, config.block_m)
    num_pid_m_shared = (
        wg_report["grid"]["num_pid_m_shared"]
        if wg_report
        else (cdiv(problem.M, config.block_m) if shared_experts > 0 else 0)
    )
    num_pid_n = wg_report["grid"]["num_pid_n"] if wg_report else cdiv(problem.N, config.block_n)
    total_m_tiles = routed_m_tiles_total + shared_experts * num_pid_m_shared
    wgs_per_expert = num_pid_m_routed * num_pid_n * config.ksplit
    total_wgs = total_m_tiles * num_pid_n * config.ksplit

    wgs_xcd_active = min(cus_per_xcd * config.wgs_per_cu, max(1, cdiv(total_wgs, num_xcds)))
    total_rounds = cdiv(total_wgs, max(1, num_xcds * cus_per_xcd * config.wgs_per_cu))
    eff_bm = problem.total_routed_tokens / max(1, total_m_tiles)
    eff_bn = problem.N / num_pid_n
    k_per_split = cdiv(problem.K, max(1, config.ksplit))
    k_win = min(k_per_split, config.block_k * config.num_stages)

    use_sorted_moe = bool(problem.moe_sorted and problem.is_moe)
    if use_sorted_moe:
        tile_exp_ids = problem.build_sorted_tile_expert_ids(config.block_m, include_shared=False)
        slots_same_k = max(1, cdiv(wgs_xcd_active, max(1, config.ksplit)))
        eff_w, eff_c = resolve_gemm_wc(
            config.pid_traversal, config.group_size_m, config.chunk_size, len(tile_exp_ids)
        )
        wc = simulate_sorted_moe_dispatch(tile_exp_ids, num_pid_n, eff_w, eff_c, num_xcds, slots_same_k)
        g_m = wc["avg_u_m_per_xcd"]
        g_n = wc["avg_u_b_per_xcd"]
        u_m_chip = wc["u_m_chip"]
        u_b_chip = wc["u_b_chip"]
        exp_concurrent_xcd = max(1, round(wc["avg_u_e_per_xcd"]))
        l2_loc = wc["xcd_locality_avg"]
        llc_coh = wc["llc_coherence_avg"]

        l2_ws_xcd = (g_m * eff_bm * a_bytes + g_n * eff_bn * b_bytes) * k_win
        chip_win = (u_m_chip * eff_bm * a_bytes + u_b_chip * eff_bn * b_bytes) * k_win
        l2_full_k_xcd = (g_m * eff_bm * a_bytes + g_n * eff_bn * b_bytes) * k_per_split
        l3_full_k_chip = (u_m_chip * eff_bm * a_bytes + u_b_chip * eff_bn * b_bytes) * k_per_split
    else:
        wgs_same_exp = min(wgs_xcd_active, wgs_per_expert)
        exp_concurrent_xcd = max(1, cdiv(wgs_xcd_active, max(1, wgs_per_expert)))
        slots_same_k = max(1, cdiv(wgs_same_exp, max(1, config.ksplit)))
        eff_w, eff_c = resolve_gemm_wc(
            config.pid_traversal, config.group_size_m, config.chunk_size, num_pid_m_routed
        )
        wc = simulate_gemm_dispatch(num_pid_m_routed, num_pid_n, eff_w, eff_c, num_xcds, slots_same_k)
        g_m = wc["avg_u_m_per_xcd"]
        g_n = wc["avg_u_n_per_xcd"]
        u_m_chip = wc["u_m_chip"]
        u_b_chip = wc["u_n_chip"]
        l2_loc = wc["xcd_locality_avg"]
        llc_coh = wc["llc_coherence_avg"]

        l2_ws_xcd = (g_m * eff_bm * a_bytes + g_n * eff_bn * b_bytes) * k_win * exp_concurrent_xcd
        chip_win = (u_m_chip * eff_bm * a_bytes + u_b_chip * eff_bn * b_bytes) * k_win * exp_concurrent_xcd
        l2_full_k_xcd = (g_m * eff_bm * a_bytes + g_n * eff_bn * b_bytes) * k_per_split * exp_concurrent_xcd
        l3_full_k_chip = (u_m_chip * eff_bm * a_bytes + u_b_chip * eff_bn * b_bytes) * k_per_split * exp_concurrent_xcd

    l2_fit = min(1.0, l2_xcd / l2_ws_xcd) if l2_ws_xcd > 0 else 1.0
    l3_wave_fit = min(1.0, l3_bytes / chip_win) if chip_win > 0 else 1.0
    l2_round_fit = min(1.0, l2_xcd / l2_full_k_xcd) if l2_full_k_xcd > 0 else 1.0
    l3_round_fit = min(1.0, l3_bytes / l3_full_k_chip) if l3_full_k_chip > 0 else 1.0

    # 2. Separate A and B compulsory + duplicated pools via shared set-based cache calculator
    # Only the input projection can share activations across experts.
    a_lds, b_lds, _ = config.resolve_lds_operands()
    a_loads = 1 if a_lds else config.waves_n
    b_loads = 1 if b_lds else config.waves_m
    a_compulsory = problem.input_rows * problem.K * a_bytes
    a_wg_vmem = num_pid_n * problem.total_routed_tokens * problem.K * a_bytes * a_loads
    a_dup = max(0.0, a_wg_vmem - a_compulsory)

    # --- Pool B (Weights): exact per-expert M-tile passes for routed experts + shared experts ---
    one_expert_b = problem.N * problem.K * b_bytes
    b_routed_compulsory = active_routed * one_expert_b
    b_routed_wg_vmem = routed_m_tiles_total * one_expert_b * b_loads
    b_routed_dup = max(0.0, b_routed_wg_vmem - b_routed_compulsory)

    b_shared_compulsory = shared_experts * one_expert_b
    b_shared_wg_vmem = shared_experts * num_pid_m_shared * one_expert_b * b_loads
    b_shared_dup = max(0.0, b_shared_wg_vmem - b_shared_compulsory)

    b_compulsory = b_routed_compulsory + b_shared_compulsory
    b_wg_vmem = b_routed_wg_vmem + b_shared_wg_vmem
    b_dup = b_routed_dup + b_shared_dup

    # Combined compulsory bytes of all concurrently reused operands (competing jointly for L2/L3 capacity)
    joint_reused_comp = (
        (a_compulsory if a_dup > 0.0 else 0.0)
        + (b_routed_compulsory if b_routed_dup > 0.0 else 0.0)
        + (b_shared_compulsory if b_shared_dup > 0.0 else 0.0)
    )

    experts_per_tok = problem.total_routed_tokens / problem.input_rows
    a_peers_same_exp = 1.0 / max(1e-9, 1.0 - wc["spatial_l2_a"]) if wc["spatial_l2_a"] < 1.0 else float(slots_same_k)
    tok_exp_on_xcd = experts_per_tok if a_compulsory <= l2_xcd else min(experts_per_tok, exp_concurrent_xcd)
    a_l2_fanout = max(1.0, a_peers_same_exp * tok_exp_on_xcd * a_loads)
    a_spatial_l2 = max(0.0, 1.0 - 1.0 / a_l2_fanout)

    a_l2_bytes, a_l3_bytes, a_spill_bytes = compute_operand_cache_splits(
        dup_bytes=a_dup,
        compulsory_bytes=a_compulsory,
        extra_xcd_copy_bytes=wc["extra_xcd_copies_a"] * eff_bm * k_per_split * a_bytes,
        spatial_l2=a_spatial_l2,
        l2_carry=wc["l2_carry_a"],
        spatial_l3=wc["spatial_l3_a"],
        l3_carry=wc["l3_carry_a"],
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

    b_routed_l2_bytes, b_routed_l3_bytes, b_routed_spill_bytes = compute_operand_cache_splits(
        dup_bytes=b_routed_dup,
        compulsory_bytes=b_routed_compulsory,
        extra_xcd_copy_bytes=wc["extra_xcd_copies_b"] * eff_bn * k_per_split * b_bytes,
        spatial_l2=1 - (1 - wc["spatial_l2_b"]) / b_loads,
        l2_carry=wc["l2_carry_b"],
        spatial_l3=wc["spatial_l3_b"],
        l3_carry=wc["l3_carry_b"],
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

    # Shared B L2/L3 reuse (always sees all M tokens -> simulate its own (num_pid_m_shared, num_pid_n) dispatch)
    if b_shared_dup > 0:
        sh_w, sh_c = resolve_gemm_wc(
            config.pid_traversal, config.group_size_m, config.chunk_size, num_pid_m_shared
        )
        wc_sh = simulate_gemm_dispatch(num_pid_m_shared, num_pid_n, sh_w, sh_c, num_xcds, slots_same_k)
        b_shared_l2_bytes, b_shared_l3_bytes, b_shared_spill_bytes = compute_operand_cache_splits(
            dup_bytes=b_shared_dup,
            compulsory_bytes=b_shared_compulsory,
            extra_xcd_copy_bytes=wc_sh["extra_xcd_copies_b"] * eff_bn * k_per_split * b_bytes,
            spatial_l2=1 - (1 - wc_sh["spatial_l2_b"]) / b_loads,
            l2_carry=wc_sh["l2_carry_b"],
            spatial_l3=wc_sh["spatial_l3_b"],
            l3_carry=wc_sh["l3_carry_b"],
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
    else:
        b_shared_l2_bytes = b_shared_l3_bytes = b_shared_spill_bytes = 0.0

    b_l2_bytes = b_routed_l2_bytes + b_shared_l2_bytes
    b_l3_bytes = b_routed_l3_bytes + b_shared_l3_bytes
    b_spill_bytes = b_routed_spill_bytes + b_shared_spill_bytes

    # 3. Combine A and B pools via shared 4-bucket additive VMEM model
    compulsory_ab = a_compulsory + b_compulsory
    wg_vmem_bytes = a_wg_vmem + b_wg_vmem
    compulsory_hbm_bytes = min(compulsory_ab, wg_vmem_bytes)
    duplicated_bytes = a_dup + b_dup
    l2_hit_bytes = a_l2_bytes + b_l2_bytes
    l3_hit_bytes = a_l3_bytes + b_l3_bytes
    hbm_spill_bytes = a_spill_bytes + b_spill_bytes

    mem_stats = compute_additive_vmem_time(
        compulsory_hbm_bytes=compulsory_hbm_bytes,
        hbm_spill_bytes=hbm_spill_bytes,
        l3_hit_bytes=l3_hit_bytes,
        l2_hit_bytes=l2_hit_bytes,
        hw_spec=hw_spec,
    )
    frac_l2 = mem_stats["memory_hierarchy"]["frac_l2"]
    frac_l3 = mem_stats["memory_hierarchy"]["frac_l3"]
    eff_l2_reuse = 1.0 / (1.0 - frac_l2) if frac_l2 < 1.0 else 10.0

    raw_st = (g_m * g_n) * (eff_bm + eff_bn)
    uniq_st = g_m * eff_bm + g_n * eff_bn
    theo_l2_reuse = raw_st / uniq_st if uniq_st > 0 else 1.0
    l3_full_fit = min(1.0, l3_bytes / compulsory_ab) if compulsory_ab > 0 else 1.0
    l3_hit_on_l2_miss = (
        l3_hit_bytes / max(1.0, duplicated_bytes - l2_hit_bytes)
        if duplicated_bytes > l2_hit_bytes
        else 0.0
    )

    warnings: List[str] = []
    if num_xcds > 1 and config.pid_traversal != "xcd_chunked" and total_wgs >= num_xcds:
        warnings.append(f"Compare '{config.pid_traversal}' against 'xcd_chunked' for L2/LLC reuse.")
    if config.pid_traversal == "xcd_chunked" and llc_coh < 0.35 and total_wgs >= num_xcds * 8:
        warnings.append(f"Low cross-XCD reuse at C={config.chunk_size} (LLC coherence={llc_coh:.2f}); compare other chunk sizes.")
    if l2_ws_xcd > l2_xcd:
        warnings.append(f"L2 working set/XCD ({l2_ws_xcd / 1e6:.2f} MB) > L2 slice ({l2_xcd / 1e6:.2f} MB).")
    if problem.is_moe and b_routed_dup == 0.0 and config.pid_traversal == "col_major":
        warnings.append(
            "Routed MoE weights have 0x reuse (b_dup=0): sweep N contiguously inside each expert "
            "((expert, N)) for HBM row-buffer streaming rather than scattering across concurrent experts."
        )

    return {
        "wave_loads": {"a": a_loads, "b": b_loads},
        "traversal": {
            "policy": config.pid_traversal,
            "window_m": eff_w,
            "group_size_m": config.group_size_m,
            "chunk_size": eff_c,
            "supertile_m_per_xcd": round(g_m, 2),
            "supertile_n_per_xcd": round(g_n, 2),
            "u_m_chip": u_m_chip,
            "u_n_chip": u_b_chip,
            "sorted_moe_grid": use_sorted_moe,
            "wgs_per_xcd_concurrent": wgs_xcd_active,
            "experts_concurrent_per_xcd": exp_concurrent_xcd,
            "xcd_locality_factor": round(l2_loc, 3),
            "llc_coherence_factor": round(llc_coh, 3),
        },
        "l2": {
            "size_per_xcd_bytes": l2_xcd,
            "total_size_bytes": l2_xcd * num_xcds,
            "working_set_per_xcd_bytes": l2_ws_xcd,
            "capacity_fit_ratio": round(l2_fit, 4),
            "theoretical_reuse": round(theo_l2_reuse, 2),
            "effective_reuse": round(eff_l2_reuse, 2),
            "hit_rate": round(frac_l2, 4),
        },
        "l3_mall": {
            "size_bytes": l3_bytes,
            "full_ab_bytes": compulsory_ab,
            "chip_k_window_bytes": chip_win,
            "full_fit_ratio": round(l3_full_fit, 4),
            "hit_rate_on_l2_miss": round(l3_hit_on_l2_miss, 4),
            "overall_hit_rate": round(frac_l3, 4),
        },
        "operand_pools": {
            "a": {
                "compulsory_bytes": round(a_compulsory, 1),
                "wg_vmem_bytes": round(a_wg_vmem, 1),
                "duplicated_bytes": round(a_dup, 1),
                "l2_fanout": round(a_l2_fanout, 1),
                "l2_hit_bytes": round(a_l2_bytes, 1),
                "l3_hit_bytes": round(a_l3_bytes, 1),
                "hbm_spill_bytes": round(a_spill_bytes, 1),
            },
            "b": {
                "compulsory_bytes": round(b_compulsory, 1),
                "wg_vmem_bytes": round(b_wg_vmem, 1),
                "duplicated_bytes": round(b_dup, 1),
                "l2_hit_bytes": round(b_l2_bytes, 1),
                "l3_hit_bytes": round(b_l3_bytes, 1),
                "hbm_spill_bytes": round(b_spill_bytes, 1),
                "in_reuse_pool": b_dup > 0.0,
                "routed_in_reuse_pool": b_routed_dup > 0.0,
                "shared_in_reuse_pool": b_shared_dup > 0.0,
                "routed_compulsory_bytes": round(b_routed_compulsory, 1),
                "shared_compulsory_bytes": round(b_shared_compulsory, 1),
                "shared_l2_hit_bytes": round(b_shared_l2_bytes, 1),
            },
        },
        "vmem_decomposition": mem_stats["vmem_decomposition"],
        "memory_hierarchy": mem_stats["memory_hierarchy"],
        "warnings": warnings,
    }

