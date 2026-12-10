"""Unified compulsory + duplicated memory hierarchy model & HipKittens (W, C) XCD swizzling."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from analyzers.gemm.types import KernelConfig, ProblemSpec
from specs.loader import resolve_problem_dtypes
from utils import cdiv, clamp


def _supertile_and_coherence(
    traversal: str,
    window_m: int,
    chunk_size: int,
    num_pid_m: int,
    num_pid_n: int,
    wgs_same_exp: int,
    wgs_xcd_active: int,
    num_xcds: int,
) -> tuple[int, int, float, float]:
    """Return (g_m, g_n, l2_xcd_locality, llc_xcd_coherence) per HipKittens Algorithm 1.

    - window_m (W): vertical folding height controlling per-XCD L2 tile shape.
    - chunk_size (C): contiguous blocks assigned per XCD controlling L2 vs. LLC trade-off.
    """
    wgs = max(1, wgs_same_exp)
    band_blocks = max(1, window_m * num_pid_n)

    if traversal == "row_major":
        g_n = min(num_pid_n, wgs)
        g_m = min(num_pid_m, max(1, cdiv(wgs, max(1, g_n))))
        # Under hardware round-robin (xcd = (m * num_pid_n + n) % num_xcds), vertical column
        # pinning depends on gcd(num_pid_n, num_xcds) / num_xcds:
        # e.g., num_pid_n=36 on 4 XCDs -> 1.0 (exact pinning), 18 on 4 XCDs -> 0.5, 57 on 8 -> 0.125.
        align = math.gcd(max(1, num_pid_n), num_xcds) / max(1, num_xcds)
        l2_loc = clamp(0.20 + 0.65 * align, 0.20, 0.85) if num_xcds > 1 else 1.0
        llc_coh = 0.90
    elif traversal == "col_major":
        g_m = min(num_pid_m, wgs)
        g_n = min(num_pid_n, max(1, cdiv(wgs, max(1, g_m))))
        align = math.gcd(max(1, num_pid_m), num_xcds) / max(1, num_xcds)
        l2_loc = clamp(0.20 + 0.65 * align, 0.20, 0.85) if num_xcds > 1 else 1.0
        llc_coh = 0.90
    elif traversal == "swizzle_m":
        g_m = min(num_pid_m, max(1, window_m))
        g_n = min(num_pid_n, max(1, cdiv(wgs, g_m)))
        l2_loc = 0.65 if num_xcds > 1 else 1.0
        llc_coh = 0.85
    else:  # "xcd_chunked" -> HipKittens Algorithm 1 (W = group_size_m, C = chunk_size)
        eff_c = min(chunk_size, wgs)
        g_m = min(num_pid_m, max(1, min(window_m, eff_c)))
        g_n = min(num_pid_n, max(1, cdiv(eff_c, g_m)))
        # Tiny C (< ~16) fragments L2 chunks; C >= ~min(wgs_xcd, 20) achieves full L2 locality
        l2_loc = clamp(chunk_size / max(1.0, min(wgs_xcd_active, 20)), 0.35, 1.0)
        # Cross-XCD LLC coherence: how many W-tall row bands are spanned simultaneously by nXCD * C
        bands_spanned = max(1.0, (num_xcds * chunk_size) / band_blocks)
        llc_coh = clamp(1.0 / bands_spanned, 0.08, 1.0)

    return g_m, g_n, l2_loc, llc_coh



def analyze_cache(
    problem: ProblemSpec,
    config: KernelConfig,
    hw_spec: Dict[str, Any],
    wg_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Model compulsory HBM + duplicated (L2 / L3 / HBM-spill) traffic & HipKittens (W, C) swizzle."""
    dt = resolve_problem_dtypes(problem, hw_spec)
    a_bytes = dt["a_bytes"]
    b_bytes = dt["b_bytes"]
    num_xcds = int(hw_spec["num_xcds"])
    cus_per_xcd = int(hw_spec.get("cus_per_xcd", int(hw_spec["num_cus"]) // num_xcds))
    cache = hw_spec["cache"]
    l2_xcd = int(cache["l2_bytes_per_xcd"])
    l3_bytes = int(cache["l3_bytes"])

    l2_bw = float(cache["l2_bandwidth_bytes_per_sec"])
    l3_bw = float(cache["l3_bandwidth_bytes_per_sec"])
    hbm_peak = float(hw_spec["mem"]["bandwidth_bytes_per_sec"])
    hbm_bw = hbm_peak * float(hw_spec["mem"].get("achievable_bw_ratio", 0.80))
    hbm_miss_bw = hbm_peak * float(hw_spec["mem"].get("miss_bw_ratio", 0.625))

    l2_lat = float(cache["l2_latency_cycles"])
    l3_lat = float(cache["l3_latency_cycles"])
    hbm_lat = float(hw_spec["mem"]["latency_cycles"])

    active_routed = problem.active_routed_experts
    shared_experts = problem.shared_experts
    active_experts = problem.active_experts
    num_pid_m_routed = wg_report["grid"]["num_pid_m"] if wg_report else cdiv(problem.avg_m_per_routed_expert, config.block_m)
    num_pid_m_shared = (
        wg_report["grid"]["num_pid_m_shared"]
        if wg_report
        else (cdiv(problem.M, config.block_m) if shared_experts > 0 else 0)
    )
    num_pid_n = wg_report["grid"]["num_pid_n"] if wg_report else cdiv(problem.N, config.block_n)
    total_m_tiles = active_routed * num_pid_m_routed + shared_experts * num_pid_m_shared
    wgs_per_expert = num_pid_m_routed * num_pid_n * config.ksplit
    total_wgs = total_m_tiles * num_pid_n * config.ksplit

    wgs_xcd_active = min(cus_per_xcd * config.wgs_per_cu, max(1, cdiv(total_wgs, num_xcds)))
    wgs_same_exp = min(wgs_xcd_active, wgs_per_expert)
    exp_concurrent_xcd = max(1, cdiv(wgs_xcd_active, max(1, wgs_per_expert)))

    g_m, g_n, l2_loc, llc_coh = _supertile_and_coherence(
        config.pid_traversal,
        config.group_size_m,
        config.chunk_size,
        num_pid_m_routed,
        num_pid_n,
        wgs_same_exp,
        wgs_xcd_active,
        num_xcds,
    )

    # 1. Per-XCD L2 working set (using masked effective tile rows/cols and per-operand storage bytes)
    eff_bm = problem.total_routed_tokens / max(1, total_m_tiles)
    eff_bn = problem.N / num_pid_n
    k_win = config.block_k * max(1, config.num_stages)
    l2_ws_xcd = (g_m * eff_bm * a_bytes + g_n * eff_bn * b_bytes) * k_win * exp_concurrent_xcd
    l2_fit = min(1.0, l2_xcd / l2_ws_xcd) if l2_ws_xcd > 0 else 1.0
    sk_pen = 1.0 / (1.0 + 0.15 * (config.ksplit - 1)) if config.ksplit > 1 else 1.0

    # 2. Separate A and B compulsory + duplicated pools
    # --- Pool A (Activations): unique M tokens compulsory; shared across (top_k + shared) experts & num_pid_n ---
    a_compulsory = problem.M * problem.K * a_bytes
    a_wg_vmem = num_pid_n * problem.total_routed_tokens * problem.K * a_bytes
    a_dup = max(0.0, a_wg_vmem - a_compulsory)

    # Unified A L2 fan-out: g_n (intra-expert N-tiles) * cross-expert token sharing on the same XCD
    # For dense GEMM (top_k=1, shared_experts=0), experts_per_tok == 1 -> reduces cleanly to g_n!
    experts_per_tok = problem.top_k + shared_experts
    if config.pid_traversal == "xcd_chunked" or num_xcds == 1:
        tok_exp_on_xcd = (
            float(experts_per_tok)
            if a_compulsory <= l2_xcd * 0.25
            else float(min(experts_per_tok, max(1, exp_concurrent_xcd)))
        )
    else:
        tok_exp_on_xcd = max(1.0, experts_per_tok * l2_loc)

    a_l2_fanout = max(1.0, g_n * tok_exp_on_xcd)
    a_l2_cap = 0.99 if (problem.is_moe and a_compulsory <= l2_xcd * 0.25) else 0.92
    a_l2_hit_on_dup = clamp((1.0 - 1.0 / a_l2_fanout) * l2_fit * l2_loc * sk_pen, 0.0, a_l2_cap)
    l3_a_fit = min(1.0, l3_bytes / a_compulsory) if a_compulsory > 0 else 1.0
    l3_a_hit_cond = clamp(max(l3_a_fit * 0.95, 0.85 * llc_coh), 0.0, 0.95)

    a_l2_bytes = a_dup * a_l2_hit_on_dup
    a_l3_bytes = (a_dup - a_l2_bytes) * l3_a_hit_cond
    a_spill_bytes = a_dup - a_l2_bytes - a_l3_bytes

    # --- Pool B (Weights): split cleanly into Routed Experts (avg_m_routed) and Shared Experts (m = M) ---
    b_routed_compulsory = active_routed * problem.N * problem.K * b_bytes
    b_routed_wg_vmem = num_pid_m_routed * b_routed_compulsory
    b_routed_dup = max(0.0, b_routed_wg_vmem - b_routed_compulsory)

    b_shared_compulsory = shared_experts * problem.N * problem.K * b_bytes
    b_shared_wg_vmem = num_pid_m_shared * b_shared_compulsory if shared_experts > 0 else 0.0
    b_shared_dup = max(0.0, b_shared_wg_vmem - b_shared_compulsory)

    b_compulsory = b_routed_compulsory + b_shared_compulsory
    b_wg_vmem = b_routed_wg_vmem + b_shared_wg_vmem
    b_dup = b_routed_dup + b_shared_dup

    chip_win = l2_ws_xcd * min(num_xcds, max(1, total_wgs))
    l3_b_full_fit = min(1.0, l3_bytes / b_compulsory) if b_compulsory > 0 else 1.0
    l3_b_wave_fit = min(1.0, l3_bytes / chip_win) if chip_win > 0 else 1.0

    # Routed B L2/L3 reuse (0 when num_pid_m_routed == 1, e.g., decode MoE)
    b_routed_l2_hit = clamp((1.0 - 1.0 / max(1, g_m)) * l2_fit * l2_loc * sk_pen, 0.0, 0.92) if b_routed_dup > 0 else 0.0
    xcds_per_expert = max(1.0, wgs_per_expert / max(1, cus_per_xcd * config.wgs_per_cu))
    moe_b_xcd_share = 1.0 if not problem.is_moe else clamp((xcds_per_expert - 0.5) / max(1.0, num_xcds * 0.25), 0.10, 1.0)
    b_routed_l3_cond = (
        clamp(max(l3_b_full_fit * 0.92, l3_b_wave_fit * 0.85) * llc_coh * moe_b_xcd_share, 0.0, 0.95)
        if b_routed_dup > 0
        else 0.0
    )
    b_routed_l2_bytes = b_routed_dup * b_routed_l2_hit
    b_routed_l3_bytes = (b_routed_dup - b_routed_l2_bytes) * b_routed_l3_cond
    b_routed_spill_bytes = b_routed_dup - b_routed_l2_bytes - b_routed_l3_bytes

    # Shared B L2/L3 reuse (always sees all M tokens -> enters reuse pool whenever num_pid_m_shared > 1)
    g_m_shared = min(num_pid_m_shared, max(1, config.group_size_m)) if shared_experts > 0 else 1
    b_shared_l2_hit = (
        clamp((1.0 - 1.0 / max(1, g_m_shared)) * l2_fit * l2_loc * sk_pen, 0.0, 0.92)
        if b_shared_dup > 0
        else 0.0
    )
    b_shared_l3_cond = (
        clamp(max(l3_b_full_fit * 0.92, l3_b_wave_fit * 0.85) * llc_coh, 0.0, 0.95)
        if b_shared_dup > 0
        else 0.0
    )
    b_shared_l2_bytes = b_shared_dup * b_shared_l2_hit
    b_shared_l3_bytes = (b_shared_dup - b_shared_l2_bytes) * b_shared_l3_cond
    b_shared_spill_bytes = b_shared_dup - b_shared_l2_bytes - b_shared_l3_bytes

    b_l2_bytes = b_routed_l2_bytes + b_shared_l2_bytes
    b_l3_bytes = b_routed_l3_bytes + b_shared_l3_bytes
    b_spill_bytes = b_routed_spill_bytes + b_shared_spill_bytes

    # 3. Combine A and B pools into unified compulsory + duplicated VMEM time
    compulsory_ab = a_compulsory + b_compulsory
    wg_vmem_bytes = a_wg_vmem + b_wg_vmem
    compulsory_hbm_bytes = min(compulsory_ab, wg_vmem_bytes)
    duplicated_bytes = a_dup + b_dup
    duplication_factor = wg_vmem_bytes / compulsory_hbm_bytes if compulsory_hbm_bytes > 0 else 1.0

    l2_hit_bytes = a_l2_bytes + b_l2_bytes
    l3_hit_bytes = a_l3_bytes + b_l3_bytes
    hbm_spill_bytes = a_spill_bytes + b_spill_bytes

    t_comp_us = (compulsory_hbm_bytes / hbm_bw) * 1e6
    t_spill_us = (hbm_spill_bytes / hbm_miss_bw) * 1e6
    t_l3_us = (l3_hit_bytes / l3_bw) * 1e6
    t_l2_us = (l2_hit_bytes / l2_bw) * 1e6
    total_vmem_us = t_comp_us + t_spill_us + t_l3_us + t_l2_us

    eff_bw = (wg_vmem_bytes / (total_vmem_us * 1e-6)) if total_vmem_us > 0 else hbm_bw
    frac_l2 = l2_hit_bytes / wg_vmem_bytes if wg_vmem_bytes > 0 else 0.0
    frac_l3 = l3_hit_bytes / wg_vmem_bytes if wg_vmem_bytes > 0 else 0.0
    frac_hbm = (compulsory_hbm_bytes + hbm_spill_bytes) / wg_vmem_bytes if wg_vmem_bytes > 0 else 1.0
    hbm_floor = compulsory_hbm_bytes / wg_vmem_bytes if wg_vmem_bytes > 0 else 1.0
    eff_lat = frac_l2 * l2_lat + frac_l3 * l3_lat + frac_hbm * hbm_lat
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
        warnings.append(f"Traversal '{config.pid_traversal}' is not XCD-aware; 'xcd_chunked' (W, C) improves L2/LLC.")
    if config.pid_traversal == "xcd_chunked" and llc_coh < 0.35 and total_wgs >= num_xcds * 8:
        warnings.append(f"chunk_size C={config.chunk_size} is too large (LLC coherence={llc_coh:.2f}); reduce C to ~16-64.")
    if l2_ws_xcd > l2_xcd:
        warnings.append(f"L2 working set/XCD ({l2_ws_xcd / 1e6:.2f} MB) > L2 slice ({l2_xcd / 1e6:.2f} MB).")
    if problem.is_moe and b_routed_dup == 0.0 and config.pid_traversal == "col_major":
        warnings.append(
            "Routed MoE weights have 0x reuse (b_dup=0): sweep N contiguously inside each expert "
            "((expert, N)) for HBM row-buffer streaming rather than scattering across concurrent experts."
        )

    return {
        "traversal": {
            "policy": config.pid_traversal,
            "window_m": config.group_size_m,
            "group_size_m": config.group_size_m,
            "chunk_size": config.chunk_size,
            "supertile_m_per_xcd": g_m,
            "supertile_n_per_xcd": g_n,
            "wgs_per_xcd_concurrent": wgs_xcd_active,
            "experts_concurrent_per_xcd": exp_concurrent_xcd,
            "xcd_locality_factor": round(l2_loc, 2),
            "llc_coherence_factor": round(llc_coh, 2),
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
        "vmem_decomposition": {
            "total_wg_vmem_bytes": round(wg_vmem_bytes, 1),
            "compulsory_hbm_bytes": round(compulsory_hbm_bytes, 1),
            "duplicated_bytes": round(duplicated_bytes, 1),
            "duplication_factor": round(duplication_factor, 2),
            "l2_hit_bytes": round(l2_hit_bytes, 1),
            "l3_hit_bytes": round(l3_hit_bytes, 1),
            "hbm_spill_bytes": round(hbm_spill_bytes, 1),
            "compulsory_hbm_time_us": round(t_comp_us, 3),
            "hbm_spill_miss_time_us": round(t_spill_us, 3),
            "l3_hit_time_us": round(t_l3_us, 3),
            "l2_hit_time_us": round(t_l2_us, 3),
            "total_vmem_time_us": round(total_vmem_us, 3),
        },
        "memory_hierarchy": {
            "frac_l2": round(frac_l2, 4),
            "frac_l3": round(frac_l3, 4),
            "frac_hbm": round(frac_hbm, 4),
            "compulsory_hbm_floor_frac": round(hbm_floor, 4),
            "effective_bw_bytes_per_sec": round(eff_bw, 1),
            "effective_bw_tb_per_sec": round(eff_bw / 1e12, 2),
            "effective_vmem_latency_cycles": round(eff_lat, 1),
            "total_wg_vmem_bytes": wg_vmem_bytes,
            "estimated_hbm_bytes": round(compulsory_hbm_bytes + hbm_spill_bytes, 1),
        },
        "warnings": warnings,
    }

