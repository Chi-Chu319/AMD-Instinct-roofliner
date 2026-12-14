"""Unified JSON-first Attention forward-pass analyzer orchestrating all 6 sub-analyzers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analyzers.attention.cache import analyze_attention_cache
from analyzers.attention.lds import analyze_attention_lds
from analyzers.attention.pipeline import analyze_attention_pipeline
from analyzers.attention.registers import analyze_attention_registers
from analyzers.attention.roofline import analyze_attention_roofline
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec
from analyzers.attention.workgroup import analyze_attention_workgroup
from analyzers.core.roofline import estimate_performance
from specs.loader import load_spec


def analyze_attention(
    problem: AttentionProblemSpec,
    config: AttentionKernelConfig,
    arch: str = "gfx950",
    hw_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all Attention sub-analyses and return a unified JSON-serializable report."""
    spec = hw_spec if hw_spec is not None else load_spec(arch)

    roofline = analyze_attention_roofline(problem, config, spec)
    workgroup = analyze_attention_workgroup(problem, config, spec)
    registers = analyze_attention_registers(problem, config, spec, workgroup["cu_mapping"]["active_wgs_per_cu"])
    lds = analyze_attention_lds(problem, config, spec)
    cache = analyze_attention_cache(problem, config, spec, wg_report=workgroup)
    pipeline = analyze_attention_pipeline(problem, config, spec, lds, cache, registers, workgroup)

    max_slots = int(workgroup["cu_mapping"]["max_wgs_per_cu_by_slots"])
    max_regs = int(registers["occupancy"]["max_wgs_per_cu_by_regs"])
    max_lds = int(lds["capacity"]["max_wgs_per_cu_by_lds"])
    max_wgs_cu = min(max_slots, max_regs, max_lds)

    if max_regs <= max_lds and max_regs <= max_slots:
        occ_limiter = "registers"
    elif max_lds <= max_regs and max_lds <= max_slots:
        occ_limiter = "lds"
    else:
        occ_limiter = "hardware_wave_slots"

    feasible = bool(
        workgroup["feasible"] and registers["feasible"] and lds["feasible"] and max_wgs_cu >= config.wgs_per_cu
    )

    clock_ghz = float(spec["clock_ghz"])
    avg_kv_iters = float(workgroup["kv_loop"]["avg_kv_iters"])
    causal_imb = float(workgroup["kv_loop"]["causal_imbalance_factor"])
    split_kv_us = float(workgroup["split_kv"]["estimated_overhead_us"])

    timing = estimate_performance(roofline, cache, pipeline, avg_kv_iters * causal_imb, clock_ghz,
                                  roofline["bytes"]["o_bytes"], split_kv_us)
    compute_us = roofline["ideal_roofline"]["compute_time_us"]
    main_us = max(timing["pipeline_time_us"], timing["transfer_time_us"], compute_us)

    if not feasible:
        bottleneck = "infeasible_resource_constraint"
    elif split_kv_us > main_us:
        bottleneck = "split_kv_reduction"
    elif compute_us == main_us:
        bottleneck = "peak_compute"
    elif timing["transfer_time_us"] >= timing["pipeline_time_us"]:
        bottleneck = "hbm_and_cache_bandwidth"
    elif workgroup["cu_mapping"]["cu_utilization"] < 0.75:
        bottleneck = "cu_underutilization"
    elif causal_imb > 1.15:
        bottleneck = "causal_load_imbalance"
    else:
        bottleneck = f"pipeline_{pipeline['dominant_pipe']}"

    warnings: List[str] = (
        workgroup["warnings"] + registers["warnings"] + lds["warnings"] + cache["warnings"] + pipeline["warnings"]
    )

    return {
        "schema_version": "1.1",
        "workload_type": "attention_fwd",
        "arch": {
            "name": spec["name"],
            "sku": spec.get("sku", spec["name"]),
            "arch_family": spec.get("arch_family", "unknown"),
            "num_cus": spec["num_cus"],
            "num_xcds": spec["num_xcds"],
            "clock_ghz": clock_ghz,
        },
        "problem": problem.to_dict(),
        "config": config.to_dict(),
        "summary": {
            "feasible": feasible,
            "problem_regime": roofline["problem_regime"],
            "primary_bottleneck": bottleneck,
            "dominant_pipe": pipeline["dominant_pipe"],
            "ranked_pipes": pipeline["ranked_pipes"],
            "recommended_schedule_pattern": pipeline["recommended_schedule_pattern"],
            "resolved_lds_mode": lds["bypass"]["resolved_mode"],
            "causal_imbalance_factor": causal_imb,
            "occupancy_limiter": occ_limiter,
            "max_wgs_per_cu": max_wgs_cu,
            "effective_waves_per_cu": min(workgroup["cu_mapping"]["active_wgs_per_cu"], max_wgs_cu) * config.waves_per_wg,
            **timing,
            "warnings_count": len(warnings),
            "warnings": warnings,
        },
        "roofline": roofline,
        "workgroup": workgroup,
        "registers": registers,
        "lds": lds,
        "cache": cache,
        "pipeline": pipeline,
    }
