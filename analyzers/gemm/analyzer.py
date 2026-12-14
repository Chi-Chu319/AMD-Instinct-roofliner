"""Unified JSON-first GEMM/MoE analytical engine orchestrating all sub-analyzers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analyzers.core.roofline import estimate_performance
from analyzers.gemm.cache import analyze_cache
from analyzers.gemm.lds import analyze_lds
from analyzers.gemm.pipeline import analyze_pipeline
from analyzers.gemm.registers import analyze_registers
from analyzers.gemm.roofline import analyze_roofline
from analyzers.gemm.types import KernelConfig, ProblemSpec
from analyzers.gemm.workgroup import analyze_workgroup
from specs.loader import load_spec


def analyze(
    problem: ProblemSpec,
    config: KernelConfig,
    arch: str = "gfx950",
    hw_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all sub-analyses and return a unified JSON-serializable report."""
    spec = hw_spec if hw_spec is not None else load_spec(arch)

    roofline = analyze_roofline(problem, config, spec)
    workgroup = analyze_workgroup(problem, config, spec)
    registers = analyze_registers(problem, config, spec, workgroup["cu_mapping"]["active_wgs_per_cu"])
    lds = analyze_lds(problem, config, spec)
    cache = analyze_cache(problem, config, spec, wg_report=workgroup)
    pipeline = analyze_pipeline(problem, config, spec, lds, cache, registers, workgroup)

    max_wgs_slots = int(workgroup["cu_mapping"]["max_wgs_per_cu_by_slots"])
    max_wgs_regs = int(registers["occupancy"]["max_wgs_per_cu_by_regs"])
    max_wgs_lds = int(lds["capacity"]["max_wgs_per_cu_by_lds"])
    max_wgs_cu = min(max_wgs_slots, max_wgs_regs, max_wgs_lds)

    if max_wgs_regs <= max_wgs_lds and max_wgs_regs <= max_wgs_slots:
        occ_limiter = "registers"
    elif max_wgs_lds <= max_wgs_regs and max_wgs_lds <= max_wgs_slots:
        occ_limiter = "lds"
    else:
        occ_limiter = "hardware_wave_slots"

    feasible = bool(
        workgroup["feasible"] and registers["feasible"] and lds["feasible"] and max_wgs_cu >= config.wgs_per_cu
    )

    clock_ghz = float(spec["clock_ghz"])
    k_iters = int(workgroup["k_loop"]["num_k_iters"])
    splitk_us = float(workgroup["splitk"]["estimated_overhead_us"])
    imbalance = float(workgroup["moe_load_imbalance"])

    timing = estimate_performance(roofline, cache, pipeline, k_iters * imbalance, clock_ghz,
                                  roofline["bytes"]["c_bytes"], splitk_us)
    compute_us = roofline["ideal_roofline"]["compute_time_us"]
    main_us = max(timing["pipeline_time_us"], timing["transfer_time_us"], compute_us)

    if not feasible:
        bottleneck = "infeasible_resource_constraint"
    elif splitk_us > main_us:
        bottleneck = "splitk_reduction"
    elif compute_us == main_us:
        bottleneck = "peak_compute"
    elif timing["transfer_time_us"] >= timing["pipeline_time_us"]:
        bottleneck = "hbm_and_cache_bandwidth"
    elif workgroup["cu_mapping"]["cu_utilization"] < 0.75:
        bottleneck = "cu_underutilization"
    elif pipeline["dominant_pipe"] == "mfma" and roofline["padding_efficiency"]["total"] < 0.65:
        bottleneck = "tile_padding_waste"
    else:
        bottleneck = f"pipeline_{pipeline['dominant_pipe']}"

    warnings: List[str] = (
        workgroup["warnings"] + registers["warnings"] + lds["warnings"] + cache["warnings"] + pipeline["warnings"]
    )

    return {
        "schema_version": "1.1",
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
