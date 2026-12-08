"""Unified JSON-first GEMM/MoE analytical engine orchestrating all sub-analyzers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from analysis.cache.cache import analyze_cache
from analysis.lds.lds import analyze_lds
from analysis.pipeline.pipeline import analyze_pipeline
from analysis.registers.registers import analyze_registers
from analysis.roofline.roofline import analyze_roofline
from analysis.types import KernelConfig, ProblemSpec
from analysis.workgroup.workgroup import analyze_workgroup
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
    registers = analyze_registers(problem, config, spec)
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
    rounds = int(workgroup["cu_mapping"]["dispatch_rounds"])
    k_iters = int(workgroup["k_loop"]["num_k_iters"])
    eff_cyc_k = float(pipeline["scheduling"]["effective_cycles_per_cu_per_k_tile"])
    splitk_us = float(workgroup["splitk"]["estimated_overhead_us"])
    imbalance = float(workgroup["moe_load_imbalance"])

    # Account for sustained clock / scheduler / epilogue efficiency smoothly (avoids flat clipping)
    sustained_eff = float(spec.get("compute", {}).get("achievable_mfma_ratio", 0.85))
    kernel_us = (rounds * k_iters * eff_cyc_k * imbalance) / (clock_ghz * 1e3 * sustained_eff)

    # Physical VMEM transfer floor: compulsory HBM + HBM cache spills + L3 hits + L2 hits + C output write
    hbm_bw = float(roofline["hardware_ceilings"]["hbm_achievable_bw_bytes_per_sec"])
    c_write_us = (float(roofline["bytes"]["c_bytes"]) / hbm_bw) * 1e6
    vmem_decomp_us = float(cache["vmem_decomposition"]["total_vmem_time_us"]) + c_write_us

    peak_tflops = float(roofline["hardware_ceilings"]["peak_tflops"])
    total_flops = float(roofline["total_flops"])

    est_time_us = max(kernel_us, vmem_decomp_us) + splitk_us
    est_tflops = (total_flops / (est_time_us * 1e-6)) / 1e12 if est_time_us > 0 else 0.0
    ideal_tflops = float(roofline["ideal_roofline"]["roofline_tflops"])
    roof_eff = min(1.0, est_tflops / ideal_tflops) if ideal_tflops > 0 else 0.0
    peak_eff = min(1.0, est_tflops / peak_tflops) if peak_tflops > 0 else 0.0

    if not feasible:
        bottleneck = "infeasible_resource_constraint"
    elif workgroup["cu_mapping"]["cu_utilization"] < 0.75:
        bottleneck = "cu_underutilization"
    elif roofline["padding_efficiency"]["total"] < 0.65:
        bottleneck = "tile_padding_waste"
    elif vmem_decomp_us >= kernel_us and roofline["problem_regime"] == "memory_bound":
        bottleneck = "hbm_and_cache_bandwidth"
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
            "effective_waves_per_cu": min(config.wgs_per_cu, max_wgs_cu) * config.waves_per_wg,
            "estimated_time_us": round(est_time_us, 3),
            "estimated_tflops": round(est_tflops, 2),
            "ideal_roofline_tflops": round(ideal_tflops, 2),
            "roofline_efficiency": round(roof_eff, 4),
            "peak_compute_efficiency": round(peak_eff, 4),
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
