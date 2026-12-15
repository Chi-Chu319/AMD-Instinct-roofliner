"""Unified JSON-first CLI for GEMM/MoE roofline analysis and optimization."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from analyzers.gemm.analyzer import analyze
from analyzers.gemm.types import KernelConfig, ProblemSpec
from optimizers.gemm_optimizer import optimize
from renderers.gemm import render_analysis, render_optimization
from specs.loader import list_specs, load_spec


def _add_problem_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-M", "--M", type=int, required=True, help="Rows of A (or num_tokens in MoE mode)")
    parser.add_argument("-N", "--N", type=int, required=True, help="Columns of B")
    parser.add_argument("-K", "--K", type=int, required=True, help="Reduction dimension K")
    parser.add_argument("--dtype", type=str, default="bf16", help="Default dtype for A, B, MFMA (when homogeneous)")
    parser.add_argument("--a-dtype", type=str, default=None, help="Input storage dtype for A (overrides --dtype)")
    parser.add_argument("--b-dtype", type=str, default=None, help="Input storage dtype for B (overrides --dtype)")
    parser.add_argument(
        "--mfma-dtype",
        type=str,
        default=None,
        help="MFMA compute dtype (for mixed-precision / in-kernel quant-dequant; defaults to wider of A/B)",
    )
    parser.add_argument("--out-dtype", type=str, default=None, help="Output storage dtype for C")
    parser.add_argument("--arch", type=str, default="gfx950", help="Target hardware spec name or JSON path")
    parser.add_argument("-E", "--num-experts", type=int, default=1, help="MoE routed expert count (>1 enables MoE mode)")
    parser.add_argument("--top-k", type=int, default=1, help="MoE top-k routed experts per token")
    parser.add_argument("--shared-experts", type=int, default=0, help="Always-active shared experts (each processes all M tokens)")
    parser.add_argument("--load-imbalance", type=float, default=1.0, help="MoE routing skew multiplier (>= 1.0)")
    parser.add_argument("--moe-sorted", action="store_true", help="Enable sorted-expert grouped MoE dispatch (AITER _moe_sorting / FlyDSL)")
    parser.add_argument("--moe-routing", choices=ProblemSpec.VALID_MOE_ROUTINGS, default="uniform", help="MoE routing distribution")
    parser.add_argument("--zipf-alpha", type=float, default=1.0, help="Zipf exponent when --moe-routing zipf")
    parser.add_argument("--expert-counts", type=str, default=None, help="Comma-separated per-expert token counts from a real trace")
    parser.add_argument(
        "--moe-stage", choices=ProblemSpec.VALID_MOE_STAGES, default="standard",
        help="MoE stage: down writes one row per assignment; down_reduce writes one reduced row per token",
    )
    parser.add_argument("--valu-ops-mk", type=float, default=0.0, help="Hot-loop VALU ops per A (BM x BK) element")
    parser.add_argument("--valu-ops-nk", type=float, default=0.0, help="Hot-loop VALU ops per B (BN x BK) element")
    parser.add_argument("--valu-ops-mn", type=float, default=0.0, help="Hot-loop VALU ops per C/acc (BM x BN) element per K-tile")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Output format")


def _problem_from_args(args: argparse.Namespace) -> ProblemSpec:
    exp_counts = None
    if args.expert_counts:
        exp_counts = tuple(int(tok.strip()) for tok in args.expert_counts.split(",") if tok.strip())
    return ProblemSpec(
        M=args.M,
        N=args.N,
        K=args.K,
        dtype=args.dtype,
        a_dtype=args.a_dtype,
        b_dtype=args.b_dtype,
        mfma_dtype=args.mfma_dtype,
        out_dtype=args.out_dtype,
        num_experts=args.num_experts,
        top_k=args.top_k,
        shared_experts=args.shared_experts,
        load_imbalance=args.load_imbalance,
        moe_sorted=args.moe_sorted,
        moe_routing=args.moe_routing,
        zipf_alpha=args.zipf_alpha,
        expert_token_counts=exp_counts,
        moe_stage=args.moe_stage,
        valu_ops_mk=args.valu_ops_mk,
        valu_ops_nk=args.valu_ops_nk,
        valu_ops_mn=args.valu_ops_mn,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemm_cli.py",
        description="ASM-level ROCm GEMM/MoE roofline analysis & multi-factor optimizer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ana = sub.add_parser("analyze", help="Analyze a specific kernel configuration")
    _add_problem_args(p_ana)
    p_ana.add_argument("--BLOCK_SIZE_M", "--block-m", dest="block_m", type=int, required=True)
    p_ana.add_argument("--BLOCK_SIZE_N", "--block-n", dest="block_n", type=int, required=True)
    p_ana.add_argument("--BLOCK_SIZE_K", "--block-k", dest="block_k", type=int, required=True)
    p_ana.add_argument("--waves-m", type=int, default=2)
    p_ana.add_argument("--waves-n", type=int, default=2)
    p_ana.add_argument("--waves-k", type=int, default=1, help="In-WG wave Split-K reduced in LDS (zero HBM Split-K)")
    p_ana.add_argument("--wgs-per-cu", type=int, default=1)
    p_ana.add_argument("--num_stages", "--num-stages", dest="num_stages", type=int, default=2)
    p_ana.add_argument("--k-unroll", type=int, default=None,
                       help="Deprecated: override automatic LDS fragment buffering (1=single, >=2=double where possible)")
    p_ana.add_argument("--ksplit", type=int, default=1)
    p_ana.add_argument("--pid-traversal", choices=KernelConfig.VALID_TRAVERSALS, default="xcd_chunked")
    p_ana.add_argument("--group-size-m", "--window-m", dest="group_size_m", type=int, default=8, help="Window height W (HipKittens Alg. 1)")
    p_ana.add_argument("--chunk-size", type=int, default=32, help="Per-XCD chunk size C (HipKittens Alg. 1)")
    p_ana.add_argument("--lds-mode", choices=KernelConfig.VALID_LDS_MODES, default="auto", help="LDS operand routing ('auto' bypasses non-shared operands)")
    p_ana.add_argument("--no-direct-to-lds", action="store_true")
    p_ana.add_argument("--no-lds-swizzle", action="store_true")
    p_ana.add_argument("--ping-pong", action="store_true")
    p_ana.add_argument("--mfma-m", type=int, default=None)

    p_opt = sub.add_parser("optimize", help="Find optimal kernel configs for a GEMM/MoE problem")
    _add_problem_args(p_opt)
    p_opt.add_argument("--top-k-configs", type=int, default=5)
    p_opt.add_argument("--compact-json", action="store_true", help="Omit nested full analysis in JSON output")

    p_ls = sub.add_parser("list-specs", help="List available hardware specs")
    p_ls.add_argument("--format", choices=("text", "json"), default="text")
    return parser



def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-specs":
        specs_info: List[Dict[str, Any]] = []
        for name in list_specs():
            s = load_spec(name)
            specs_info.append(
                {
                    "name": s["name"],
                    "sku": s.get("sku", s["name"]),
                    "arch_family": s.get("arch_family", ""),
                    "num_cus": s["num_cus"],
                    "num_xcds": s["num_xcds"],
                    "lds_kb": s["lds"]["size_bytes"] // 1024,
                    "hbm_tb_s": round(s["mem"]["bandwidth_bytes_per_sec"] / 1e12, 2),
                    "dtypes": sorted(s["dtypes"].keys()),
                }
            )
        if args.format == "json":
            print(json.dumps(specs_info, indent=2))
        else:
            for item in specs_info:
                print(
                    f"{item['name']:<16} | {item['sku']:<8} ({item['arch_family']}) | "
                    f"{item['num_cus']:>3} CUs, {item['num_xcds']} XCDs | "
                    f"LDS {item['lds_kb']:>3} KB | HBM {item['hbm_tb_s']:.1f} TB/s | "
                    f"dtypes: {', '.join(item['dtypes'])}"
                )
        return 0

    problem = _problem_from_args(args)

    if args.command == "analyze":
        config = KernelConfig(
            block_m=args.block_m,
            block_n=args.block_n,
            block_k=args.block_k,
            waves_m=args.waves_m,
            waves_n=args.waves_n,
            waves_k=args.waves_k,
            wgs_per_cu=args.wgs_per_cu,
            num_stages=args.num_stages,
            k_unroll=args.k_unroll,
            ksplit=args.ksplit,
            pid_traversal=args.pid_traversal,
            group_size_m=args.group_size_m,
            chunk_size=args.chunk_size,
            lds_mode=args.lds_mode,
            direct_to_lds=not args.no_direct_to_lds,
            lds_swizzle=not args.no_lds_swizzle,
            ping_pong=args.ping_pong,
            mfma_m=args.mfma_m,
        )
        report = analyze(problem, config, arch=args.arch)
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(render_analysis(report))
        return 0

    if args.command == "optimize":
        result = optimize(problem, arch=args.arch, top_k=args.top_k_configs)
        if args.compact_json:
            for entry in result["top_configs"]:
                entry.pop("analysis", None)
        if args.format == "json":
            print(json.dumps(result, indent=2))
        else:
            print(render_optimization(result))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

