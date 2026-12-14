"""Dedicated JSON-first CLI for Attention forward-pass roofline analysis & optimization."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List, Optional

from analyzers.attention import AttentionKernelConfig, AttentionProblemSpec, analyze_attention
from renderers.attention import render_attention_analysis, render_attention_optimization
from optimizers.attn_optimizer import optimize_attention
from specs.loader import list_specs, load_spec


def _add_attn_problem_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("-B", "--batch", type=int, default=1, help="Batch size")
    parser.add_argument("--hq", "--num-q-heads", dest="num_q_heads", type=int, required=True, help="Query heads (multiple of --hkv)")
    parser.add_argument("--hkv", "--num-kv-heads", dest="num_kv_heads", type=int, required=True, help="KV heads")
    parser.add_argument("--sq", "--seqlen-q", dest="seqlen_q", type=int, required=True, help="Query sequence length")
    parser.add_argument("--skv", "--seqlen-kv", dest="seqlen_kv", type=int, required=True, help="KV sequence length")
    parser.add_argument("-D", "--head-dim", dest="head_dim", type=int, required=True, help="Head dimension (shared across Q/K/V/O)")
    parser.add_argument("--causal", action="store_true", help="Enable bottom-right causal attention mask")
    parser.add_argument("--dtype", type=str, default="bf16", help="Default dtype for Q, K, V, MFMA")
    parser.add_argument("--q-dtype", type=str, default=None, help="Q storage dtype (or 'none')")
    parser.add_argument("--k-dtype", type=str, default=None, help="K storage dtype (or 'none')")
    parser.add_argument("--v-dtype", type=str, default=None, help="V storage dtype ('none' = 0 bytes for MLA / shared KV)")
    parser.add_argument("--mfma-dtype", type=str, default=None, help="MFMA compute dtype")
    parser.add_argument("--out-dtype", type=str, default=None, help="Output O storage dtype")
    parser.add_argument("--softmax-exp", choices=AttentionProblemSpec.VALID_SOFTMAX_EXP, default="on", help="'on': hw v_exp_f32 + packed softmax preset; 'off': pure user --valu-ops-* (e.g. Schraudolph)")
    parser.add_argument("--valu-ops-qk", type=float, default=0.0, help="Hot-loop VALU ops per (BM x BN) score elem")
    parser.add_argument("--valu-ops-pv", type=float, default=0.0, help="Hot-loop VALU ops per (BN x D) KV elem")
    parser.add_argument("--valu-ops-o", type=float, default=0.0, help="Hot-loop VALU ops per (BM x D) O-tile elem per KV step")
    parser.add_argument("--arch", type=str, default="gfx950", help="Target hardware spec name or JSON path")
    parser.add_argument("--format", choices=("text", "json"), default="text", help="Output format")


def _problem_from_args(args: argparse.Namespace) -> AttentionProblemSpec:
    return AttentionProblemSpec(
        batch=args.batch,
        num_q_heads=args.num_q_heads,
        num_kv_heads=args.num_kv_heads,
        seqlen_q=args.seqlen_q,
        seqlen_kv=args.seqlen_kv,
        head_dim=args.head_dim,
        causal=args.causal,
        dtype=args.dtype,
        q_dtype=args.q_dtype,
        k_dtype=args.k_dtype,
        v_dtype=args.v_dtype,
        mfma_dtype=args.mfma_dtype,
        out_dtype=args.out_dtype,
        softmax_exp=args.softmax_exp,
        valu_ops_qk=args.valu_ops_qk,
        valu_ops_pv=args.valu_ops_pv,
        valu_ops_o=args.valu_ops_o,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attn_cli.py",
        description="ASM-level AMD Instinct Attention (MHA/GQA/Cross/Causal/MLA) roofline analyzer & optimizer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ana = sub.add_parser("analyze", help="Analyze a specific Attention kernel configuration")
    _add_attn_problem_args(p_ana)
    p_ana.add_argument("--block-m", type=int, required=True, help="Q tile rows (BM)")
    p_ana.add_argument("--block-n", type=int, required=True, help="KV tile cols per inner step (BN)")
    p_ana.add_argument("--waves-m", type=int, default=4)
    p_ana.add_argument("--waves-n", type=int, default=1)
    p_ana.add_argument("--waves-d", type=int, default=1)
    p_ana.add_argument("--wgs-per-cu", type=int, default=1)
    p_ana.add_argument("--num-stages", type=int, default=2)
    p_ana.add_argument("--k-unroll", type=int, default=None,
                       help="Deprecated: override automatic LDS fragment buffering (1=single, >=2=double where possible)")
    p_ana.add_argument("--split-kv", type=int, default=1, help="FlashDecoding KV split factor")
    p_ana.add_argument("--gqa-pack", choices=AttentionKernelConfig.VALID_GQA_PACK, default="auto")
    p_ana.add_argument("--q-in-lds", action="store_true", help="Keep Q in static LDS instead of pinning Q in VGPRs")
    p_ana.add_argument("--causal-schedule", choices=AttentionKernelConfig.VALID_CAUSAL_SCHEDULES, default="xcd_head_balanced")
    p_ana.add_argument("--lds-mode", choices=AttentionKernelConfig.VALID_LDS_MODES, default="auto")
    p_ana.add_argument("--no-direct-to-lds", action="store_true")
    p_ana.add_argument("--no-lds-swizzle", action="store_true")
    p_ana.add_argument("--ping-pong", action="store_true")
    p_ana.add_argument("--mfma-m", type=int, default=None)

    p_opt = sub.add_parser("optimize", help="Find optimal Attention kernel configs")
    _add_attn_problem_args(p_opt)
    p_opt.add_argument("--top-k-configs", type=int, default=5)
    p_opt.add_argument("--compact-json", action="store_true")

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
                }
            )
        if args.format == "json":
            print(json.dumps(specs_info, indent=2))
        else:
            for item in specs_info:
                print(
                    f"{item['name']:<16} | {item['sku']:<8} ({item['arch_family']}) | "
                    f"{item['num_cus']:>3} CUs, {item['num_xcds']} XCDs | LDS {item['lds_kb']:>3} KB | HBM {item['hbm_tb_s']:.1f} TB/s"
                )
        return 0

    problem = _problem_from_args(args)

    if args.command == "analyze":
        config = AttentionKernelConfig(
            block_m=args.block_m,
            block_n=args.block_n,
            waves_m=args.waves_m,
            waves_n=args.waves_n,
            waves_d=args.waves_d,
            wgs_per_cu=args.wgs_per_cu,
            num_stages=args.num_stages,
            k_unroll=args.k_unroll,
            split_kv=args.split_kv,
            gqa_pack=args.gqa_pack,
            q_in_vgpr=not args.q_in_lds,
            causal_schedule=args.causal_schedule,
            lds_mode=args.lds_mode,
            direct_to_lds=not args.no_direct_to_lds,
            lds_swizzle=not args.no_lds_swizzle,
            ping_pong=args.ping_pong,
            mfma_m=args.mfma_m,
        )
        report = analyze_attention(problem, config, arch=args.arch)
        if args.format == "json":
            print(json.dumps(report, indent=2))
        else:
            print(render_attention_analysis(report))
        return 0

    if args.command == "optimize":
        result = optimize_attention(problem, arch=args.arch, top_k=args.top_k_configs)
        if args.compact_json:
            for entry in result["top_configs"]:
                entry.pop("analysis", None)
        if args.format == "json":
            print(json.dumps(result, indent=2))
        else:
            print(render_attention_optimization(result))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())

