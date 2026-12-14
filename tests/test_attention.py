"""Unit and integration tests for Attention analysis, attn_optimizer, and attn_cli."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

from analyzers.attention import AttentionKernelConfig, AttentionProblemSpec, analyze_attention
from analyzers.core.dispatch_sim import simulate_attention_dispatch
from analyzers.core.remappers import remap_attn_hw_slot, remap_attn_slot
from renderers.attention import render_attention_analysis, render_attention_optimization
from optimizers.attn_optimizer import optimize_attention


class TestAttentionEngine(unittest.TestCase):
    def test_gqa_divisibility_enforced(self) -> None:
        with self.assertRaises(ValueError):
            AttentionProblemSpec(batch=1, num_q_heads=30, num_kv_heads=8, seqlen_q=1024, seqlen_kv=1024, head_dim=128)

    def test_causal_xcd_per_head_removes_load_imbalance(self) -> None:
        prob = AttentionProblemSpec(batch=2, num_q_heads=64, num_kv_heads=8, seqlen_q=4096, seqlen_kv=4096, head_dim=128, causal=True, dtype="bf16")
        r_bal = analyze_attention(prob, AttentionKernelConfig(block_m=128, block_n=64, waves_m=4, causal_schedule="xcd_head_balanced"), arch="gfx950")
        r_naive = analyze_attention(prob, AttentionKernelConfig(block_m=128, block_n=64, waves_m=4, causal_schedule="naive"), arch="gfx950")

        self.assertTrue(r_bal["summary"]["feasible"])
        self.assertAlmostEqual(r_bal["roofline"]["causal_active_fraction"], 0.5, places=2)
        self.assertEqual(r_bal["workgroup"]["kv_loop"]["causal_imbalance_factor"], 1.0)
        self.assertGreater(r_naive["workgroup"]["kv_loop"]["causal_imbalance_factor"], 1.1)
        self.assertGreater(r_bal["summary"]["estimated_tflops"], r_naive["summary"]["estimated_tflops"])
        self.assertGreater(r_bal["cache"]["xcd_mapping"]["xcd_kv_locality"], r_naive["cache"]["xcd_mapping"]["xcd_kv_locality"])
        self.assertIn("Attention Forward Roofline Analysis", render_attention_analysis(r_bal))

        # Long-context causal (Sq=32768, BM=128 -> Q=256 = 8*32 SPI chunks on MI355X):
        # naive aliases light Q-blocks onto XCD 0 and heavy onto XCD 7 (~1.87x XCD imbalance!)
        prob_lc = AttentionProblemSpec(batch=1, num_q_heads=32, num_kv_heads=8, seqlen_q=32768, seqlen_kv=32768, head_dim=128, causal=True, dtype="bf16")
        lc_naive = analyze_attention(prob_lc, AttentionKernelConfig(block_m=128, block_n=64, waves_m=4, causal_schedule="naive"), arch="gfx950")
        lc_bal = analyze_attention(prob_lc, AttentionKernelConfig(block_m=128, block_n=64, waves_m=4, causal_schedule="xcd_head_balanced"), arch="gfx950")
        self.assertGreater(lc_naive["workgroup"]["kv_loop"]["max_xcd_work_ratio"], 1.8)
        self.assertLess(lc_naive["workgroup"]["kv_loop"]["min_xcd_work_ratio"], 0.2)
        self.assertEqual(lc_bal["workgroup"]["kv_loop"]["max_xcd_work_ratio"], 1.0)
        self.assertEqual(lc_bal["workgroup"]["kv_loop"]["min_xcd_work_ratio"], 1.0)

        zig = analyze_attention(prob_lc, AttentionKernelConfig(128, 64, causal_schedule="zig_zag"), arch="gfx950")
        self.assertEqual(zig["workgroup"]["kv_loop"]["xcd_work_ratios"], [1.0] * 8)
        self.assertEqual(zig["summary"]["causal_imbalance_factor"], 1.0)
        self.assertEqual(zig["cache"]["xcd_mapping"]["xcd_kv_locality"], 1 / 8)
        self.assertEqual(lc_bal["cache"]["xcd_mapping"]["xcd_kv_locality"], 1.0)
        self.assertGreater(lc_bal["cache"]["memory_hierarchy"]["frac_l2"], zig["cache"]["memory_hierarchy"]["frac_l2"])

    def test_zigzag_dispatch_preserves_symmetric_pairs(self) -> None:
        expected = [[0, 15, 4, 11], [1, 14, 5, 10], [2, 13, 6, 9], [3, 12, 7, 8]]
        for xcd, blocks in enumerate(expected):
            slots = [remap_attn_hw_slot(xcd, s, 1, 1, 16, 1, "zig_zag", 4, 3) for s in range(5)]
            self.assertEqual(slots, [(0, q) for q in blocks] + [None])

    def test_odd_pairs_splits_and_remainder_heads(self) -> None:
        # Three XCDs, two GQA groups, two splits. The middle Q block runs once.
        for schedule, heads in (("zig_zag", 2), ("xcd_head_balanced", 5)):
            expected = [[] for _ in range(3)]
            pair_id = 0
            for head in range(heads):
                for _ in range(2):
                    for split in range(2):
                        if schedule == "xcd_head_balanced" and head < 3:
                            expected[head].extend((head, split, q) for q in reversed(range(7)))
                        else:
                            for pair in ((0, 6), (1, 5), (2, 4), (3,)):
                                expected[pair_id % 3].extend((head, split, q) for q in pair)
                                pair_id += 1
            for xcd, coords in enumerate(expected):
                actual = [remap_attn_slot(xcd, s, heads, 2, 7, 2, schedule, 3, 5)
                          for s in range(len(coords) + 1)]
                self.assertEqual(actual, coords + [None])

            # 7 Q blocks of 64, KV split at 224, KV tiles of 32.
            visits = (2, 4, 6, 7, 7, 7, 7, 0, 0, 0, 1, 3, 5, 7)
            work = [sum(visits[s * 7 + q] for _, s, q in coords) for coords in expected]
            from specs.loader import load_spec
            spec = load_spec("gfx950")
            spec.update(num_xcds=3, num_cus=15, cus_per_xcd=5)
            problem = AttentionProblemSpec(1, heads * 2, heads, 448, 448, 64, causal=True)
            cfg = AttentionKernelConfig(64, 32, split_kv=2, causal_schedule=schedule)
            report = analyze_attention(problem, cfg, hw_spec=spec)
            self.assertEqual(report["workgroup"]["kv_loop"]["xcd_work_ratios"],
                             [round(w * 3 / sum(work), 3) for w in work])

            # Enumerate tile identities independently, including a window cutting a pair.
            sim = simulate_attention_dispatch(heads, 2, 7, 2, schedule, 3, 5, kv_visits=visits)
            windows = []
            for start in (0, 5):
                windows.append([[(h, s, t) for h, s, q in coords[start:start + 5]
                                 for t in range(visits[s * 7 + q])] for coords in expected])
            first, second = windows
            local = sum(len(set(row)) for row in first)
            self.assertAlmostEqual(sim["spatial_l2_kv"], 1 - local / sum(map(len, first)))
            self.assertAlmostEqual(sim["spatial_l3_kv"], 1 - len(set().union(*first)) / local)
            overlap = sum(len(set(a).intersection(b)) for a, b in zip(first, second))
            self.assertAlmostEqual(sim["l2_carry_kv"], overlap / sum(len(set(row)) for row in second))

    def test_cross_attention_different_seqlens(self) -> None:
        prob = AttentionProblemSpec(batch=2, num_q_heads=32, num_kv_heads=8, seqlen_q=512, seqlen_kv=4096, head_dim=128, causal=False, dtype="fp8")
        rep = analyze_attention(prob, AttentionKernelConfig(block_m=128, block_n=64, waves_m=4), arch="gfx950")
        self.assertTrue(rep["summary"]["feasible"])
        self.assertTrue(rep["problem"]["is_cross_attention"])
        self.assertEqual(rep["roofline"]["causal_active_fraction"], 1.0)
        self.assertEqual(rep["workgroup"]["grid"]["num_q_blocks"], 4)

    def test_mla_v_dtype_none_zero_bytes_and_gqa_pack(self) -> None:
        prob = AttentionProblemSpec(batch=1, num_q_heads=128, num_kv_heads=1, seqlen_q=1, seqlen_kv=16384, head_dim=576, causal=True, dtype="bf16", v_dtype="none")
        # D=576 bf16: Q pinned in VGPRs (72V) + K(64x576x2B = 72KB) x 2 stages = 144KB <= 160KB LDS (V=0 bytes!)
        cfg = AttentionKernelConfig(block_m=64, block_n=64, waves_m=4, waves_d=2, split_kv=64, num_stages=2, q_in_vgpr=True)
        rep = analyze_attention(prob, cfg, arch="gfx950")
        self.assertTrue(rep["summary"]["feasible"])
        self.assertTrue(rep["roofline"]["v_shared_no_reload"])
        self.assertEqual(rep["roofline"]["bytes"]["v_bytes"], 0.0)
        self.assertEqual(rep["lds"]["capacity"]["tile_v_bytes"], 0.0)
        self.assertEqual(rep["registers"]["per_wave"]["vgprs_v"], 0)
        self.assertEqual(rep["cache"]["operand_pools"]["v"]["compulsory_bytes"], 0.0)
        self.assertGreater(rep["pipeline"]["mfma_breakdown"]["pv_cycles"], 0.0)
        self.assertEqual(rep["workgroup"]["grid"]["gqa_packed_heads"], 64)

        prob_v = AttentionProblemSpec(batch=1, num_q_heads=128, num_kv_heads=1, seqlen_q=1, seqlen_kv=16384, head_dim=576, causal=True, dtype="bf16")
        rep_v = analyze_attention(prob_v, cfg, arch="gfx950")
        self.assertAlmostEqual(rep["roofline"]["arithmetic_intensity"]["tile_flops_per_byte"], 2.0 * rep_v["roofline"]["arithmetic_intensity"]["tile_flops_per_byte"], places=1)

    def test_attention_optimizer_and_cli(self) -> None:
        prob_pre = AttentionProblemSpec(batch=4, num_q_heads=64, num_kv_heads=8, seqlen_q=8192, seqlen_kv=8192, head_dim=128, causal=True, dtype="bf16")
        res = optimize_attention(prob_pre, arch="gfx950", top_k=3)
        self.assertEqual(res["step1_regime"]["problem_regime"], "compute_bound")
        self.assertEqual(res["top_configs"][0]["config"]["causal_schedule"], "xcd_head_balanced")
        self.assertIn("Top Configurations:", render_attention_optimization(res))

        prob_mla = AttentionProblemSpec(batch=1, num_q_heads=128, num_kv_heads=1, seqlen_q=1, seqlen_kv=16384, head_dim=576, causal=True, dtype="bf16", v_dtype="none")
        res_mla = optimize_attention(prob_mla, arch="gfx950", top_k=3)
        self.assertGreater(res_mla["top_configs"][0]["config"]["split_kv"], 1)

        out_json = subprocess.check_output(
            [sys.executable, "attn_cli.py", "analyze", "-B", "2", "--hq", "64", "--hkv", "8", "--sq", "4096", "--skv", "4096", "-D", "128", "--causal", "--dtype", "bf16", "--arch", "gfx950", "--block-m", "128", "--block-n", "64", "--waves-m", "4", "--format", "json"],
            text=True,
        )
        parsed = json.loads(out_json)
        self.assertTrue(parsed["summary"]["feasible"])
        self.assertEqual(parsed["workload_type"], "attention_fwd")

        out_opt = subprocess.check_output(
            [sys.executable, "attn_cli.py", "optimize", "-B", "1", "--hq", "128", "--hkv", "1", "--sq", "1", "--skv", "8192", "-D", "576", "--causal", "--dtype", "bf16", "--v-dtype", "none", "--arch", "gfx950", "--top-k-configs", "2", "--compact-json", "--format", "json"],
            text=True,
        )
        opt_parsed = json.loads(out_opt)
        self.assertEqual(len(opt_parsed["top_configs"]), 2)
        self.assertTrue(opt_parsed["step1_regime"]["v_shared_no_reload"])

    def test_softmax_exp_on_vs_off_schraudolph_valu(self) -> None:
        cfg = AttentionKernelConfig(block_m=128, block_n=128, waves_m=4, num_stages=2)
        # Hardware v_exp_f32 preset ON (FP8 Attention on gfx950 is exp2-VALU-bound!)
        p_hw = AttentionProblemSpec(batch=2, num_q_heads=64, num_kv_heads=8, seqlen_q=4096, seqlen_kv=4096, head_dim=128, causal=True, dtype="fp8", softmax_exp="on")
        # Preset OFF + packed-VALU Schraudolph emulation (1.0 scalar-equiv exp + 2.5 softmax = 3.5 ops/score,
        # beating CDNA4's 32 exp/clk/CU break-even of 2.0 scalar-equiv exp + 2.5 = 4.5 ops/score)
        p_off = AttentionProblemSpec(batch=2, num_q_heads=64, num_kv_heads=8, seqlen_q=4096, seqlen_kv=4096, head_dim=128, causal=True, dtype="fp8", softmax_exp="off", valu_ops_qk=3.5, valu_ops_o=0.5)

        r_hw = analyze_attention(p_hw, cfg, arch="gfx950")
        r_off = analyze_attention(p_off, cfg, arch="gfx950")

        self.assertGreater(r_hw["pipeline"]["valu_breakdown"]["exp2_cycles"], 0.0)
        self.assertEqual(r_off["pipeline"]["valu_breakdown"]["exp2_cycles"], 0.0)
        # Emulating exp via full-rate VALU cuts total VALU cycles vs hw v_exp_f32
        self.assertLess(
            r_off["pipeline"]["cycles_per_cu_per_kv_step"]["valu"],
            r_hw["pipeline"]["cycles_per_cu_per_kv_step"]["valu"],
        )

    def test_fused_softmax_mxfp6_mxfp4_256x128_8wave_and_cdna4_exp_rate(self) -> None:
        # Paper arXiv:2611.09225: BM=256, BN=128, D=128, 8 waves on MI355X (gfx950)
        cfg = AttentionKernelConfig(block_m=256, block_n=128, waves_m=8, num_stages=2, ping_pong=True)
        p_fp4 = AttentionProblemSpec(batch=1, num_q_heads=24, num_kv_heads=24, seqlen_q=32768, seqlen_kv=32768, head_dim=128, dtype="fp4", softmax_exp="off", valu_ops_qk=1.25)
        p_fp6 = AttentionProblemSpec(batch=1, num_q_heads=24, num_kv_heads=24, seqlen_q=32768, seqlen_kv=32768, head_dim=128, dtype="fp6", softmax_exp="off", valu_ops_qk=1.5)

        r4 = analyze_attention(p_fp4, cfg, arch="gfx950")
        r6 = analyze_attention(p_fp6, cfg, arch="gfx950")
        self.assertTrue(r4["summary"]["feasible"])
        self.assertTrue(r6["summary"]["feasible"])
        # Exact tensor-only VGPRs (S + Q + K + V + L, aligned to gran=4; no fudge misc_vgprs)
        self.assertEqual(r4["registers"]["per_wave"]["vgprs_k"], 32)
        self.assertEqual(r4["registers"]["per_wave"]["vgprs_v"], 32)
        self.assertEqual(r4["registers"]["per_wave"]["vgprs_l"], 2)
        self.assertEqual(r4["registers"]["per_wave"]["vgprs_total"], 140)
        self.assertEqual(r6["registers"]["per_wave"]["vgprs_k"], 48)
        self.assertEqual(r6["registers"]["per_wave"]["vgprs_v"], 48)
        self.assertEqual(r6["registers"]["per_wave"]["vgprs_l"], 2)
        self.assertEqual(r6["registers"]["per_wave"]["vgprs_total"], 176)
        self.assertEqual(r4["pipeline"]["cycles_per_cu_per_kv_step"]["mfma"], 1024.0)

        # CDNA4 (32 exp/clk/CU) has 2x the exp rate of CDNA3 (16 exp/clk/CU)
        p_exp = AttentionProblemSpec(batch=1, num_q_heads=24, num_kv_heads=24, seqlen_q=4096, seqlen_kv=4096, head_dim=128, dtype="bf16", softmax_exp="on")
        c_sm = AttentionKernelConfig(block_m=128, block_n=64, waves_m=4, num_stages=1)
        e942 = analyze_attention(p_exp, c_sm, arch="gfx942")["pipeline"]["valu_breakdown"]["exp2_cycles"]
        e950 = analyze_attention(p_exp, c_sm, arch="gfx950")["pipeline"]["valu_breakdown"]["exp2_cycles"]
        self.assertAlmostEqual(e942, 2.0 * e950, places=1)


if __name__ == "__main__":
    unittest.main()
