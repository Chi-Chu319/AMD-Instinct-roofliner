"""Reference arithmetic and hardware sensitivity, not GPU performance measurements."""

import json
import tempfile
import unittest
from pathlib import Path

from analyzers import (
    AttentionKernelConfig, AttentionProblemSpec, KernelConfig, ProblemSpec, analyze, analyze_attention,
)
from analyzers.core.lds_model import compute_vmem_issue_cycles, reduction_cycles
from renderers.gemm import render_analysis
from specs.loader import get_dtype_spec, list_specs, load_spec, resolve_problem_dtypes


class TestPredictionContract(unittest.TestCase):
    def variant(self, **changes):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "variant.json"
            path.write_text(json.dumps({"extends": "gfx950", "name": "variant", **changes}))
            return load_spec(str(path))

    def test_clock_topology_and_instruction_overrides(self):
        spec = self.variant(num_cus=128, clock_ghz=2.0, dtypes={"fp8": {"tflops": 1000}})
        self.assertEqual(spec["cus_per_xcd"], 16)
        self.assertEqual(spec["mem"]["latency_cycles"], 1000)
        self.assertEqual(spec["cache"]["l2_latency_cycles"], 180)
        self.assertEqual(spec["dtypes"]["fp8"]["tflops"], 1000)
        self.assertEqual(spec["dtypes"]["bf16"]["tflops"], 128 * 4 * 1024 * 2 / 1000)
        self.assertEqual(load_spec("gfx950_mi350x")["mem"]["latency_cycles"], 1100)
        manual = self.variant(mem={"latency_cycles": 500})
        self.assertEqual(manual["mem"]["latency_cycles"], 500)
        with self.assertRaises(ValueError):
            self.variant(mem={"sustained_bw_ratio": 1.2})
        with self.assertRaises(ValueError):
            self.variant(mem={"vgpr_load_bytes_per_lane": 0})
        with self.assertRaises(ValueError):
            self.variant(reduction_launch_us=-1)

    def test_capabilities_not_architecture_name(self):
        spec = self.variant(arch_family="other", mem={"vgpr_load_bytes_per_lane": 8, "issue_cycles_per_wave": 8})
        problem = ProblemSpec(128, 128, 256, a_dtype="fp8", b_dtype="mxfp4")
        self.assertTrue(resolve_problem_dtypes(problem, spec)["native_mixed_mfma"])
        spec["native_mixed_mfma_dtypes"] = []
        self.assertFalse(resolve_problem_dtypes(problem, spec)["native_mixed_mfma"])
        self.assertEqual(compute_vmem_issue_cycles(0, 1024, 1, spec)[0], 4)
        self.assertEqual(reduction_cycles(256, spec), 3)
        spec["max_threads_per_wg"] = 128
        self.assertFalse(analyze(problem, KernelConfig(64, 64, 128, waves_m=2, waves_n=2),
                                 hw_spec=spec)["workgroup"]["feasible"])
        attn = AttentionProblemSpec(1, 1, 1, 64, 64, 64)
        self.assertFalse(analyze_attention(attn, AttentionKernelConfig(64, 64),
                                           hw_spec=spec)["workgroup"]["feasible"])

    def test_mx_selects_scaled_shapes_without_changing_storage_or_peak(self):
        hw = load_spec("gfx950")
        scaled = [{"m": 16, "n": 16, "k": 128, "cycles": 32},
                  {"m": 32, "n": 32, "k": 64, "cycles": 64}]
        for a, b, compute in (("mxfp8", "mxfp4", None), ("mxfp8", "mxfp4", "fp8"),
                              ("fp8", "mxfp4", None), ("mxfp4", "fp8", None),
                              ("fp8", "fp8", "mxfp8")):
            with self.subTest(a=a, b=b, compute=compute):
                p = ProblemSpec(1024, 1152, 5120, a_dtype=a, b_dtype=b, mfma_dtype=compute)
                dt = resolve_problem_dtypes(p, hw)
                self.assertEqual(dt["mfma_spec"]["mfma"], scaled)
                self.assertEqual(dt["mfma_spec"]["tflops"], 5000)
                self.assertEqual(dt["mfma_dtype"], "fp8")
                self.assertEqual(dt["mfma_bytes"], 1)
                self.assertEqual(dt["a_bytes"], {"mxfp8": 33/32, "mxfp4": 17/32, "fp8": 1}[a])
        for mx in ("mxfp4", "mxfp6", "mxfp8"):
            spec = get_dtype_spec(hw, mx)
            self.assertTrue(spec["is_scaled"])
            self.assertEqual(spec["tflops"], hw["dtypes"][mx[2:]]["tflops"])
            self.assertEqual([(s["m"], s["n"], s["k"]) for s in spec["mfma"]],
                             [(16, 16, 128), (32, 32, 64)])
        # Neither output-only MX nor software conversion to BF16 requires scaled MFMA.
        for p in (ProblemSpec(64, 64, 128, dtype="fp8", out_dtype="mxfp8"),
                  ProblemSpec(64, 64, 128, a_dtype="bf16", b_dtype="mxfp4")):
            self.assertFalse(resolve_problem_dtypes(p, hw)["mfma_spec"]["is_scaled"])
        self.assertIn(32, [s["k"] for s in get_dtype_spec(hw, "fp8")["mfma"]])

    def test_scaled_mfma_capability_and_sku_inheritance(self):
        spec = get_dtype_spec(load_spec("gfx950_mi350x"), "mxfp8")
        self.assertEqual(spec["tflops"], 4600)
        self.assertEqual(spec["mfma"], get_dtype_spec(load_spec("gfx950"), "mxfp8")["mfma"])
        override = [{"m": 16, "n": 16, "k": 128, "cycles": 32}]
        hw = self.variant(dtypes={"fp8": {"scaled_mfma": override}})
        self.assertEqual(get_dtype_spec(hw, "mxfp8")["mfma"], override)
        self.assertNotEqual(get_dtype_spec(hw, "fp8")["mfma"], override)
        with self.assertRaisesRegex(ValueError, "scaled_mfma"):
            self.variant(dtypes={"fp8": {"scaled_mfma": []}})
        with self.assertRaisesRegex(ValueError, "scaled MFMA"):
            get_dtype_spec(load_spec("gfx942"), "mxfp8")

    def test_scaled_mfma_wave_divisibility(self):
        p = ProblemSpec(1024, 1152, 5120, a_dtype="mxfp8", b_dtype="mxfp4",
                        mfma_dtype="fp8", num_experts=384, top_k=6, shared_experts=1, moe_sorted=True)
        for wk, expected in ((1, (16, 16, 128)), (2, (32, 32, 64)), (4, None)):
            cfg = KernelConfig(64, 128, 128, waves_m=1, waves_n=4, waves_k=wk)
            report = analyze(p, cfg)
            self.assertTrue(report["roofline"]["scaled_mfma"])
            self.assertEqual(report["registers"]["mfma_divisible"], expected is not None)
            self.assertEqual(report["summary"]["feasible"], expected is not None)
            if expected:
                shape = report["registers"]["mfma_shape"]
                self.assertEqual((shape["m"], shape["n"], shape["k"]), expected)
        narrow = KernelConfig(32, 64, 64, waves_m=1, waves_n=4)
        self.assertFalse(analyze(p, narrow)["registers"]["mfma_divisible"])
        self.assertTrue(analyze(ProblemSpec(1024, 1152, 5120, dtype="fp8"), narrow)["summary"]["feasible"])

    def test_mx_attention_uses_scaled_shapes_for_both_products(self):
        p = AttentionProblemSpec(1, 8, 8, 512, 512, 128, dtype="mxfp8", mfma_dtype="fp8")
        report = analyze_attention(p, AttentionKernelConfig(128, 64, waves_m=4))
        self.assertTrue(report["roofline"]["scaled_mfma"])
        self.assertTrue(report["registers"]["mfma_divisible"])
        self.assertEqual(report["registers"]["mfma_qk"]["k"], 128)
        self.assertEqual(report["registers"]["mfma_pv"]["k"], 64)

    def test_sustained_bandwidth_changes_prediction_not_nameplate(self):
        problem = ProblemSpec(16, 8192, 4096)
        cfg = KernelConfig(16, 32, 64, waves_m=1, waves_n=2)
        base = analyze(problem, cfg)
        slow = analyze(problem, cfg, hw_spec=self.variant(mem={"sustained_bw_ratio": 0.5}))
        self.assertEqual(base["roofline"]["ideal_roofline"], slow["roofline"]["ideal_roofline"])
        self.assertEqual(slow["roofline"]["ridge_points"]["hbm_achievable"], 625)
        self.assertGreater(slow["summary"]["estimated_time_us"], base["summary"]["estimated_time_us"])
        hbm_bytes = 2 * (16 * 8192 + 16 * 4096 + 8192 * 4096)
        # 256 N tiles on 8 XCDs: one HBM copy, seven L3 fills, 248 local hits.
        l2_bytes = 248 * 16 * 4096 * 2
        l3_bytes = 7 * 16 * 4096 * 2
        self.assertEqual(slow["cache"]["vmem_decomposition"]["l2_hit_bytes"], l2_bytes)
        self.assertEqual(slow["cache"]["vmem_decomposition"]["l3_hit_bytes"], l3_bytes)
        self.assertAlmostEqual(slow["summary"]["transfer_time_us"],
                               hbm_bytes / 4e6 + l2_bytes / 28e6 + l3_bytes / 9.5e6, places=5)

    def test_moe_stage_contract_and_histogram(self):
        args = dict(M=33, N=128, K=256, num_experts=2, top_k=1, shared_experts=1, dtype="fp8", out_dtype="fp8")
        cfg = KernelConfig(16, 128, 128, waves_m=1, waves_n=4)
        up = analyze(ProblemSpec(**args, moe_stage="gate_up_swiglu"), cfg)
        down = analyze(ProblemSpec(**args, moe_stage="down_reduce"), cfg)
        # Balanced routes (17, 16) plus 33 shared rows: 2 + 1 + 3 tiles, not 2 + 2 + 3.
        self.assertEqual(up["workgroup"]["grid"]["total_m_tiles"], 6)
        self.assertEqual(up["roofline"]["bytes"]["c_bytes"], 66 * 64)
        self.assertEqual(up["roofline"]["bytes"]["a_bytes"], 33 * 256)
        self.assertEqual(down["roofline"]["bytes"]["a_bytes"], 66 * 256)
        self.assertEqual(down["roofline"]["bytes"]["c_bytes"], 33 * 128)
        self.assertEqual(down["cache"]["operand_pools"]["a"]["duplicated_bytes"], 0)
        for counts in ((-1, 34), (0, 0), (17, 17), (11, 11, 11)):
            with self.assertRaises(ValueError):
                ProblemSpec(**args, expert_token_counts=counts)

    def test_moe_down_writes_one_row_per_assignment(self):
        args = dict(M=33, N=128, K=256, num_experts=3, top_k=2, shared_experts=1,
                    expert_token_counts=(30, 21, 15), dtype="fp8", out_dtype="bf16")
        cfg = KernelConfig(16, 128, 128, waves_m=1, waves_n=4)
        down = analyze(ProblemSpec(**args, moe_stage="down"), cfg)
        reduced = analyze(ProblemSpec(**args, moe_stage="down_reduce"), cfg)
        # 66 routed + 33 shared assignments, before padding each expert to whole tiles.
        for report in (down, reduced):
            self.assertEqual(report["roofline"]["total_flops"], 2 * 99 * 128 * 256)
            self.assertEqual(report["roofline"]["bytes"]["a_bytes"], 99 * 256)
            self.assertEqual(report["cache"]["operand_pools"]["a"]["compulsory_bytes"], 99 * 256)
        self.assertEqual(down["roofline"]["bytes"]["c_bytes"], 99 * 128 * 2)
        self.assertEqual(reduced["roofline"]["bytes"]["c_bytes"], 33 * 128 * 2)
        self.assertAlmostEqual(down["summary"]["transfer_time_us"] - reduced["summary"]["transfer_time_us"],
                               (99 - 33) * 128 * 2 / 8e6)

    def test_split_traffic_and_masked_k_tail(self):
        hw = self.variant(reduction_launch_us=1.5)
        gemm = analyze(ProblemSpec(64, 64, 257), KernelConfig(64, 64, 64, ksplit=2), hw_spec=hw)
        attn = analyze_attention(AttentionProblemSpec(1, 1, 1, 64, 257, 64),
                                 AttentionKernelConfig(64, 64, split_kv=2), hw_spec=hw)
        for r, key, extra, partial in ((gemm, "splitk", "splitk_extra_bytes", 2*64*64*4),
                                      (attn, "split_kv", "split_kv_extra_bytes", 2*64*(64*4 + 4))):
            split = r["workgroup"][key]
            self.assertEqual(r["roofline"]["bytes"][extra], 2 * partial)
            self.assertEqual(split["reduction_bytes"], partial + 64*64*2)
            self.assertAlmostEqual(split["estimated_overhead_us"], 1.5 + (2*partial + 64*64*2) / 8e6)
            self.assertAlmostEqual(r["summary"]["transfer_time_us"], r["cache"]["vmem_decomposition"]["total_vmem_time_us"], places=5)
        # Six steps, but only 257 actual K values fetched across both splits.
        self.assertAlmostEqual(gemm["pipeline"]["vmem_breakdown"]["vmem_bw_cycles"],
                               (2 * 64 * 257 * 2 / 6) * 256 * 2.4e9 / 8e12, delta=0.005)

    def test_causal_tiles_vs_explicit_mask(self):
        for sq, skv, splits in ((128, 128, 1), (64, 64, 1), (193, 75, 2), (70, 193, 3)):
            problem = AttentionProblemSpec(1, 8, 8, sq, skv, 64, causal=True)
            cfg = AttentionKernelConfig(64, 32, split_kv=splits)
            r = analyze_attention(problem, cfg)
            width = (skv + splits - 1) // splits
            tiles = set()
            rows = set()
            scores = 0
            for q in range(sq):
                for k in range(skv):
                    if k <= q + skv - sq:
                        scores += 1
                        tiles.add((q // 64, k // width, (k % width) // 32))
            for q, s, tile in tiles:
                for k in range(skv):
                    if k // width == s and (k % width) // 32 == tile:
                        rows.add((q, k))
            self.assertEqual(r["workgroup"]["kv_loop"]["kv_rows_per_q_group"], len(rows))
            self.assertAlmostEqual(r["roofline"]["total_flops"], scores * 4 * 8 * 64)
            self.assertAlmostEqual(r["workgroup"]["kv_loop"]["avg_kv_iters"], len(tiles) / (splits * ((sq + 63) // 64)))
            self.assertEqual(r["cache"]["operand_pools"]["k"]["duplicated_bytes"], (len(rows) - skv) * 8 * 64 * 2)

    def test_sorted_moe_partial_m_bodies(self):
        # Empty expert, both sides of each 16-row boundary, multi-tile expert,
        # and a shared expert with 5 full tiles and a 5-row tail.
        counts = (0, 1, 16, 17, 32, 33, 48, 49, 64, 65)
        p = ProblemSpec(sum(counts), 256, 256, dtype="fp8", num_experts=len(counts),
                        expert_token_counts=counts, shared_experts=1, valu_ops_mk=1, valu_ops_mn=1)
        cfg = KernelConfig(64, 128, 128, waves_m=1, waves_n=4, lds_mode="both")
        r = analyze(p, cfg)
        grid = r["workgroup"]["grid"]
        self.assertEqual(grid["m_tile_histogram"], {"16": 4, "32": 2, "48": 2, "64": 8})
        self.assertEqual(grid["total_m_tiles"], 16)
        self.assertEqual(grid["total_wgs"], 32)
        self.assertEqual(grid["valid_m_rows"], 650)
        self.assertEqual(grid["issued_m_rows"], 736)
        self.assertEqual(grid["loaded_m_rows"], 736)
        self.assertIn("valid=650, issued=736, grid=1024 rows", render_analysis(r))
        self.assertEqual(r["roofline"]["padding_efficiency"]["m"], round(650 / 736, 4))
        self.assertEqual(r["roofline"]["total_flops"], 2 * 650 * 256 * 256)
        pools = r["cache"]["operand_pools"]
        self.assertEqual(pools["a"]["compulsory_bytes"], 325 * 256)
        self.assertEqual(pools["a"]["wg_vmem_bytes"], 2 * 736 * 256)
        self.assertEqual(pools["b"]["wg_vmem_bytes"], 16 * 256 * 256)
        # Mean body height is 46. Reserve a full tile, but transfer only issued rows.
        self.assertEqual(r["lds"]["capacity"]["single_stage_bytes"], (64 + 128) * 128)
        traffic = r["lds"]["traffic_per_k_tile"]
        self.assertEqual(traffic["write_bytes_per_wg"], (46 + 128) * 128)
        self.assertEqual(traffic["read_bytes_a_per_wg"], 46 * 128 * 4)
        self.assertEqual(traffic["read_bytes_b_per_wg"], 128 * 128)
        self.assertEqual(r["pipeline"]["cycles_per_cu_per_k_tile"]["mfma"], 184)
        self.assertEqual(r["pipeline"]["valu_breakdown"]["cycles_mk"], 92)
        self.assertEqual(r["pipeline"]["valu_breakdown"]["cycles_mn"], 92)

    def test_partial_m_preserves_grid_and_ideal_bounds(self):
        p = ProblemSpec(81, 128, 128, dtype="fp8", num_experts=2,
                        expert_token_counts=(16, 65), moe_stage="down")
        small, large = [analyze(p, KernelConfig(bm, 128, 128, waves_m=1, waves_n=4))
                        for bm in (64, 128)]
        self.assertEqual(small["workgroup"]["grid"]["m_tile_histogram"], {"16": 2, "64": 1})
        self.assertEqual(large["workgroup"]["grid"]["m_tile_histogram"], {"16": 1, "80": 1})
        self.assertEqual(small["roofline"]["ideal_roofline"], large["roofline"]["ideal_roofline"])
        for r in (small, large):
            self.assertEqual(r["cache"]["operand_pools"]["a"]["wg_vmem_bytes"], 96 * 128)
            self.assertEqual(r["cache"]["operand_pools"]["a"]["compulsory_bytes"], 81 * 128)
        self.assertEqual(large["lds"]["capacity"]["main_loop_lds_bytes"], 80 * 128)
        self.assertEqual(large["lds"]["traffic_per_k_tile"]["write_bytes_per_wg"], 48 * 128)

    def test_prefill_moe_is_limited_by_memory_despite_padding(self):
        problem = ProblemSpec(1024, 1280, 5120, a_dtype="fp8", b_dtype="mxfp4", out_dtype="fp8",
                              num_experts=384, top_k=6, shared_experts=1, moe_sorted=True, moe_stage="gate_up_swiglu")
        report = analyze(problem, KernelConfig(32, 128, 256, waves_m=1, waves_n=4))
        weights = 385 * 1280 * 5120 * 17 / 32
        memory_us = (1024 * 5120 + weights + 7168 * 640) / 8e6
        self.assertAlmostEqual(report["roofline"]["ideal_roofline"]["memory_time_us"], memory_us)
        # Uniform 16-row routed experts fill a half BM32 body exactly.
        self.assertLess(report["roofline"]["padding_efficiency"]["m_grid"], 0.65)
        self.assertEqual(report["roofline"]["padding_efficiency"]["m"], 1.0)
        self.assertEqual(report["summary"]["primary_bottleneck"], "pipeline_vmem")
        self.assertIn("4160 WGs (416 M tiles x 10 N tiles", render_analysis(report))

    def test_small_problem_preserves_positive_metrics(self):
        report = analyze(ProblemSpec(1, 1, 1), KernelConfig(64, 64, 64))
        summary = report["summary"]
        self.assertGreater(summary["peak_compute_efficiency"], 0)
        self.assertGreater(summary["roofline_efficiency"], 0)
        self.assertAlmostEqual(summary["estimated_tflops"] * summary["estimated_time_us"] * 1e6, 2)

    def test_estimates_obey_physical_bounds(self):
        for arch in list_specs():
            for r in (analyze(ProblemSpec(4096, 4096, 4096), KernelConfig(128, 128, 64), arch),
                      analyze_attention(AttentionProblemSpec(2, 8, 4, 512, 512, 64, causal=True),
                                        AttentionKernelConfig(64, 64), arch)):
                summary, roof = r["summary"], r["roofline"]
                self.assertTrue(summary["feasible"])
                self.assertGreaterEqual(summary["estimated_time_us"], roof["ideal_roofline"]["roofline_time_us"])
                self.assertLessEqual(summary["estimated_tflops"], summary["ideal_roofline_tflops"])
                self.assertAlmostEqual(summary["estimated_tflops"], roof["total_flops"] / summary["estimated_time_us"] / 1e6, delta=0.006)