"""Behavioral tests for structural search and independent buffering levels."""

from dataclasses import replace
import unittest

from analyzers import (
    AttentionKernelConfig, AttentionProblemSpec, KernelConfig, ProblemSpec, analyze, analyze_attention,
)
from optimizers import optimize, optimize_attention
from optimizers.attn_search_space import generate_attention_coarse_candidates, generate_attention_refined_candidates
from optimizers.gemm_search_space import generate_coarse_candidates, generate_refined_candidates
from optimizers.ranking import rank_key
from specs import load_spec


class TestStructuralSearch(unittest.TestCase):
    def setUp(self):
        self.hw = load_spec("gfx950")
        self.problem = ProblemSpec(4096, 4096, 4096)
        self.tile = KernelConfig(64, 64, 64)

    def gemm(self, **changes):
        return analyze(self.problem, replace(self.tile, **changes), hw_spec=self.hw)

    def test_sorted_moe_block_m_cap_includes_shared_experts(self):
        def block_sizes(problem):
            return {c.block_m for c in generate_coarse_candidates(problem, self.hw, "memory_bound")}

        # 144 assignments / 9 active experts = 16. Include BM64 exactly at 4x.
        p = ProblemSpec(72, 128, 256, num_experts=8, shared_experts=1, moe_sorted=True)
        self.assertEqual(block_sizes(p), {16, 32, 64})
        self.assertEqual(block_sizes(replace(p, M=71)), {16, 32})
        self.assertEqual(block_sizes(replace(p, moe_sorted=False)), {16, 32})
        self.assertEqual(block_sizes(ProblemSpec(16, 128, 256)), {16, 32})
        # Supplying counts implicitly selects sorted prefill; inactive experts
        # do not dilute the mean. BM256 remains the largest candidate.
        custom = ProblemSpec(128, 128, 256, num_experts=8, expert_token_counts=(0, 64, 64))
        self.assertEqual(block_sizes(custom), {16, 32, 64, 128, 256})

    def test_global_stages_and_lds_fragments_are_independent(self):
        for mode, lds, vgprs in (("both", (16384, 32768), (16, 16)),
                                 ("none", (0, 0), (32, 64)),
                                 ("a_only", (8192, 16384), (24, 40))):
            for i in range(2):
                r = self.gemm(lds_mode=mode, num_stages=i + 1, k_unroll=1)
                self.assertEqual(r["lds"]["capacity"]["per_wg_lds_bytes"], lds[i])
                self.assertEqual(r["registers"]["per_wave"]["vgprs_total"], vgprs[i])
                self.assertEqual(r["registers"]["per_wave"]["agprs_acc"], 16)
        single, auto = self.gemm(k_unroll=1), self.gemm()
        plan = auto["registers"]["fragment_buffering"]
        self.assertEqual((plan["single_buffer_vgprs"], plan["double_buffer_vgprs"]), (16, 32))
        self.assertEqual(plan["selected_buffers"], 2)
        self.assertEqual(single["summary"]["structural_tflops"], auto["summary"]["structural_tflops"])
        self.assertLess(single["summary"]["estimated_tflops"], auto["summary"]["estimated_tflops"])

    def test_auto_respects_budget_and_no_phantom_fragment_overlap(self):
        for changes in ({"block_k": 32}, {"lds_mode": "none"}):
            one = self.gemm(**changes, k_unroll=1)
            two = self.gemm(**changes, k_unroll=2)
            self.assertEqual(two["registers"]["fragment_buffering"]["selected_buffers"], 1)
            self.assertEqual(one["summary"]["estimated_tflops"], two["summary"]["estimated_tflops"])
        self.hw["registers"]["vgpr_per_simd"] = 72
        auto = self.gemm(wgs_per_cu=2)
        self.assertTrue(auto["summary"]["feasible"])
        self.assertFalse(auto["registers"]["fragment_buffering"]["double_buffer_feasible"])
        self.assertEqual(auto["registers"]["fragment_buffering"]["selected_buffers"], 1)
        self.assertFalse(self.gemm(wgs_per_cu=2, k_unroll=2)["summary"]["feasible"])
        self.hw["lds"]["latency_cycles"] = 0
        self.assertEqual(self.gemm()["registers"]["fragment_buffering"]["selected_buffers"], 1)

    def test_prefetch_and_active_work_are_bounded(self):
        cfg = KernelConfig(16, 32, 32, waves_m=1, waves_n=2, num_stages=6)
        r = analyze(ProblemSpec(16, 8192, 32), cfg)
        hiding = r["pipeline"]["latency_hiding"]
        self.assertEqual(hiding["useful_num_stages"], 1)
        self.assertEqual(hiding["in_flight_slots_per_cu"], 0)
        self.assertFalse(hiding["vmem_latency_hidden"])
        self.assertTrue(hiding["loop_limited"])
        self.assertEqual(hiding["recommended_num_stages"], 1)
        self.assertEqual(r["summary"]["recommended_schedule_pattern"], "2_wave_interleave")
        under = ProblemSpec(16, 4096, 4096)
        reports = [analyze(under, replace(cfg, wgs_per_cu=w, num_stages=2)) for w in (1, 2, 4, 8)]
        self.assertEqual({r["summary"]["effective_waves_per_cu"] for r in reports}, {2})
        self.assertEqual(len({r["summary"]["estimated_time_us"] for r in reports}), 1)
        # 3 layers of WGs across 256 CUs, dispatched as 2 + 1, not 2 + 2.
        tail = analyze(ProblemSpec(16, 32 * 768, 4096), replace(cfg, wgs_per_cu=2))
        self.assertEqual(tail["workgroup"]["cu_mapping"]["last_round_wgs_per_cu"], 1)
        self.assertEqual(tail["workgroup"]["cu_mapping"]["dispatch_rounds"], 2)

    def test_short_k_uses_real_mfma_tuples_and_minimum_probes(self):
        for dtype, k in (("bf16", 16), ("fp8", 32), ("fp4", 64), ("mxfp8", 64)):
            p = ProblemSpec(1, 4096, k, dtype)
            coarse = generate_coarse_candidates(p, self.hw, "memory_bound")
            self.assertTrue(coarse)
            self.assertTrue(all((c.num_stages, c.k_unroll, c.ping_pong) == (1, 1, False) for c in coarse))
            refined = generate_refined_candidates(coarse[0], self.hw, 1, 1, loop_iterations=1)
            self.assertTrue(all(c.k_unroll is None and c.num_stages == 1 for c in refined))
            result = optimize(p, top_k=2)
            self.assertTrue(result["top_configs"])
            for entry in result["top_configs"]:
                self.assertTrue(entry["analysis"]["registers"]["mfma_divisible"])
                self.assertEqual(entry["config"]["num_stages"], 1)
                self.assertEqual(analyze(p, KernelConfig.from_dict(entry["config"]))["summary"], entry["summary"])
        self.assertFalse(self.gemm(mfma_m=123)["summary"]["feasible"])

    def test_mx_search_filters_before_ranking(self):
        p = ProblemSpec(128, 128, 256, a_dtype="mxfp8", b_dtype="mxfp4", mfma_dtype="fp8",
                        num_experts=8, top_k=2, moe_sorted=True)
        coarse = generate_coarse_candidates(p, self.hw, "memory_bound")
        shapes = ((16, 16, 128), (32, 32, 64))
        self.assertTrue(coarse)
        for c in coarse:
            self.assertTrue(any(c.block_m % (c.waves_m * m) == 0
                                and c.block_n % (c.waves_n * n) == 0
                                and c.block_k % (c.waves_k * k) == 0
                                for m, n, k in shapes))
        result = optimize(p, hw_spec=self.hw, top_k=5)
        self.assertTrue(result["step1_regime"]["scaled_mfma"])
        self.assertTrue(result["top_configs"])
        for entry in result["top_configs"]:
            shape = entry["analysis"]["registers"]["mfma_shape"]
            self.assertIn((shape["m"], shape["n"], shape["k"]), shapes)
            self.assertIn("scaled MFMA=", entry["rationale"])

    def test_attention_seed_survives_two_stage_spill(self):
        problem = AttentionProblemSpec(1, 64, 8, 1, 16384, 576)
        coarse = generate_attention_coarse_candidates(problem, self.hw, "memory_bound")
        self.assertTrue(all((c.num_stages, c.k_unroll, c.ping_pong) == (1, 1, False) for c in coarse))
        seed = AttentionKernelConfig(16, 32, waves_m=1, waves_d=2, num_stages=1, k_unroll=1, q_in_vgpr=False)
        self.assertIn(seed, coarse)
        self.assertFalse(analyze_attention(problem, replace(seed, num_stages=2))["summary"]["feasible"])
        refined = generate_attention_refined_candidates(seed, problem, self.hw, 2, 2, 2)
        self.assertTrue(all(c.k_unroll is None for c in refined))
        result = optimize_attention(problem, top_k=2)
        self.assertGreater(result["feasible_coarse_candidates"], 0)
        best = result["top_configs"][0]
        self.assertEqual(best["config"]["num_stages"], 1)
        self.assertEqual(best["analysis"]["registers"]["fragment_buffering"]["buffers_per_product"], {"qk": 2, "pv": 1})
        self.assertEqual(analyze_attention(problem, AttentionKernelConfig.from_dict(best["config"]))["summary"], best["summary"])

    def test_ranking_uses_potential_not_startup_penalties(self):
        r = self.gemm(num_stages=1)
        other = self.gemm(num_stages=1)
        other["summary"]["estimated_tflops"] *= 1.01
        other["cache"]["memory_hierarchy"]["frac_l2"] = 0
        self.assertGreater(rank_key(other), rank_key(r))
        other["summary"]["structural_tflops"] *= 0.99
        self.assertLess(rank_key(other, structural=True), rank_key(r, structural=True))
        result = optimize(ProblemSpec(16, 64, 128), top_k=3)
        self.assertNotIn("saturates", " ".join(result["agent_guidance"]))
        self.assertNotIn("k_unroll", result["search_space_guidance"])
        self.assertTrue(all(e["config"]["wgs_per_cu"] == 1 for e in result["top_configs"]))

    def test_bypass_replication_does_not_increase_compulsory_bytes(self):
        direct, staged = self.gemm(lds_mode="none"), self.gemm(lds_mode="both")
        a, b = [r["cache"]["vmem_decomposition"] for r in (direct, staged)]
        self.assertEqual(a["total_wg_vmem_bytes"], 2 * b["total_wg_vmem_bytes"])
        self.assertEqual(a["compulsory_hbm_bytes"], b["compulsory_hbm_bytes"])
        p = AttentionProblemSpec(1, 8, 8, 2048, 2048, 128)
        cfg = AttentionKernelConfig(16, 64, waves_m=1, num_stages=1)
        single, double = [analyze_attention(p, replace(cfg, waves_d=d)) for d in (1, 2)]
        self.assertEqual(double["cache"]["wave_loads"], {"q": 2, "k": 2, "v": 1})
        self.assertGreater(double["cache"]["operand_pools"]["k"]["duplicated_bytes"],
                           single["cache"]["operand_pools"]["k"]["duplicated_bytes"])

    def test_split_identity_and_private_l2_cold_misses(self):
        problem = AttentionProblemSpec(1, 64, 8, 1, 16384, 128)
        cfg = AttentionKernelConfig(64, 64, split_kv=16, gqa_pack="off")
        a, b = [analyze_attention(replace(problem, causal=flag), cfg) for flag in (True, False)]
        self.assertEqual(a["cache"], b["cache"])
        self.assertEqual(a["summary"]["estimated_time_us"], b["summary"]["estimated_time_us"])
        self.assertEqual(a["cache"]["xcd_mapping"]["kv_spatial_reuse_per_xcd"], 0.5)
        p = AttentionProblemSpec(1, 8, 8, 2048, 2048, 64, causal=True)
        zig, pinned = [analyze_attention(p, AttentionKernelConfig(128, 32, causal_schedule=s))
                       for s in ("zig_zag", "xcd_head_balanced")]
        self.assertLess(zig["cache"]["memory_hierarchy"]["frac_l2"], pinned["cache"]["memory_hierarchy"]["frac_l2"])

    def test_random_moe_routing_preserves_assignment_budget_and_tile_tails(self):
        p = ProblemSpec(1024, 1280, 5120, num_experts=384, top_k=6, moe_routing="coupon_collector")
        self.assertEqual(sum(p.resolve_routed_expert_tokens()), 6144)
        # Binomial marginal: E[sum(ceil(X / 16))] = 550.71, E[sum(ceil(X / 32))] = 384.04.
        self.assertAlmostEqual(sum(p.routed_m_tile_counts(16)), 550.71, delta=2)
        self.assertAlmostEqual(sum(p.routed_m_tile_counts(32)), 384.04, delta=2)
        self.assertEqual(sum(replace(p, moe_routing="uniform").routed_m_tile_counts(16)), 384)
        trace = replace(p, expert_token_counts=(12, 20) * 192)
        self.assertEqual(trace.routed_m_tile_counts(16)[:4], (1, 2, 1, 2))

    def test_spec_compute_limit_is_identified(self):
        self.hw["dtypes"]["bf16"]["tflops"] = 100
        self.assertEqual(self.gemm()["summary"]["primary_bottleneck"], "peak_compute")