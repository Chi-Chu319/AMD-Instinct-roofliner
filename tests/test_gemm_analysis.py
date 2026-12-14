"""Unit tests for hardware specs and all 6 JSON-first analyzers."""

from __future__ import annotations

import json
import unittest

from analyzers import KernelConfig, ProblemSpec, analyze
from renderers.gemm import render_analysis
from specs import list_specs, load_spec


class TestSpecs(unittest.TestCase):
    def test_list_and_load_all_specs(self) -> None:
        names = list_specs()
        for expected in ("gfx942", "gfx942_mi308x", "gfx950", "gfx950_mi350x"):
            self.assertIn(expected, names)
        for name in names:
            spec = load_spec(name)
            self.assertEqual(spec["name"], name)
            self.assertGreater(spec["num_cus"], 0)
            self.assertIn("l2_total_bytes", spec["cache"])

    def test_sku_inheritance(self) -> None:
        base = load_spec("gfx942")
        sku = load_spec("gfx942_mi308x")
        self.assertEqual(sku["num_cus"], 80)
        self.assertEqual(sku["num_xcds"], 4)
        self.assertEqual(sku["lds"]["size_bytes"], base["lds"]["size_bytes"])
        self.assertEqual(sku["registers"]["vgpr_per_simd"], base["registers"]["vgpr_per_simd"])
        self.assertEqual(sku["dtypes"]["bf16"]["mfma"], base["dtypes"]["bf16"]["mfma"])
        self.assertLess(sku["dtypes"]["bf16"]["tflops"], base["dtypes"]["bf16"]["tflops"])


class TestAnalysisEngine(unittest.TestCase):
    def test_compute_bound_fp4_gfx950_json_serializable(self) -> None:
        prob = ProblemSpec(M=16384, N=16384, K=16384, dtype="fp4")
        cfg = KernelConfig(
            block_m=256,
            block_n=256,
            block_k=256,
            waves_m=2,
            waves_n=4,
            wgs_per_cu=1,
            num_stages=2,
            k_unroll=2,
            ksplit=1,
            pid_traversal="xcd_chunked",
            group_size_m=8,
            ping_pong=True,
        )
        rep = analyze(prob, cfg, arch="gfx950")
        roundtrip = json.loads(json.dumps(rep))
        self.assertTrue(roundtrip["summary"]["feasible"])
        self.assertEqual(roundtrip["summary"]["problem_regime"], "compute_bound")
        self.assertEqual(roundtrip["registers"]["per_wave"]["agprs_acc"], 128)
        self.assertEqual(roundtrip["lds"]["capacity"]["per_wg_lds_bytes"], 131072)
        # At 10 PFLOPS FP4 on gfx950, 256x256 tile sits right at the L2+L3 BW ridge (VMEM ~ MFMA -> balanced!)
        self.assertIn(roundtrip["pipeline"]["dominant_pipe"], ("mfma", "vmem"))
        self.assertEqual(roundtrip["pipeline"]["recommended_schedule_pattern"], "8_wave_ping_pong")
        self.assertTrue(roundtrip["pipeline"]["scheduling"]["ping_pong_active"])
        self.assertIn("GEMM / MoE Roofline Analysis", render_analysis(roundtrip))

        # On gfx942 (MI300X), BF16 256x256x32 (64KB LDS @ 2 stages) needs only ~10.2 TB/s -> cleanly MFMA-dominant
        gfx942_rep = analyze(
            ProblemSpec(M=16384, N=16384, K=16384, dtype="bf16"),
            KernelConfig(block_m=256, block_n=256, block_k=32, waves_m=2, waves_n=4, num_stages=2, ping_pong=True),
            arch="gfx942",
        )
        self.assertEqual(gfx942_rep["pipeline"]["dominant_pipe"], "mfma")

    def test_agpr_overflow_detected(self) -> None:
        prob = ProblemSpec(M=4096, N=4096, K=4096, dtype="bf16")
        cfg = KernelConfig(block_m=256, block_n=256, block_k=64, waves_m=1, waves_n=2, num_stages=1)
        rep = analyze(prob, cfg, arch="gfx950")
        self.assertFalse(rep["summary"]["feasible"])
        self.assertTrue(rep["registers"]["spill_risk"]["agpr_spill"])

    def test_lds_overflow_detected_on_gfx942(self) -> None:
        prob = ProblemSpec(M=4096, N=4096, K=4096, dtype="bf16")
        cfg = KernelConfig(block_m=256, block_n=256, block_k=64, waves_m=2, waves_n=4, num_stages=2)
        rep = analyze(prob, cfg, arch="gfx942")
        self.assertFalse(rep["summary"]["feasible"])
        self.assertFalse(rep["lds"]["feasible"])

    def test_xcd_chunked_beats_row_major_l2_hit(self) -> None:
        # 1. Wide 16384^3 grid (128x128 tiles): row_major degenerates to a skinny strip and
        #    swizzle_m (W=8, C=1) aliases every XCD to 1 row -> xcd_chunked beats both!
        prob = ProblemSpec(M=16384, N=16384, K=8192, dtype="bf16")
        cfg_xcd = KernelConfig(block_m=128, block_n=128, block_k=64, waves_m=2, waves_n=2, pid_traversal="xcd_chunked", group_size_m=8, chunk_size=32)
        cfg_row = KernelConfig(block_m=128, block_n=128, block_k=64, waves_m=2, waves_n=2, pid_traversal="row_major", group_size_m=1)
        cfg_swz = KernelConfig(block_m=128, block_n=128, block_k=64, waves_m=2, waves_n=2, pid_traversal="swizzle_m", group_size_m=8)
        r_xcd = analyze(prob, cfg_xcd, arch="gfx942")["cache"]["l2"]["hit_rate"]
        r_row = analyze(prob, cfg_row, arch="gfx942")["cache"]["l2"]["hit_rate"]
        r_swz = analyze(prob, cfg_swz, arch="gfx942")["cache"]["l2"]["hit_rate"]
        self.assertGreater(r_xcd, r_row)
        self.assertGreater(r_xcd, r_swz)

        # 2. Non-XCD-divisible N tiles (57 cols, gcd(57, 8)=1): row_major B L2 reuse collapses to 0%
        prob_57 = ProblemSpec(M=14592, N=14592, K=8192, dtype="bf16")
        c_x57 = KernelConfig(block_m=192, block_n=256, block_k=64, waves_m=2, waves_n=4, pid_traversal="xcd_chunked", group_size_m=8, chunk_size=32)
        c_r57 = KernelConfig(block_m=192, block_n=256, block_k=64, waves_m=2, waves_n=4, pid_traversal="row_major")
        self.assertGreater(
            analyze(prob_57, c_x57, arch="gfx950")["cache"]["l2"]["hit_rate"],
            analyze(prob_57, c_r57, arch="gfx950")["cache"]["l2"]["hit_rate"] + 0.30,
        )

    def test_lds_swizzle_eliminates_bank_conflict(self) -> None:
        prob = ProblemSpec(M=4096, N=4096, K=4096, dtype="bf16")
        rep_swz = analyze(prob, KernelConfig(block_m=128, block_n=128, block_k=64, lds_swizzle=True), arch="gfx942")
        rep_raw = analyze(prob, KernelConfig(block_m=128, block_n=128, block_k=64, lds_swizzle=False), arch="gfx942")
        self.assertEqual(rep_swz["lds"]["banks"]["bank_conflict_factor"], 1.0)
        self.assertGreater(rep_raw["lds"]["banks"]["bank_conflict_factor"], 1.0)

    def test_tile_responsive_valu_ops_mk_nk_mn(self) -> None:
        # Weight dequantization on NK tile (6 ops/elem): growing BM hides NK VALU behind MFMA!
        prob_nk = ProblemSpec(M=4096, N=4096, K=4096, a_dtype="bf16", b_dtype="int4", valu_ops_nk=6.0)
        r_small_m = analyze(prob_nk, KernelConfig(block_m=32, block_n=128, block_k=64, waves_m=1, waves_n=4), arch="gfx942")
        r_large_m = analyze(prob_nk, KernelConfig(block_m=128, block_n=128, block_k=64, waves_m=2, waves_n=2, lds_mode="a_only"), arch="gfx942")
        self.assertEqual(r_small_m["pipeline"]["valu_source"], "per_element_ops")
        # At BM=32: NK VALU (128*64*6/64 = 768 cyc) dominates MFMA (256 cyc)
        self.assertEqual(r_small_m["pipeline"]["dominant_pipe"], "valu")
        # At BM=128 (with B bypassed so 1x dequant): VALU/MFMA ratio drops 4x!
        self.assertLess(r_large_m["pipeline"]["ratios_to_mfma"]["valu"], r_small_m["pipeline"]["ratios_to_mfma"]["valu"] / 3.0)

        # Activation quant on MK tile & per-K scaling on MN tile respond to BN and BK / waves_k
        prob_mn = ProblemSpec(M=4096, N=4096, K=4096, dtype="fp8", valu_ops_mk=2.0, valu_ops_mn=4.0)
        r_k1 = analyze(prob_mn, KernelConfig(block_m=64, block_n=64, block_k=128, waves_m=2, waves_n=2, waves_k=1), arch="gfx950")
        r_k2 = analyze(prob_mn, KernelConfig(block_m=64, block_n=64, block_k=128, waves_m=2, waves_n=2, waves_k=2), arch="gfx950")
        # waves_k=2 doubles partial MN accumulator ops
        self.assertAlmostEqual(
            r_k2["pipeline"]["valu_breakdown"]["cycles_mn"],
            2.0 * r_k1["pipeline"]["valu_breakdown"]["cycles_mn"],
            places=1,
        )

        # Small-M decode online A quant (a_rep == 1): only valid eff_bm rows (1), not padded BM (16), incur MK VALU
        prob_dec_q = ProblemSpec(M=1, N=4096, K=5120, a_dtype="bf16", b_dtype="fp8", mfma_dtype="fp8", valu_ops_mk=8.0)
        r_dec_q = analyze(prob_dec_q, KernelConfig(block_m=16, block_n=32, block_k=256, waves_m=1, waves_n=2, waves_k=2), arch="gfx950")
        # 1 valid row * 256 BK * 8 ops / 64 ops/cyc = 32.0 cycles (not 16x = 512.0 cycles!)
        self.assertAlmostEqual(r_dec_q["pipeline"]["valu_breakdown"]["cycles_mk"], 32.0, places=1)

    def test_moe_padding_and_imbalance(self) -> None:
        prob = ProblemSpec(M=128, N=4096, K=4096, dtype="fp8", num_experts=64, top_k=8, load_imbalance=1.25)
        r_small = analyze(prob, KernelConfig(block_m=16, block_n=128, block_k=128, waves_m=1, waves_n=4), arch="gfx950")
        r_big = analyze(prob, KernelConfig(block_m=128, block_n=128, block_k=128, waves_m=2, waves_n=2), arch="gfx950")
        self.assertAlmostEqual(r_small["roofline"]["padding_efficiency"]["m"], 1.0, places=3)
        self.assertAlmostEqual(r_big["roofline"]["padding_efficiency"]["m"], 0.125, places=3)
        self.assertEqual(r_small["workgroup"]["moe_load_imbalance"], 1.25)

    def test_hipkittens_chunk_size_llc_tradeoff_and_additive_vmem(self) -> None:
        # HipKittens Table 4 scenario: 14592^3 BF16 on MI355X (gfx950)
        prob = ProblemSpec(M=14592, N=14592, K=14592, dtype="bf16")
        cfg_good_c = KernelConfig(
            block_m=192, block_n=256, block_k=64, waves_m=2, waves_n=4,
            pid_traversal="xcd_chunked", group_size_m=8, chunk_size=64,
        )
        cfg_huge_c = KernelConfig(
            block_m=192, block_n=256, block_k=64, waves_m=2, waves_n=4,
            pid_traversal="xcd_chunked", group_size_m=8, chunk_size=542,
        )
        r_good = analyze(prob, cfg_good_c, arch="gfx950")
        r_huge = analyze(prob, cfg_huge_c, arch="gfx950")
        # Huge C destroys cross-XCD LLC coherence -> more HBM spills and lower effective BW
        self.assertGreater(
            r_good["cache"]["l3_mall"]["hit_rate_on_l2_miss"],
            r_huge["cache"]["l3_mall"]["hit_rate_on_l2_miss"],
        )
        self.assertGreater(
            r_good["cache"]["memory_hierarchy"]["effective_bw_tb_per_sec"],
            r_huge["cache"]["memory_hierarchy"]["effective_bw_tb_per_sec"],
        )
        # Additive VMEM decomposition must sum cleanly to total_vmem_time_us
        vd = r_good["cache"]["vmem_decomposition"]
        summed = (
            vd["compulsory_hbm_time_us"]
            + vd["hbm_spill_miss_time_us"]
            + vd["l3_hit_time_us"]
            + vd["l2_hit_time_us"]
        )
        self.assertAlmostEqual(summed, vd["total_vmem_time_us"], places=1)

    def test_selective_lds_bypass_and_sorted_pipes(self) -> None:
        # Decode / skinny-M with waves_m=1, waves_n=4 -> B has 0x inter-wave reuse (bypassed!)
        prob = ProblemSpec(M=16, N=4096, K=8192, dtype="bf16")
        cfg_auto = KernelConfig(block_m=16, block_n=128, block_k=64, waves_m=1, waves_n=4, lds_mode="auto")
        cfg_both = KernelConfig(block_m=16, block_n=128, block_k=64, waves_m=1, waves_n=4, lds_mode="both")
        cfg_none = KernelConfig(block_m=16, block_n=128, block_k=64, waves_m=1, waves_n=1, lds_mode="auto")

        r_auto = analyze(prob, cfg_auto, arch="gfx950")
        r_both = analyze(prob, cfg_both, arch="gfx950")
        r_none = analyze(prob, cfg_none, arch="gfx950")

        self.assertEqual(r_auto["lds"]["bypass"]["resolved_mode"], "a_only")
        self.assertLess(r_auto["lds"]["capacity"]["per_wg_lds_bytes"], r_both["lds"]["capacity"]["per_wg_lds_bytes"])
        self.assertLess(r_auto["lds"]["traffic_per_k_tile"]["total_cycles_per_cu"], r_both["lds"]["traffic_per_k_tile"]["total_cycles_per_cu"])
        self.assertEqual(r_none["lds"]["bypass"]["resolved_mode"], "none")
        self.assertEqual(r_none["lds"]["capacity"]["per_wg_lds_bytes"], 0.0)
        self.assertEqual(r_none["lds"]["traffic_per_k_tile"]["total_cycles_per_cu"], 0.0)

        # Sorted pipes check: rank 1 is 100%, monotonically descending
        rp = r_auto["pipeline"]["ranked_pipes"]
        self.assertEqual(len(rp), 4)
        self.assertEqual(rp[0]["pct_of_first"], 100.0)
        self.assertGreaterEqual(rp[0]["pct_of_first"], rp[1]["pct_of_first"])
        self.assertGreaterEqual(rp[1]["pct_of_first"], rp[2]["pct_of_first"])
        self.assertGreaterEqual(rp[2]["pct_of_first"], rp[3]["pct_of_first"])

    def test_separate_ab_pools_moe_decode_vs_long_context(self) -> None:
        # 1. Decode MoE (M=1, E=64, top_k=8 -> 8 active experts, avg_m=1 <= BM=16 -> num_pid_m=1)
        prob_dec = ProblemSpec(M=1, N=4096, K=4096, dtype="fp8", num_experts=64, top_k=8)
        cfg_dec = KernelConfig(block_m=16, block_n=128, block_k=128, waves_m=1, waves_n=4)
        r_dec = analyze(prob_dec, cfg_dec, arch="gfx950")
        pools_dec = r_dec["cache"]["operand_pools"]
        # B has 0 duplication -> 100% compulsory HBM, NOT in reuse pool
        self.assertFalse(pools_dec["b"]["in_reuse_pool"])
        self.assertEqual(pools_dec["b"]["duplicated_bytes"], 0.0)
        self.assertEqual(pools_dec["b"]["l2_hit_bytes"], 0.0)
        self.assertEqual(pools_dec["b"]["l3_hit_bytes"], 0.0)
        # Masked A load: only 1 valid row per expert (not 16 padded rows) -> a_wg_vmem == num_pid_n * 8 * K * 1B
        self.assertAlmostEqual(pools_dec["a"]["wg_vmem_bytes"], 32 * 8 * 4096 * 1.0, places=1)
        self.assertGreater(pools_dec["a"]["duplicated_bytes"], 0.0)

        # 2. Long-context sorted MoE (M=4096, E=64, top_k=8 -> avg_m=512, BM=128 -> num_pid_m=4)
        prob_lc = ProblemSpec(M=4096, N=4096, K=4096, dtype="fp8", num_experts=64, top_k=8)
        cfg_lc = KernelConfig(block_m=128, block_n=128, block_k=128, waves_m=2, waves_n=2)
        r_lc = analyze(prob_lc, cfg_lc, arch="gfx950")
        pools_lc = r_lc["cache"]["operand_pools"]
        # Sorted expert has num_pid_m=4 -> B naturally enters the L2/L3 reuse pool!
        self.assertTrue(pools_lc["b"]["in_reuse_pool"])
        self.assertGreater(pools_lc["b"]["l2_hit_bytes"], 0.0)

    def test_mixed_precision_w4a16_and_in_kernel_quant(self) -> None:
        # 1. W4A16 on gfx942 (int4 weights dequantized to bf16 MFMA, fp16 output)
        prob_w4a16 = ProblemSpec(
            M=32, N=4096, K=8192, a_dtype="bf16", b_dtype="int4", out_dtype="fp16",
            valu_ops_nk=6.0,
        )
        cfg = KernelConfig(block_m=32, block_n=128, block_k=64, waves_m=2, waves_n=2, lds_mode="both")
        r_w4a16 = analyze(prob_w4a16, cfg, arch="gfx942")
        self.assertTrue(r_w4a16["summary"]["feasible"])
        self.assertTrue(r_w4a16["roofline"]["is_mixed_precision"])
        self.assertEqual(r_w4a16["roofline"]["mfma_dtype"], "bf16")
        self.assertEqual(r_w4a16["roofline"]["out_dtype"], "fp16")
        # B storage bytes = 0.5B/elem (4x smaller than bf16), A = 2B/elem
        self.assertEqual(r_w4a16["roofline"]["bytes"]["b_bytes"], 4096 * 8192 * 0.5)
        self.assertEqual(r_w4a16["lds"]["capacity"]["tile_a_bytes"], 32 * 64 * 2.0)
        self.assertEqual(r_w4a16["lds"]["capacity"]["tile_b_bytes"], 128 * 64 * 0.5)
        self.assertEqual(r_w4a16["pipeline"]["valu_source"], "per_element_ops")

        # 2. In-kernel activation quantization on gfx950: bf16 A + fp4 B -> fp4 MFMA, bf16 out
        prob_q = ProblemSpec(
            M=4096, N=4096, K=4096, a_dtype="bf16", b_dtype="fp4", mfma_dtype="fp4", out_dtype="bf16",
            valu_ops_mk=4.0,
        )
        cfg_q = KernelConfig(block_m=128, block_n=128, block_k=256, waves_m=2, waves_n=2, k_unroll=1)
        r_q = analyze(prob_q, cfg_q, arch="gfx950")
        self.assertTrue(r_q["summary"]["feasible"])
        self.assertEqual(r_q["roofline"]["mfma_dtype"], "fp4")
        self.assertEqual(r_q["roofline"]["hardware_ceilings"]["peak_tflops"], 10000.0)
        self.assertEqual(r_q["cache"]["operand_pools"]["a"]["compulsory_bytes"], 4096 * 4096 * 2.0)
        self.assertEqual(r_q["cache"]["operand_pools"]["b"]["compulsory_bytes"], 4096 * 4096 * 0.5)
        # Operand VGPRs use max(a_bytes, mfma_bytes) for A (2B > 0.5B) and max(b_bytes, mfma_bytes) for B (0.5B)
        # -> A uses 4x as many operand VGPRs as B for a square 64x64 wave tile!
        self.assertEqual(r_q["registers"]["per_wave"]["vgprs_a_operand"], 4 * r_q["registers"]["per_wave"]["vgprs_b_operand"])

    def test_decode_vgpr_prefetch_static_lds_and_waves_k(self) -> None:
        # Real MoE decode scenario: M=1, E=64, top_k=8, K=5120, fp8, BN=32 with waves=(1,2,2) -> 4 waves/WG
        prob = ProblemSpec(M=1, N=4096, K=5120, dtype="fp8", num_experts=64, top_k=8)
        cfg_pf4 = KernelConfig(
            block_m=16, block_n=32, block_k=256,
            waves_m=1, waves_n=2, waves_k=2,
            num_stages=4, lds_mode="auto",
        )
        cfg_pf6 = KernelConfig(
            block_m=16, block_n=32, block_k=256,
            waves_m=1, waves_n=2, waves_k=2,
            num_stages=6, lds_mode="auto",
        )
        r4 = analyze(prob, cfg_pf4, arch="gfx950")
        r6 = analyze(prob, cfg_pf6, arch="gfx950")

        # 1. waves_k=2 on BN=32 makes 4 waves/WG cleanly feasible (wave_n=16, wave_k=128) with 0 HBM Split-K
        self.assertTrue(r4["summary"]["feasible"])
        self.assertTrue(r6["summary"]["feasible"])
        self.assertEqual(r4["workgroup"]["waves"]["waves_k"], 2)
        self.assertEqual(r4["workgroup"]["splitk"]["partial_write_bytes"], 0.0)

        # 2. Bypassed B prefetches into VGPRs -> VGPRs grow with num_stages (PF=6 > PF=4),
        #    while static xq in LDS stays ~5KB (NOT multiplied by num_stages) and registers limit occupancy!
        self.assertEqual(r4["lds"]["bypass"]["resolved_mode"], "a_only")
        self.assertTrue(r4["lds"]["capacity"]["static_lds_operand"])
        self.assertEqual(r4["lds"]["capacity"]["main_loop_lds_bytes"], 5120.0)
        self.assertEqual(r4["lds"]["capacity"]["per_wg_lds_bytes"], r6["lds"]["capacity"]["per_wg_lds_bytes"])
        self.assertGreater(r6["registers"]["per_wave"]["vgprs_total"], r4["registers"]["per_wave"]["vgprs_total"])
        self.assertEqual(r6["summary"]["occupancy_limiter"], "registers")

    def test_direct_to_lds_issue_width_gfx942_vs_gfx950(self) -> None:
        # gfx942 d2lds = 4 B/lane vs gfx950 d2lds = 16 B/lane -> 4x VMEM issue cycles on gfx942!
        prob = ProblemSpec(M=4096, N=4096, K=4096, dtype="bf16")
        cfg = KernelConfig(block_m=128, block_n=128, block_k=64, waves_m=2, waves_n=2, num_stages=1, direct_to_lds=True)
        r942 = analyze(prob, cfg, arch="gfx942")
        r950 = analyze(prob, cfg, arch="gfx950")
        self.assertEqual(r942["pipeline"]["vmem_breakdown"]["direct_to_lds_bytes_per_lane"], 4)
        self.assertEqual(r950["pipeline"]["vmem_breakdown"]["direct_to_lds_bytes_per_lane"], 16)
        self.assertAlmostEqual(
            r942["pipeline"]["vmem_breakdown"]["vmem_issue_cycles"],
            4.0 * r950["pipeline"]["vmem_breakdown"]["vmem_issue_cycles"],
            places=1,
        )

    def test_littles_law_occupancy_and_stages_latency_hiding(self) -> None:
        # Both wgs_per_cu (occupancy) and num_stages (prefetch) contribute to in-flight VMEM slots
        prob = ProblemSpec(M=1, N=4096, K=5120, dtype="fp8", num_experts=64, top_k=8)
        base_1x1 = KernelConfig(
            block_m=16, block_n=32, block_k=256, waves_m=1, waves_n=2, waves_k=2,
            wgs_per_cu=1, num_stages=1, lds_mode="auto",
        )
        occ_4x1 = KernelConfig(
            block_m=16, block_n=32, block_k=256, waves_m=1, waves_n=2, waves_k=2,
            wgs_per_cu=4, num_stages=1, lds_mode="auto",
        )
        pf_1x4 = KernelConfig(
            block_m=16, block_n=32, block_k=256, waves_m=1, waves_n=2, waves_k=2,
            wgs_per_cu=1, num_stages=4, lds_mode="auto",
        )
        r_1x1 = analyze(prob, base_1x1, arch="gfx950")
        r_4x1 = analyze(prob, occ_4x1, arch="gfx950")
        r_1x4 = analyze(prob, pf_1x4, arch="gfx950")

        # (1 WG x 1 stage) has 0 in-flight overlap slots -> VMEM latency exposed
        self.assertEqual(r_1x1["pipeline"]["latency_hiding"]["in_flight_slots_per_cu"], 0)
        self.assertFalse(r_1x1["pipeline"]["latency_hiding"]["vmem_latency_hidden"])

        # (4 WGs x 1 stage) and (1 WG x 4 stages) provide identical 3 in-flight slots & hide latency!
        self.assertEqual(r_4x1["pipeline"]["latency_hiding"]["in_flight_slots_per_cu"], 3)
        self.assertEqual(r_1x4["pipeline"]["latency_hiding"]["in_flight_slots_per_cu"], 3)
        self.assertTrue(r_4x1["pipeline"]["latency_hiding"]["vmem_latency_hidden"])
        self.assertTrue(r_1x4["pipeline"]["latency_hiding"]["vmem_latency_hidden"])
        # High occupancy (4 WGs/CU) lowers recommended_num_stages compared to 1 WG/CU
        self.assertLess(
            r_4x1["pipeline"]["latency_hiding"]["recommended_num_stages"],
            r_1x1["pipeline"]["latency_hiding"]["recommended_num_stages"],
        )

    def test_row_major_xcd_aliasing_cross_expert_token_l2_and_shared_experts(self) -> None:
        # 1. MI308X (4 XCDs) row_major aliasing: num_pid_n=36 (36%4==0) pins cleanly vs num_pid_n=18 (18%4==2)
        p_36 = ProblemSpec(M=512, N=36 * 64, K=4096, dtype="bf16")
        p_18 = ProblemSpec(M=512, N=18 * 64, K=4096, dtype="bf16")
        c_row = KernelConfig(block_m=64, block_n=64, block_k=64, waves_m=2, waves_n=2, pid_traversal="row_major")
        r_36 = analyze(p_36, c_row, arch="gfx942_mi308x")
        r_18 = analyze(p_18, c_row, arch="gfx942_mi308x")
        self.assertGreater(
            r_36["cache"]["traversal"]["xcd_locality_factor"],
            r_18["cache"]["traversal"]["xcd_locality_factor"],
        )

        # 2. Cross-expert token L2 reuse + DeepSeek-style shared_experts on MI308X:
        # M=32, E=64, top_k=6 -> avg_m_routed = 3 <= BM=16 (routed b_dup == 0),
        # while shared_experts=2 sees M=32 -> num_pid_m_shared = 2 (shared B enters L2/L3 reuse pool!)
        p_ds = ProblemSpec(
            M=32, N=4096, K=4096, dtype="fp8",
            num_experts=64, top_k=6, shared_experts=2,
        )
        c_ds = KernelConfig(
            block_m=16, block_n=128, block_k=64, waves_m=1, waves_n=4,
            pid_traversal="xcd_chunked", group_size_m=4, chunk_size=32,
        )
        r_ds = analyze(p_ds, c_ds, arch="gfx942_mi308x")
        pools = r_ds["cache"]["operand_pools"]
        # Routed weights stay out of reuse pool (avg_m_routed=3 <= 16), shared weights enter reuse pool!
        self.assertFalse(pools["b"]["routed_in_reuse_pool"])
        self.assertTrue(pools["b"]["shared_in_reuse_pool"])
        self.assertGreater(pools["b"]["shared_l2_hit_bytes"], 0.0)
        # Token A has cross-expert fan-out > g_n and stays >90% L2-resident
        self.assertGreater(pools["a"]["l2_fanout"], r_ds["cache"]["traversal"]["supertile_n_per_xcd"])
        self.assertGreater(pools["a"]["l2_hit_bytes"] / pools["a"]["duplicated_bytes"], 0.90)

    def test_three_layer_remapper_dispatch_sim_and_serpentine_carryover(self) -> None:
        from analyzers.core.dispatch_sim import simulate_gemm_dispatch
        from analyzers.core.remappers import remap_gemm_hw_slot, resolve_gemm_wc

        # 1. Exact (W, C) equivalence: row_major -> (1, 1), col_major -> (M, 1)
        self.assertEqual(resolve_gemm_wc("row_major", 8, 32, 64), (1, 1))
        self.assertEqual(resolve_gemm_wc("col_major", 8, 32, 64), (64, 1))
        self.assertEqual(resolve_gemm_wc("swizzle_m", 8, 32, 64), (8, 1))
        self.assertEqual(resolve_gemm_wc("xcd_chunked", 8, 32, 64), (8, 32))
        self.assertEqual(remap_gemm_hw_slot(0, 0, 16, 16, 8, 32, 8), (0, 0))

        # 2. Exact Round 0 -> Round 1 B carryover:
        #    - On 8-XCD 16x32 (1 band == 1 wave): plain keeps each XCD on the exact same columns (l2_carry_b=1.0),
        #      while reversing Band 1 swaps XCD 0 <-> XCD 7 (l2_carry_b=0.0, l3_carry_b=1.0)!
        #    - On 1-XCD 16x8 (2 rounds/band turnaround): serpentine keeps turnaround columns hot in L2!
        plain_8 = simulate_gemm_dispatch(16, 32, 8, 32, 8, 32, num_rounds=2, serpentine=False)
        serp_8 = simulate_gemm_dispatch(16, 32, 8, 32, 8, 32, num_rounds=2, serpentine=True)
        self.assertEqual(plain_8["rounds_simulated"], 2)
        self.assertEqual(plain_8["l2_carry_b"], 1.0)
        self.assertEqual(serp_8["l3_carry_b"], 1.0)

        plain_1 = simulate_gemm_dispatch(16, 8, 8, 32, 1, 32, num_rounds=2, serpentine=False)
        serp_1 = simulate_gemm_dispatch(16, 8, 8, 32, 1, 32, num_rounds=2, serpentine=True)
        self.assertEqual(plain_1["l2_carry_b"], 0.0)
        self.assertEqual(serp_1["l2_carry_b"], 0.0)  # band 0 finishes at slot 64 (2 rounds)
        # Round 0 finishes Band 0 (slots 0..31 -> n=0..3), Round 1 starts Band 1 (n=0..3 plain vs n=7..4 serp):
        # On 16x6 with W=8, slots=32: Round 0 gets n=0..3, Round 1 gets n=4..5 (Band 0) + Band 1 turnaround!
        p_turn = simulate_gemm_dispatch(16, 6, 8, 32, 1, 32, num_rounds=2, serpentine=False)
        s_turn = simulate_gemm_dispatch(16, 6, 8, 32, 1, 32, num_rounds=2, serpentine=True)
        self.assertGreater(p_turn["l2_carry_b"], s_turn["l2_carry_b"])

        # 3. Bit-exactness of O(chunks)/bitmask fast paths vs brute-force per-slot remappers
        from analyzers.core.dispatch_sim import simulate_attention_dispatch
        from analyzers.core.remappers import remap_attn_hw_slot

        for nm, nn, w, c, nx, slots, serp in [
            (76, 57, 8, 64, 8, 32, False),
            (76, 57, 8, 64, 8, 32, True),
            (13, 19, 3, 1, 8, 32, True),
            (5, 7, 3, 7, 4, 17, True),
            (64, 64, 1, 1, 8, 64, False),
        ]:
            got = simulate_gemm_dispatch(nm, nn, w, c, nx, slots, 2, serp)
            m0 = [set() for _ in range(nx)]
            n0 = [set() for _ in range(nx)]
            cnt0 = 0
            for x in range(nx):
                for off in range(slots):
                    coord = remap_gemm_hw_slot(x, off, nm, nn, w, c, nx, serpentine=serp)
                    if coord is None:
                        break
                    m0[x].add(coord[0])
                    n0[x].add(coord[1])
                    cnt0 += 1
            self.assertEqual(got["u_m_chip"], len(set().union(*m0)))
            self.assertEqual(got["u_n_chip"], len(set().union(*n0)))
            self.assertAlmostEqual(got["spatial_l2_a"], 1.0 - sum(len(s) for s in m0) / cnt0, places=9)
            self.assertAlmostEqual(got["spatial_l2_b"], 1.0 - sum(len(s) for s in n0) / cnt0, places=9)

        for tkv, qg, nqb, skv, sched, nx, slots in [
            (8, 4, 256, 1, "naive", 8, 32),
            (11, 4, 17, 1, "xcd_head_balanced", 8, 32),
            (3, 1, 3, 1, "zig_zag", 4, 19),
            (1, 64, 128, 1, "xcd_head_balanced", 8, 64),
        ]:
            got = simulate_attention_dispatch(tkv, qg, nqb, skv, sched, nx, slots, 2)
            k0 = [set() for _ in range(nx)]
            cnt0 = 0
            for x in range(nx):
                for off in range(slots):
                    coord = remap_attn_hw_slot(x, off, tkv, qg, nqb, skv, sched, nx, slots)
                    if coord is None:
                        break
                    k0[x].add(coord[0])
                    cnt0 += 1
            self.assertEqual(got["u_kv_chip"], len(set().union(*k0)))
            self.assertAlmostEqual(got["spatial_l2_kv"], 1.0 - sum(len(s) for s in k0) / cnt0, places=9)

    def test_mx_storage_overhead_and_sorted_prefill_moe(self) -> None:
        # 1. MX storage overhead (+1/32 B/elem E8M0 scale) inherits tile LDS/VGPR staging without altering MFMA
        p_fp4 = ProblemSpec(M=1024, N=1280, K=5120, a_dtype="fp8", b_dtype="fp4", out_dtype="fp8")
        p_mx4 = ProblemSpec(M=1024, N=1280, K=5120, a_dtype="fp8", b_dtype="mxfp4", out_dtype="fp8")
        cfg = KernelConfig(block_m=32, block_n=128, block_k=256, waves_m=1, waves_n=4, num_stages=2, lds_mode="both")
        r_fp4 = analyze(p_fp4, cfg, arch="gfx950")
        r_mx4 = analyze(p_mx4, cfg, arch="gfx950")
        self.assertAlmostEqual(r_mx4["roofline"]["b_bytes_per_elem"], 0.5 + 1.0 / 32.0, places=6)
        self.assertEqual(
            r_mx4["roofline"]["hardware_ceilings"]["peak_tflops"],
            r_fp4["roofline"]["hardware_ceilings"]["peak_tflops"],
        )
        self.assertGreater(
            r_mx4["lds"]["capacity"]["per_wg_lds_bytes"],
            r_fp4["lds"]["capacity"]["per_wg_lds_bytes"],
        )
        # Native CDNA4 f8f6f4 mixed MFMA should not inject the software-dequant VALU penalty
        self.assertEqual(
            r_mx4["pipeline"]["cycles_per_cu_per_k_tile"]["valu"],
            r_fp4["pipeline"]["cycles_per_cu_per_k_tile"]["valu"],
        )

        # 2. Sorted-expert Prefill MoE: coupon_collector reduces active experts at M=128, custom counts respected
        p_cc = ProblemSpec(
            M=128, N=1280, K=5120, a_dtype="fp8", b_dtype="mxfp4", out_dtype="fp8",
            num_experts=384, top_k=6, shared_experts=1,
            moe_sorted=True, moe_routing="coupon_collector", moe_stage="gate_up_swiglu",
        )
        self.assertLess(p_cc.active_routed_experts, 384)
        r_s1 = analyze(p_cc, cfg, arch="gfx950")
        self.assertTrue(r_s1["cache"]["traversal"]["sorted_moe_grid"])
        # Stage 1 gate_up_swiglu writes N/2 outputs per routed token
        self.assertAlmostEqual(
            r_s1["roofline"]["bytes"]["c_bytes"],
            p_cc.total_routed_tokens * (1280 / 2.0) * 1.0,
            places=1,
        )

        # Stage 2 down_reduce writes M * N reduced outputs (not M * (top_k + shared) * N)
        p_s2 = ProblemSpec(
            M=1024, N=5120, K=640, a_dtype="fp8", b_dtype="mxfp4", out_dtype="fp8",
            num_experts=384, top_k=6, shared_experts=1,
            moe_sorted=True, moe_stage="down_reduce",
            expert_token_counts=tuple([64] * 96 + [0] * 288),
        )
        self.assertEqual(p_s2.active_routed_experts, 96)
        r_s2 = analyze(p_s2, KernelConfig(block_m=32, block_n=256, block_k=128, waves_m=1, waves_n=4), arch="gfx950")
        self.assertAlmostEqual(r_s2["roofline"]["bytes"]["c_bytes"], 1024 * 5120 * 1.0, places=1)
        # 96 experts x 2 M-tiles each -> intra-expert L2 weight reuse keeps HBM amp near 1.0x!
        vd = r_s2["cache"]["vmem_decomposition"]
        amp = (vd["compulsory_hbm_bytes"] + vd["hbm_spill_bytes"]) / vd["compulsory_hbm_bytes"]
        self.assertLess(amp, 1.10)


if __name__ == "__main__":
    unittest.main()
