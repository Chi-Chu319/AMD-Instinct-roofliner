"""Integration tests for the regime-guided optimizer and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

from analyzers import ProblemSpec
from optimizers import optimize
from renderers.gemm import render_optimization


class TestOptimizerAndCLI(unittest.TestCase):
    def test_optimize_compute_bound_fp4(self) -> None:
        prob = ProblemSpec(M=16384, N=16384, K=16384, dtype="fp4")
        res = optimize(prob, arch="gfx950", top_k=5)
        self.assertEqual(res["step1_regime"]["problem_regime"], "compute_bound")
        self.assertGreaterEqual(len(res["top_configs"]), 3)
        best = res["top_configs"][0]
        self.assertTrue(best["summary"]["feasible"])
        self.assertEqual(best["config"]["pid_traversal"], "xcd_chunked")
        self.assertGreater(best["summary"]["estimated_tflops"], 4000.0)
        self.assertIn("Top Configurations:", render_optimization(res))

    def test_optimize_memory_bound_uses_splitk(self) -> None:
        prob = ProblemSpec(M=16, N=4096, K=16384, dtype="bf16")
        res = optimize(prob, arch="gfx942", top_k=3)
        self.assertEqual(res["step1_regime"]["problem_regime"], "memory_bound")
        best = res["top_configs"][0]
        self.assertTrue(best["summary"]["feasible"])
        self.assertGreater(best["config"]["ksplit"], 1)

    def test_optimize_moe_avoids_m_padding_waste(self) -> None:
        prob = ProblemSpec(M=256, N=4096, K=4096, dtype="fp8", num_experts=64, top_k=8)
        res = optimize(prob, arch="gfx950", top_k=3)
        best = res["top_configs"][0]
        self.assertTrue(best["summary"]["feasible"])
        self.assertLessEqual(best["config"]["block_m"], 64)

    def test_optimize_variant_sku_mi308x(self) -> None:
        prob = ProblemSpec(M=4096, N=4096, K=4096, dtype="bf16")
        res = optimize(prob, arch="gfx942_mi308x", top_k=3)
        self.assertEqual(res["arch"]["num_cus"], 80)
        self.assertTrue(res["top_configs"][0]["summary"]["feasible"])

    def test_cli_json_and_text_output(self) -> None:
        out = subprocess.check_output(
            [sys.executable, "gemm_cli.py", "list-specs", "--format", "json"], text=True
        )
        self.assertGreaterEqual(len(json.loads(out)), 4)

        out_ana = subprocess.check_output(
            [
                sys.executable, "gemm_cli.py", "analyze",
                "-M", "8192", "-N", "8192", "-K", "8192",
                "--block-m", "128", "--block-n", "128", "--block-k", "64",
                "--dtype", "bf16", "--arch", "gfx942", "--format", "json",
            ],
            text=True,
        )
        self.assertTrue(json.loads(out_ana)["summary"]["feasible"])

        out_opt = subprocess.check_output(
            [
                sys.executable, "gemm_cli.py", "optimize",
                "-M", "4096", "-N", "4096", "-K", "4096",
                "--dtype", "fp8", "--arch", "gfx950",
                "--top-k-configs", "3", "--compact-json", "--format", "json",
            ],
            text=True,
        )
        opt_parsed = json.loads(out_opt)
        self.assertEqual(len(opt_parsed["top_configs"]), 3)
        self.assertNotIn("analysis", opt_parsed["top_configs"][0])

        out_text = subprocess.check_output(
            [
                sys.executable, "gemm_cli.py", "analyze",
                "-M", "16384", "-N", "16384", "-K", "16384",
                "--block-m", "256", "--block-n", "256", "--block-k", "256",
                "--dtype", "fp4", "--format", "text",
            ],
            text=True,
        )
        self.assertIn("GEMM / MoE Roofline Analysis", out_text)


    def test_optimize_mixed_precision_w4a16_cli(self) -> None:
        out = subprocess.check_output(
            [
                sys.executable, "gemm_cli.py", "optimize",
                "-M", "32", "-N", "4096", "-K", "8192",
                "--a-dtype", "bf16", "--b-dtype", "int4", "--mfma-dtype", "bf16", "--out-dtype", "bf16",
                "--valu-ops-nk", "6", "--arch", "gfx942",
                "--top-k-configs", "3", "--compact-json", "--format", "json",
            ],
            text=True,
        )
        res = json.loads(out)
        self.assertEqual(res["step1_regime"]["a_dtype"], "bf16")
        self.assertEqual(res["step1_regime"]["b_dtype"], "int4")
        self.assertEqual(res["step1_regime"]["mfma_dtype"], "bf16")
        self.assertTrue(res["step1_regime"]["is_mixed_precision"])
        self.assertTrue(res["top_configs"][0]["summary"]["feasible"])


    def test_optimizer_uncapped_wgs_per_cu_and_waves_k(self) -> None:
        from optimizers.gemm_search_space import generate_coarse_candidates
        from specs import load_spec

        prob = ProblemSpec(M=1, N=4096, K=5120, dtype="fp8", num_experts=64, top_k=8)
        spec = load_spec("gfx950")
        cands = generate_coarse_candidates(prob, spec, "memory_bound")
        # Must explore wgs_per_cu > 4 (un-capped) and waves_k > 1 for small decode tiles
        self.assertTrue(any(c.wgs_per_cu > 4 for c in cands))
        self.assertTrue(any(c.waves_k > 1 for c in cands))


if __name__ == "__main__":
    unittest.main()
