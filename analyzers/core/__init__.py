"""Shared workload-agnostic hardware primitives for GEMM, MoE, and Attention analyzers."""

from analyzers.core.dispatch_sim import simulate_attention_dispatch, simulate_gemm_dispatch
from analyzers.core.lds_model import compute_vmem_issue_cycles, estimate_bank_conflict_factor
from analyzers.core.memory_model import (
    compute_additive_vmem_time,
    compute_littles_law_hiding,
    compute_operand_cache_splits,
    resolve_wc_params,
    simulate_wc_wave,
)
from analyzers.core.mfma import select_mfma_shape
from analyzers.core.pipe_ranker import rank_four_pipes
from analyzers.core.remappers import (
    remap_attn_hw_slot,
    remap_gemm_hw_slot,
    remap_gemm_pid_xcd,
    resolve_gemm_wc,
    swizzled_pid_to_mn,
)

__all__ = [
    "select_mfma_shape",
    "estimate_bank_conflict_factor",
    "compute_vmem_issue_cycles",
    "resolve_gemm_wc",
    "remap_gemm_pid_xcd",
    "swizzled_pid_to_mn",
    "remap_gemm_hw_slot",
    "remap_attn_hw_slot",
    "simulate_gemm_dispatch",
    "simulate_attention_dispatch",
    "resolve_wc_params",
    "simulate_wc_wave",
    "compute_operand_cache_splits",
    "compute_additive_vmem_time",
    "compute_littles_law_hiding",
    "rank_four_pipes",
]
