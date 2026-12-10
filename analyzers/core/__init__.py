"""Shared hardware primitives used by both GEMM/MoE and Attention analyzers."""

from analyzers.core.lds_model import compute_vmem_issue_cycles, estimate_bank_conflict_factor
from analyzers.core.memory_model import compute_additive_vmem_time, compute_littles_law_hiding
from analyzers.core.mfma import select_mfma_shape
from analyzers.core.pipe_ranker import rank_four_pipes

__all__ = [
    "select_mfma_shape",
    "estimate_bank_conflict_factor",
    "compute_vmem_issue_cycles",
    "compute_additive_vmem_time",
    "compute_littles_law_hiding",
    "rank_four_pipes",
]
