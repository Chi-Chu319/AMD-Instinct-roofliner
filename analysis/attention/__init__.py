"""Pure JSON-first FlashAttention / GQA / Cross-Attention / MLA analytical engine."""

from analysis.attention.analyzer import analyze_attention
from analysis.attention.types import AttentionKernelConfig, AttentionProblemSpec

__all__ = ["AttentionProblemSpec", "AttentionKernelConfig", "analyze_attention"]
