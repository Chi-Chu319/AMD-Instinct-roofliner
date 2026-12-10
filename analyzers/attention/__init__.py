"""Pure JSON-first FlashAttention / GQA / Cross-Attention / MLA analytical engine."""

from analyzers.attention.analyzer import analyze_attention
from analyzers.attention.types import AttentionKernelConfig, AttentionProblemSpec

__all__ = ["AttentionProblemSpec", "AttentionKernelConfig", "analyze_attention"]
