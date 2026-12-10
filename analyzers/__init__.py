"""Pure JSON-first analytical roofline and hardware-constraint engine."""

from analyzers.attention import AttentionKernelConfig, AttentionProblemSpec, analyze_attention
from analyzers.gemm import KernelConfig, ProblemSpec, analyze

__all__ = [
    "ProblemSpec",
    "KernelConfig",
    "analyze",
    "AttentionProblemSpec",
    "AttentionKernelConfig",
    "analyze_attention",
]

