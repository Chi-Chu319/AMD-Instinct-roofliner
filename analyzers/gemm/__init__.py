"""GEMM & MoE analytical roofline engine (exact mirror of analyzers/attention/)."""

from analyzers.gemm.analyzer import analyze
from analyzers.gemm.types import KernelConfig, ProblemSpec

__all__ = ["ProblemSpec", "KernelConfig", "analyze"]
