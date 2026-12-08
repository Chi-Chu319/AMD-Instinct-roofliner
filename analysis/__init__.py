"""Pure JSON-first analytical roofline and hardware-constraint engine."""

from analysis.analyzer import analyze
from analysis.types import KernelConfig, ProblemSpec

__all__ = ["ProblemSpec", "KernelConfig", "analyze"]
