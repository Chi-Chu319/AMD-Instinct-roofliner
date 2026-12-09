"""Human-readable terminal renderers consuming pure JSON analysis & optimizer reports."""

from renderers.attention import render_attention_analysis, render_attention_optimization
from renderers.gemm import render_analysis, render_optimization

__all__ = [
    "render_analysis",
    "render_optimization",
    "render_attention_analysis",
    "render_attention_optimization",
]
