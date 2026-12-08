"""Shared math and formatting utilities."""

from __future__ import annotations

import math


def cdiv(a: int | float, b: int | float) -> int:
    """Ceiling division returning an integer."""
    if b <= 0:
        raise ValueError(f"Divisor must be positive, got {b}")
    return int(math.ceil(a / b))


def align_up(value: int, granularity: int) -> int:
    """Round `value` up to the nearest multiple of `granularity`."""
    if granularity <= 1:
        return int(value)
    return int(((value + granularity - 1) // granularity) * granularity)


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp value into [lo, hi]."""
    return max(lo, min(hi, value))


def format_bytes(num_bytes: float) -> str:
    """Format a byte count into a human-readable string."""
    if num_bytes < 0:
        raise ValueError("Bytes cannot be negative")
    if num_bytes == 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    idx = 0
    val = float(num_bytes)
    while val >= 1024.0 and idx < len(units) - 1:
        val /= 1024.0
        idx += 1
    return f"{val:.2f} {units[idx]}"


def format_bw(bytes_per_sec: float) -> str:
    """Format bandwidth in bytes/sec as GB/s or TB/s."""
    tb_s = bytes_per_sec / 1e12
    if tb_s >= 1.0:
        return f"{tb_s:.2f} TB/s"
    return f"{bytes_per_sec / 1e9:.2f} GB/s"
