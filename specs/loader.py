"""Hardware specification loader with inheritance (`extends`) support."""

from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, List, Optional, Set

SPECS_DIR = os.path.dirname(os.path.abspath(__file__))

REQUIRED_TOP_LEVEL_KEYS = (
    "name",
    "wavefront_size",
    "num_cus",
    "num_xcds",
    "simds_per_cu",
    "clock_ghz",
    "mem",
    "cache",
    "lds",
    "registers",
    "dtypes",
)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `override` onto a copy of `base`."""
    merged = copy.deepcopy(base)
    # Don't inherit an aggregate device peak when the underlying hardware changes.
    if "dtypes" in base:
        changed = any(k in override and override[k] != base.get(k) for k in ("num_cus", "simds_per_cu", "clock_ghz"))
        for dtype, spec in merged["dtypes"].items():
            fields = override.get("dtypes", {}).get(dtype, {})
            if changed or "mfma" in fields or "tops" in fields:
                spec.pop("tflops", None)
                spec.pop("tops", None)
    for prefix in ("", "l2_", "l3_"):
        if prefix + "latency_ns" in override:
            merged.pop(prefix + "latency_cycles", None)
        elif prefix + "latency_cycles" in override:
            merged.pop(prefix + "latency_ns", None)
    for key, value in override.items():
        if key == "extends":
            continue
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def list_specs(specs_dir: Optional[str] = None) -> List[str]:
    """Return sorted list of available architecture/SKU spec names."""
    directory = specs_dir or SPECS_DIR
    names: List[str] = []
    for entry in os.listdir(directory):
        if entry.endswith(".json"):
            names.append(entry[:-5])
    return sorted(names)


def _load_raw(name: str, directory: str, seen: Set[str]) -> Dict[str, Any]:
    if name in seen:
        raise ValueError(f"Circular spec inheritance detected involving '{name}'")
    seen.add(name)

    path = os.path.join(directory, f"{name}.json")
    if not os.path.exists(path):
        available = ", ".join(list_specs(directory))
        raise FileNotFoundError(
            f"Architecture spec '{name}' not found at {path}. "
            f"Available specs: [{available}]"
        )

    with open(path, "r", encoding="utf-8") as fh:
        data: Dict[str, Any] = json.load(fh)

    parent_name = data.get("extends")
    if parent_name:
        parent = _load_raw(parent_name, directory, seen)
        data = _deep_merge(parent, data)

    return data


def load_spec(arch: str, specs_dir: Optional[str] = None) -> Dict[str, Any]:
    """Load and validate a hardware specification by name (or path to JSON)."""
    directory = specs_dir or SPECS_DIR

    if arch.endswith(".json") and os.path.exists(arch):
        with open(arch, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        parent_name = data.get("extends")
        if parent_name:
            parent = _load_raw(parent_name, directory, set())
            data = _deep_merge(parent, data)
    else:
        data = _load_raw(arch, directory, set())

    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in data]
    if missing:
        raise ValueError(
            f"Spec '{arch}' is missing required keys: {', '.join(missing)}"
        )

    # Resolve derived quantities only after all SKU overrides have been applied.
    for key in ("wavefront_size", "num_cus", "num_xcds", "simds_per_cu"):
        if not isinstance(data[key], int) or data[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if data["num_cus"] % data["num_xcds"]:
        raise ValueError("num_cus must be divisible by num_xcds for uniform XCDs")
    data["cus_per_xcd"] = data["num_cus"] // data["num_xcds"]
    cache, mem = data["cache"], data["mem"]
    cache["l2_total_bytes"] = cache["l2_bytes_per_xcd"] * data["num_xcds"]
    for section, keys in (
        (data, ("clock_ghz", "max_threads_per_wg")),
        (mem, ("bandwidth_bytes_per_sec", "vgpr_load_bytes_per_lane", "issue_cycles_per_wave")),
        (cache, ("l2_bandwidth_bytes_per_sec", "l3_bandwidth_bytes_per_sec")),
        (data["lds"], ("size_bytes", "bytes_per_cycle_per_cu", "write_bytes_per_cycle_per_cu", "direct_to_lds_bytes_per_lane")),
        (data.get("valu", {}), ("ops_per_cycle_per_cu", "exp_ops_per_cycle_per_cu")),
    ):
        for key in keys:
            if key in section and (not math.isfinite(section[key]) or section[key] <= 0):
                raise ValueError(f"{key} must be finite and positive")
    launch = data.get("reduction_launch_us", 0)
    if not math.isfinite(launch) or launch < 0:
        raise ValueError("reduction_launch_us must be finite and nonnegative")
    for key in ("sustained_bw_ratio", "miss_bw_ratio"):
        if not 0 < mem.get(key, 1.0) <= 1:
            raise ValueError(f"mem.{key} must be in (0, 1]")
    for section, prefix in ((mem, ""), (cache, "l2_"), (cache, "l3_")):
        if prefix + "latency_cycles" not in section:
            section[prefix + "latency_cycles"] = section[prefix + "latency_ns"] * data["clock_ghz"]
    for name, dtype in data["dtypes"].items():
        for family in ("mfma", "scaled_mfma"):
            if family == "scaled_mfma" and family not in dtype:
                continue
            shapes = dtype.get(family)
            if not isinstance(shapes, list) or not shapes or any(
                not isinstance(s, dict) or any(s.get(k, 0) <= 0 for k in ("m", "n", "k", "cycles"))
                for s in shapes
            ):
                raise ValueError(f"Invalid {family} shapes for {name}")
        if "tflops" not in dtype and "tops" not in dtype:
            rate = max(2 * s["m"] * s["n"] * s["k"] / s["cycles"] for s in dtype["mfma"])
            dtype["tflops"] = rate * data["simds_per_cu"] * data["num_cus"] * data["clock_ghz"] / 1000
        peak = dtype.get("tflops", dtype.get("tops"))
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError(f"Peak throughput must be positive for {name}")
    return data


def hbm_bandwidth(hw_spec: Dict[str, Any]) -> float:
    """HBM rate for predictions. Uncalibrated specs use nameplate bandwidth."""
    mem = hw_spec["mem"]
    return mem["bandwidth_bytes_per_sec"] * mem.get("sustained_bw_ratio", 1.0)


def max_waves_per_wg(hw_spec: Dict[str, Any]) -> int:
    return hw_spec.get("max_threads_per_wg", 1024) // hw_spec["wavefront_size"]


STORAGE_DTYPE_BYTES: Dict[str, float] = {
    "none": 0.0,
    "fp64": 8.0,
    "fp32": 4.0,
    "tf32": 4.0,
    "int32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int16": 2.0,
    "fp8": 1.0,
    "mxfp8": 1.0 + 1.0 / 32.0,  # FP8 + 1 E8M0 scale byte per 32 elements
    "int8": 1.0,
    "fp6": 0.75,
    "mxfp6": 0.75 + 1.0 / 32.0,  # FP6 + 1 E8M0 scale byte per 32 elements
    "fp4": 0.5,
    "mxfp4": 0.5 + 1.0 / 32.0,  # FP4 + 1 E8M0 scale byte per 32 elements
    "int4": 0.5,
}

_F8F6F4_BASE_DTYPES = frozenset({"fp8", "fp6", "fp4"})


def base_mfma_dtype(dtype: str) -> str:
    """Map storage dtype (including MX variants) to its underlying MFMA dtype."""
    return dtype[2:] if dtype.startswith("mx") and dtype[2:] in _F8F6F4_BASE_DTYPES else dtype


def get_storage_bytes(dtype: str, hw_spec: Optional[Dict[str, Any]] = None) -> float:
    """Return storage bytes per element (including MX E8M0 scale bytes when mxfp* is used)."""
    if dtype.startswith("mx") and dtype in STORAGE_DTYPE_BYTES:
        return STORAGE_DTYPE_BYTES[dtype]
    if hw_spec and dtype in hw_spec.get("dtypes", {}):
        return float(hw_spec["dtypes"][dtype]["bytes"])
    if dtype in STORAGE_DTYPE_BYTES:
        return STORAGE_DTYPE_BYTES[dtype]
    supported = ", ".join(sorted(STORAGE_DTYPE_BYTES.keys()))
    raise ValueError(f"Unknown storage dtype '{dtype}'. Known dtypes: [{supported}]")


def get_dtype_spec(hw_spec: Dict[str, Any], dtype: str, *, operands: tuple[str, ...] = ()) -> Dict[str, Any]:
    """Resolve the compute rate and legal instructions before search or analysis.

    An MX operand selects scaled instructions even with an explicit base
    compute type (e.g. MXFP8 x MXFP4 with --mfma-dtype fp8). Output storage
    and conversions to other compute families such as BF16 do not.
    """
    dtypes = hw_spec["dtypes"]
    lookup = base_mfma_dtype(dtype)
    if lookup not in dtypes:
        supported = ", ".join(sorted(dtypes.keys()))
        raise ValueError(
            f"Unsupported MFMA dtype '{dtype}' for arch '{hw_spec['name']}'. "
            f"Supported MFMA dtypes: [{supported}]"
        )
    spec = dict(dtypes[lookup])
    scaled = dtype != lookup or (
        lookup in _F8F6F4_BASE_DTYPES and any(base_mfma_dtype(t) != t for t in operands)
    )
    if scaled:
        if not spec.get("scaled_mfma"):
            raise ValueError(f"No scaled MFMA shapes for {lookup} on arch '{hw_spec['name']}'")
        spec["mfma"] = spec["scaled_mfma"]
    spec["is_scaled"] = scaled
    if "tflops" not in spec and "tops" in spec:
        spec["tflops"] = spec["tops"]
    return spec


def resolve_problem_dtypes(problem: Any, hw_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve (a_dtype, b_dtype, mfma_dtype, out_dtype) and byte sizes for a ProblemSpec."""
    a_dtype = problem.a_dtype or problem.dtype
    b_dtype = problem.b_dtype or problem.dtype
    a_bytes = get_storage_bytes(a_dtype, hw_spec)
    b_bytes = get_storage_bytes(b_dtype, hw_spec)
    a_base = base_mfma_dtype(a_dtype)
    b_base = base_mfma_dtype(b_dtype)

    if problem.mfma_dtype:
        mfma_dtype = problem.mfma_dtype
    elif a_base == b_base:
        mfma_dtype = a_base
    else:
        # Default to the wider operand when A and B differ (e.g., W4A16 -> bf16, A8W4 -> fp8)
        mfma_dtype = a_base if a_bytes >= b_bytes else b_base

    mfma_spec = get_dtype_spec(hw_spec, mfma_dtype, operands=(a_dtype, b_dtype))
    mfma_dtype = base_mfma_dtype(mfma_dtype)
    mfma_bytes = float(mfma_spec["bytes"])
    acc_bytes = float(mfma_spec["acc_bytes"])

    if problem.out_dtype:
        out_dtype = problem.out_dtype
    elif mfma_bytes < 2.0:
        out_dtype = "bf16"
    else:
        out_dtype = mfma_dtype
    out_bytes = get_storage_bytes(out_dtype, hw_spec)

    is_mixed = (a_base != b_base) or (a_base != mfma_dtype) or (b_base != mfma_dtype)
    mixed_types = hw_spec.get("native_mixed_mfma_dtypes", ())
    native_mixed_mfma = all(t in mixed_types for t in (a_base, b_base, mfma_dtype))
    return {
        "a_dtype": a_dtype,
        "b_dtype": b_dtype,
        "mfma_dtype": mfma_dtype,
        "out_dtype": out_dtype,
        "a_bytes": a_bytes,
        "b_bytes": b_bytes,
        "mfma_bytes": mfma_bytes,
        "acc_bytes": acc_bytes,
        "out_bytes": out_bytes,
        "mfma_spec": mfma_spec,
        "is_mixed_precision": is_mixed,
        "native_mixed_mfma": native_mixed_mfma,
    }


def resolve_attention_dtypes(problem: Any, hw_spec: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve (q_dtype, k_dtype, v_dtype, mfma_dtype, out_dtype) for Attention.

    Supports 'none' (0 bytes) for operands that need no separate reload (e.g. V in MLA).
    """
    q_dtype = problem.q_dtype or problem.dtype
    k_dtype = problem.k_dtype or problem.dtype
    v_dtype = problem.v_dtype or problem.dtype

    q_bytes = get_storage_bytes(q_dtype, hw_spec)
    k_bytes = get_storage_bytes(k_dtype, hw_spec)
    v_bytes = get_storage_bytes(v_dtype, hw_spec)

    if problem.mfma_dtype:
        mfma_dtype = problem.mfma_dtype
    else:
        # Pick widest non-'none' input dtype as default MFMA compute dtype
        active = [(d, b) for d, b in ((q_dtype, q_bytes), (k_dtype, k_bytes), (v_dtype, v_bytes)) if d != "none"]
        if not active:
            raise ValueError("At least one of q_dtype, k_dtype, v_dtype must be non-'none'")
        mfma_dtype = max(active, key=lambda item: item[1])[0]

    mfma_spec = get_dtype_spec(hw_spec, mfma_dtype, operands=(q_dtype, k_dtype, v_dtype))
    mfma_bytes = float(mfma_spec["bytes"])
    acc_bytes = float(mfma_spec["acc_bytes"])

    if problem.out_dtype:
        out_dtype = problem.out_dtype
    elif mfma_bytes < 2.0:
        out_dtype = "bf16"
    else:
        out_dtype = mfma_dtype
    out_bytes = get_storage_bytes(out_dtype, hw_spec)

    non_none = {d for d in (q_dtype, k_dtype, v_dtype) if d != "none"}
    is_mixed = (len(non_none) > 1) or any(d != mfma_dtype for d in non_none) or ("none" in (q_dtype, k_dtype, v_dtype))
    return {
        "q_dtype": q_dtype,
        "k_dtype": k_dtype,
        "v_dtype": v_dtype,
        "mfma_dtype": mfma_dtype,
        "out_dtype": out_dtype,
        "q_bytes": q_bytes,
        "k_bytes": k_bytes,
        "v_bytes": v_bytes,
        "mfma_bytes": mfma_bytes,
        "acc_bytes": acc_bytes,
        "out_bytes": out_bytes,
        "mfma_spec": mfma_spec,
        "is_mixed_precision": is_mixed,
    }
