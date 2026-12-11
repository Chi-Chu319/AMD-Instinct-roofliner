"""Hardware specification loader with inheritance (`extends`) support."""

from __future__ import annotations

import copy
import json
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

    # Derived convenience fields for analyzers
    data.setdefault("cus_per_xcd", data["num_cus"] // data["num_xcds"])
    data["cache"].setdefault(
        "l2_total_bytes", data["cache"]["l2_bytes_per_xcd"] * data["num_xcds"]
    )
    return data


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


def get_dtype_spec(hw_spec: Dict[str, Any], dtype: str) -> Dict[str, Any]:
    """Return MFMA dtype capability dict from a loaded hardware spec."""
    dtypes = hw_spec["dtypes"]
    lookup = base_mfma_dtype(dtype)
    if lookup not in dtypes:
        supported = ", ".join(sorted(dtypes.keys()))
        raise ValueError(
            f"Unsupported MFMA dtype '{dtype}' for arch '{hw_spec['name']}'. "
            f"Supported MFMA dtypes: [{supported}]"
        )
    spec = dict(dtypes[lookup])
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
        mfma_dtype = base_mfma_dtype(problem.mfma_dtype)
    elif a_base == b_base:
        mfma_dtype = a_base
    else:
        # Default to the wider operand when A and B differ (e.g., W4A16 -> bf16, A8W4 -> fp8)
        mfma_dtype = a_base if a_bytes >= b_bytes else b_base

    mfma_spec = get_dtype_spec(hw_spec, mfma_dtype)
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
    native_mixed_mfma = (
        hw_spec.get("arch_family") == "CDNA4"
        and a_base in _F8F6F4_BASE_DTYPES
        and b_base in _F8F6F4_BASE_DTYPES
        and mfma_dtype in _F8F6F4_BASE_DTYPES
    )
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

    mfma_spec = get_dtype_spec(hw_spec, mfma_dtype)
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
