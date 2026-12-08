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


def get_dtype_spec(hw_spec: Dict[str, Any], dtype: str) -> Dict[str, Any]:
    """Return dtype capability dict from a loaded hardware spec."""
    dtypes = hw_spec["dtypes"]
    if dtype not in dtypes:
        supported = ", ".join(sorted(dtypes.keys()))
        raise ValueError(
            f"Unsupported dtype '{dtype}' for arch '{hw_spec['name']}'. "
            f"Supported dtypes: [{supported}]"
        )
    spec = dict(dtypes[dtype])
    if "tflops" not in spec and "tops" in spec:
        spec["tflops"] = spec["tops"]
    return spec
