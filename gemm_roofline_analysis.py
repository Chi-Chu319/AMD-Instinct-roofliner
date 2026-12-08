"""Backward-compatible entrypoint delegating to the JSON-first `analysis/` engine."""

from __future__ import annotations

import sys

from cli import main as cli_main


def main() -> int:
    # Preserve legacy invocation: `python3 gemm_roofline_analysis.py -M ... --BLOCK_SIZE_M ...`
    argv = sys.argv[1:]
    if not argv or argv[0] not in ("analyze", "optimize", "list-specs", "-h", "--help"):
        argv = ["analyze", *argv]
    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
