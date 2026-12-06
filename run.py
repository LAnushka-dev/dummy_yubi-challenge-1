"""Cross-platform entry point (Windows, macOS, Linux) requiring no Make or shell env vars.

Usage:
    python run.py           # end-to-end sample pricing, parity check, benchmark, elasticity
    python run.py test      # run full pytest suite
    python run.py bench     # run 50k-bond benchmark
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "test":
        try:
            import pytest
        except ImportError as exc:
            raise SystemExit(
                "pytest is not installed. Run: pip install -r requirements.lock"
            ) from exc
        os.chdir(ROOT)
        return int(pytest.main(args[1:]))

    from yubi_bonds.cli import main as cli_main

    cli_main(args or ["run"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
