#!/usr/bin/env python3
"""Thin wrapper delegating to the canonical scripts/beta-report.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_canonical_path = Path(__file__).resolve().parent.parent.parent / "scripts" / "beta-report.py"

if not _canonical_path.exists():
    raise FileNotFoundError(f"Canonical beta report script not found at {_canonical_path}")

_spec = importlib.util.spec_from_file_location("canonical_beta_report", _canonical_path)
if _spec is None or _spec.loader is None:
    raise ImportError(f"Could not load specification for {_canonical_path}")

_module = importlib.util.module_from_spec(_spec)
sys.modules["canonical_beta_report"] = _module
_spec.loader.exec_module(_module)

generate_beta_report = _module.generate_beta_report
main = _module.main

if __name__ == "__main__":
    main()
