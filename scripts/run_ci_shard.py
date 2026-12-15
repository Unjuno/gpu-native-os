#!/usr/bin/env python3
"""Deterministic round-robin shard runner for CPU functional regression tests.

Splits sorted ``tests/test_*.py`` modules across ``--shard-total`` workers using
round-robin assignment so heavier later-version suites (v6x-v10x) distribute
evenly across CI runners without extra dependencies.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time


def discover_test_modules(tests_dir: Path) -> list[str]:
    """Return sorted dotted module names for all test_*.py files under tests_dir."""
    if not tests_dir.is_dir():
        raise FileNotFoundError(f"Tests directory not found: {tests_dir}")
    files = sorted(p for p in tests_dir.glob("test_*.py") if p.is_file())
    prefix = tests_dir.name
    return [f"{prefix}.{p.stem}" for p in files]


def select_shard(modules: list[str], shard_index: int, shard_total: int) -> list[str]:
    if shard_total <= 0:
        raise ValueError(f"shard_total must be positive, got {shard_total}")
    if not (0 <= shard_index < shard_total):
        raise ValueError(
            f"shard_index must be in [0, {shard_total}), got {shard_index}"
        )
    return [m for idx, m in enumerate(modules) if idx % shard_total == shard_index]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a deterministic shard of unittest modules under tests/."
    )
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-total", type=int, required=True)
    parser.add_argument("--tests-dir", type=Path, default=Path("tests"))
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print assigned modules without executing unittest.",
    )
    args = parser.parse_args()

    all_modules = discover_test_modules(args.tests_dir)
    selected = select_shard(all_modules, args.shard_index, args.shard_total)

    print(
        f"[ci-shard] shard {args.shard_index}/{args.shard_total}: "
        f"{len(selected)}/{len(all_modules)} test modules",
        flush=True,
    )
    for mod in selected:
        print(f"  - {mod}", flush=True)

    if args.list_only or not selected:
        return 0

    t0 = time.monotonic()
    cmd = [sys.executable, "-m", "unittest", "-v", *selected]
    proc = subprocess.run(cmd, check=False)
    elapsed = time.monotonic() - t0
    print(
        f"[ci-shard] shard {args.shard_index}/{args.shard_total} "
        f"finished with rc={proc.returncode} in {elapsed:.2f}s",
        flush=True,
    )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
