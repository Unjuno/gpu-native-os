"""Unit tests for the deterministic CI regression shard runner."""

from __future__ import annotations

from pathlib import Path
import unittest

from scripts.run_ci_shard import discover_test_modules, select_shard


class TestCiShardRunner(unittest.TestCase):
    def test_partition_is_complete_and_disjoint(self) -> None:
        repo_tests = Path(__file__).resolve().parent
        all_mods = discover_test_modules(repo_tests)
        self.assertGreater(len(all_mods), 0)
        self.assertEqual(all_mods, sorted(all_mods))

        for total in (1, 2, 4, 8):
            seen: list[str] = []
            counts: list[int] = []
            for idx in range(total):
                part = select_shard(all_mods, idx, total)
                seen.extend(part)
                counts.append(len(part))
            self.assertEqual(len(seen), len(set(seen)))
            self.assertEqual(sorted(seen), all_mods)
            self.assertLessEqual(max(counts) - min(counts), 1)

    def test_invalid_arguments_raise(self) -> None:
        mods = ["tests.test_a", "tests.test_b"]
        with self.assertRaises(ValueError):
            select_shard(mods, 0, 0)
        with self.assertRaises(ValueError):
            select_shard(mods, -1, 2)
        with self.assertRaises(ValueError):
            select_shard(mods, 2, 2)


if __name__ == "__main__":
    unittest.main()
