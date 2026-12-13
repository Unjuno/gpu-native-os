"""Unit tests for v7.1 GNO-AUTOBOOT-E2E (SymPy rollback proofs, 16-tick oracle, 3-mutant kill)."""

import unittest

from experiments.v71_autoboot_e2e.experiment import verify_all
from experiments.v71_autoboot_e2e.runtime import (
    ARCH_GPU_AUTOBOOT,
    ARCH_MIN_CPU_HOST,
    GnoV71Runtime,
    build_os_scenario,
)


class TestV71AutobootE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV71Runtime(sanitize=False)

    def test_sympy_oracle_and_mutant_kills(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_autoboot_reduces_host_roundtrips_and_ckpt_bytes(self) -> None:
        sc = build_os_scenario("test_e2e", 16, 256, 32, 128, 0, 4, 10, seed=77)
        _, st_cpu = self.rt.run(sc, ARCH_MIN_CPU_HOST)
        _, st_gpu = self.rt.run(sc, ARCH_GPU_AUTOBOOT)
        self.assertEqual(int(st_gpu.state_hash), int(st_cpu.state_hash))
        self.assertEqual(int(st_gpu.roundtrip_ok), 1)
        self.assertEqual(int(st_cpu.host_roundtrips), 16)
        self.assertEqual(int(st_gpu.host_roundtrips), 1)
        self.assertEqual(int(st_gpu.faults_trapped), 2)
        self.assertLess(int(st_gpu.total_ckpt_bytes), int(st_cpu.total_ckpt_bytes))


if __name__ == "__main__":
    unittest.main()
