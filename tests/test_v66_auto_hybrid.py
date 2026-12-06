"""Unit tests for v6.6 GNO-AUTO-HYBRID (oracle parity, SymPy proofs, adaptive compression, 3-mutant kill)."""

import unittest

from experiments.v66_auto_hybrid.experiment import verify_oracle_and_mutants
from experiments.v66_auto_hybrid.runtime import (
    COMP_ADAPTIVE,
    COMP_DELTA_VARINT,
    COMP_RAW,
    MODE_HYBRID_ADAPT,
    MODE_SEQ_REF,
    GnoV66Runtime,
    build_workload,
)


class TestV66AutoHybrid(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV66Runtime(sanitize=False)

    def test_sympy_oracle_and_mutant_kills(self) -> None:
        res = verify_oracle_and_mutants(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_adaptive_compression_prevents_dense_expansion(self) -> None:
        wl_dense = build_workload(
            "test_dense_90",
            "verify",
            [64, 64],
            0.90,
            work_iters=32,
            num_words=128,
            seed=123,
        )
        _, st_ref = self.rt.run(wl_dense, MODE_SEQ_REF, COMP_RAW)
        _, st_uncond = self.rt.run(wl_dense, MODE_HYBRID_ADAPT, COMP_DELTA_VARINT, tau_wave=32)
        _, st_adapt = self.rt.run(wl_dense, MODE_HYBRID_ADAPT, COMP_ADAPTIVE, tau_wave=32, tau_dirty=0.60)

        self.assertEqual(int(st_uncond.state_hash), int(st_ref.state_hash))
        self.assertEqual(int(st_adapt.state_hash), int(st_ref.state_hash))
        self.assertEqual(int(st_uncond.roundtrip_ok), 1)
        self.assertEqual(int(st_adapt.roundtrip_ok), 1)
        self.assertEqual(int(st_adapt.used_compression), 0)
        self.assertLess(int(st_adapt.ckpt_bytes), int(st_uncond.ckpt_bytes))


if __name__ == "__main__":
    unittest.main()
