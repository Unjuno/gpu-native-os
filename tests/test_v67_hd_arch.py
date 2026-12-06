"""Unit tests for v6.7 GNO-HD-ARCH (SymPy ring proof, multi-ASID oracle, fault isolation, 2-mutant kill)."""

import unittest

from experiments.v67_hd_arch.experiment import verify_all_safety_properties
from experiments.v67_hd_arch.runtime import (
    CODEC_DELTA_VARINT,
    CODEC_RLE_ZERO,
    GRAN_FUSED_MAT4,
    LAYOUT_SOA_VEC,
    GnoV67Runtime,
    build_asid_workload,
)


class TestV67HdArch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV67Runtime(sanitize=False)

    def test_ring_proof_oracle_isolation_and_mutants(self) -> None:
        res = verify_all_safety_properties(self.rt)
        self.assertTrue(all(res["ring_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["faults_contained"], res["faults_total"])
        self.assertEqual(res["mutants_killed"], res["mutants_total"])

    def test_rle_zero_beats_varint_on_clustered_64bit_pages(self) -> None:
        wl = build_asid_workload(
            "test_clustered", "verify", [256, 256, 256, 256], [32, 32, 32, 32],
            [0.25, 0.25, 0.25, 0.25], clustered=True, seed=77,
        )
        _, st_var = self.rt.run(wl, (LAYOUT_SOA_VEC,) * 4, (GRAN_FUSED_MAT4,) * 4, CODEC_DELTA_VARINT)
        _, st_rle = self.rt.run(wl, (LAYOUT_SOA_VEC,) * 4, (GRAN_FUSED_MAT4,) * 4, CODEC_RLE_ZERO)
        self.assertEqual(int(st_var.state_hash), int(st_rle.state_hash))
        self.assertEqual(int(st_var.roundtrip_ok), 1)
        self.assertEqual(int(st_rle.roundtrip_ok), 1)
        self.assertLess(int(st_rle.ckpt_bytes), int(st_var.ckpt_bytes))


if __name__ == "__main__":
    unittest.main()
