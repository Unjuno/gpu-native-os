"""Unit tests for v6.8 GNO-CTX-CODEGEN (SymPy M^8/M^16 proofs, oracle parity, 3-mutant kill, PTX/WGSL codegen)."""

import unittest

from experiments.v68_ctx_codegen.experiment import verify_all
from experiments.v68_ctx_codegen.runtime import (
    EXEC_CTX_ADAPT,
    EXEC_SCALAR_1T,
    GnoV68Runtime,
    build_asid_workload,
)


class TestV68CtxCodegen(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rt = GnoV68Runtime(sanitize=False)

    def test_sympy_oracle_mutants_and_codegen(self) -> None:
        res = verify_all(self.rt)
        self.assertTrue(all(res["sympy_proofs"].values()))
        self.assertEqual(res["oracle_mismatches"], 0)
        self.assertEqual(res["mutants_killed"], res["mutants_total"])
        self.assertTrue(res["codegen_ok"])

    def test_contextual_dispatch_splits_bimodal_asids(self) -> None:
        wl = build_asid_workload(
            "test_bimodal", "verify", [256] * 4, [512, 8, 512, 8], [0.50, 0.04, 0.50, 0.04], True, seed=99
        )
        _, st_ref = self.rt.run(wl, EXEC_SCALAR_1T, fusion_k=1, use_adaptive_rle=0)
        _, st_ctx = self.rt.run(wl, EXEC_CTX_ADAPT, fusion_k=16, tau_work=16384, use_adaptive_rle=1)
        self.assertEqual(int(st_ctx.state_hash), int(st_ref.state_hash))
        self.assertEqual(int(st_ctx.roundtrip_ok), 1)
        self.assertEqual(int(st_ctx.parallel_asids), 2)
        self.assertEqual(int(st_ctx.inline_asids), 2)


if __name__ == "__main__":
    unittest.main()
