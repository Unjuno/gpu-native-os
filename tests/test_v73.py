"""Unit tests for GPU-Native OS v7.3 (GNO-COMMUTE16)."""
import itertools
import unittest

from experiments.v73.runtime import GnoV73NativeKernel, eval_commute16_python_oracle


class TestV73Commute16(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kernel = GnoV73NativeKernel()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kernel.close()

    def test_v73_oracle_all_modes_and_telemetry(self) -> None:
        oracle_fields = (
            "read_xor_64", "ipc_xor_64", "recovered_xor_64",
            "fault_cnt", "cap_fault_cnt", "committed_writes",
            "aborted_writes", "ipc_msgs_committed", "ipc_msgs_aborted",
        )
        for regime in (0, 1, 2):
            oracle = eval_commute16_python_oracle(n_ops=9216, regime=regime, seed=4801)
            for mrw, rcm, dhl in itertools.product((0, 1), (0, 1), (0, 1)):
                res = self.kernel.run_commute16_bench(
                    mode=1, workers=1, n_ops=9216, regime=regime, seed=4801,
                    config={
                        "mask_rw_mode": mrw,
                        "rec_commute_mode": rcm,
                        "dense_hot_loop_mode": dhl,
                    },
                )
                for fld in oracle_fields:
                    self.assertEqual(
                        res[fld], oracle[fld],
                        f"Mismatch r={regime} ({mrw},{rcm},{dhl}) {fld}: {res[fld]} != {oracle[fld]}",
                    )
                if dhl == 1 and regime == 1:
                    self.assertEqual(res["dense_hot_fast_ops"], 0)
                if dhl == 1 and regime == 2:
                    self.assertGreater(res["dense_hot_fast_ops"], 0)
                if rcm == 0:
                    self.assertEqual(res["rec_commute_a_flushes"], 0)
                    self.assertEqual(res["rec_commute_p_flushes"], 0)

        # Codex P2 regression check: epoch_only_bm_folds must reset cleanly across repeat runs
        r1 = self.kernel.run_commute16_bench(mode=1, workers=1, n_ops=9216, regime=2, seed=4801)
        r2 = self.kernel.run_commute16_bench(mode=1, workers=1, n_ops=9216, regime=2, seed=4801)
        self.assertEqual(r1["epoch_only_bm_folds"], r2["epoch_only_bm_folds"])

    def test_v73_multiworker_parity(self) -> None:
        for regime in (0, 1, 2):
            r1 = self.kernel.run_commute16_bench(mode=1, workers=1, n_ops=18432, regime=regime, seed=4803)
            r2 = self.kernel.run_commute16_bench(mode=1, workers=2, n_ops=18432, regime=regime, seed=4803)
            for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "committed_writes", "aborted_writes"):
                self.assertEqual(r1[fld], r2[fld], f"w=1 vs w=2 mismatch r={regime} {fld}")


if __name__ == "__main__":
    unittest.main()
