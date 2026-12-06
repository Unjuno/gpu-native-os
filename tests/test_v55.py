"""Unit, bit-exactness, unified key_gen KV, batch MLP prefetching & zero-alloc tests for v5.5 (GNO-BATCH)."""
import unittest
from experiments.v55.runtime import GnoV55NativeKernel, eval_batch_python_oracle
from experiments.v55.shell import GnoShellV55


class TestGnoV55Batch(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV55NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v55_bit_exact_across_modes_pf_dists_and_granularities(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_batch_python_oracle(n_ops=9_600, regime=regime, seed=2501)
            for mode in ("posix_pipe_criu", "v55_unified_batch"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"filter_gran": 0, "load_factor_pct": 55, "pf_dist": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 1, "load_factor_pct": 40, "pf_dist": 4, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 55, "pf_dist": 8, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"filter_gran": 2, "load_factor_pct": 70, "pf_dist": 12, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 0},
                    ]
                    if mode == "v55_unified_batch"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_batch_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2501, config=cfg
                    )
                    tag = f"{mode} r={regime} cfg={cfg}"
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                    self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                    self.assertEqual(r["ipc_msgs_committed"], oracle["ipc_msgs_committed"])
                    self.assertEqual(r["ipc_msgs_aborted"], oracle["ipc_msgs_aborted"])
                    if mode != "posix_pipe_criu":
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["exec_p0_alloc_calls"], 0)
                        self.assertEqual(r["exec_p1_alloc_calls"], 0)
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                        self.assertEqual(r["exec_rehashes"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["slot_direct_undos"], oracle["aborted_writes"])

    def test_v55_sector_skips_and_sparse_resets(self) -> None:
        r_sp = self.k.run_batch_bench(
            mode="v55_unified_batch", workers=2, n_ops=46_080, regime=1, seed=2501,
            config={"filter_gran": 2, "load_factor_pct": 55, "pf_dist": 8, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
        )
        self.assertEqual(r_sp["exec_p0_alloc_calls"], 0)
        self.assertEqual(r_sp["exec_rehashes"], 0)
        self.assertEqual(r_sp["pages_promoted_exec"], 0)
        self.assertGreater(r_sp["filter_ipc_chunks_skipped"], 0)
        self.assertGreater(r_sp["filter_rec_probes_skipped"], 0)

        r_hot = self.k.run_batch_bench(
            mode="v55_unified_batch", workers=2, n_ops=46_080, regime=2, seed=2501,
            config={"filter_gran": 2, "load_factor_pct": 55, "pf_dist": 8, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
        )
        self.assertGreater(r_hot["sparse_resets"], 0)

    def test_v55_shell_commands(self) -> None:
        sh = GnoShellV55(self.k, boot_banner=False)
        out1 = sh.execute("batchstat", echo_prompt=False)
        out2 = sh.execute("batch_bench 9600 1 2501", echo_prompt=False)
        self.assertIn("GNO-BATCH", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
