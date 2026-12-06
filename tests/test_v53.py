"""Unit, bit-exactness, 128B cache-line filter, and all-phase zero-alloc tests for v5.3 (GNO-CLINE)."""
import unittest
from experiments.v53.runtime import GnoV53NativeKernel, eval_cline_python_oracle
from experiments.v53.shell import GnoShellV53


class TestGnoV53Cline(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV53NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v53_bit_exact_across_modes_and_regimes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_cline_python_oracle(n_ops=9_600, regime=regime, seed=2301)
            for mode in ("posix_pipe_criu", "v52_zero_pagebm", "v53_cline_fast"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"rho_thresh_pct": 150, "promote_thresh": 8, "skew_mult": 12, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 16, "skew_mult": 8, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 32, "skew_mult": 16, "pre_promote_rec": 0},
                    ]
                    if mode == "v53_cline_fast"
                    else [{"rho_thresh_pct": 150, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}]
                )
                for cfg in cfgs:
                    r = self.k.run_cline_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2301, config=cfg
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

    def test_v53_cline_skips_active_on_sparse_holdout(self) -> None:
        r_sp = self.k.run_cline_bench(
            mode="v53_cline_fast", workers=2, n_ops=46_080, regime=1, seed=2301,
            config={"promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
        )
        self.assertEqual(r_sp["exec_p0_alloc_calls"], 0)
        self.assertEqual(r_sp["exec_rehashes"], 0)
        self.assertEqual(r_sp["pages_promoted_exec"], 0)
        self.assertGreater(r_sp["cline_ipc_chunks_skipped"], 0)
        self.assertGreater(r_sp["cline_rec_probes_skipped"], 0)

    def test_v53_shell_commands(self) -> None:
        sh = GnoShellV53(self.k, boot_banner=False)
        out1 = sh.execute("clinestat", echo_prompt=False)
        out2 = sh.execute("cline_bench 9600 1 2301", echo_prompt=False)
        self.assertIn("GNO-CLINE", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
