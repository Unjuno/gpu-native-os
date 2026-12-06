"""Unit, bit-exactness, zero-imul SoA dense pool, pf_dist & scale-invariant promotion tests for v6.1 (GNO-DIRECT)."""
import unittest
from experiments.v61.runtime import GnoV61NativeKernel, eval_direct_python_oracle
from experiments.v61.shell import GnoShellV61


class TestGnoV61Direct(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV61NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v61_bit_exact_across_modes_pf_and_scale_promote(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_direct_python_oracle(n_ops=9_600, regime=regime, seed=3001)
            for mode in ("posix_pipe_criu", "v61_direct"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"filter_gran": 0, "load_factor_pct": 55, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1, "pf_dist": 0, "scale_promote": 0},
                        {"filter_gran": 1, "load_factor_pct": 70, "probe_step_mode": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1, "pf_dist": 4, "scale_promote": 0},
                        {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1, "pf_dist": 0, "scale_promote": 1},
                        {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 64, "skew_mult": 12, "pre_promote_rec": 1, "pf_dist": 4, "scale_promote": 1},
                        {"filter_gran": 2, "load_factor_pct": 85, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 0, "pf_dist": 0, "scale_promote": 0},
                    ]
                    if mode == "v61_direct"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_direct_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=3001, config=cfg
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

    def test_v61_scale_invariant_promotion_fires_on_minitrain(self) -> None:
        base = {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 64, "skew_mult": 12, "pre_promote_rec": 1}
        r_abs = self.k.run_direct_bench(mode="v61_direct", workers=2, n_ops=24_000, regime=2, seed=3001, config=dict(base, scale_promote=0))
        r_si = self.k.run_direct_bench(mode="v61_direct", workers=2, n_ops=24_000, regime=2, seed=3001, config=dict(base, scale_promote=1))
        self.assertGreaterEqual(r_si["pages_promoted_exec"], r_abs["pages_promoted_exec"])
        self.assertGreater(r_si["pages_promoted_exec"], 0)

    def test_v61_shell_commands(self) -> None:
        sh = GnoShellV61(self.k, boot_banner=False)
        out1 = sh.execute("directstat", echo_prompt=False)
        out2 = sh.execute("direct_bench 9600 1 3001", echo_prompt=False)
        self.assertIn("GNO-DIRECT", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
