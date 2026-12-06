"""Unit, bit-exactness, 8-way vs 4-way SIMD8 overflow reduction, 4x ILP recovery & zero-alloc tests for v6.0 (GNO-WIDE8)."""
import unittest
from experiments.v60.runtime import GnoV60NativeKernel, eval_wide8_python_oracle
from experiments.v60.shell import GnoShellV60


class TestGnoV60Wide8(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV60NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v60_bit_exact_across_ways_load_factors_and_probe_modes(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_wide8_python_oracle(n_ops=9_600, regime=regime, seed=3001)
            for mode in ("posix_pipe_criu", "v60_wide8_simd8"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"bucket_way": 4, "filter_gran": 0, "load_factor_pct": 70, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"bucket_way": 8, "filter_gran": 1, "load_factor_pct": 70, "probe_step_mode": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"bucket_way": 8, "filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"bucket_way": 8, "filter_gran": 2, "load_factor_pct": 85, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 0},
                        {"bucket_way": 4, "filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                    ]
                    if mode == "v60_wide8_simd8"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_wide8_bench(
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
                        self.assertEqual(r["bucket_way_used"], cfg["bucket_way"])
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["exec_p0_alloc_calls"], 0)
                        self.assertEqual(r["exec_p1_alloc_calls"], 0)
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                        self.assertEqual(r["exec_rehashes"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["slot_direct_undos"], oracle["aborted_writes"])

    def test_v60_wide8_reduces_bucket_overflows_vs_way4(self) -> None:
        base = {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}
        r4 = self.k.run_wide8_bench(mode="v60_wide8_simd8", workers=2, n_ops=92_160, regime=1, seed=3001, config=dict(base, bucket_way=4))
        r8 = self.k.run_wide8_bench(mode="v60_wide8_simd8", workers=2, n_ops=92_160, regime=1, seed=3001, config=dict(base, bucket_way=8))
        self.assertEqual(r4["read_xor_64"], r8["read_xor_64"])
        self.assertEqual(r4["ipc_xor_64"], r8["ipc_xor_64"])
        self.assertEqual(r4["recovered_xor_64"], r8["recovered_xor_64"])
        self.assertLess(r8["bucket_overflows"], r4["bucket_overflows"])
        self.assertEqual(r8["adaptive_quad_selected"], 0)

    def test_v60_shell_commands(self) -> None:
        sh = GnoShellV60(self.k, boot_banner=False)
        out1 = sh.execute("wide8stat", echo_prompt=False)
        out2 = sh.execute("wide8_bench 9600 1 3001", echo_prompt=False)
        self.assertIn("GNO-WIDE8", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
