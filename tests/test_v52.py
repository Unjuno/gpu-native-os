"""Unit, bit-exactness, all-phase zero-alloc, zero-rehash, and minimax skew tests for v5.2 (GNO-ZERO)."""
import unittest
from experiments.v52.runtime import GnoV52NativeKernel, eval_zero_python_oracle
from experiments.v52.shell import GnoShellV52


class TestGnoV52Zero(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV52NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v52_bit_exact_and_all_phase_zero_alloc_zero_rehash(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_zero_python_oracle(n_ops=9_600, regime=regime, seed=2201)
            for mode in ("posix_pipe_criu", "v51_scale_p0alloc", "v52_zero_allphase"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"rho_thresh_pct": 150, "promote_thresh": 8, "skew_mult": 12, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 16, "skew_mult": 8, "pre_promote_rec": 1},
                        {"rho_thresh_pct": 150, "promote_thresh": 32, "skew_mult": 16, "pre_promote_rec": 0},
                    ]
                    if mode == "v52_zero_allphase"
                    else [{"rho_thresh_pct": 150, "promote_thresh": 16, "skew_mult": 8, "pre_promote_rec": 1}]
                )
                for cfg in cfgs:
                    r = self.k.run_zero_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=2201, config=cfg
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
                        self.assertEqual(r["exec_p1_alloc_calls"], 0)
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                    if mode == "v52_zero_allphase":
                        self.assertEqual(r["exec_p0_alloc_calls"], 0, f"{tag} Phase-0 zero-alloc violated")
                        self.assertEqual(r["exec_rehashes"], 0, f"{tag} zero-rehash violated")

    def test_v52_large_scale_zero_rehash_and_partial_skew_guard(self) -> None:
        # At N=184,320 on massive_sparse and mixed_skew, v52 must achieve:
        #   - 0 Phase-0 allocs, 0 Phase-1 allocs, 0 recovery allocs, 0 exec rehashes, 0 recovery rehashes
        #   - With skew_mult=12 and aggressive d_min=8: 0 false promotions on massive_sparse,
        #     and no partial-skew explosion on mixed_skew (< 200 promotions vs 581 at skew_mult=4).
        r_sp = self.k.run_zero_bench(
            mode="v52_zero_allphase", workers=2, n_ops=184_320, regime=1, seed=2201,
            config={"promote_thresh": 8, "skew_mult": 12, "pre_promote_rec": 1},
        )
        r_mx = self.k.run_zero_bench(
            mode="v52_zero_allphase", workers=2, n_ops=184_320, regime=0, seed=2201,
            config={"promote_thresh": 8, "skew_mult": 12, "pre_promote_rec": 1},
        )
        for tag, r in [("sparse", r_sp), ("mixed", r_mx)]:
            self.assertEqual(r["exec_p0_alloc_calls"], 0, f"{tag} p0 allocs")
            self.assertEqual(r["exec_p1_alloc_calls"], 0, f"{tag} p1 allocs")
            self.assertEqual(r["recovery_alloc_calls"], 0, f"{tag} rec allocs")
            self.assertEqual(r["exec_rehashes"], 0, f"{tag} exec rehashes")
            self.assertEqual(r["recovery_rehashes"], 0, f"{tag} rec rehashes")
        self.assertEqual(r_sp["pages_promoted_exec"], 0)
        self.assertEqual(r_sp["pages_promoted_rec"], 0)
        self.assertLess(r_mx["pages_promoted_exec"], 200)

    def test_v52_shell_commands(self) -> None:
        sh = GnoShellV52(self.k, boot_banner=False)
        out1 = sh.execute("zerostat", echo_prompt=False)
        out2 = sh.execute("zero_bench 9600 1 2201", echo_prompt=False)
        self.assertIn("GNO-ZERO", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
