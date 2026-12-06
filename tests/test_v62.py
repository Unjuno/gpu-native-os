"""Unit, bit-exactness, telemetry-gated prefetch, HWM partial-zeroing & formal verification tests for v6.2 (GNO-GATE)."""
import unittest
from experiments.v62.formal_verify import run_all_verifications
from experiments.v62.runtime import GnoV62NativeKernel, eval_gate_python_oracle
from experiments.v62.shell import GnoShellV62


class TestGnoV62Gate(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV62NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v62_bit_exact_and_hwm_partial_zeroing(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_gate_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            for mode in ("posix_pipe_criu", "v62_gt_b4", "v62_gt_b8", "v62_gt_adapt"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"prefetch_mode": 0, "prefetch_dist": 8, "pf_gate_pages": 64, "adaptive_b8_mode": 0},
                        {"prefetch_mode": 1, "prefetch_dist": 4, "pf_gate_pages": 64, "adaptive_b8_mode": 1},
                        {"prefetch_mode": 2, "prefetch_dist": 8, "pf_gate_pages": 64, "adaptive_b8_mode": 2},
                    ]
                    if mode != "posix_pipe_criu"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_gt_bench(
                        mode=mode, workers=workers, n_ops=1_920, regime=regime, seed=3101, config=cfg
                    )
                    tag = f"{mode} r={regime} cfg={cfg}"
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                    self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                    if mode != "posix_pipe_criu":
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["ckpt_alloc_calls"], 0)
                        self.assertEqual(r["arena_slab_bytes"], 524_288)
                        self.assertLessEqual(r["slab_hwm_max_bytes"], 524_288)

    def test_v62_telemetry_gate_bypasses_hot_and_enables_sparse(self) -> None:
        cfg = {"prefetch_mode": 2, "prefetch_dist": 8, "pf_gate_pages": 64, "adaptive_b8_mode": 0}
        r_hot = self.k.run_gt_bench(mode="v62_gt_b4", workers=2, n_ops=46_080, regime=2, seed=3101, config=cfg)
        r_sparse = self.k.run_gt_bench(mode="v62_gt_b4", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg)
        self.assertEqual(r_hot["pf_gate_enabled_asids"], 0)
        self.assertEqual(r_hot["pf_gate_bypassed_asids"], 15)
        self.assertEqual(r_sparse["pf_gate_enabled_asids"], 15)
        self.assertEqual(r_sparse["pf_gate_bypassed_asids"], 0)

    def test_v62_formal_invariants_pass(self) -> None:
        rep = run_all_verifications()
        self.assertEqual(rep["mix64_bijection_and_simd8"]["exhaustive_16bit_states"], 65536)
        self.assertEqual(rep["capability_noninterference"]["exhaustive_states"], 864)
        self.assertTrue(rep["union_slab_hwm_safety"]["mutation_bug_caught"])
        self.assertGreaterEqual(rep["union_slab_hwm_safety"]["exhaustive_sequences"], 2800)
        self.assertGreaterEqual(rep["promotion_bisimulation_and_live_v62"]["live_c_kernel_checks"], 18)

    def test_v62_shell_commands(self) -> None:
        sh = GnoShellV62(self.k, boot_banner=False)
        out1 = sh.execute("gtstat", echo_prompt=False)
        out2 = sh.execute("gt_bench 1920 1 3101", echo_prompt=False)
        self.assertIn("GNO-GATE", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
