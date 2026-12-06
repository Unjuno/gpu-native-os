"""Unit, bit-exactness, union-slab footprint, prefetch, AVX-512DQ exec read-XOR & formal verification tests for v6.1 (GNO-PREFETCH)."""
import unittest
from experiments.v61.formal_verify import run_all_verifications
from experiments.v61.runtime import GnoV61NativeKernel, eval_pf_python_oracle
from experiments.v61.shell import GnoShellV61


class TestGnoV61Prefetch(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV61NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v61_bit_exact_across_modes_prefetch_and_adaptive_b8(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_pf_python_oracle(n_ops=9_600, regime=regime, seed=3101)
            for mode in ("posix_pipe_criu", "v61_pf_b4", "v61_pf_b8", "v61_pf_adapt"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"filter_gran": 2, "load_factor_pct": 70, "probe_step_mode": 0, "prefetch_dist": 0, "adaptive_b8_mode": 0},
                        {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "prefetch_dist": 4, "adaptive_b8_mode": 2},
                        {"filter_gran": 1, "load_factor_pct": 80, "probe_step_mode": 1, "prefetch_dist": 8, "adaptive_b8_mode": 1},
                    ]
                    if mode != "posix_pipe_criu"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_pf_bench(
                        mode=mode, workers=workers, n_ops=9_600, regime=regime, seed=3101, config=cfg
                    )
                    tag = f"{mode} r={regime} cfg={cfg}"
                    self.assertEqual(r["read_xor_64"], oracle["read_xor_64"], f"{tag} read_xor")
                    self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"], f"{tag} ipc_xor")
                    self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"], f"{tag} rec_xor")
                    self.assertEqual(r["fault_cnt"], oracle["fault_cnt"], f"{tag} fault_cnt")
                    self.assertEqual(r["cap_fault_cnt"], oracle["cap_fault_cnt"], f"{tag} cap_fault_cnt")
                    self.assertEqual(r["committed_writes"], oracle["committed_writes"])
                    self.assertEqual(r["aborted_writes"], oracle["aborted_writes"])
                    if mode != "posix_pipe_criu":
                        self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                        self.assertEqual(r["ckpt_alloc_calls"], 0)
                        self.assertEqual(r["exec_rehashes"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["arena_slab_bytes"], 524_288)
                        self.assertGreater(r["exec_read_vec_batches"], 0)

    def test_v61_adaptive_b8_selects_b8_on_high_lf_skew_only(self) -> None:
        cfg = {"filter_gran": 2, "load_factor_pct": 80, "probe_step_mode": 2, "prefetch_dist": 4, "adaptive_b8_mode": 2}
        r_sparse = self.k.run_pf_bench(mode="v61_pf_adapt", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg)
        r_hot = self.k.run_pf_bench(mode="v61_pf_adapt", workers=2, n_ops=46_080, regime=2, seed=3101, config=cfg)
        r_skew = self.k.run_pf_bench(mode="v61_pf_adapt", workers=2, n_ops=46_080, regime=0, seed=3101, config=cfg)
        self.assertEqual(r_sparse["adaptive_b8_selected"], 0)
        self.assertEqual(r_hot["adaptive_b8_selected"], 0)
        self.assertGreater(r_skew["adaptive_b8_selected"], 0)

    def test_v61_formal_invariants_pass(self) -> None:
        rep = run_all_verifications()
        self.assertEqual(rep["mix64_bijection_and_simd8"]["exhaustive_16bit_states"], 65536)
        self.assertEqual(rep["capability_noninterference"]["exhaustive_states"], 864)
        self.assertGreaterEqual(rep["promotion_bisimulation_and_live_kernel"]["live_c_kernel_checks"], 48)

    def test_v61_shell_commands(self) -> None:
        sh = GnoShellV61(self.k, boot_banner=False)
        out1 = sh.execute("pfstat", echo_prompt=False)
        out2 = sh.execute("pf_bench 9600 1 3101", echo_prompt=False)
        self.assertIn("GNO-PREFETCH", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-4Phase=True", out2)
        self.assertIn("SlabKiB=512", out2)


if __name__ == "__main__":
    unittest.main()
