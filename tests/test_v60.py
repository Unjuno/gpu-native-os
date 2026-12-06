"""Unit, bit-exactness, decoupled SIMD8/16 arena, zero-alloc ckpt slab & compact bandit tests for v6.0 (GNO-KV16)."""
import unittest
from experiments.v60.experiment import (
    BASE_CFG,
    PHI_COMPACT_DIM,
    PHI_ONEHOT_DIM,
    encode_phi_compact,
    encode_phi_onehot,
)
from experiments.v60.runtime import GnoV60NativeKernel, eval_kv16_python_oracle
from experiments.v60.shell import GnoShellV60


class TestGnoV60Kv16(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV60NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v60_bit_exact_across_modes_ways_probe_modes_and_load_factors(self) -> None:
        for regime in (0, 1, 2):
            oracle = eval_kv16_python_oracle(n_ops=9_600, regime=regime, seed=3001)
            for mode in ("posix_pipe_criu", "v60_kv16_simd"):
                workers = 1 if mode == "posix_pipe_criu" else 2
                cfgs = (
                    [
                        {"bucket_ways": 8, "filter_gran": 0, "load_factor_pct": 65, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"bucket_ways": 8, "filter_gran": 1, "load_factor_pct": 75, "probe_step_mode": 1, "promote_thresh": 8, "skew_mult": 8, "pre_promote_rec": 1},
                        {"bucket_ways": 16, "filter_gran": 2, "load_factor_pct": 75, "probe_step_mode": 0, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"bucket_ways": 16, "filter_gran": 2, "load_factor_pct": 85, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1},
                        {"bucket_ways": 16, "filter_gran": 2, "load_factor_pct": 85, "probe_step_mode": 2, "promote_thresh": 32, "skew_mult": 16, "pre_promote_rec": 0, "hash_fn": 1},
                    ]
                    if mode == "v60_kv16_simd"
                    else [{"promote_thresh": 16, "skew_mult": 12}]
                )
                for cfg in cfgs:
                    r = self.k.run_kv16_bench(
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
                        self.assertEqual(r["ckpt_alloc_calls"], 0)
                        self.assertEqual(r["recovery_alloc_calls"], 0)
                        self.assertEqual(r["exec_rehashes"], 0)
                        self.assertEqual(r["recovery_rehashes"], 0)
                        self.assertEqual(r["slot_direct_undos"], oracle["aborted_writes"])

    def test_v60_16way_slashes_bucket_overflows_and_separates_regimes(self) -> None:
        cfg8 = {"bucket_ways": 8, "filter_gran": 2, "load_factor_pct": 75, "probe_step_mode": 2, "promote_thresh": 16, "skew_mult": 12, "pre_promote_rec": 1}
        cfg16 = dict(cfg8, bucket_ways=16)
        r8_sparse = self.k.run_kv16_bench(mode="v60_kv16_simd", workers=2, n_ops=92_160, regime=1, seed=3001, config=cfg8)
        r16_sparse = self.k.run_kv16_bench(mode="v60_kv16_simd", workers=2, n_ops=92_160, regime=1, seed=3001, config=cfg16)
        r16_skew = self.k.run_kv16_bench(mode="v60_kv16_simd", workers=2, n_ops=92_160, regime=0, seed=3001, config=cfg16)
        r16_hot = self.k.run_kv16_bench(mode="v60_kv16_simd", workers=2, n_ops=92_160, regime=2, seed=3001, config=cfg16)
        self.assertLess(r16_sparse["bucket_overflows"], r8_sparse["bucket_overflows"])
        self.assertEqual(r16_sparse["adaptive_quad_selected"], 0)
        self.assertGreater(r16_skew["adaptive_quad_selected"], 0)
        self.assertGreater(r16_hot["adaptive_quad_selected"], 0)
        self.assertEqual(r16_sparse["ckpt_alloc_calls"], 0)
        self.assertGreater(r16_hot["sparse_resets"], 0)

    def test_v60_compact_encoding_dimension_and_shell(self) -> None:
        self.assertLessEqual(PHI_COMPACT_DIM, 12)
        self.assertLess(PHI_COMPACT_DIM * 2, PHI_ONEHOT_DIM)
        self.assertEqual(len(encode_phi_compact(BASE_CFG)), PHI_COMPACT_DIM)
        self.assertEqual(len(encode_phi_onehot(BASE_CFG)), PHI_ONEHOT_DIM)
        sh = GnoShellV60(self.k, boot_banner=False)
        out1 = sh.execute("kv16stat", echo_prompt=False)
        out2 = sh.execute("kv16_bench 9600 1 3001", echo_prompt=False)
        self.assertIn("GNO-KV16", out1)
        self.assertIn("Bit-exact=True", out2)
        self.assertIn("Zero-Copy=True", out2)
        self.assertIn("Zero-Alloc-AllPhase=True", out2)


if __name__ == "__main__":
    unittest.main()
