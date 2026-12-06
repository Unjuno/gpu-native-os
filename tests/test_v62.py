"""Unit, bit-exactness, filter/reverse-recovery/vector-tensor/threaded-dispatch tests for v6.2 (`GNO-UNI-OPT`)."""
import unittest

from experiments.v62.experiment import BASE_CFG, PHI_DIM, encode_phi_compact
from experiments.v62.runtime import GnoV62NativeKernel, eval_uni_python_oracle


class TestGnoV62UniOpt(unittest.TestCase):
    def setUp(self) -> None:
        self.k = GnoV62NativeKernel()

    def tearDown(self) -> None:
        self.k.close()

    def test_v62_bit_exact_across_all_optimization_combinations(self) -> None:
        cfgs = [
            dict(BASE_CFG, use_key_filter=1, use_rev_rec=0, use_vec_tensor=0, use_threaded=0),
            dict(BASE_CFG, use_key_filter=1, use_rev_rec=1, use_vec_tensor=1, use_threaded=1),
            dict(BASE_CFG, num_buckets=512, probe_quad=1, use_key_filter=1, use_rev_rec=1, use_vec_tensor=1, use_threaded=1),
        ]
        for wl in ("tx_kv", "ipc_pipe", "fb_render", "tensor_svc", "mixed_os"):
            oracle = eval_uni_python_oracle(workload=wl, n_ops=1024, seed=4201, num_epochs=4)
            for cfg in cfgs:
                r = self.k.run_opt_bench(
                    mode="v62_opt", workload=wl, n_ops=1024, seed=4201,
                    config=dict(cfg, num_epochs=4),
                )
                self.assertEqual(r["kv_xor_64"], oracle["kv_xor_64"])
                self.assertEqual(r["ipc_xor_64"], oracle["ipc_xor_64"])
                self.assertEqual(r["fb_xor_64"], oracle["fb_xor_64"])
                self.assertEqual(r["tensor_xor_64"], oracle["tensor_xor_64"])
                self.assertEqual(r["recovered_xor_64"], oracle["recovered_xor_64"])
                self.assertEqual(r["cap_faults"], oracle["cap_faults"])
                self.assertEqual(r["ipc_payload_copied_bytes"], 0)
                self.assertEqual(r["hot_alloc_calls"], 0)

    def test_v62_key_filter_and_reverse_recovery_counters(self) -> None:
        full_cfg = dict(BASE_CFG, use_key_filter=1, use_rev_rec=1, use_vec_tensor=1, use_threaded=1)
        r_ipc = self.k.run_opt_bench(mode="v62_opt", workload="ipc_pipe", n_ops=4096, seed=4201, config=full_cfg)
        r_kv = self.k.run_opt_bench(mode="v62_opt", workload="tx_kv", n_ops=8192, seed=4201, config=full_cfg)
        self.assertGreater(r_ipc["filter_probes_skipped"], 0)
        self.assertGreater(r_kv["rev_rec_dups_skipped"], 0)
        self.assertEqual(PHI_DIM, 7)
        self.assertEqual(len(encode_phi_compact(BASE_CFG)), 7)


if __name__ == "__main__":
    unittest.main()
