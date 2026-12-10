"""Fast Unit & ASan/UBSan tests for GPU-Native OS v8.9 (`GNO-V89-ZERO-COPY-HASH-CACHED-PARTITION-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v86.runtime import COAL_CHECKPOINT_GATE, COAL_OFF
from experiments.v87.experiment import gen_adversarial_skewed_shard0_stream
from experiments.v87.runtime import REMAP_LPT64
from experiments.v89.runtime import (
    MODE_DIRECT_SERIAL,
    MODE_REF8_EXACT_PAR,
    MODE_REF8_STRIDE_PAR,
    MODE_V88_COPY40_PAR,
    run_v89_asan_ubsan_check,
    run_v89_zerocopy,
)


class TestV89ZeroCopyHashCachedOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_ref8_4x_scatter_reduction_and_exactness(self):
        skew = gen_adversarial_skewed_shard0_stream(n_ops=4096, n_unique=1024, skew_frac=0.90, n_shards=4, seed=891)
        oracle = eval_v76_flat_vm_oracle(skew, reg_dim=16)

        r40 = run_v89_zerocopy(
            skew, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=16384,
            coal_mode=COAL_OFF, remap_mode=REMAP_LPT64, exec_mode=MODE_V88_COPY40_PAR,
            n_compile_trials=1, n_exec_trials=1,
        )
        r8 = run_v89_zerocopy(
            skew, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=16384,
            coal_mode=COAL_OFF, remap_mode=REMAP_LPT64, exec_mode=MODE_REF8_STRIDE_PAR,
            n_compile_trials=1, n_exec_trials=1,
        )
        rds = run_v89_zerocopy(
            skew, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=16384,
            coal_mode=COAL_OFF, remap_mode=REMAP_LPT64, exec_mode=MODE_DIRECT_SERIAL,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r40, oracle)
        self._assert_oracle(r8, oracle)
        self._assert_oracle(rds, oracle)
        self.assertAlmostEqual(r40["plan_scatter_kib"] / r8["plan_scatter_kib"], 4.0, places=2)
        self.assertEqual(rds["plan_scatter_kib"], 0.0)

    def test_tx_holdout_all_modes_exact(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=892)
        oracle = eval_v76_flat_vm_oracle(tx_prog, reg_dim=tx_r)
        for em in (MODE_V88_COPY40_PAR, MODE_REF8_STRIDE_PAR, MODE_REF8_EXACT_PAR, MODE_DIRECT_SERIAL):
            r = run_v89_zerocopy(
                tx_prog, reg_dim=tx_r, n_shards=4, init_total_cap=1024, max_total_cap=16384,
                coal_mode=COAL_CHECKPOINT_GATE, remap_mode=REMAP_LPT64, exec_mode=em,
                n_compile_trials=1, n_exec_trials=1,
            )
            self._assert_oracle(r, oracle)

    def test_v89_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=893)
        chk = run_v89_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, remap_mode=REMAP_LPT64)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
