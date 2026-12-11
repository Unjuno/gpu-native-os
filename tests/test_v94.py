"""Fast Unit & ASan/UBSan tests for GPU-Native OS v9.4 (`GNO-V94-SPECULATIVE-TX-CONFLICT-OS`)."""
import random
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v92.runtime import (
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v94.experiment import gen_tx_contention_stream
from experiments.v94.runtime import (
    V94_ENGINE_ADAPTIVE_SPEC,
    V94_ENGINE_SERIAL_BARRIER,
    V94_ENGINE_STATIC_SPEC,
    run_v94_asan_ubsan_check,
    run_v94_spec_tx_bench,
    test_v94_conflict_primitives,
    test_v94_rollback_isolation,
)


class TestV94SpeculativeTxConflictOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_16lane_simd_conflict_overlap_primitives(self):
        rng = random.Random(9400)
        pairs = [
            (bytes([0x00] * 16), bytes([0xFF] * 16)),
            (bytes([0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80] * 2),
             bytes([0x01, 0x00, 0x04, 0x00, 0x10, 0x00, 0x40, 0x80] * 2)),
            (bytes([0xAA] * 16), bytes([0x55] * 16)),
            (bytes([0xFF] * 16), bytes([0x80] * 16)),
        ]
        for _ in range(64):
            a = bytes([rng.randint(0, 255) for _ in range(16)])
            b = bytes([rng.randint(0, 255) for _ in range(16)])
            pairs.append((a, b))

        for a, b in pairs:
            expected = sum((1 << i) for i in range(16) if (a[i] & b[i]) != 0)
            got = test_v94_conflict_primitives(a, b)
            self.assertEqual(got["scalar"], expected)
            self.assertEqual(got["swar64"], expected)
            self.assertEqual(got["native"], expected)

    def test_isolated_per_tx_undo_rollback_zero_leak(self):
        insts = gen_tx_contention_stream(n_tx=16, ops_per_tx=64, overlap_prob=0.5, seed=9402)
        self.assertTrue(test_v94_rollback_isolation(insts, reg_dim=16, n_shards=4))

    def test_disjoint_vs_high_contention_and_adaptive_throttle(self):
        # 1. Disjoint stream: 0% recomputation rate, full speculative commitment
        disjoint = gen_tx_contention_stream(n_tx=32, ops_per_tx=64, overlap_prob=0.0, seed=9403)
        o_dis = eval_v76_flat_vm_oracle(disjoint, reg_dim=16)
        r_dis = run_v94_spec_tx_bench(
            disjoint, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=32768,
            engine_mode=V94_ENGINE_ADAPTIVE_SPEC, spec_batch_size=8, conflict_abort_thresh=35,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=1,
        )
        self._assert_oracle(r_dis, o_dis)
        self.assertEqual(r_dis["recomputation_rate"], 0.0)
        self.assertEqual(r_dis["conflict_abort_count"], 0)
        self.assertGreater(r_dis["spec_batches_committed"], 0)

        # 2. High-contention hot-16 negative control: static has high recomputation, adaptive throttles
        hot16 = gen_tx_contention_stream(n_tx=48, ops_per_tx=64, overlap_prob=0.95, hot_pool_size=16, seed=9404)
        o_hot = eval_v76_flat_vm_oracle(hot16, reg_dim=16)
        r_stat = run_v94_spec_tx_bench(
            hot16, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=32768,
            engine_mode=V94_ENGINE_STATIC_SPEC, spec_batch_size=8, conflict_abort_thresh=100,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=1,
        )
        r_adap = run_v94_spec_tx_bench(
            hot16, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=32768,
            engine_mode=V94_ENGINE_ADAPTIVE_SPEC, spec_batch_size=8, conflict_abort_thresh=35,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=1,
        )
        self._assert_oracle(r_stat, o_hot)
        self._assert_oracle(r_adap, o_hot)
        self.assertGreater(r_stat["recomputation_rate"], 0.5)
        self.assertGreater(r_adap["adaptive_throttles"], 0)
        self.assertLess(r_adap["recomputation_rate"], r_stat["recomputation_rate"])

    def test_mixed_abort_snapshot_crash_and_holdouts_bit_exact(self):
        mixed = gen_tx_contention_stream(
            n_tx=40, ops_per_tx=48, overlap_prob=0.20, hot_pool_size=16,
            explicit_abort_prob=0.20, n_crash_cycles=4, seed=9405,
        )
        o_mix = eval_v76_flat_vm_oracle(mixed, reg_dim=16)
        for eng, bsz, sm in (
            (V94_ENGINE_SERIAL_BARRIER, 1, SIMD_MODE_SCALAR),
            (V94_ENGINE_STATIC_SPEC, 8, SIMD_MODE_SWAR64),
            (V94_ENGINE_ADAPTIVE_SPEC, 16, SIMD_MODE_SSE2_128),
        ):
            r = run_v94_spec_tx_bench(
                mixed, reg_dim=16, n_shards=4, init_total_cap=2048, max_total_cap=32768,
                engine_mode=eng, spec_batch_size=bsz, conflict_abort_thresh=35,
                simd_mode=sm, n_exec_trials=1,
            )
            self._assert_oracle(r, o_mix)

        for seed in (9410, 9411, 9412):
            prog, rdim = generate_v76_tx_holdout(seed=seed)
            oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
            for sm in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                r = run_v94_spec_tx_bench(
                    prog, reg_dim=rdim, n_shards=4, init_total_cap=1024, max_total_cap=16384,
                    engine_mode=V94_ENGINE_ADAPTIVE_SPEC, spec_batch_size=8,
                    conflict_abort_thresh=35, simd_mode=sm, n_exec_trials=1,
                )
                self._assert_oracle(r, oracle)

    def test_v94_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=9499)
        chk = run_v94_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
