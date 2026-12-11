"""Fast Unit & ASan/UBSan tests for GPU-Native OS v9.2 (`GNO-V92-SIMD-WARP-BALLOT-SWISSTABLE-OS`)."""
import random
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v90.runtime import ROUTER_AUTO, ROUTER_STATIC_COPY32, ROUTER_STATIC_DIRECT
from experiments.v92.runtime import (
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
    V92_ENGINE_SCALAR_BASELINE,
    V92_ENGINE_SIMD_PREFETCH,
    run_v92_asan_ubsan_check,
    run_v92_simd_bench,
    test_v92_match_primitives,
)


def _gen_tombstone_churn_unit(n_waves: int = 4, wave_keys: int = 600, seed: int = 9201):
    rng = random.Random(seed)
    insts = []
    next_k = 1
    live = []
    for _ in range(n_waves):
        for _ in range(wave_keys):
            k = next_k
            next_k += 1
            insts.append((0, 0, 0, 0, k, rng.randint(1, 100000), 0))
            live.append(k)
        rng.shuffle(live)
        n_del = int(len(live) * 0.85)
        for k in live[:n_del]:
            insts.append((4, 0, 0, 0, k, 0, 0))
        live = live[n_del:]
        for k in live[:50]:
            insts.append((2, 0, 0, 0, k, 7, 0))
    return insts


class TestV92SimdSwissTableOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_16lane_bitmask_primitives_swar_vs_sse2(self):
        rng = random.Random(9200)
        # Edge patterns including adjacent 0x00/0x01 bytes that break naive SWAR haszero
        edge_groups = [
            bytes([0x00, 0x01, 0x00, 0x01, 0x80, 0x81, 0xFF, 0x7F] * 2),
            bytes([0x00] * 16),
            bytes([0x01] * 16),
            bytes([0x80 | i for i in range(16)]),
            bytes([0x80, 0x00, 0x01, 0x80, 0x81, 0x80, 0xFF, 0x00, 0x01, 0x01, 0x80, 0xFE, 0x00, 0x80, 0x01, 0x80]),
        ]
        for _ in range(64):
            edge_groups.append(bytes([rng.choice([0x00, 0x01, 0x80, 0x81, 0x82, 0xFE, 0xFF, rng.randint(0x80, 0xFF)]) for _ in range(16)]))

        for grp in edge_groups:
            exp_empty = sum((1 << i) for i, b in enumerate(grp) if b == 0x00)
            exp_eod = sum((1 << i) for i, b in enumerate(grp) if (b & 0x80) == 0)
            for tag in (0x80, 0x81, 0x82, 0xFE, 0xFF):
                exp_tag = sum((1 << i) for i, b in enumerate(grp) if b == tag)
                got = test_v92_match_primitives(grp, tag)
                self.assertEqual(got["swar_tag"], exp_tag)
                self.assertEqual(got["native_tag"], exp_tag)
                self.assertEqual(got["swar_empty"], exp_empty)
                self.assertEqual(got["native_empty"], exp_empty)
                self.assertEqual(got["swar_eod"], exp_eod)
                self.assertEqual(got["native_eod"], exp_eod)

    def test_tombstone_churn_rehash_shrink_bit_exact(self):
        insts = _gen_tombstone_churn_unit(n_waves=4, wave_keys=600, seed=9201)
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim=16)
        digests = []
        for eng, sm, pf, rmode in (
            (V92_ENGINE_SCALAR_BASELINE, SIMD_MODE_SCALAR, 0, ROUTER_STATIC_COPY32),
            (V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SWAR64, 4, ROUTER_STATIC_COPY32),
            (V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 8, ROUTER_STATIC_COPY32),
            (V92_ENGINE_SIMD_PREFETCH, SIMD_MODE_SSE2_128, 4, ROUTER_STATIC_DIRECT),
        ):
            r = run_v92_simd_bench(
                insts, reg_dim=16, n_shards=4,
                init_total_cap=1024, max_total_cap=16384,
                rehash_occ_pct=75, shrink_load_pct=12,
                engine_mode=eng, simd_mode=sm, prefetch_dist=pf,
                router_mode=rmode, expected_reuse=1,
                n_compile_trials=1, n_exec_trials=1,
            )
            self._assert_oracle(r, oracle)
            self.assertEqual(r["dropped_inserts"], 0)
            self.assertGreater(r["grow_count"] + r["scrub_count"] + r["shrink_count"], 0)
            digests.append(r["vm_digest"])
        self.assertEqual(len(set(digests)), 1)

    def test_tx_abort_crash_recovery_bit_exact_all_backends(self):
        for seed in (9210, 9211, 9212):
            prog, rdim = generate_v76_tx_holdout(seed=seed)
            oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
            for sm in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                for pf in (0, 8):
                    r = run_v92_simd_bench(
                        prog, reg_dim=rdim, n_shards=4,
                        init_total_cap=1024, max_total_cap=16384,
                        rehash_occ_pct=80, shrink_load_pct=12,
                        engine_mode=V92_ENGINE_SIMD_PREFETCH,
                        simd_mode=sm, prefetch_dist=pf,
                        router_mode=ROUTER_AUTO, expected_reuse=1,
                        n_compile_trials=1, n_exec_trials=1,
                    )
                    self._assert_oracle(r, oracle)

    def test_v92_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=9299)
        chk = run_v92_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
