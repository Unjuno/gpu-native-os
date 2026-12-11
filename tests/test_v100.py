"""Unit tests for GPU-Native OS v10.0 (`GNO-V100-PERSISTENT-WAL-CHECKPOINT-OS`)."""
from __future__ import annotations

import unittest

from experiments.v60.oracle_v60 import OP_ADD, OP_DEL, OP_PUT, OP_TX_ABORT, OP_TX_BEGIN, OP_TX_COMMIT
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v92.runtime import SIMD_MODE_SCALAR, SIMD_MODE_SSE2_128, SIMD_MODE_SWAR64
from experiments.v100.experiment import _v76_oracle_matches, _wal_oracle_matches, gen_wal_workload
from experiments.v100.runtime import (
    V100_FAULT_BITFLIP_HEADER,
    V100_FAULT_BITFLIP_PAYLOAD,
    V100_FAULT_NONE,
    V100_FAULT_TORN_WRITE,
    V100_FAULT_UNCOMMITTED_TAIL,
    V100_MODE_UNLOGGED,
    V100_MODE_WAL_GC_K16,
    V100_MODE_WAL_GC_K64_CKPT,
    V100_MODE_WAL_SYNC_K1,
    crc64_ecma_py,
    eval_v100_wal_durability_oracle,
    run_v100_asan_ubsan_check,
    run_v100_wal_bench,
    test_v100_wal_primitives,
)


class TestGnoV100WalCheckpointOS(unittest.TestCase):
    def test_crc64_ecma_and_wal_primitives(self) -> None:
        self.assertEqual(crc64_ecma_py(b"123456789"), 0x995DC9BBDF1939FA)
        prim = test_v100_wal_primitives()
        self.assertTrue(prim["pass"], f"WAL primitives failed with rc={prim['rc']}")

    def test_group_commit_speedup_over_k1(self) -> None:
        ops, icap, mcap = gen_wal_workload("oltp_tx_group_commit_64k", seed=10010)
        res_k1 = run_v100_wal_bench(
            ops, init_total_cap=icap, max_total_cap=mcap,
            wal_mode=V100_MODE_WAL_SYNC_K1, group_commit_k=1,
            ckpt_interval_tx=0, commit_fence_cycles=256,
            simd_mode=SIMD_MODE_SSE2_128, simulate_crash=True, n_exec_trials=3,
        )
        res_k16 = run_v100_wal_bench(
            ops, init_total_cap=icap, max_total_cap=mcap,
            wal_mode=V100_MODE_WAL_GC_K16, group_commit_k=16,
            ckpt_interval_tx=0, commit_fence_cycles=256,
            simd_mode=SIMD_MODE_SSE2_128, simulate_crash=True, n_exec_trials=3,
        )
        ora_v76 = eval_v76_flat_vm_oracle(ops, reg_dim=16)
        self.assertTrue(_v76_oracle_matches(res_k1, ora_v76))
        self.assertTrue(_v76_oracle_matches(res_k16, ora_v76))
        self.assertEqual(res_k1["rec_vm_digest"], ora_v76["vm_digest"])
        self.assertEqual(res_k16["rec_vm_digest"], ora_v76["vm_digest"])
        self.assertLess(res_k16["fence_count"], res_k1["fence_count"] // 10)
        self.assertGreater(res_k1["exec_p50_us"], res_k16["exec_p50_us"])

    def test_checkpoint_truncation_recovery_speedup(self) -> None:
        ops, icap, mcap = gen_wal_workload("hot_key_updates_with_periodic_ckpt", seed=10012)
        res_full = run_v100_wal_bench(
            ops, init_total_cap=icap, max_total_cap=mcap,
            wal_mode=V100_MODE_WAL_GC_K16, group_commit_k=16,
            ckpt_interval_tx=0, commit_fence_cycles=0,
            simd_mode=SIMD_MODE_SSE2_128, simulate_crash=True, n_exec_trials=3,
        )
        res_ckpt = run_v100_wal_bench(
            ops, init_total_cap=icap, max_total_cap=mcap,
            wal_mode=V100_MODE_WAL_GC_K64_CKPT, group_commit_k=64,
            ckpt_interval_tx=100, commit_fence_cycles=0,
            simd_mode=SIMD_MODE_SSE2_128, simulate_crash=True, n_exec_trials=3,
        )
        ora = eval_v100_wal_durability_oracle(
            ops, reg_dim=16, wal_mode=V100_MODE_WAL_GC_K64_CKPT,
            group_commit_k=64, ckpt_interval_tx=100, simulate_crash=True,
        )
        self.assertTrue(_wal_oracle_matches(res_ckpt, ora, check_recovery=True))
        self.assertEqual(res_full["rec_vm_digest"], res_ckpt["rec_vm_digest"])
        self.assertGreater(res_ckpt["checkpoints_taken"], 0)
        self.assertGreater(res_ckpt["truncations"], 0)
        self.assertLess(res_ckpt["peak_wal_bytes"], res_full["peak_wal_bytes"] // 3)
        self.assertLess(res_ckpt["records_replayed"], res_full["records_replayed"] // 5)
        self.assertLess(res_ckpt["recovery_p50_us"], res_full["recovery_p50_us"])

    def test_tx_abort_and_uncommitted_tail_durability(self) -> None:
        ops = []
        for tx in range(20):
            ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
            for j in range(6):
                ops.append((OP_PUT if j % 2 == 0 else OP_ADD, 0, 0, 0, 100 + tx * 2 + j, tx * 100 + j + 1, 0))
            if tx % 3 == 2:
                ops.append((OP_TX_ABORT, 0, 0, 0, 0, 0, 0))
            else:
                ops.append((OP_TX_COMMIT, 0, 0, 0, 0, 0, 0))
        # Open uncommitted TX at crash — must NOT survive crash recovery
        ops.append((OP_TX_BEGIN, 0, 0, 0, 0, 0, 0))
        ops.append((OP_PUT, 0, 0, 0, 999999, 123456789, 0))
        ops.append((OP_DEL, 0, 0, 0, 100, 0, 0))

        for gck, cint in [(1, 0), (4, 0), (4, 5)]:
            wmode = V100_MODE_WAL_GC_K64_CKPT if cint > 0 else (V100_MODE_WAL_SYNC_K1 if gck == 1 else V100_MODE_WAL_GC_K16)
            res = run_v100_wal_bench(
                ops, init_total_cap=4096, max_total_cap=8192,
                wal_mode=wmode, group_commit_k=gck, ckpt_interval_tx=cint,
                simulate_crash=True, fault_mode=V100_FAULT_NONE, n_exec_trials=1,
            )
            ora = eval_v100_wal_durability_oracle(
                ops, reg_dim=16, wal_mode=wmode, group_commit_k=gck,
                ckpt_interval_tx=cint, simulate_crash=True, fault_mode=V100_FAULT_NONE,
            )
            self.assertTrue(_wal_oracle_matches(res, ora, check_recovery=True))
            # Live state had uncommitted TX applied; recovered state must differ from uncommitted live state
            self.assertNotEqual(res["live_kv_hash"], res["rec_kv_hash"])

    def test_fault_injection_torn_write_and_bitflips(self) -> None:
        ops, icap, mcap = gen_wal_workload("corrupted_torn_wal_fault_injection_negctrl", seed=10099)
        for fmode in (
            V100_FAULT_TORN_WRITE,
            V100_FAULT_BITFLIP_HEADER,
            V100_FAULT_BITFLIP_PAYLOAD,
            V100_FAULT_UNCOMMITTED_TAIL,
        ):
            for fframe, foff, fmask in [(0, 13, 0x01), (2, 47, 0x80), (5, 91, 0x55)]:
                res = run_v100_wal_bench(
                    ops, init_total_cap=icap, max_total_cap=mcap,
                    wal_mode=V100_MODE_WAL_GC_K16, group_commit_k=4,
                    ckpt_interval_tx=0, simulate_crash=True,
                    fault_mode=fmode, fault_frame_idx=fframe,
                    fault_byte_offset=foff, fault_bit_mask=fmask, n_exec_trials=1,
                )
                ora = eval_v100_wal_durability_oracle(
                    ops, reg_dim=16, wal_mode=V100_MODE_WAL_GC_K16, group_commit_k=4,
                    ckpt_interval_tx=0, simulate_crash=True,
                    fault_mode=fmode, fault_frame_idx=fframe,
                    fault_byte_offset=foff, fault_bit_mask=fmask,
                )
                self.assertEqual(res["fault_injected"], 1)
                self.assertEqual(res["corruption_detected"], 1)
                self.assertTrue(_wal_oracle_matches(res, ora, check_recovery=True))

    def test_zero_malloc_during_exec_and_recovery(self) -> None:
        ops, icap, mcap = gen_wal_workload("mixed_tx_commit_abort_durability", seed=10013)
        for wmode, gck, cint in [
            (V100_MODE_UNLOGGED, 1, 0),
            (V100_MODE_WAL_SYNC_K1, 1, 0),
            (V100_MODE_WAL_GC_K16, 16, 0),
            (V100_MODE_WAL_GC_K64_CKPT, 64, 200),
        ]:
            for smode in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                res = run_v100_wal_bench(
                    ops, init_total_cap=icap, max_total_cap=mcap,
                    wal_mode=wmode, group_commit_k=gck, ckpt_interval_tx=cint,
                    simd_mode=smode, simulate_crash=(wmode != V100_MODE_UNLOGGED),
                    n_exec_trials=2,
                )
                self.assertEqual(res["heap_allocs_during_exec"], 0)
                self.assertEqual(res["wal_overflows"], 0)

    def test_asan_ubsan_clean(self) -> None:
        ops, _, _ = gen_wal_workload("corrupted_torn_wal_fault_injection_negctrl", seed=10077)
        asan = run_v100_asan_ubsan_check(ops, reg_dim=16, n_shards=4)
        self.assertTrue(asan["pass"], f"ASan/UBSan failed: {asan}")


if __name__ == "__main__":
    unittest.main()
