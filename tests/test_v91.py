"""Fast Unit & ASan/UBSan tests for GPU-Native OS v9.1 (`GNO-V91-MIDSTREAM-ADAPTIVE-OS`)."""
import unittest

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v87.experiment import gen_uniform_stream
from experiments.v90.experiment import gen_hidden_hot_burst_negctrl
from experiments.v91.experiment import gen_phase_shift_4regime_stream
from experiments.v91.runtime import (
    V91_MODE_CHUNK_ADAPTIVE,
    run_v91_asan_ubsan_check,
    run_v91_dispatch,
)


class TestV91MidstreamAdaptiveOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_tx_boundary_chunk_splitting_bit_exact(self):
        # Small chunk_ops forces frequent splits across TX_BEGIN/COMMIT/ABORT/SNAPSHOT/CRASH_RECOVER + IPC_PUSH
        for seed in (911, 912, 913):
            prog, rdim = generate_v76_tx_holdout(seed=seed)
            oracle = eval_v76_flat_vm_oracle(prog, reg_dim=rdim)
            for chunk_ops in (64, 128, 256):
                res = run_v91_dispatch(
                    prog, reg_dim=rdim, n_shards=4,
                    init_total_cap=1024, max_total_cap=16384,
                    mode=V91_MODE_CHUNK_ADAPTIVE, expected_reuse=1,
                    chunk_ops=chunk_ops, direct_serial_max_ops=32,
                    n_compile_trials=1, n_exec_trials=1,
                )
                self._assert_oracle(res, oracle)
                self.assertEqual(res["heap_allocs_during_exec"], 0)

    def test_midstream_mode_switching_on_phase_shift_4regime(self):
        prog = gen_phase_shift_4regime_stream(
            cold_ops=8192, hot_ops=8192, n_tx=30, ops_per_tx=128,
            snap_epochs=16, snap_ops_per_epoch=256, seed=914,
        )
        oracle = eval_v76_flat_vm_oracle(prog, reg_dim=16)
        res = run_v91_dispatch(
            prog, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            mode=V91_MODE_CHUNK_ADAPTIVE, expected_reuse=1,
            chunk_ops=4096, direct_serial_max_ops=2048,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(res, oracle)
        self.assertGreater(res["total_chunks"], 3)
        # Must use BOTH DIRECT_SERIAL (TX barrier phase) AND COPY32_PAR (bulk phases)
        self.assertGreater(res["chunks_direct"], 0)
        self.assertGreater(res["chunks_copy32"], 0)
        # Must toggle coalescing ON for hot/dead-snap chunks and OFF for cold chunks
        self.assertGreater(res["chunks_coal_on"], 0)
        self.assertLess(res["chunks_coal_on"], res["total_chunks"])
        self.assertGreater(res["snapshots_elided"], 0)

    def test_detects_v90_hidden_burst_and_enforces_ram_cap(self):
        # 1. Catch v9.0's hidden hot burst mid-stream
        hb = gen_hidden_hot_burst_negctrl(n_ops=32768, seed=915)
        hb_o = eval_v76_flat_vm_oracle(hb, reg_dim=16)
        r_hb = run_v91_dispatch(
            hb, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            mode=V91_MODE_CHUNK_ADAPTIVE, expected_reuse=1,
            chunk_ops=4096, direct_serial_max_ops=2048,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_hb, hb_o)
        self.assertGreater(r_hb["chunks_coal_on"], 0)
        self.assertLess(r_hb["out_kv_ops"], r_hb["orig_kv_ops"])

        # 2. Strict RAM cap compliance: 64 KiB cap on 32k stream (monolithic REF8 would need 256 KiB!)
        uni = gen_uniform_stream(n_ops=32768, n_unique=8192, seed=916)
        uni_o = eval_v76_flat_vm_oracle(uni, reg_dim=16)
        budget = 64 * 1024
        r_ram = run_v91_dispatch(
            uni, reg_dim=16, n_shards=4,
            init_total_cap=4096, max_total_cap=65536,
            mode=V91_MODE_CHUNK_ADAPTIVE, expected_reuse=1,
            chunk_ops=4096, direct_serial_max_ops=1024,
            plan_mem_budget_bytes=budget,
            n_compile_trials=1, n_exec_trials=1,
        )
        self._assert_oracle(r_ram, uni_o)
        self.assertLessEqual(r_ram["plan_peak_scatter_bytes"], budget)
        self.assertGreater(r_ram["chunks_ref8"], 0)
        self.assertTrue(r_ram["ram_cap_triggered"])

    def test_v91_asan_ubsan_clean(self):
        tx_prog, tx_r = generate_v76_tx_holdout(seed=917)
        chk1 = run_v91_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, chunk_ops=128, plan_mem_budget_bytes=0)
        chk2 = run_v91_asan_ubsan_check(tx_prog, reg_dim=tx_r, n_shards=4, chunk_ops=128, plan_mem_budget_bytes=1024)
        self.assertTrue(chk1["pass"], msg=f"ASan/UBSan unbounded failed: {chk1}")
        self.assertTrue(chk2["pass"], msg=f"ASan/UBSan ramcap failed: {chk2}")


if __name__ == "__main__":
    unittest.main()
