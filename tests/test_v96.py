"""Fast Unit, Oracle, HoL Preemption, Anti-Starvation, and ASan/UBSan tests for
GPU-Native OS v9.6 (`GNO-V96-PERSISTENT-WORKQUEUE-QOS-OS`).
"""
import unittest

from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v92.runtime import (
    SIMD_MODE_SCALAR,
    SIMD_MODE_SSE2_128,
    SIMD_MODE_SWAR64,
)
from experiments.v96.experiment import (
    gen_adversarial_multitenant_holdout,
    gen_multitenant_workload,
)
from experiments.v96.runtime import (
    V96_SCHED_AGING_QOS_PREEMPT,
    V96_SCHED_FIFO_NONPREEMPT,
    V96_SCHED_STRICT_PRIO_PREEMPT,
    run_v96_asan_ubsan_check,
    run_v96_workqueue_bench,
    test_v96_ring_primitives,
)


class TestV96PersistentWorkqueueQoSOS(unittest.TestCase):
    def _assert_oracle(self, res, oracle):
        self.assertEqual(res["kv_hash"], oracle["kv_hash"])
        self.assertEqual(res["reg_hash"], oracle["reg_hash"])
        self.assertEqual(res["vm_digest"], oracle["vm_digest"])
        self.assertEqual(res["ipc_xor"], oracle["ipc_xor"])
        self.assertEqual(res["tx_commits"], oracle["tx_commits"])
        self.assertEqual(res["tx_aborts"], oracle["tx_aborts"])

    def test_ring_queue_and_tx_safe_quantum_primitives(self):
        self.assertTrue(test_v96_ring_primitives())

    def test_hol_preemption_reduces_interactive_p99_and_matches_oracle(self):
        all_ops, tasks, icap, mcap = gen_multitenant_workload(
            "interactive_tx_under_64k_bulk_scan", seed=9601
        )
        r_fifo = run_v96_workqueue_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V96_SCHED_FIFO_NONPREEMPT, quantum_ops=0, aging_limit=4,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5, return_committed_trace=True,
        )
        r_qos = run_v96_workqueue_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V96_SCHED_AGING_QOS_PREEMPT, quantum_ops=1024, aging_limit=4,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=5, return_committed_trace=True,
        )

        self._assert_oracle(r_fifo, eval_v76_flat_vm_oracle(r_fifo["committed_trace"], reg_dim=16))
        self._assert_oracle(r_qos, eval_v76_flat_vm_oracle(r_qos["committed_trace"], reg_dim=16))
        self.assertEqual(r_fifo["heap_allocs_during_exec"], 0)
        self.assertEqual(r_qos["heap_allocs_during_exec"], 0)
        self.assertEqual(r_fifo["preemptions"], 0)
        self.assertGreater(r_qos["preemptions"], 10)
        # Preemptive micro-quantum QoS must cut HI-PRIO P99 dramatically vs non-preemptive FIFO
        self.assertLess(r_qos["hi_p99_us"], r_fifo["hi_p99_us"] * 0.25)

    def test_anti_starvation_bounds_lo_gap_under_hi_flood(self):
        all_ops, tasks, icap, mcap = gen_multitenant_workload(
            "starvation_hi_flood_negctrl", seed=9602
        )
        r_strict = run_v96_workqueue_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V96_SCHED_STRICT_PRIO_PREEMPT, quantum_ops=512, aging_limit=4,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3, return_committed_trace=True,
        )
        r_aging = run_v96_workqueue_bench(
            all_ops, tasks, reg_dim=16, n_shards=4, init_total_cap=icap, max_total_cap=mcap,
            sched_policy=V96_SCHED_AGING_QOS_PREEMPT, quantum_ops=512, aging_limit=4,
            simd_mode=SIMD_MODE_SSE2_128, n_exec_trials=3, return_committed_trace=True,
        )

        self._assert_oracle(r_strict, eval_v76_flat_vm_oracle(r_strict["committed_trace"], reg_dim=16))
        self._assert_oracle(r_aging, eval_v76_flat_vm_oracle(r_aging["committed_trace"], reg_dim=16))
        self.assertEqual(r_strict["heap_allocs_during_exec"], 0)
        self.assertEqual(r_aging["heap_allocs_during_exec"], 0)
        # STRICT_PRIO starves LO under 90% HI flood; AGING_QOS strictly bounds gap <= aging_limit
        self.assertGreater(r_strict["max_lo_starvation_gap"], 50)
        self.assertLessEqual(r_aging["max_lo_starvation_gap"], 4)
        self.assertGreater(r_aging["aging_forced_lo_grants"], 0)

    def test_adversarial_multitenant_tx_abort_crash_ipc_bit_exact(self):
        for seed in (96101, 96102, 96103):
            all_ops, tasks, rdim = gen_adversarial_multitenant_holdout(seed=seed)
            for pol, qops, alim in (
                (V96_SCHED_FIFO_NONPREEMPT, 0, 4),
                (V96_SCHED_STRICT_PRIO_PREEMPT, 64, 4),
                (V96_SCHED_AGING_QOS_PREEMPT, 64, 2),
            ):
                digests = []
                for sm in (SIMD_MODE_SCALAR, SIMD_MODE_SWAR64, SIMD_MODE_SSE2_128):
                    r = run_v96_workqueue_bench(
                        all_ops, tasks, reg_dim=rdim, n_shards=4,
                        init_total_cap=512, max_total_cap=8192,
                        sched_policy=pol, quantum_ops=qops, aging_limit=alim,
                        simd_mode=sm, n_exec_trials=1, return_committed_trace=True,
                    )
                    oracle = eval_v76_flat_vm_oracle(r["committed_trace"], reg_dim=rdim)
                    self._assert_oracle(r, oracle)
                    self.assertEqual(r["heap_allocs_during_exec"], 0)
                    self.assertEqual(r["total_committed_ops"], len(all_ops))
                    if pol == V96_SCHED_AGING_QOS_PREEMPT:
                        self.assertLessEqual(r["max_lo_starvation_gap"], alim)
                    digests.append(r["vm_digest"])
                # All SIMD backends must produce identical digests for the same scheduling policy
                self.assertEqual(digests[0], digests[1])
                self.assertEqual(digests[0], digests[2])

    def test_v96_asan_ubsan_clean(self):
        all_ops, tasks, rdim = gen_adversarial_multitenant_holdout(seed=96999)
        chk = run_v96_asan_ubsan_check(all_ops, tasks, reg_dim=rdim, n_shards=4)
        self.assertTrue(chk["pass"], msg=f"ASan/UBSan failed: {chk}")


if __name__ == "__main__":
    unittest.main()
