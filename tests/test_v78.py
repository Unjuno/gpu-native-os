"""Regression & bit-exact differential equivalence tests for GPU-Native OS v7.8 (`GNO-OS-ALGEBRAIC-DCE-78`)."""
from __future__ import annotations

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v78.runtime import (
    MODE_ALGEBRAIC_JIT,
    MODE_SCALAR_FLAT,
    GnoV78AlgebraicOsSession,
    pack_flat_insts,
)


def test_v78_algebraic_os_compression_bit_exact() -> None:
    insts, reg_dim, est_u = generate_v77_multi_loop_stream(
        n_os_per_phase=2048,
        sched_dim=16,
        loop_specs=((16, 64), (24, 64), (32, 64)),
        glue_lens=(7, 9, 11, 5),
        n_phases=2,
        seed=7801,
    )
    packed = pack_flat_insts(insts)
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)

    for n_shards in (1, 2):
        with GnoV78AlgebraicOsSession(n_shards=n_shards, est_unique_keys=est_u, max_insts=len(insts)) as sess:
            r_sc = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SCALAR_FLAT)
            r_cold = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_ALGEBRAIC_JIT)
            r_warm = sess.execute_compiled(packed, len(insts), reg_dim)
            for res in (r_sc, r_cold, r_warm):
                assert res["kv_hash"] == oracle["kv_hash"]
                assert res["reg_hash"] == oracle["reg_hash"]
                assert res["vm_digest"] == oracle["vm_digest"]
                assert res["ipc_xor"] == oracle["ipc_xor"]
                assert res["tx_commits"] == oracle["tx_commits"]
                assert res["tx_aborts"] == oracle["tx_aborts"]
            assert r_cold["total_os_compiled"] < r_cold["total_os_raw"] // 2


def test_v78_adversarial_tx_cas_holdout_bit_exact() -> None:
    for idx in range(6):
        insts, reg_dim = generate_v76_tx_holdout(seed=78900 + idx)
        packed = pack_flat_insts(insts)
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
        with GnoV78AlgebraicOsSession(2, 256, len(insts)) as sess:
            r = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_ALGEBRAIC_JIT)
            assert r["vm_digest"] == oracle["vm_digest"]
            assert r["kv_hash"] == oracle["kv_hash"]
            assert r["ipc_xor"] == oracle["ipc_xor"]
            assert r["tx_commits"] == oracle["tx_commits"]
            assert r["tx_aborts"] == oracle["tx_aborts"]
