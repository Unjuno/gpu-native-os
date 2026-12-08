"""Regression & bit-exact differential equivalence tests for GPU-Native OS v7.6 (`GNO-PROLOGUE-LOOP-EPILOGUE-76`)."""
from __future__ import annotations

from experiments.v76.experiment import generate_v76_realistic_stream, generate_v76_tx_holdout
from experiments.v76.runtime import (
    MODE_INTERIOR_JIT,
    MODE_SCALAR_FLAT,
    GnoV76InteriorJitSession,
    eval_v76_flat_vm_oracle,
    pack_flat_insts,
)


def test_v76_interior_loop_split_and_tx_bit_exact() -> None:
    insts, reg_dim, est_u = generate_v76_realistic_stream(
        n_os_per_phase=2048,
        sched_dim=16,
        prologue_len=7,
        loop_body_len=32,
        loop_repeats=128,
        epilogue_len=5,
        n_phases=2,
        include_tx=True,
        seed=7601,
    )
    packed = pack_flat_insts(insts)
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)

    for n_shards in (1, 2):
        with GnoV76InteriorJitSession(n_shards=n_shards, est_unique_keys=est_u, max_insts=len(insts)) as sess:
            r_sc = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SCALAR_FLAT)
            r_cold = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_INTERIOR_JIT)
            r_warm = sess.execute_compiled(packed, len(insts), reg_dim)
            for res in (r_sc, r_cold, r_warm):
                assert res["kv_hash"] == oracle["kv_hash"]
                assert res["reg_hash"] == oracle["reg_hash"]
                assert res["vm_digest"] == oracle["vm_digest"]
                assert res["ipc_xor"] == oracle["ipc_xor"]
                assert res["tx_commits"] == oracle["tx_commits"]
                assert res["tx_aborts"] == oracle["tx_aborts"]
            assert r_cold["detected_loops"] == 2
            assert r_cold["interior_splits"] == 2


def test_v76_adversarial_tx_and_prime_period_holdout() -> None:
    for idx in range(6):
        insts, reg_dim = generate_v76_tx_holdout(seed=76900 + idx)
        packed = pack_flat_insts(insts)
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
        with GnoV76InteriorJitSession(2, 256, len(insts)) as sess:
            r_sc = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SCALAR_FLAT)
            r_jit = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_INTERIOR_JIT)
            for r in (r_sc, r_jit):
                assert r["vm_digest"] == oracle["vm_digest"]
                assert r["kv_hash"] == oracle["kv_hash"]
                assert r["ipc_xor"] == oracle["ipc_xor"]
                assert r["tx_commits"] == oracle["tx_commits"]
                assert r["tx_aborts"] == oracle["tx_aborts"]
            assert r_jit["interior_splits"] == 1
            assert r_jit["detected_loops"] == 1
