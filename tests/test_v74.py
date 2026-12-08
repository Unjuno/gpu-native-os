"""Regression & bit-exact differential equivalence tests for GPU-Native OS v7.4 (`GNO-C11-JIT-PERSISTENT-74`)."""
from __future__ import annotations

from experiments.v73.dag_compiler import eval_v73_flat_vm_oracle, generate_v73_mixed_bytecode
from experiments.v74.experiment import generate_holdout_adversarial_stream
from experiments.v74.runtime import (
    MODE_JIT_PERSIST,
    MODE_SCALAR_FLAT,
    GnoV74JitSession,
    pack_flat_insts,
)


def test_v74_primary_stream_bit_exact_and_kmp_folding() -> None:
    insts, reg_dim, est_u = generate_v73_mixed_bytecode(
        n_os_per_phase=2048,
        sched_dim=16,
        loop_body_len=32,
        loop_repeats=128,
        n_mixed_phases=2,
        seed=7401,
    )
    packed = pack_flat_insts(insts)
    oracle = eval_v73_flat_vm_oracle(insts, reg_dim)

    for n_shards in (1, 2):
        with GnoV74JitSession(n_shards=n_shards, est_unique_keys=est_u, max_insts=len(insts)) as sess:
            r_sc = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SCALAR_FLAT)
            r_cold = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_JIT_PERSIST)
            r_warm = sess.execute_compiled(packed, len(insts), reg_dim)
            for res in (r_sc, r_cold, r_warm):
                assert res["kv_hash"] == oracle["kv_hash"]
                assert res["reg_hash"] == oracle["reg_hash"]
                assert res["vm_digest"] == oracle["vm_digest"]
            assert r_cold["detected_loops"] == 2
            assert r_cold["total_affine_raw"] == 2 * 32 * 128
            assert r_cold["total_affine_folded"] == 2 * 32


def test_v74_holdout_adversarial_streams_bit_exact() -> None:
    kinds = [
        "cross_phase_snapshot_bridge_recover",
        "non_periodic_affine_and_wrap64",
        "large_period_1024",
        "mixed_stress",
    ]
    for idx, kind in enumerate(kinds):
        insts, reg_dim = generate_holdout_adversarial_stream(seed=74900 + idx, kind=kind)
        packed = pack_flat_insts(insts)
        oracle = eval_v73_flat_vm_oracle(insts, reg_dim)
        with GnoV74JitSession(n_shards=2, est_unique_keys=256, max_insts=len(insts)) as sess:
            r_sc = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SCALAR_FLAT)
            r_jit = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_JIT_PERSIST)
            assert r_sc["vm_digest"] == oracle["vm_digest"]
            assert r_jit["vm_digest"] == oracle["vm_digest"]
            assert r_jit["kv_hash"] == oracle["kv_hash"]
            if kind == "large_period_1024":
                assert r_jit["detected_loops"] == 1
                assert r_jit["total_affine_folded"] == 1024
