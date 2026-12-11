"""Regression & bit-exact differential equivalence tests for GPU-Native OS v7.5 (`GNO-SUBMS-SIMD-JIT-75`)."""
from __future__ import annotations

from experiments.v73.dag_compiler import eval_v73_flat_vm_oracle, generate_v73_mixed_bytecode
from experiments.v74.experiment import generate_holdout_adversarial_stream
from experiments.v75.experiment import generate_dirty_padding_periodic_stream, generate_non_periodic_stream
from experiments.v75.runtime import (
    MODE_SCALAR_FLAT,
    MODE_SIMD_JIT,
    GnoV75SimdJitSession,
    pack_flat_insts,
)


def test_v75_primary_and_memcmp_verification() -> None:
    insts, reg_dim, est_u = generate_v73_mixed_bytecode(
        n_os_per_phase=2048,
        sched_dim=16,
        loop_body_len=32,
        loop_repeats=128,
        n_mixed_phases=2,
        seed=7501,
    )
    packed = pack_flat_insts(insts)
    oracle = eval_v73_flat_vm_oracle(insts, reg_dim)
    for n_shards in (1, 2):
        with GnoV75SimdJitSession(n_shards=n_shards, est_unique_keys=est_u, max_insts=len(insts)) as sess:
            r_sc = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SCALAR_FLAT)
            r_cold = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SIMD_JIT)
            r_warm = sess.execute_compiled(packed, len(insts), reg_dim)
            for res in (r_sc, r_cold, r_warm):
                assert res["kv_hash"] == oracle["kv_hash"]
                assert res["reg_hash"] == oracle["reg_hash"]
                assert res["vm_digest"] == oracle["vm_digest"]
            assert r_cold["detected_loops"] == 2
            assert r_cold["memcmp_verified_loops"] == 2


def test_v75_dirty_padding_fallback_and_non_periodic() -> None:
    dp_insts, dp_dim = generate_dirty_padding_periodic_stream(seed=7503)
    dp_pack = pack_flat_insts(dp_insts)
    dp_oracle = eval_v73_flat_vm_oracle(dp_insts, dp_dim)
    with GnoV75SimdJitSession(2, 256, len(dp_insts)) as sess:
        r = sess.run_stream(dp_pack, len(dp_insts), dp_dim, mode=MODE_SIMD_JIT)
        assert r["vm_digest"] == dp_oracle["vm_digest"]
        assert r["detected_loops"] == 1
        assert r["fallback_verified_loops"] == 1
        assert r["total_affine_folded"] == 32

    np_insts, np_dim = generate_non_periodic_stream(n_affine=4096, reg_dim=16, seed=7504)
    np_pack = pack_flat_insts(np_insts)
    np_oracle = eval_v73_flat_vm_oracle(np_insts, np_dim)
    with GnoV75SimdJitSession(1, 256, len(np_insts)) as sess:
        r = sess.run_stream(np_pack, len(np_insts), np_dim, mode=MODE_SIMD_JIT)
        assert r["vm_digest"] == np_oracle["vm_digest"]
        assert r["detected_loops"] == 0


def test_v75_holdout_adversarial_streams() -> None:
    kinds = [
        "cross_phase_snapshot_bridge_recover",
        "non_periodic_affine_and_wrap64",
        "large_period_1024",
        "mixed_stress",
    ]
    for idx, kind in enumerate(kinds):
        insts, reg_dim = generate_holdout_adversarial_stream(seed=75900 + idx, kind=kind)
        packed = pack_flat_insts(insts)
        oracle = eval_v73_flat_vm_oracle(insts, reg_dim)
        with GnoV75SimdJitSession(2, 256, len(insts)) as sess:
            r = sess.run_stream(packed, len(insts), reg_dim, mode=MODE_SIMD_JIT)
            assert r["vm_digest"] == oracle["vm_digest"]
            assert r["kv_hash"] == oracle["kv_hash"]
