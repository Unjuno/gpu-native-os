"""Regression & bit-exact verification tests for GPU-Native OS v8.1 (`GNO-V81-MULTISM-SPATIAL-MEGAKERNEL`)."""
from __future__ import annotations

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v81.spatial_codegen import compile_and_run_v81_multism


def test_v81_multism_undo_elision_bit_exact() -> None:
    insts, reg_dim, _ = generate_v77_multi_loop_stream(
        n_os_per_phase=512,
        sched_dim=16,
        loop_specs=((16, 32), (24, 32)),
        glue_lens=(5, 7, 3),
        n_phases=2,
        seed=8101,
    )
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
    for n_shards, n_workers, elide in ((1, 1, False), (4, 2, True)):
        res = compile_and_run_v81_multism(
            insts,
            reg_dim,
            n_shards=n_shards,
            n_workers=n_workers,
            total_kv_cap=4096,
            enable_undo_elision=elide,
            n_warm_trials=3,
            use_asan=False,
        )
        assert res["vm_digest"] == oracle["vm_digest"]
        assert res["kv_hash"] == oracle["kv_hash"]
        assert res["ipc_xor"] == oracle["ipc_xor"]
        assert res["tx_commits"] == oracle["tx_commits"]
        assert res["tx_aborts"] == oracle["tx_aborts"]
        if elide:
            assert res["mem_undo_bytes"] == 0
            assert res["any_needs_undo"] is False


def test_v81_transactional_holdout_multishard_bit_exact() -> None:
    for idx in range(3):
        insts, reg_dim = generate_v76_tx_holdout(seed=81900 + idx)
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
        res = compile_and_run_v81_multism(
            insts,
            reg_dim,
            n_shards=4,
            n_workers=2,
            total_kv_cap=2048,
            enable_undo_elision=True,
            n_warm_trials=3,
            use_asan=False,
        )
        assert res["vm_digest"] == oracle["vm_digest"]
        assert res["kv_hash"] == oracle["kv_hash"]
        assert res["ipc_xor"] == oracle["ipc_xor"]
        assert res["tx_commits"] == oracle["tx_commits"]
        assert res["tx_aborts"] == oracle["tx_aborts"]
