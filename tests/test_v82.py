"""Regression & bit-exact verification tests for GPU-Native OS v8.2 (`GNO-V82-SWISSTABLE-SOA-PREFETCH-OS`)."""
from __future__ import annotations

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v82.swisstable_codegen import compile_and_run_v82_swisstable


def test_v82_swisstable_soa_prefetch_bit_exact() -> None:
    insts, reg_dim, _ = generate_v77_multi_loop_stream(
        n_os_per_phase=512,
        sched_dim=16,
        loop_specs=((16, 32), (24, 32)),
        glue_lens=(5, 7, 3),
        n_phases=2,
        seed=8201,
    )
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
    res = compile_and_run_v82_swisstable(
        insts,
        reg_dim,
        n_shards=2,
        prefetch_dist=8,
        total_kv_cap=4096,
        enable_undo_elision=True,
        n_warm_trials=3,
        use_asan=False,
    )
    assert res["vm_digest"] == oracle["vm_digest"]
    assert res["kv_hash"] == oracle["kv_hash"]
    assert res["ipc_xor"] == oracle["ipc_xor"]
    assert res["tx_commits"] == oracle["tx_commits"]
    assert res["tx_aborts"] == oracle["tx_aborts"]
    assert res["mem_undo_bytes"] == 0
    # 17B/slot SoA (+32B mirror) vs 24B/slot AoS (4096*24 = 98304 B)
    assert res["mem_kv_bytes"] < 4096 * 24


def test_v82_swisstable_tx_holdout_bit_exact() -> None:
    for idx in range(3):
        insts, reg_dim = generate_v76_tx_holdout(seed=82900 + idx)
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
        res = compile_and_run_v82_swisstable(
            insts,
            reg_dim,
            n_shards=4,
            prefetch_dist=4,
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
