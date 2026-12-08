"""Regression & bit-exact verification tests for GPU-Native OS v8.0 (`GNO-V80-AUTONOMOUS-GPU-MEGAKERNEL`)."""
from __future__ import annotations

from experiments.v76.experiment import generate_v76_tx_holdout
from experiments.v76.runtime import eval_v76_flat_vm_oracle
from experiments.v77.experiment import generate_v77_multi_loop_stream
from experiments.v80.cuda_codegen import compile_and_run_dual_target


def test_v80_dual_target_megakernel_bit_exact() -> None:
    insts, reg_dim, _ = generate_v77_multi_loop_stream(
        n_os_per_phase=512,
        sched_dim=16,
        loop_specs=((16, 32), (24, 32)),
        glue_lens=(5, 7, 3),
        n_phases=2,
        seed=8001,
    )
    oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
    res = compile_and_run_dual_target(insts, reg_dim, kv_cap=2048, use_asan=False)
    assert res["vm_digest"] == oracle["vm_digest"]
    assert res["kv_hash"] == oracle["kv_hash"]
    assert res["ipc_xor"] == oracle["ipc_xor"]
    assert res["tx_commits"] == oracle["tx_commits"]
    assert res["tx_aborts"] == oracle["tx_aborts"]
    assert res["super_matrices_built"] == 2
    assert res["detected_loops"] == 4


def test_v80_transactional_holdout_megakernel_bit_exact() -> None:
    for idx in range(3):
        insts, reg_dim = generate_v76_tx_holdout(seed=80900 + idx)
        oracle = eval_v76_flat_vm_oracle(insts, reg_dim)
        res = compile_and_run_dual_target(insts, reg_dim, kv_cap=1024, use_asan=False)
        assert res["vm_digest"] == oracle["vm_digest"]
        assert res["kv_hash"] == oracle["kv_hash"]
        assert res["ipc_xor"] == oracle["ipc_xor"]
        assert res["tx_commits"] == oracle["tx_commits"]
        assert res["tx_aborts"] == oracle["tx_aborts"]
