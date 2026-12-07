"""Minimal shell wrapper for v7.0 (`GNO-PROVE`) consistent with v6.x chain."""
from .runtime import GnoV70NativeKernel, eval_prove_python_oracle


def run_v70_shell_check(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> bool:
    k = GnoV70NativeKernel()
    try:
        res = k.run_prove_bench("v70_prove", workers=2, n_ops=n_ops, regime=regime, seed=seed)
    finally:
        k.close()
    oracle = eval_prove_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
    return (
        res["read_xor_64"] == oracle["read_xor_64"]
        and res["ipc_xor_64"] == oracle["ipc_xor_64"]
        and res["recovered_xor_64"] == oracle["recovered_xor_64"]
    )
