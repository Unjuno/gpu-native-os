"""Minimal shell wrapper for v7.1 (`GNO-SPLIT`)."""
from .runtime import GnoV71NativeKernel, eval_split_python_oracle


def run_v71_shell_check(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> bool:
    k = GnoV71NativeKernel()
    try:
        res = k.run_split_bench("v71_split", workers=2, n_ops=n_ops, regime=regime, seed=seed)
    finally:
        k.close()
    oracle = eval_split_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
    return (
        res["read_xor_64"] == oracle["read_xor_64"]
        and res["ipc_xor_64"] == oracle["ipc_xor_64"]
        and res["recovered_xor_64"] == oracle["recovered_xor_64"]
    )
