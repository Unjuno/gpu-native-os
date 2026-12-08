"""Minimal shell wrapper for v7.2 (`GNO-ADAPT-SPLIT`)."""
from .runtime import GnoV72NativeKernel, eval_asplit_python_oracle


def run_v72_shell_check(n_ops: int = 9_600, regime: int = 1, seed: int = 3001) -> bool:
    k = GnoV72NativeKernel()
    try:
        res = k.run_asplit_bench("v72_asplit", workers=2, n_ops=n_ops, regime=regime, seed=seed)
    finally:
        k.close()
    oracle = eval_asplit_python_oracle(n_ops=n_ops, regime=regime, seed=seed)
    return (
        res["read_xor_64"] == oracle["read_xor_64"]
        and res["ipc_xor_64"] == oracle["ipc_xor_64"]
        and res["recovered_xor_64"] == oracle["recovered_xor_64"]
    )
