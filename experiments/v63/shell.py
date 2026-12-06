"""Interactive/scriptable GNO-WAVE v6.3 shell wrapper."""
from typing import Any, Dict, Optional
from experiments.v63.runtime import GnoV63NativeKernel, DEFAULT_CFG_V63


def run_wave_command(
    mode: str = "v63_wave",
    workers: int = 2,
    n_ops: int = 9_600,
    regime: int = 1,
    seed: int = 3001,
    config: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    k = GnoV63NativeKernel()
    try:
        return k.run_wave_bench(mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config or DEFAULT_CFG_V63)
    finally:
        k.close()
