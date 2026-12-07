"""Shell facade for GPU-Native OS v6.8 (`GNO-GATE`)."""
from typing import Any, Dict, Optional
from .runtime import GnoV68NativeKernel


class GnoV68Shell:
    def __init__(self) -> None:
        self.kernel = GnoV68NativeKernel()

    def close(self) -> None:
        self.kernel.close()

    def run_gate_bench(
        self,
        mode: str = "v68_gate",
        workers: int = 2,
        n_ops: int = 9_600,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_gate_bench(
            mode=mode, workers=workers, n_ops=n_ops, regime=regime, seed=seed, config=config
        )
