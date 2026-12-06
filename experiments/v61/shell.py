"""Interactive / scriptable shell wrapper for GPU-Native OS v6.1 (`GNO-KV16-P2`)."""
from typing import Any, Dict, Optional

from experiments.v61.runtime import GnoV61NativeKernel


class GnoV61Shell:
    def __init__(self) -> None:
        self.kernel = GnoV61NativeKernel()

    def run(
        self,
        mode: str = "v61_kv16p2",
        workers: int = 2,
        n_ops: int = 184_320,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_kv16p2_bench(
            mode=mode,
            workers=workers,
            n_ops=n_ops,
            regime=regime,
            seed=seed,
            config=config,
        )

    def close(self) -> None:
        self.kernel.close()
