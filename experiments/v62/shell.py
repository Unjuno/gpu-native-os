"""Interactive / scriptable shell wrapper for GPU-Native OS v6.2 (`GNO-KV16-S4`)."""
from typing import Any, Dict, Optional

from experiments.v62.runtime import GnoV62NativeKernel


class GnoV62Shell:
    def __init__(self) -> None:
        self.kernel = GnoV62NativeKernel()

    def run(
        self,
        mode: str = "v62_kv16s4",
        workers: int = 2,
        n_ops: int = 184_320,
        regime: int = 1,
        seed: int = 3001,
        config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return self.kernel.run_kv16s4_bench(
            mode=mode,
            workers=workers,
            n_ops=n_ops,
            regime=regime,
            seed=seed,
            config=config,
        )

    def close(self) -> None:
        self.kernel.close()
