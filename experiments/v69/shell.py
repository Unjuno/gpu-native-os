"""Interactive shell helper for GPU-Native OS v6.9 (`GNO-FAST16`)."""
from experiments.v69.runtime import GnoV69NativeKernel

def quick_demo() -> dict:
    k = GnoV69NativeKernel()
    try:
        return k.run_fast16_bench("v69_fast16_avx512", 2, 46080, 0, 4401)
    finally:
        k.close()
