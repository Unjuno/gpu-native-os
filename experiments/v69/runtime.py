"""GPU-Native OS v6.9 Runtime (`GNO-ADAPT-WAVE`)."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v68.runtime import WORKLOAD68_MAP, eval_det_occ_python_oracle

MODE69_MAP = {
    "posix_2pl_2w": 0,
    "scalar_wave_1w": 1,
    "vec_wave_1w": 2,
    "vec_wave_2w": 3,
    "adapt_wave": 4,
}


class _GnoV69ConfigC(ctypes.Structure):
    _fields_ = [
        ("wave_size", ctypes.c_uint32),
        ("work_iters", ctypes.c_uint32),
        ("work_threshold", ctypes.c_uint64),
    ]


class _GnoV69BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("work_iters", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("simd_width_bits", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("phase1_us", ctypes.c_double),
        ("phase2_us", ctypes.c_double),
        ("m_tx_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("total_sum_64", ctypes.c_uint64),
        ("expected_sum_64", ctypes.c_uint64),
        ("tx_total", ctypes.c_uint64),
        ("tx_committed", ctypes.c_uint64),
        ("tx_overdraft_rejected", ctypes.c_uint64),
        ("mutex_acquires", ctypes.c_uint64),
    ]


_LIB69_CACHE = None
_BUILD69_DIR = None


def _shutdown_v69_pool() -> None:
    if _LIB69_CACHE is not None:
        try:
            _LIB69_CACHE.gno_v69_pool_shutdown()
        except Exception:
            pass


def _load_v69_lib() -> ctypes.CDLL:
    global _LIB69_CACHE, _BUILD69_DIR
    if _LIB69_CACHE is not None:
        return _LIB69_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v69_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v69.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD69_DIR is None:
        _BUILD69_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD69_DIR.name, f"libgno_v69_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v69_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV69ConfigC), ctypes.POINTER(_GnoV69BenchResultC),
    ]
    lib.gno_v69_run_bench.restype = ctypes.c_int
    lib.gno_v69_pool_shutdown.argtypes = []
    lib.gno_v69_pool_shutdown.restype = None
    _LIB69_CACHE = lib
    atexit.register(_shutdown_v69_pool)
    return lib


class GnoV69AdaptWaveKernel:
    """v6.9 Adaptive SIMT-Wavefront OCC Kernel (`GNO-ADAPT-WAVE`)."""

    def __init__(self) -> None:
        self._lib = _load_v69_lib()

    def close(self) -> None:
        pass

    def run_bench(
        self,
        mode: str = "adapt_wave",
        workload: str = "zipf_med",
        n_tx: int = 65_536,
        seed: int = 4901,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE69_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD68_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        cfg = _GnoV69ConfigC(
            wave_size=int(c.get("wave_size", 256)),
            work_iters=int(c.get("work_iters", 64)),
            work_threshold=int(c.get("work_threshold", 2_000_000)),
        )
        out = _GnoV69BenchResultC()
        rc = self._lib.gno_v69_run_bench(
            mode_id, wl_id, int(n_tx), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v69_run_bench failed rc={rc}")
        return {
            "mode": str(mode),
            "workload": str(workload),
            "work_iters": int(out.work_iters),
            "workers_used": int(out.workers_used),
            "simd_width_bits": int(out.simd_width_bits),
            "elapsed_us": float(out.elapsed_us),
            "phase1_us": float(out.phase1_us),
            "phase2_us": float(out.phase2_us),
            "m_tx_per_sec": float(out.m_tx_per_sec),
            "state_xor_64": int(out.state_xor_64),
            "total_sum_64": int(out.total_sum_64),
            "expected_sum_64": int(out.expected_sum_64),
            "tx_total": int(out.tx_total),
            "tx_committed": int(out.tx_committed),
            "tx_overdraft_rejected": int(out.tx_overdraft_rejected),
            "mutex_acquires": int(out.mutex_acquires),
        }


__all__ = [
    "GnoV69AdaptWaveKernel",
    "eval_det_occ_python_oracle",
    "MODE69_MAP",
]
