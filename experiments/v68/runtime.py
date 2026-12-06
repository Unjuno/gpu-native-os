"""GPU-Native OS v6.8 Runtime (`GNO-DET-OCC`) + Independent Pure-Python Sequential Oracle."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

MASK64 = 0xFFFFFFFFFFFFFFFF
NUM_KEYS = 4096
INIT_BAL = 1_000_000

MODE68_MAP = {
    "posix_2pl_2w": 0,
    "gno_occ_cas_2w": 1,
    "gno_det_wave_1w": 2,
    "gno_det_wave_2w": 3,
}

WORKLOAD68_MAP = {
    "uniform_low": 0,
    "zipf_med": 1,
    "hotspot_extreme": 2,
}


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def eval_det_occ_python_oracle(
    workload: str = "zipf_med",
    n_tx: int = 4096,
    seed: int = 4801,
    work_iters: int = 8,
) -> Dict[str, int]:
    """Independent pure-Python sequential oracle executing tx_0..tx_{N-1} in strict order."""
    wl_id = WORKLOAD68_MAP[workload] if isinstance(workload, str) else int(workload)
    accts = [INIT_BAL] * NUM_KEYS
    rng = _splitmix64(((seed & 0xFFFFFFFF) << 32) ^ wl_id ^ 0x8C8C8C8C)
    committed = 0
    rejected = 0

    for i in range(n_tx):
        rng = _splitmix64((rng + i) & MASK64)
        pct = rng % 100
        r2 = _splitmix64(rng ^ 0x12345678)
        if wl_id == 0:
            src = rng & (NUM_KEYS - 1)
            dst = r2 & (NUM_KEYS - 1)
        elif wl_id == 1:
            if pct < 80:
                src = rng & 63
                dst = r2 & 63
            else:
                src = rng & (NUM_KEYS - 1)
                dst = r2 & (NUM_KEYS - 1)
        else:
            if pct < 90:
                src = rng & 7
                dst = r2 & 7
            else:
                src = rng & (NUM_KEYS - 1)
                dst = r2 & (NUM_KEYS - 1)
        if dst == src:
            dst = (src + 1) & (NUM_KEYS - 1)
        tx_seed = _splitmix64(rng ^ ((src << 16) & MASK64) ^ dst)

        h = tx_seed
        for w in range(work_iters):
            h = _splitmix64(h ^ w)
        delta = (h & 0x3FF) + 1

        if accts[src] >= delta:
            accts[src] -= delta
            accts[dst] += delta
            committed += 1
        else:
            rejected += 1

    state_xor = 0
    total_sum = 0
    for idx, bal in enumerate(accts):
        total_sum = (total_sum + bal) & MASK64
        state_xor ^= _splitmix64(((idx << 32) & MASK64) ^ bal)

    return {
        "state_xor_64": state_xor,
        "total_sum_64": total_sum,
        "expected_sum_64": (NUM_KEYS * INIT_BAL) & MASK64,
        "tx_committed": committed,
        "tx_overdraft_rejected": rejected,
    }


class _GnoV68ConfigC(ctypes.Structure):
    _fields_ = [
        ("wave_size", ctypes.c_uint32),
        ("work_iters", ctypes.c_uint32),
    ]


class _GnoV68BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("wave_size", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("m_tx_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("total_sum_64", ctypes.c_uint64),
        ("expected_sum_64", ctypes.c_uint64),
        ("tx_total", ctypes.c_uint64),
        ("tx_committed", ctypes.c_uint64),
        ("tx_overdraft_rejected", ctypes.c_uint64),
        ("occ_aborts", ctypes.c_uint64),
        ("conflict_deferred", ctypes.c_uint64),
        ("mutex_acquires", ctypes.c_uint64),
        ("hot_alloc_calls", ctypes.c_uint64),
    ]


_LIB68_CACHE = None
_BUILD68_DIR = None


def _shutdown_v68_pool() -> None:
    if _LIB68_CACHE is not None:
        try:
            _LIB68_CACHE.gno_v68_pool_shutdown()
        except Exception:
            pass


def _load_v68_lib() -> ctypes.CDLL:
    global _LIB68_CACHE, _BUILD68_DIR
    if _LIB68_CACHE is not None:
        return _LIB68_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v68_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v68.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD68_DIR is None:
        _BUILD68_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD68_DIR.name, f"libgno_v68_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v68_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV68ConfigC), ctypes.POINTER(_GnoV68BenchResultC),
    ]
    lib.gno_v68_run_bench.restype = ctypes.c_int
    lib.gno_v68_pool_shutdown.argtypes = []
    lib.gno_v68_pool_shutdown.restype = None
    _LIB68_CACHE = lib
    atexit.register(_shutdown_v68_pool)
    return lib


class GnoV68DetOccKernel:
    """v6.8 Contended Shared-Key Concurrency Control Kernel (`GNO-DET-OCC`)."""

    def __init__(self) -> None:
        self._lib = _load_v68_lib()

    def close(self) -> None:
        pass

    def run_bench(
        self,
        mode: str = "gno_det_wave_2w",
        workload: str = "zipf_med",
        n_tx: int = 65_536,
        seed: int = 4801,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE68_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD68_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        cfg = _GnoV68ConfigC(
            wave_size=int(c.get("wave_size", 256)),
            work_iters=int(c.get("work_iters", 8)),
        )
        out = _GnoV68BenchResultC()
        rc = self._lib.gno_v68_run_bench(
            mode_id, wl_id, int(n_tx), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v68_run_bench failed rc={rc}")
        return {
            "mode": str(mode),
            "workload": str(workload),
            "wave_size": int(out.wave_size),
            "workers_used": int(out.workers_used),
            "elapsed_us": float(out.elapsed_us),
            "m_tx_per_sec": float(out.m_tx_per_sec),
            "state_xor_64": int(out.state_xor_64),
            "total_sum_64": int(out.total_sum_64),
            "expected_sum_64": int(out.expected_sum_64),
            "tx_total": int(out.tx_total),
            "tx_committed": int(out.tx_committed),
            "tx_overdraft_rejected": int(out.tx_overdraft_rejected),
            "occ_aborts": int(out.occ_aborts),
            "conflict_deferred": int(out.conflict_deferred),
            "mutex_acquires": int(out.mutex_acquires),
            "hot_alloc_calls": int(out.hot_alloc_calls),
        }


__all__ = [
    "GnoV68DetOccKernel",
    "eval_det_occ_python_oracle",
    "MODE68_MAP",
    "WORKLOAD68_MAP",
]
