"""GPU-Native OS v6.4 Runtime (`GNO-UNI-LAZY-POOL`)."""
import atexit
import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional, Sequence

from experiments.v61.runtime import (
    WORKLOAD61_MAP,
    eval_program_python_oracle,
    eval_uni_python_oracle,
    pack_insn,
)
from experiments.v63.runtime import eval_multi_actor_python_oracle

MODE64_MAP = {
    "posix_emu": 0,
    "v63_base": 1,
    "v64_opt": 2,
}


class _GnoV64ConfigC(ctypes.Structure):
    _fields_ = [
        ("num_buckets", ctypes.c_uint32),
        ("probe_quad", ctypes.c_uint32),
        ("use_lazy_vec_ipc", ctypes.c_uint32),
        ("use_ipc_fusion", ctypes.c_uint32),
        ("num_actors", ctypes.c_uint32),
        ("workers", ctypes.c_uint32),
        ("num_epochs", ctypes.c_uint32),
    ]


class _GnoV64BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("workload", ctypes.c_uint32),
        ("num_actors", ctypes.c_uint32),
        ("workers_used", ctypes.c_uint32),
        ("n_insns_orig", ctypes.c_uint32),
        ("n_insns_fused", ctypes.c_uint32),
        ("simd_width_bits", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("ipc_us", ctypes.c_double),
        ("ckpt_us", ctypes.c_double),
        ("recover_us", ctypes.c_double),
        ("m_insns_per_sec", ctypes.c_double),
        ("kv_xor_64", ctypes.c_uint64),
        ("ipc_xor_64", ctypes.c_uint64),
        ("fb_xor_64", ctypes.c_uint64),
        ("tensor_xor_64", ctypes.c_uint64),
        ("recovered_xor_64", ctypes.c_uint64),
        ("committed_tx", ctypes.c_uint64),
        ("aborted_tx", ctypes.c_uint64),
        ("committed_writes", ctypes.c_uint64),
        ("slot_direct_undos", ctypes.c_uint64),
        ("ipc_msgs_delivered", ctypes.c_uint64),
        ("ipc_payload_copied_bytes", ctypes.c_uint64),
        ("cap_faults", ctypes.c_uint64),
        ("fb_pixels_written", ctypes.c_uint64),
        ("tensor_macs", ctypes.c_uint64),
        ("ckpt_bytes_written", ctypes.c_uint64),
        ("hot_alloc_calls", ctypes.c_uint64),
        ("lazy_vdef_skipped", ctypes.c_uint64),
        ("superinsns_fused", ctypes.c_uint64),
        ("bucket_overflows", ctypes.c_uint64),
    ]


_LIB64_CACHE = None
_BUILD64_DIR = None


def _shutdown_v64_pool() -> None:
    if _LIB64_CACHE is not None:
        try:
            _LIB64_CACHE.gno_v64_pool_shutdown()
        except Exception:
            pass


def _load_v64_lib() -> ctypes.CDLL:
    global _LIB64_CACHE, _BUILD64_DIR
    if _LIB64_CACHE is not None:
        return _LIB64_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v64_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v64.h")
    h = hashlib.sha256()
    for p in (c_src, h_src):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD64_DIR is None:
        _BUILD64_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD64_DIR.name, f"libgno_v64_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path, "-lm",
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v64_run_bench.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV64ConfigC), ctypes.POINTER(_GnoV64BenchResultC),
    ]
    lib.gno_v64_run_bench.restype = ctypes.c_int
    lib.gno_v64_exec_program.argtypes = [
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(_GnoV64ConfigC), ctypes.POINTER(_GnoV64BenchResultC),
    ]
    lib.gno_v64_exec_program.restype = ctypes.c_int
    lib.gno_v64_pool_shutdown.argtypes = []
    lib.gno_v64_pool_shutdown.restype = None
    _LIB64_CACHE = lib
    atexit.register(_shutdown_v64_pool)
    return lib


def _res64_to_dict(out: _GnoV64BenchResultC, mode: str, workload: str) -> Dict[str, Any]:
    return {
        "mode": mode,
        "workload": workload,
        "num_actors": int(out.num_actors),
        "workers_used": int(out.workers_used),
        "n_insns_orig": int(out.n_insns_orig),
        "n_insns_fused": int(out.n_insns_fused),
        "simd_width_bits": int(out.simd_width_bits),
        "elapsed_us": float(out.elapsed_us),
        "exec_us": float(out.exec_us),
        "ipc_us": float(out.ipc_us),
        "ckpt_us": float(out.ckpt_us),
        "recover_us": float(out.recover_us),
        "m_insns_per_sec": float(out.m_insns_per_sec),
        "kv_xor_64": int(out.kv_xor_64),
        "ipc_xor_64": int(out.ipc_xor_64),
        "fb_xor_64": int(out.fb_xor_64),
        "tensor_xor_64": int(out.tensor_xor_64),
        "recovered_xor_64": int(out.recovered_xor_64),
        "committed_tx": int(out.committed_tx),
        "aborted_tx": int(out.aborted_tx),
        "committed_writes": int(out.committed_writes),
        "slot_direct_undos": int(out.slot_direct_undos),
        "ipc_msgs_delivered": int(out.ipc_msgs_delivered),
        "ipc_payload_copied_bytes": int(out.ipc_payload_copied_bytes),
        "cap_faults": int(out.cap_faults),
        "fb_pixels_written": int(out.fb_pixels_written),
        "tensor_macs": int(out.tensor_macs),
        "ckpt_bytes_written": int(out.ckpt_bytes_written),
        "hot_alloc_calls": int(out.hot_alloc_calls),
        "lazy_vdef_skipped": int(out.lazy_vdef_skipped),
        "superinsns_fused": int(out.superinsns_fused),
        "bucket_overflows": int(out.bucket_overflows),
    }


class GnoV64NativeKernel:
    """v6.4 Lazy-Miss Vectorized IPC + Pattern-5 IPC Fusion + Persistent Worker Pool (`GNO-UNI-LAZY-POOL`)."""

    def __init__(self) -> None:
        self._lib = _load_v64_lib()

    def close(self) -> None:
        pass

    def shutdown_pool(self) -> None:
        self._lib.gno_v64_pool_shutdown()

    def run_bench(
        self,
        mode: str = "v64_opt",
        workload: str = "mixed_os",
        n_ops: int = 32_768,
        seed: int = 4401,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE64_MAP[mode] if isinstance(mode, str) else int(mode)
        wl_id = WORKLOAD61_MAP[workload] if isinstance(workload, str) else int(workload)
        c = config or {}
        cfg = _GnoV64ConfigC(
            num_buckets=int(c.get("num_buckets", 512)),
            probe_quad=int(c.get("probe_quad", 1)),
            use_lazy_vec_ipc=int(c.get("use_lazy_vec_ipc", 1)),
            use_ipc_fusion=int(c.get("use_ipc_fusion", 1)),
            num_actors=int(c.get("num_actors", 1)),
            workers=int(c.get("workers", 1)),
            num_epochs=int(c.get("num_epochs", 8)),
        )
        out = _GnoV64BenchResultC()
        rc = self._lib.gno_v64_run_bench(
            mode_id, wl_id, int(n_ops), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v64_run_bench failed rc={rc}")
        return _res64_to_dict(out, mode=str(mode), workload=str(workload))

    def exec_program(
        self,
        insns: Sequence[int],
        mode: str = "v64_opt",
        seed: int = 4401,
        config: Optional[Dict[str, int]] = None,
    ) -> Dict[str, Any]:
        mode_id = MODE64_MAP[mode] if isinstance(mode, str) else int(mode)
        c = config or {}
        cfg = _GnoV64ConfigC(
            num_buckets=int(c.get("num_buckets", 512)),
            probe_quad=int(c.get("probe_quad", 1)),
            use_lazy_vec_ipc=int(c.get("use_lazy_vec_ipc", 1)),
            use_ipc_fusion=int(c.get("use_ipc_fusion", 1)),
            num_actors=1,
            workers=1,
            num_epochs=int(c.get("num_epochs", 8)),
        )
        arr = (ctypes.c_uint64 * len(insns))(*insns)
        out = _GnoV64BenchResultC()
        rc = self._lib.gno_v64_exec_program(
            mode_id, arr, len(insns), int(seed), ctypes.byref(cfg), ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v64_exec_program failed rc={rc}")
        return _res64_to_dict(out, mode=str(mode), workload="custom_program")


__all__ = [
    "GnoV64NativeKernel",
    "eval_uni_python_oracle",
    "eval_multi_actor_python_oracle",
    "eval_program_python_oracle",
    "pack_insn",
]
