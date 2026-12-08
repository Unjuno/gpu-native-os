"""GPU-Native OS v7.5 Runtime (`GNO-SUBMS-SIMD-JIT-75`): ctypes Wrapper for Divisor-Guided Vectorized Period-JIT."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v74.runtime import pack_flat_insts

MODE_SCALAR_FLAT = 0
MODE_SIMD_JIT = 1


class _GnoV75ResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("n_shards", ctypes.c_uint32),
        ("reg_dim", ctypes.c_uint32),
        ("total_insts", ctypes.c_uint32),
        ("dag_nodes", ctypes.c_uint32),
        ("detected_loops", ctypes.c_uint32),
        ("total_affine_raw", ctypes.c_uint32),
        ("total_affine_folded", ctypes.c_uint32),
        ("memcmp_verified_loops", ctypes.c_uint32),
        ("fallback_verified_loops", ctypes.c_uint32),
        ("compile_us", ctypes.c_double),
        ("exec_os_us", ctypes.c_double),
        ("exec_affine_us", ctypes.c_double),
        ("exec_bridge_us", ctypes.c_double),
        ("exec_total_us", ctypes.c_double),
        ("e2e_total_us", ctypes.c_double),
        ("kv_hash", ctypes.c_uint64),
        ("reg_hash", ctypes.c_uint64),
        ("vm_digest", ctypes.c_uint64),
        ("ipc_xor", ctypes.c_uint64),
    ]


_LIB75_CACHE: Optional[ctypes.CDLL] = None
_BUILD75_DIR: Optional[tempfile.TemporaryDirectory] = None


def _load_v75_lib() -> ctypes.CDLL:
    global _LIB75_CACHE, _BUILD75_DIR
    if _LIB75_CACHE is not None:
        return _LIB75_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v75_simd_jit.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v75.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD75_DIR is None:
        _BUILD75_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD75_DIR.name, f"libgno_v75_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path,
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v75_session_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.gno_v75_session_create.restype = ctypes.c_void_p
    lib.gno_v75_session_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v75_session_destroy.restype = None

    for fn_name in ("gno_v75_compile_only", "gno_v75_execute_compiled"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_GnoV75ResultC),
        ]
        fn.restype = ctypes.c_int

    lib.gno_v75_run_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV75ResultC),
    ]
    lib.gno_v75_run_stream.restype = ctypes.c_int
    _LIB75_CACHE = lib
    return lib


def _res_to_dict(r: _GnoV75ResultC) -> Dict[str, Any]:
    return {
        "mode": int(r.mode),
        "n_shards": int(r.n_shards),
        "reg_dim": int(r.reg_dim),
        "total_insts": int(r.total_insts),
        "dag_nodes": int(r.dag_nodes),
        "detected_loops": int(r.detected_loops),
        "total_affine_raw": int(r.total_affine_raw),
        "total_affine_folded": int(r.total_affine_folded),
        "memcmp_verified_loops": int(r.memcmp_verified_loops),
        "fallback_verified_loops": int(r.fallback_verified_loops),
        "compile_us": float(r.compile_us),
        "exec_os_us": float(r.exec_os_us),
        "exec_affine_us": float(r.exec_affine_us),
        "exec_bridge_us": float(r.exec_bridge_us),
        "exec_total_us": float(r.exec_total_us),
        "e2e_total_us": float(r.e2e_total_us),
        "kv_hash": int(r.kv_hash),
        "reg_hash": int(r.reg_hash),
        "vm_digest": int(r.vm_digest),
        "ipc_xor": int(r.ipc_xor),
    }


class GnoV75SimdJitSession:
    """Managed persistent C11 Divisor-Guided Vectorized Period-JIT session."""

    def __init__(self, n_shards: int = 1, est_unique_keys: int = 4096, max_insts: int = 300_000) -> None:
        self.lib = _load_v75_lib()
        self.handle = self.lib.gno_v75_session_create(int(n_shards), int(est_unique_keys), int(max_insts))
        if not self.handle:
            raise RuntimeError("Failed to create GnoV75Session")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.gno_v75_session_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "GnoV75SimdJitSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def run_stream(self, packed: bytes, n_insts: int, reg_dim: int, mode: int = MODE_SIMD_JIT) -> Dict[str, Any]:
        out = _GnoV75ResultC()
        rc = self.lib.gno_v75_run_stream(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.c_uint32(mode),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v75_run_stream failed with rc={rc}")
        return _res_to_dict(out)

    def compile_only(self, packed: bytes, n_insts: int, reg_dim: int) -> Dict[str, Any]:
        out = _GnoV75ResultC()
        rc = self.lib.gno_v75_compile_only(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v75_compile_only failed with rc={rc}")
        return _res_to_dict(out)

    def execute_compiled(self, packed: bytes, n_insts: int, reg_dim: int) -> Dict[str, Any]:
        out = _GnoV75ResultC()
        rc = self.lib.gno_v75_execute_compiled(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v75_execute_compiled failed with rc={rc}")
        return _res_to_dict(out)


__all__ = ["MODE_SCALAR_FLAT", "MODE_SIMD_JIT", "GnoV75SimdJitSession", "pack_flat_insts"]
