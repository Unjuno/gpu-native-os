"""GPU-Native OS v7.8 Runtime (`GNO-OS-ALGEBRAIC-DCE-78`): ctypes Wrapper for Algebraic OS DCE + Super-Matrix JIT."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional

from experiments.v74.runtime import pack_flat_insts
from experiments.v76.runtime import eval_v76_flat_vm_oracle

MODE_SCALAR_FLAT = 0
MODE_ALGEBRAIC_JIT = 1


class _GnoV78ResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("n_shards", ctypes.c_uint32),
        ("reg_dim", ctypes.c_uint32),
        ("total_insts", ctypes.c_uint32),
        ("dag_nodes", ctypes.c_uint32),
        ("detected_loops", ctypes.c_uint32),
        ("super_matrices_built", ctypes.c_uint32),
        ("total_os_raw", ctypes.c_uint32),
        ("total_os_compiled", ctypes.c_uint32),
        ("total_affine_raw", ctypes.c_uint32),
        ("total_affine_folded", ctypes.c_uint32),
        ("tx_commits", ctypes.c_uint32),
        ("tx_aborts", ctypes.c_uint32),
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


_LIB78_CACHE: Optional[ctypes.CDLL] = None
_BUILD78_DIR: Optional[tempfile.TemporaryDirectory] = None


def _load_v78_lib() -> ctypes.CDLL:
    global _LIB78_CACHE, _BUILD78_DIR
    if _LIB78_CACHE is not None:
        return _LIB78_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v78_algebraic_os_jit.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v78.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD78_DIR is None:
        _BUILD78_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD78_DIR.name, f"libgno_v78_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path,
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v78_session_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.gno_v78_session_create.restype = ctypes.c_void_p
    lib.gno_v78_session_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v78_session_destroy.restype = None

    for fn_name in ("gno_v78_compile_only", "gno_v78_execute_compiled"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_GnoV78ResultC),
        ]
        fn.restype = ctypes.c_int

    lib.gno_v78_run_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV78ResultC),
    ]
    lib.gno_v78_run_stream.restype = ctypes.c_int
    _LIB78_CACHE = lib
    return lib


def _res_to_dict(r: _GnoV78ResultC) -> Dict[str, Any]:
    return {
        "mode": int(r.mode),
        "n_shards": int(r.n_shards),
        "reg_dim": int(r.reg_dim),
        "total_insts": int(r.total_insts),
        "dag_nodes": int(r.dag_nodes),
        "detected_loops": int(r.detected_loops),
        "super_matrices_built": int(r.super_matrices_built),
        "total_os_raw": int(r.total_os_raw),
        "total_os_compiled": int(r.total_os_compiled),
        "total_affine_raw": int(r.total_affine_raw),
        "total_affine_folded": int(r.total_affine_folded),
        "tx_commits": int(r.tx_commits),
        "tx_aborts": int(r.tx_aborts),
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


class GnoV78AlgebraicOsSession:
    """Managed persistent C11 Algebraic OS DCE + Super-Matrix Collapse OS session."""

    def __init__(self, n_shards: int = 1, est_unique_keys: int = 4096, max_insts: int = 500_000) -> None:
        self.lib = _load_v78_lib()
        self.handle = self.lib.gno_v78_session_create(int(n_shards), int(est_unique_keys), int(max_insts))
        if not self.handle:
            raise RuntimeError("Failed to create GnoV78Session")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.gno_v78_session_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "GnoV78AlgebraicOsSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def run_stream(self, packed: bytes, n_insts: int, reg_dim: int, mode: int = MODE_ALGEBRAIC_JIT) -> Dict[str, Any]:
        out = _GnoV78ResultC()
        rc = self.lib.gno_v78_run_stream(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.c_uint32(mode),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v78_run_stream failed with rc={rc}")
        return _res_to_dict(out)

    def compile_only(self, packed: bytes, n_insts: int, reg_dim: int) -> Dict[str, Any]:
        out = _GnoV78ResultC()
        rc = self.lib.gno_v78_compile_only(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v78_compile_only failed with rc={rc}")
        return _res_to_dict(out)

    def execute_compiled(self, packed: bytes, n_insts: int, reg_dim: int) -> Dict[str, Any]:
        out = _GnoV78ResultC()
        rc = self.lib.gno_v78_execute_compiled(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v78_execute_compiled failed with rc={rc}")
        return _res_to_dict(out)


__all__ = [
    "MODE_SCALAR_FLAT",
    "MODE_ALGEBRAIC_JIT",
    "GnoV78AlgebraicOsSession",
    "eval_v76_flat_vm_oracle",
    "pack_flat_insts",
]
