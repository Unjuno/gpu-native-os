"""GPU-Native OS v7.6 Runtime (`GNO-PROLOGUE-LOOP-EPILOGUE-76`): ctypes Wrapper & Independent 18-Opcode Flat VM Oracle."""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import tempfile
from typing import Any, Dict, Optional, Sequence

from experiments.v60.oracle_v60 import (
    MASK64,
    OP_ADD,
    OP_CAS,
    OP_CRASH_RECOVER,
    OP_DEL,
    OP_GET,
    OP_IPC_PUSH,
    OP_PUT,
    OP_SNAPSHOT,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    rotl64,
    splitmix64,
)
from experiments.v73.dag_compiler import (
    OP_BRIDGE_HASH_TO_REGS,
    OP_BRIDGE_REGS_TO_KV,
    OP_MAT_BASE,
    OP_MAT_END,
    FlatInst,
)
from experiments.v74.runtime import pack_flat_insts

MODE_SCALAR_FLAT = 0
MODE_INTERIOR_JIT = 1


def eval_v76_flat_vm_oracle(insts: Sequence[FlatInst], reg_dim: int) -> Dict[str, int]:
    """Completely independent 18-opcode Pure-Python reference VM (includes TX_BEGIN/TX_COMMIT/TX_ABORT)."""
    kv: Dict[int, int] = {}
    snap_kv: Dict[int, int] = {}
    tx_kv: Optional[Dict[int, int]] = None
    regs = [0] * reg_dim
    ipc_xor = 0
    snap_ipc_xor = 0
    tx_ipc_xor = 0
    tx_commits = 0
    tx_aborts = 0

    def _cur_kv_hash() -> int:
        kh = 0
        for k, v in kv.items():
            kh ^= splitmix64(k ^ rotl64(v, 17))
        return kh

    for idx, (oc, a, b, _c, kc, vi, aux) in enumerate(insts):
        if oc == OP_PUT:
            kv[kc] = vi & MASK64
        elif oc == OP_GET:
            _ = kv.get(kc, 0)
        elif oc == OP_ADD:
            kv[kc] = (kv.get(kc, 0) + (vi & MASK64)) & MASK64
        elif oc == OP_CAS:
            if kc in kv and kv[kc] == (aux & MASK64):
                kv[kc] = vi & MASK64
        elif oc == OP_DEL:
            kv.pop(kc, None)
        elif oc == OP_IPC_PUSH:
            term = splitmix64((((idx << 16) | ((a & 0xFF) << 8) | (b & 0xFF)) & MASK64)) ^ rotl64(vi & MASK64, 23)
            ipc_xor ^= term
        elif oc == OP_TX_BEGIN:
            if tx_kv is None:
                tx_kv = dict(kv)
                tx_ipc_xor = ipc_xor
        elif oc == OP_TX_COMMIT:
            if tx_kv is not None:
                tx_kv = None
                tx_commits += 1
        elif oc == OP_TX_ABORT:
            if tx_kv is not None:
                kv = tx_kv
                ipc_xor = tx_ipc_xor
                tx_kv = None
                tx_aborts += 1
        elif oc == OP_SNAPSHOT:
            if tx_kv is not None:
                kv = tx_kv
                ipc_xor = tx_ipc_xor
                tx_kv = None
                tx_aborts += 1
            snap_kv = dict(kv)
            snap_ipc_xor = ipc_xor
        elif oc == OP_CRASH_RECOVER:
            tx_kv = None
            kv = dict(snap_kv)
            ipc_xor = snap_ipc_xor
        elif OP_MAT_BASE <= oc <= OP_MAT_END:
            moc = oc - OP_MAT_BASE
            dst = a % reg_dim
            src = b % reg_dim
            coeff = kc & MASK64
            imm = vi & MASK64
            if moc == 0:
                regs[dst] = imm
            elif moc == 1:
                regs[dst] = (regs[dst] + imm) & MASK64
            elif moc == 2:
                regs[dst] = (regs[dst] + coeff * regs[src]) & MASK64
            elif moc == 3:
                regs[dst] = (regs[src] + imm) & MASK64
            elif moc == 4:
                regs[dst] = (coeff * regs[dst] + imm) & MASK64
        elif oc == OP_BRIDGE_HASH_TO_REGS:
            kh = _cur_kv_hash()
            for i in range(reg_dim):
                regs[i] = splitmix64((kh ^ ((i + 1) * 0x9E3779B97F4A7C15)) & MASK64)
        elif oc == OP_BRIDGE_REGS_TO_KV:
            phase_tag = a & 0xFF
            for i, val in enumerate(regs):
                kv[(1 << 48) | ((phase_tag + 1) << 16) | i] = val & MASK64

    final_kv_hash = _cur_kv_hash()
    reg_h = 0x9E3779B97F4A7C15
    for i, val in enumerate(regs):
        reg_h ^= splitmix64(((i << 32) ^ rotl64(val, (i & 31) + 1)) & MASK64)
    final_reg_hash = splitmix64(reg_h & MASK64)
    vm_digest = splitmix64(final_kv_hash ^ rotl64(final_reg_hash, 23))
    return {
        "kv_hash": final_kv_hash,
        "reg_hash": final_reg_hash,
        "vm_digest": vm_digest,
        "ipc_xor": ipc_xor,
        "tx_commits": tx_commits,
        "tx_aborts": tx_aborts,
    }


class _GnoV76ResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("n_shards", ctypes.c_uint32),
        ("reg_dim", ctypes.c_uint32),
        ("total_insts", ctypes.c_uint32),
        ("dag_nodes", ctypes.c_uint32),
        ("detected_loops", ctypes.c_uint32),
        ("interior_splits", ctypes.c_uint32),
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


_LIB76_CACHE: Optional[ctypes.CDLL] = None
_BUILD76_DIR: Optional[tempfile.TemporaryDirectory] = None


def _load_v76_lib() -> ctypes.CDLL:
    global _LIB76_CACHE, _BUILD76_DIR
    if _LIB76_CACHE is not None:
        return _LIB76_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v76_interior_jit.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v76.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD76_DIR is None:
        _BUILD76_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD76_DIR.name, f"libgno_v76_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path,
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v76_session_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.gno_v76_session_create.restype = ctypes.c_void_p
    lib.gno_v76_session_destroy.argtypes = [ctypes.c_void_p]
    lib.gno_v76_session_destroy.restype = None

    for fn_name in ("gno_v76_compile_only", "gno_v76_execute_compiled"):
        fn = getattr(lib, fn_name)
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_GnoV76ResultC),
        ]
        fn.restype = ctypes.c_int

    lib.gno_v76_run_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_GnoV76ResultC),
    ]
    lib.gno_v76_run_stream.restype = ctypes.c_int
    _LIB76_CACHE = lib
    return lib


def _res_to_dict(r: _GnoV76ResultC) -> Dict[str, Any]:
    return {
        "mode": int(r.mode),
        "n_shards": int(r.n_shards),
        "reg_dim": int(r.reg_dim),
        "total_insts": int(r.total_insts),
        "dag_nodes": int(r.dag_nodes),
        "detected_loops": int(r.detected_loops),
        "interior_splits": int(r.interior_splits),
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


class GnoV76InteriorJitSession:
    """Managed persistent C11 Interior Loop-Splitting JIT + 18-Opcode Transactional OS session."""

    def __init__(self, n_shards: int = 1, est_unique_keys: int = 4096, max_insts: int = 300_000) -> None:
        self.lib = _load_v76_lib()
        self.handle = self.lib.gno_v76_session_create(int(n_shards), int(est_unique_keys), int(max_insts))
        if not self.handle:
            raise RuntimeError("Failed to create GnoV76Session")

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.gno_v76_session_destroy(self.handle)
            self.handle = None

    def __enter__(self) -> "GnoV76InteriorJitSession":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def run_stream(self, packed: bytes, n_insts: int, reg_dim: int, mode: int = MODE_INTERIOR_JIT) -> Dict[str, Any]:
        out = _GnoV76ResultC()
        rc = self.lib.gno_v76_run_stream(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.c_uint32(mode),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v76_run_stream failed with rc={rc}")
        return _res_to_dict(out)

    def compile_only(self, packed: bytes, n_insts: int, reg_dim: int) -> Dict[str, Any]:
        out = _GnoV76ResultC()
        rc = self.lib.gno_v76_compile_only(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v76_compile_only failed with rc={rc}")
        return _res_to_dict(out)

    def execute_compiled(self, packed: bytes, n_insts: int, reg_dim: int) -> Dict[str, Any]:
        out = _GnoV76ResultC()
        rc = self.lib.gno_v76_execute_compiled(
            self.handle,
            ctypes.c_char_p(packed),
            ctypes.c_uint32(n_insts),
            ctypes.c_uint32(reg_dim),
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v76_execute_compiled failed with rc={rc}")
        return _res_to_dict(out)


__all__ = [
    "MODE_SCALAR_FLAT",
    "MODE_INTERIOR_JIT",
    "GnoV76InteriorJitSession",
    "eval_v76_flat_vm_oracle",
    "pack_flat_insts",
]
