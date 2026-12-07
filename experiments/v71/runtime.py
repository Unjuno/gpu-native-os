"""GPU-Native OS v7.1 Runtime (`GNO-MATRIX-ISA-71`): Exact Integer Matrix-Opcode Hierarchical Execution & Independent Pure-Python Oracle."""
from __future__ import annotations

import ctypes
import hashlib
import os
import random
import struct
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

from experiments.v60.oracle_v60 import MASK64, rotl64, splitmix64

OP_SET = 0
OP_ADD_IMM = 1
OP_AXPY = 2
OP_SWAP_ADD = 3
OP_SCALE = 4

MODE_DENSE_MAT = 0
MODE_FUSED_MAT = 1
MODE_SPARSE_DELTA = 2
MODE_AUTO_SELECT = 3

MatOpTuple = Tuple[int, int, int, int, int]


class _GnoV71ResultC(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("state_dim", ctypes.c_uint32),
        ("n_ops", ctypes.c_uint32),
        ("n_batches_applied", ctypes.c_uint32),
        ("elapsed_us", ctypes.c_double),
        ("m_ops_per_sec", ctypes.c_double),
        ("ns_per_op", ctypes.c_double),
        ("state_hash", ctypes.c_uint64),
    ]


_LIB71_CACHE: Optional[ctypes.CDLL] = None
_BUILD71_DIR: Optional[tempfile.TemporaryDirectory] = None


def _load_v71_lib() -> ctypes.CDLL:
    global _LIB71_CACHE, _BUILD71_DIR
    if _LIB71_CACHE is not None:
        return _LIB71_CACHE
    hdr_dir = os.path.dirname(os.path.abspath(__file__))
    c_src = os.path.join(hdr_dir, "v71_kernel.c")
    h_src = os.path.join(hdr_dir, "kernel_abi_v71.h")
    h = hashlib.sha256()
    with open(c_src, "rb") as f:
        h.update(f.read())
    with open(h_src, "rb") as f:
        h.update(f.read())
    key = h.hexdigest()[:12]
    if _BUILD71_DIR is None:
        _BUILD71_DIR = tempfile.TemporaryDirectory(dir=hdr_dir)
    so_path = os.path.join(_BUILD71_DIR.name, f"libgno_v71_{key}.so")
    if not os.path.exists(so_path):
        cmd = [
            "gcc", "-O3", "-march=native", "-std=c11",
            "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
            f"-I{hdr_dir}", c_src, "-o", so_path,
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(so_path)
    lib.gno_v71_run_matrix_isa.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(_GnoV71ResultC),
    ]
    lib.gno_v71_run_matrix_isa.restype = ctypes.c_int
    _LIB71_CACHE = lib
    return lib


def pack_mat_ops(ops: Sequence[MatOpTuple]) -> bytes:
    buf = bytearray(len(ops) * 24)
    for i, (oc, dst, src, coeff, imm) in enumerate(ops):
        struct.pack_into("<BBBBIQQ", buf, i * 24, oc, dst, src, 0, 0, coeff & MASK64, imm & MASK64)
    return bytes(buf)


def generate_v71_matrix_trace(
    state_dim: int,
    n_ops: int,
    seed: int = 7101,
) -> Tuple[List[MatOpTuple], bytes, List[int]]:
    rng = random.Random(seed)
    init_state = [rng.getrandbits(64) for _ in range(state_dim)]
    ops: List[MatOpTuple] = []
    for _ in range(n_ops):
        oc = rng.randrange(5)
        dst = rng.randrange(state_dim)
        src = rng.randrange(state_dim)
        coeff = rng.getrandbits(64)
        imm = rng.getrandbits(64)
        ops.append((oc, dst, src, coeff, imm))
    return ops, pack_mat_ops(ops), init_state


def eval_v71_matrix_oracle(
    ops: Sequence[MatOpTuple],
    init_state: Sequence[int],
    repeat_batches: int = 1,
) -> Tuple[List[int], int]:
    """Independent Pure-Python exact uint64 (mod 2^64) oracle for v7.1 Matrix-ISA."""
    d = len(init_state)
    s = [x & MASK64 for x in init_state]
    for _ in range(repeat_batches):
        for oc, dst, src, coeff, imm in ops:
            dst %= d
            src %= d
            c = coeff & MASK64
            im = imm & MASK64
            if oc == OP_SET:
                s[dst] = im
            elif oc == OP_ADD_IMM:
                s[dst] = (s[dst] + im) & MASK64
            elif oc == OP_AXPY:
                s[dst] = (s[dst] + c * s[src]) & MASK64
            elif oc == OP_SWAP_ADD:
                s[dst] = (s[src] + im) & MASK64
            elif oc == OP_SCALE:
                s[dst] = (c * s[dst] + im) & MASK64
    h = 0x9E3779B97F4A7C15
    for i, val in enumerate(s):
        h ^= splitmix64(((i << 32) ^ rotl64(val, (i & 31) + 1)) & MASK64)
    return s, splitmix64(h & MASK64)


class GnoV71MatrixKernel:
    """Native C11 v7.1 Hierarchical Exact-Integer Matrix-ISA Kernel."""

    def __init__(self) -> None:
        self._lib = _load_v71_lib()

    def run(
        self,
        packed_ops: bytes,
        n_ops: int,
        init_state: Sequence[int],
        mode: int = MODE_AUTO_SELECT,
        repeat_batches: int = 1,
    ) -> Dict[str, Any]:
        d = len(init_state)
        op_buf = ctypes.create_string_buffer(packed_ops, max(len(packed_ops), 1))
        in_arr = (ctypes.c_uint64 * d)(*(x & MASK64 for x in init_state))
        out_arr = (ctypes.c_uint64 * d)()
        res = _GnoV71ResultC()
        rc = self._lib.gno_v71_run_matrix_isa(
            ctypes.cast(op_buf, ctypes.c_void_p),
            int(n_ops),
            in_arr,
            int(d),
            int(mode),
            int(repeat_batches),
            out_arr,
            ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v71_run_matrix_isa failed with code {rc}")
        return {
            "mode_requested": int(res.mode_requested),
            "mode_selected": int(res.mode_selected),
            "state_dim": int(res.state_dim),
            "n_ops": int(res.n_ops),
            "n_batches_applied": int(res.n_batches_applied),
            "elapsed_us": float(res.elapsed_us),
            "m_ops_per_sec": float(res.m_ops_per_sec),
            "ns_per_op": float(res.ns_per_op),
            "state_hash": int(res.state_hash),
            "state": [int(out_arr[i]) for i in range(d)],
        }
