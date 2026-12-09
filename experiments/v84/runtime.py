"""Python ctypes runtime and independent Pure-Python exact mod-2^64 oracle for v8.4 GNO-SCC-TRIANGULAR-IR."""

from __future__ import annotations

import ctypes
import pathlib
import random
import subprocess
from dataclasses import dataclass
from typing import List, Sequence, Tuple

MASK64 = (1 << 64) - 1
DIM = 64
CONST_LANE = 63

OP_MOV = 0
OP_ADD = 1
OP_SUB = 2
OP_ADDI = 3
OP_MULI = 4
OP_MAC = 5
OP_SWAP = 6
OP_LOADI = 7
OP_XOR = 8
OP_SHR = 9
OP_ANDI = 10
OP_CMOV_NZ = 11

MODE_DIRECT = 0
MODE_V83_WCC = 1
MODE_SCC_TRI = 2
MODE_AUTO = 3


class CInstrV84(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class CCostParamsV84(ctypes.Structure):
    _fields_ = [
        ("w_sq_milli", ctypes.c_uint32),
        ("w_apply_milli", ctypes.c_uint32),
        ("w_compile_milli", ctypes.c_uint32),
    ]


class CBenchResultV84(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("iters", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("active_dim", ctypes.c_uint32),
        ("n_sccs", ctypes.c_uint32),
        ("max_scc_dim", ctypes.c_uint32),
        ("n_reach_blocks", ctypes.c_uint32),
        ("n_segments", ctypes.c_uint32),
        ("n_fused_segments", ctypes.c_uint32),
        ("n_gate_skipped", ctypes.c_uint32),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class GnoV84CostModel:
    w_sq_milli: int = 1800
    w_apply_milli: int = 650
    w_compile_milli: int = 600

    def to_ctypes(self) -> CCostParamsV84:
        return CCostParamsV84(self.w_sq_milli, self.w_apply_milli, self.w_compile_milli)


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def pure_python_oracle_hash(
    prog: Sequence[Tuple[int, int, int, int]],
    iters: int,
    batch_size: int,
    tx_abort_every: int,
    seed: int,
) -> int:
    """Independent Pure-Python exact mod 2^64 scalar oracle."""
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S = [[0] * batch_size for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(batch_size):
            rng, val = _splitmix64(rng)
            row[b] = val
    S[CONST_LANE] = [1] * batch_size
    snap = [row[:] for row in S]

    for _ in range(iters):
        for op, dst, src, imm in prog:
            if dst >= CONST_LANE:
                continue
            imm64 = imm & MASK64
            rd = S[dst]
            if op == OP_MOV:
                if dst != src and src < DIM:
                    S[dst] = S[src][:]
            elif op == OP_ADD:
                if src < DIM:
                    rs = S[src]
                    for b in range(batch_size):
                        rd[b] = (rd[b] + rs[b]) & MASK64
            elif op == OP_SUB:
                if src < DIM:
                    rs = S[src]
                    for b in range(batch_size):
                        rd[b] = (rd[b] - rs[b]) & MASK64
            elif op == OP_ADDI:
                for b in range(batch_size):
                    rd[b] = (rd[b] + imm64) & MASK64
            elif op == OP_MULI:
                for b in range(batch_size):
                    rd[b] = (rd[b] * imm64) & MASK64
            elif op == OP_MAC:
                if src < DIM:
                    rs = S[src]
                    for b in range(batch_size):
                        rd[b] = (rd[b] + imm64 * rs[b]) & MASK64
            elif op == OP_SWAP:
                if dst != src and src < CONST_LANE:
                    rs = S[src]
                    for b in range(batch_size):
                        rd[b], rs[b] = rs[b], rd[b]
            elif op == OP_LOADI:
                for b in range(batch_size):
                    rd[b] = imm64
            elif op == OP_XOR:
                if src < DIM:
                    rs = S[src]
                    for b in range(batch_size):
                        rd[b] ^= rs[b]
            elif op == OP_SHR:
                sh = imm64 & 63
                for b in range(batch_size):
                    rd[b] >>= sh
            elif op == OP_ANDI:
                for b in range(batch_size):
                    rd[b] &= imm64
            elif op == OP_CMOV_NZ:
                if src < DIM:
                    rs = S[src]
                    for b in range(batch_size):
                        if rs[b] != 0:
                            rd[b] = imm64

    if tx_abort_every > 0:
        for b in range(0, batch_size, tx_abort_every):
            for r in range(DIM):
                S[r][b] = snap[r][b]

    x = 0
    for r in range(DIM):
        for val in S[r]:
            x ^= (val + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64
    return x


class GnoV84Runtime:
    """Compiles and wraps libgno_v84_scc_ir.so."""

    def __init__(self, force_rebuild: bool = False) -> None:
        base = pathlib.Path(__file__).resolve().parent
        src = base / "gno_v84_scc_ir.c"
        so = base / "libgno_v84_scc_ir.so"
        if force_rebuild or not so.exists() or src.stat().st_mtime > so.stat().st_mtime:
            cmd = [
                "gcc",
                "-O3",
                "-march=native",
                "-shared",
                "-fPIC",
                "-Wall",
                "-Wextra",
                "-Werror",
                str(src),
                "-o",
                str(so),
            ]
            subprocess.run(cmd, check=True)
        self._lib = ctypes.CDLL(str(so))
        self._lib.gno_v84_run_loop_bench.argtypes = [
            ctypes.POINTER(CInstrV84),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CCostParamsV84),
            ctypes.POINTER(CBenchResultV84),
        ]
        self._lib.gno_v84_run_loop_bench.restype = ctypes.c_int

        self._lib.gno_v84_run_mixed_ir_bench.argtypes = [
            ctypes.POINTER(CInstrV84),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CCostParamsV84),
            ctypes.POINTER(CBenchResultV84),
        ]
        self._lib.gno_v84_run_mixed_ir_bench.restype = ctypes.c_int

    @staticmethod
    def _pack(prog: Sequence[Tuple[int, int, int, int]]) -> ctypes.Array:
        arr = (CInstrV84 * len(prog))()
        for i, (op, dst, src, imm) in enumerate(prog):
            arr[i] = CInstrV84(op, dst, src, 0, imm & MASK64)
        return arr

    def run_loop(
        self,
        prog: Sequence[Tuple[int, int, int, int]],
        iters: int,
        batch_size: int,
        mode: int,
        tx_abort_every: int = 10,
        seed: int = 42,
        cost_model: GnoV84CostModel | None = None,
    ) -> CBenchResultV84:
        arr = self._pack(prog)
        res = CBenchResultV84()
        cp = cost_model.to_ctypes() if cost_model is not None else None
        cp_ptr = ctypes.byref(cp) if cp is not None else None
        rc = self._lib.gno_v84_run_loop_bench(
            arr, len(prog), iters, batch_size, mode, tx_abort_every, seed, cp_ptr, ctypes.byref(res)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v84_run_loop_bench failed with rc={rc}")
        return res

    def run_mixed_ir(
        self,
        prog: Sequence[Tuple[int, int, int, int]],
        batch_size: int,
        mode: int,
        tx_abort_every: int = 10,
        seed: int = 42,
        cost_model: GnoV84CostModel | None = None,
    ) -> CBenchResultV84:
        arr = self._pack(prog)
        res = CBenchResultV84()
        cp = cost_model.to_ctypes() if cost_model is not None else None
        cp_ptr = ctypes.byref(cp) if cp is not None else None
        rc = self._lib.gno_v84_run_mixed_ir_bench(
            arr, len(prog), batch_size, mode, tx_abort_every, seed, cp_ptr, ctypes.byref(res)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v84_run_mixed_ir_bench failed with rc={rc}")
        return res


def _scrambled_partition(sizes: Sequence[int], seed: int) -> List[List[int]]:
    rng = random.Random(seed)
    regs = list(range(sum(sizes)))
    rng.shuffle(regs)
    groups: List[List[int]] = []
    pos = 0
    for sz in sizes:
        groups.append(regs[pos : pos + sz])
        pos += sz
    return groups


def make_directed_dag_loop(
    scc_sizes: Sequence[int],
    dag_edges: Sequence[Tuple[int, int]],
    n_instr: int = 128,
    seed: int = 100,
) -> List[Tuple[int, int, int, int]]:
    """Build a scrambled multi-SCC affine loop with exact directed condensation DAG edges (u -> v)."""
    rng = random.Random(seed)
    groups = _scrambled_partition(scc_sizes, seed)
    prog: List[Tuple[int, int, int, int]] = []

    # 1. Establish internal SCC cycles so each group is a single strongly connected component
    for g in groups:
        sz = len(g)
        if sz == 1:
            prog.append((OP_MULI, g[0], 0, (rng.randrange(1, 1000) | 1)))
            prog.append((OP_ADDI, g[0], 0, rng.randrange(1, 1000)))
        else:
            for i in range(sz):
                dst = g[i]
                src = g[(i + 1) % sz]
                prog.append((OP_MAC, dst, src, (rng.randrange(1, 50) | 1)))

    # 2. Add directed one-way cross-SCC edges (u -> v: v reads from u)
    for u, v in dag_edges:
        gu, gv = groups[u], groups[v]
        src = rng.choice(gu)
        dst = rng.choice(gv)
        prog.append((OP_MAC, dst, src, (rng.randrange(1, 50) | 1)))

    # 3. Pad to n_instr with intra-SCC and valid DAG-consistent cross-SCC ops
    while len(prog) < n_instr:
        if dag_edges and rng.random() < 0.25:
            u, v = rng.choice(dag_edges)
            dst = rng.choice(groups[v])
            src = rng.choice(groups[u])
            op = rng.choice([OP_ADD, OP_SUB, OP_MAC])
            imm = (rng.randrange(1, 100) | 1) if op == OP_MAC else 0
            prog.append((op, dst, src, imm))
        else:
            g = rng.choice(groups)
            dst = rng.choice(g)
            src = rng.choice(g)
            op = rng.choice([OP_ADD, OP_SUB, OP_ADDI, OP_MULI, OP_MAC])
            imm = (rng.randrange(1, 100) | 1) if op in (OP_ADDI, OP_MULI, OP_MAC) else 0
            prog.append((op, dst, src, imm))

    return prog[:n_instr]


def make_mixed_dag_program(
    scc_sizes: Sequence[int],
    dag_edges: Sequence[Tuple[int, int]],
    span_len: int,
    n_spans: int,
    seed: int = 200,
) -> List[Tuple[int, int, int, int]]:
    """Mixed linear/non-linear IR with directed multi-SCC linear spans separated by XOR/SHR barriers."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    for s in range(n_spans):
        prog.extend(make_directed_dag_loop(scc_sizes, dag_edges, n_instr=span_len, seed=seed + s * 31))
        for b in range(4):
            r0 = rng.randrange(0, sum(scc_sizes))
            r1 = rng.randrange(0, sum(scc_sizes))
            prog.append((OP_XOR, r0, r1, 0))
            prog.append((OP_SHR, r0, 0, rng.randrange(1, 5)))
    return prog
