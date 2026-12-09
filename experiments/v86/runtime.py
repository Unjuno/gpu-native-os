"""Python ctypes runtime and independent Pure-Python exact mod-2^64 oracle for v8.6 GNO-SCC-HYBRID4-IR."""

from __future__ import annotations

import ctypes
import pathlib
import random
import subprocess
from dataclasses import dataclass
from typing import List, Sequence, Tuple

from experiments.v85.runtime import (
    CONST_LANE,
    DIM,
    MASK64,
    OP_ADDI,
    OP_ADD,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_SUB,
    OP_SWAP,
    _splitmix64,
    build_chain_dag,
    build_fanout_dag,
    build_monolithic_scc,
    build_pipelines_dag,
    build_tree_dag,
    build_wcc_blocks,
    gen_trip_counts,
)

OP_XOR = 8
OP_SHR = 9
OP_ANDI = 10
OP_CMOV_NZ = 11

MODE_DIRECT_DIV = 0
MODE_SIMT_PRED = 1
MODE_MONO_DYADIC = 2
MODE_SCC_DYADIC = 3
MODE_SCC_BUCKET = 4
MODE_AUTO3_V85 = 5
MODE_AUTO4 = 6

MODE_NAMES = {
    MODE_DIRECT_DIV: "direct_div",
    MODE_SIMT_PRED: "simt_pred",
    MODE_MONO_DYADIC: "mono_dyadic",
    MODE_SCC_DYADIC: "scc_dyadic",
    MODE_SCC_BUCKET: "scc_bucket",
    MODE_AUTO3_V85: "auto3_v85",
    MODE_AUTO4: "auto4",
}

SEG_LINEAR_DIV_LOOP = 0
SEG_NONLINEAR_BARRIER = 1


class CInstrV86(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class CSegmentV86(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("instr_offset", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("trip_offset", ctypes.c_uint32),
    ]


class CCostParamsV86(ctypes.Structure):
    _fields_ = [
        ("w_simt_milli", ctypes.c_uint32),
        ("w_sq_milli", ctypes.c_uint32),
        ("w_apply_milli", ctypes.c_uint32),
        ("w_gather_milli", ctypes.c_uint32),
        ("max_bucket_u", ctypes.c_uint32),
    ]


class CBenchResultV86(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_segments", ctypes.c_uint32),
        ("n_linear_segments", ctypes.c_uint32),
        ("n_tier_direct", ctypes.c_uint32),
        ("n_tier_simt", ctypes.c_uint32),
        ("n_tier_dyadic", ctypes.c_uint32),
        ("n_tier_bucket", ctypes.c_uint32),
        ("n_instr_total", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("active_dim", ctypes.c_uint32),
        ("n_sccs", ctypes.c_uint32),
        ("max_scc_dim", ctypes.c_uint32),
        ("n_reach_blocks", ctypes.c_uint32),
        ("t_max", ctypes.c_uint32),
        ("n_unique_t", ctypes.c_uint32),
        ("sum_eff_ops", ctypes.c_uint64),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class GnoV86CostModel:
    w_simt_milli: int = 125
    w_sq_milli: int = 600
    w_apply_milli: int = 200
    w_gather_milli: int = 250
    max_bucket_u: int = 32

    def to_ctypes(self) -> CCostParamsV86:
        return CCostParamsV86(
            self.w_simt_milli,
            self.w_sq_milli,
            self.w_apply_milli,
            self.w_gather_milli,
            self.max_bucket_u,
        )


def pure_python_mixed_oracle_hash(
    segments: Sequence[Tuple[int, Sequence[Tuple[int, int, int, int]], Sequence[int] | None]],
    batch_size: int,
    tx_abort_every: int,
    seed: int,
) -> int:
    """Independent Pure-Python exact mod 2^64 oracle for mixed linear/non-linear divergent programs."""
    B = batch_size
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S = [[0] * B for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(B):
            rng, val = _splitmix64(rng)
            row[b] = val
    S[CONST_LANE] = [1] * B
    snap = [row[:] for row in S]

    for kind, body, trips in segments:
        if kind == SEG_NONLINEAR_BARRIER:
            for op, dst, src, imm in body:
                if dst >= CONST_LANE:
                    continue
                imm64 = imm & MASK64
                rd = S[dst]
                if op == OP_XOR and src < DIM:
                    rs = S[src]
                    for b in range(B):
                        rd[b] ^= rs[b]
                elif op == OP_SHR:
                    sh = imm64 & 63
                    for b in range(B):
                        rd[b] >>= sh
                elif op == OP_ANDI:
                    for b in range(B):
                        rd[b] &= imm64
                elif op == OP_CMOV_NZ and src < DIM:
                    rs = S[src]
                    for b in range(B):
                        if rs[b] != 0:
                            rd[b] = imm64
                elif op == OP_ADD and src < DIM:
                    rs = S[src]
                    for b in range(B):
                        rd[b] = (rd[b] + rs[b]) & MASK64
                elif op == OP_ADDI:
                    for b in range(B):
                        rd[b] = (rd[b] + imm64) & MASK64
                elif op == OP_MOV and src < DIM:
                    S[dst] = S[src][:]
                elif op == OP_LOADI:
                    for b in range(B):
                        rd[b] = imm64
        else:
            assert trips is not None and len(trips) == B
            for b in range(B):
                t = int(trips[b])
                if t == 0:
                    continue
                lane = [S[r][b] for r in range(DIM)]
                for _ in range(t):
                    for op, dst, src, imm in body:
                        if dst >= CONST_LANE:
                            continue
                        imm64 = imm & MASK64
                        if op == OP_MOV and src < DIM:
                            lane[dst] = lane[src]
                        elif op == OP_ADD and src < DIM:
                            lane[dst] = (lane[dst] + lane[src]) & MASK64
                        elif op == OP_SUB and src < DIM:
                            lane[dst] = (lane[dst] - lane[src]) & MASK64
                        elif op == OP_ADDI:
                            lane[dst] = (lane[dst] + imm64) & MASK64
                        elif op == OP_MULI:
                            lane[dst] = (lane[dst] * imm64) & MASK64
                        elif op == OP_MAC and src < DIM:
                            lane[dst] = (lane[dst] + imm64 * lane[src]) & MASK64
                        elif op == OP_SWAP and dst != src and src < CONST_LANE:
                            lane[dst], lane[src] = lane[src], lane[dst]
                        elif op == OP_LOADI:
                            lane[dst] = imm64
                for r in range(CONST_LANE):
                    S[r][b] = lane[r]

    if tx_abort_every > 0:
        for b in range(0, B, tx_abort_every):
            for r in range(CONST_LANE):
                S[r][b] = snap[r][b]

    x = 0
    for r in range(DIM):
        row = S[r]
        for b in range(B):
            x ^= (row[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64
    return x


class GnoV86Runtime:
    """Thin ctypes wrapper around experiments/v86/gno_v86_scc_hybrid4.c."""

    def __init__(self, force_rebuild: bool = False) -> None:
        here = pathlib.Path(__file__).resolve().parent
        src = here / "gno_v86_scc_hybrid4.c"
        hdr = here / "gno_v86_scc_hybrid4.h"
        so = here / "libgno_v86_scc_hybrid4.so"
        need_build = force_rebuild or (not so.exists()) or (
            max(src.stat().st_mtime, hdr.stat().st_mtime) > so.stat().st_mtime
        )
        if need_build:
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
        self.lib = ctypes.CDLL(str(so))
        self.lib.gno_v86_default_cost_params.argtypes = [ctypes.POINTER(CCostParamsV86)]
        self.lib.gno_v86_default_cost_params.restype = None
        self.lib.gno_v86_run_divergent_bench.argtypes = [
            ctypes.POINTER(CInstrV86),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CCostParamsV86),
            ctypes.POINTER(CBenchResultV86),
        ]
        self.lib.gno_v86_run_divergent_bench.restype = ctypes.c_int
        self.lib.gno_v86_run_mixed_program.argtypes = [
            ctypes.POINTER(CInstrV86),
            ctypes.c_uint32,
            ctypes.POINTER(CSegmentV86),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CCostParamsV86),
            ctypes.POINTER(CBenchResultV86),
        ]
        self.lib.gno_v86_run_mixed_program.restype = ctypes.c_int

    def default_cost_model(self) -> GnoV86CostModel:
        c = CCostParamsV86()
        self.lib.gno_v86_default_cost_params(ctypes.byref(c))
        return GnoV86CostModel(
            w_simt_milli=int(c.w_simt_milli),
            w_sq_milli=int(c.w_sq_milli),
            w_apply_milli=int(c.w_apply_milli),
            w_gather_milli=int(c.w_gather_milli),
            max_bucket_u=int(c.max_bucket_u),
        )

    def run_divergent_bench(
        self,
        body: Sequence[Tuple[int, int, int, int]],
        trip_counts: Sequence[int],
        mode: int,
        tx_abort_every: int = 10,
        seed: int = 42,
        cost_model: GnoV86CostModel | None = None,
    ) -> CBenchResultV86:
        n = len(body)
        arr = (CInstrV86 * n)()
        for i, (op, dst, src, imm) in enumerate(body):
            arr[i] = CInstrV86(op, dst, src, 0, imm & MASK64)
        B = len(trip_counts)
        t_arr = (ctypes.c_uint32 * B)(*[int(x) for x in trip_counts])
        out = CBenchResultV86()
        c_ptr = ctypes.byref(cost_model.to_ctypes()) if cost_model is not None else None
        rc = self.lib.gno_v86_run_divergent_bench(
            arr, n, t_arr, B, mode, tx_abort_every, seed, c_ptr, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v86_run_divergent_bench failed with rc={rc}")
        return out

    def run_mixed_program(
        self,
        segments: Sequence[Tuple[int, Sequence[Tuple[int, int, int, int]], Sequence[int] | None]],
        batch_size: int,
        mode: int,
        tx_abort_every: int = 10,
        seed: int = 42,
        cost_model: GnoV86CostModel | None = None,
    ) -> CBenchResultV86:
        flat_instrs: List[Tuple[int, int, int, int]] = []
        flat_trips: List[int] = []
        c_segs = (CSegmentV86 * len(segments))()
        for idx, (kind, body, trips) in enumerate(segments):
            ioff = len(flat_instrs)
            flat_instrs.extend(body)
            toff = len(flat_trips)
            if kind == SEG_LINEAR_DIV_LOOP:
                assert trips is not None and len(trips) == batch_size
                flat_trips.extend(int(x) for x in trips)
            c_segs[idx] = CSegmentV86(kind, ioff, len(body), toff)

        n_tot = len(flat_instrs)
        arr = (CInstrV86 * n_tot)()
        for i, (op, dst, src, imm) in enumerate(flat_instrs):
            arr[i] = CInstrV86(op, dst, src, 0, imm & MASK64)

        t_arr = (ctypes.c_uint32 * max(1, len(flat_trips)))(*flat_trips) if flat_trips else (ctypes.c_uint32 * 1)(0)
        out = CBenchResultV86()
        c_ptr = ctypes.byref(cost_model.to_ctypes()) if cost_model is not None else None
        rc = self.lib.gno_v86_run_mixed_program(
            arr,
            n_tot,
            c_segs,
            len(segments),
            t_arr,
            batch_size,
            mode,
            tx_abort_every,
            seed,
            c_ptr,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v86_run_mixed_program failed with rc={rc}")
        return out


def build_nonlinear_barrier(n_ops: int = 24, seed: int = 900) -> List[Tuple[int, int, int, int]]:
    """Generate an exact 64-bit non-linear barrier (XOR, SHR, ANDI, CMOV_NZ)."""
    rng = random.Random(seed)
    ops: List[Tuple[int, int, int, int]] = []
    for i in range(n_ops):
        d = (i * 5) % CONST_LANE
        s = (i * 5 + 3) % CONST_LANE
        kind = i % 4
        if kind == 0:
            ops.append((OP_XOR, d, s, 0))
        elif kind == 1:
            ops.append((OP_SHR, d, 0, rng.randint(1, 7)))
        elif kind == 2:
            ops.append((OP_ANDI, d, 0, 0x00FFFFFFFFFFFFFF))
        else:
            ops.append((OP_CMOV_NZ, d, s, rng.getrandbits(32) | 1))
    return ops


def build_mixed_os_program(
    topo_name: str,
    batch_size: int = 1024,
    seed: int = 7000,
) -> List[Tuple[int, Sequence[Tuple[int, int, int, int]], Sequence[int] | None]]:
    """Build a realistic 5-segment mixed OS kernel:
    [0] Linear divergent setup loop (tiny_t0_3 -> ideal for simt_pred!)
    [1] Non-linear barrier (XOR/SHR/ANDI/CMOV_NZ)
    [2] Linear divergent priority-class scheduler loop (prio4_highpop -> ideal for scc_bucket!)
    [3] Non-linear barrier (XOR/SHR/ANDI/CMOV_NZ)
    [4] Linear divergent heavy-tail/uniform worker loop (uniform_1_1023 -> ideal for scc_dyadic!)
    """
    if topo_name == "fanout_mixed":
        b0 = build_fanout_dag(7, 8, seed=seed + 1, scramble_seed=seed + 11)
        b2 = build_fanout_dag(7, 8, seed=seed + 2, scramble_seed=seed + 12)
        b4 = build_fanout_dag(7, 8, seed=seed + 3, scramble_seed=seed + 13)
    elif topo_name == "pipelines_mixed":
        b0 = build_pipelines_dag(4, 8, seed=seed + 1, scramble_seed=seed + 21)
        b2 = build_pipelines_dag(4, 8, seed=seed + 2, scramble_seed=seed + 22)
        b4 = build_pipelines_dag(4, 8, seed=seed + 3, scramble_seed=seed + 23)
    elif topo_name == "wcc_mixed":
        b0 = build_wcc_blocks(8, 8, seed=seed + 1, scramble_seed=seed + 31)
        b2 = build_wcc_blocks(8, 8, seed=seed + 2, scramble_seed=seed + 32)
        b4 = build_wcc_blocks(8, 8, seed=seed + 3, scramble_seed=seed + 33)
    elif topo_name == "chain_mixed":
        b0 = build_chain_dag(8, 8, seed=seed + 1, scramble_seed=seed + 41)
        b2 = build_chain_dag(8, 8, seed=seed + 2, scramble_seed=seed + 42)
        b4 = build_chain_dag(8, 8, seed=seed + 3, scramble_seed=seed + 43)
    elif topo_name == "mono_mixed":
        b0 = build_monolithic_scc(63, seed=seed + 1, scramble_seed=seed + 51)
        b2 = build_monolithic_scc(63, seed=seed + 2, scramble_seed=seed + 52)
        b4 = build_monolithic_scc(63, seed=seed + 3, scramble_seed=seed + 53)
    elif topo_name == "mono_short_barrier_heavy":
        b0 = build_monolithic_scc(63, seed=seed + 1, scramble_seed=seed + 61)
        b2 = build_monolithic_scc(63, seed=seed + 2, scramble_seed=seed + 62)
        return [
            (SEG_LINEAR_DIV_LOOP, b0, gen_trip_counts("tiny_t0_3", batch_size, seed + 101)),
            (SEG_NONLINEAR_BARRIER, build_nonlinear_barrier(64, seed + 201), None),
            (SEG_LINEAR_DIV_LOOP, b2, gen_trip_counts("tiny_t0_3", batch_size, seed + 102)),
            (SEG_NONLINEAR_BARRIER, build_nonlinear_barrier(64, seed + 202), None),
        ]
    else:
        raise ValueError(f"Unknown mixed program: {topo_name}")

    return [
        (SEG_LINEAR_DIV_LOOP, b0, gen_trip_counts("tiny_t0_3", batch_size, seed + 101)),
        (SEG_NONLINEAR_BARRIER, build_nonlinear_barrier(24, seed + 201), None),
        (SEG_LINEAR_DIV_LOOP, b2, gen_trip_counts("prio4_highpop", batch_size, seed + 102)),
        (SEG_NONLINEAR_BARRIER, build_nonlinear_barrier(24, seed + 202), None),
        (SEG_LINEAR_DIV_LOOP, b4, gen_trip_counts("uniform_1_1023", batch_size, seed + 103)),
    ]
