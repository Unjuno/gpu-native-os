"""Python ctypes runtime and independent Pure-Python exact mod-2^64 oracle for v8.5 GNO-SCC-DYADIC-IR."""

from __future__ import annotations

import ctypes
import math
import pathlib
import random
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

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

MODE_DIRECT_DIV = 0
MODE_SIMT_PRED = 1
MODE_MONO_DYADIC = 2
MODE_SCC_DYADIC = 3
MODE_SCC_BUCKET = 4
MODE_AUTO = 5

MODE_NAMES = {
    MODE_DIRECT_DIV: "direct_div",
    MODE_SIMT_PRED: "simt_pred",
    MODE_MONO_DYADIC: "mono_dyadic",
    MODE_SCC_DYADIC: "scc_dyadic",
    MODE_SCC_BUCKET: "scc_bucket",
    MODE_AUTO: "auto",
}


class CInstrV85(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class CCostParamsV85(ctypes.Structure):
    _fields_ = [
        ("w_sq_milli", ctypes.c_uint32),
        ("w_apply_milli", ctypes.c_uint32),
        ("w_gather_milli", ctypes.c_uint32),
        ("max_bucket_u", ctypes.c_uint32),
    ]


class CBenchResultV85(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("active_dim", ctypes.c_uint32),
        ("n_sccs", ctypes.c_uint32),
        ("max_scc_dim", ctypes.c_uint32),
        ("n_reach_blocks", ctypes.c_uint32),
        ("t_max", ctypes.c_uint32),
        ("n_unique_t", ctypes.c_uint32),
        ("sum_t", ctypes.c_uint64),
        ("sum_popcount_t", ctypes.c_uint64),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class GnoV85CostModel:
    w_sq_milli: int = 600
    w_apply_milli: int = 200
    w_gather_milli: int = 250
    max_bucket_u: int = 32

    def to_ctypes(self) -> CCostParamsV85:
        return CCostParamsV85(
            self.w_sq_milli,
            self.w_apply_milli,
            self.w_gather_milli,
            self.max_bucket_u,
        )


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def pure_python_divergent_oracle_hash(
    body: Sequence[Tuple[int, int, int, int]],
    trip_counts: Sequence[int],
    tx_abort_every: int,
    seed: int,
) -> int:
    """Independent Pure-Python exact mod 2^64 per-context divergent scalar oracle."""
    B = len(trip_counts)
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S = [[0] * B for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(B):
            rng, val = _splitmix64(rng)
            row[b] = val
    S[CONST_LANE] = [1] * B
    snap = [row[:] for row in S]

    for b in range(B):
        t = int(trip_counts[b])
        if t == 0:
            continue
        lane = [S[r][b] for r in range(DIM)]
        for _ in range(t):
            for op, dst, src, imm in body:
                if dst >= CONST_LANE:
                    continue
                imm64 = imm & MASK64
                if op == OP_MOV:
                    if src < DIM:
                        lane[dst] = lane[src]
                elif op == OP_ADD:
                    if src < DIM:
                        lane[dst] = (lane[dst] + lane[src]) & MASK64
                elif op == OP_SUB:
                    if src < DIM:
                        lane[dst] = (lane[dst] - lane[src]) & MASK64
                elif op == OP_ADDI:
                    lane[dst] = (lane[dst] + imm64) & MASK64
                elif op == OP_MULI:
                    lane[dst] = (lane[dst] * imm64) & MASK64
                elif op == OP_MAC:
                    if src < DIM:
                        lane[dst] = (lane[dst] + imm64 * lane[src]) & MASK64
                elif op == OP_SWAP:
                    if dst != src and src < CONST_LANE:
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


class GnoV85Runtime:
    """Thin ctypes wrapper around experiments/v85/gno_v85_scc_dyadic.c."""

    def __init__(self, force_rebuild: bool = False) -> None:
        here = pathlib.Path(__file__).resolve().parent
        src = here / "gno_v85_scc_dyadic.c"
        hdr = here / "gno_v85_scc_dyadic.h"
        so = here / "libgno_v85_scc_dyadic.so"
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
        self.lib.gno_v85_default_cost_params.argtypes = [ctypes.POINTER(CCostParamsV85)]
        self.lib.gno_v85_default_cost_params.restype = None
        self.lib.gno_v85_run_divergent_bench.argtypes = [
            ctypes.POINTER(CInstrV85),
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(CCostParamsV85),
            ctypes.POINTER(CBenchResultV85),
        ]
        self.lib.gno_v85_run_divergent_bench.restype = ctypes.c_int

    def default_cost_model(self) -> GnoV85CostModel:
        c = CCostParamsV85()
        self.lib.gno_v85_default_cost_params(ctypes.byref(c))
        return GnoV85CostModel(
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
        cost_model: GnoV85CostModel | None = None,
    ) -> CBenchResultV85:
        n = len(body)
        arr = (CInstrV85 * n)()
        for i, (op, dst, src, imm) in enumerate(body):
            arr[i] = CInstrV85(op, dst, src, 0, imm & MASK64)
        B = len(trip_counts)
        t_arr = (ctypes.c_uint32 * B)(*[int(x) for x in trip_counts])
        out = CBenchResultV85()
        c_ptr = ctypes.byref(cost_model.to_ctypes()) if cost_model is not None else None
        rc = self.lib.gno_v85_run_divergent_bench(
            arr, n, t_arr, B, mode, tx_abort_every, seed, c_ptr, ctypes.byref(out)
        )
        if rc != 0:
            raise RuntimeError(f"gno_v85_run_divergent_bench failed with rc={rc}")
        return out


# ---------------------------------------------------------------------------
# DAG & SCC topology generators (linear/affine loop bodies over Z / 2^64 Z)
# ---------------------------------------------------------------------------

def _permute_prog(
    prog: Sequence[Tuple[int, int, int, int]],
    seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    if seed == 0:
        return list(prog)
    rng = random.Random(seed)
    perm = list(range(CONST_LANE))
    rng.shuffle(perm)
    out = []
    for op, dst, src, imm in prog:
        nd = perm[dst] if dst < CONST_LANE else dst
        ns = perm[src] if src < CONST_LANE else src
        out.append((op, nd, ns, imm))
    return out


def _add_scc_block(
    prog: List[Tuple[int, int, int, int]],
    regs: Sequence[int],
    rng: random.Random,
) -> None:
    k = len(regs)
    for i in range(k):
        r0 = regs[i]
        r1 = regs[(i + 1) % k]
        c_mac = (rng.randrange(1, 17) | 1)
        c_add = rng.getrandbits(32) | 1
        prog.append((OP_MAC, r0, r1, c_mac))
        prog.append((OP_ADDI, r0, 0, c_add))
    if k >= 4:
        prog.append((OP_SWAP, regs[0], regs[k // 2], 0))
        prog.append((OP_SUB, regs[k - 1], regs[0], 0))


def _add_directed_coupling(
    prog: List[Tuple[int, int, int, int]],
    src_regs: Sequence[int],
    dst_regs: Sequence[int],
    rng: random.Random,
    n_edges: int = 2,
) -> None:
    for e in range(n_edges):
        s = src_regs[e % len(src_regs)]
        d = dst_regs[e % len(dst_regs)]
        prog.append((OP_MAC, d, s, (rng.randrange(1, 15) | 1)))


def build_fanout_dag(
    n_leaves: int = 7,
    block_size: int = 8,
    seed: int = 101,
    scramble_seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """1 root SCC feeding n_leaves leaf SCCs (all weakly connected, 1+n_leaves SCCs)."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    root = list(range(0, block_size))
    _add_scc_block(prog, root, rng)
    cursor = block_size
    for _ in range(n_leaves):
        end = min(cursor + block_size, CONST_LANE)
        leaf = list(range(cursor, end))
        if not leaf:
            break
        _add_scc_block(prog, leaf, rng)
        _add_directed_coupling(prog, root, leaf, rng, n_edges=2)
        cursor = end
    return _permute_prog(prog, scramble_seed)


def build_chain_dag(
    n_stages: int = 8,
    block_size: int = 8,
    seed: int = 102,
    scramble_seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """Linear pipeline chain SCC_0 -> SCC_1 -> ... -> SCC_{n_stages-1}."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    blocks: List[List[int]] = []
    cursor = 0
    for _ in range(n_stages):
        end = min(cursor + block_size, CONST_LANE)
        blk = list(range(cursor, end))
        if not blk:
            break
        blocks.append(blk)
        _add_scc_block(prog, blk, rng)
        cursor = end
    for i in range(len(blocks) - 1):
        _add_directed_coupling(prog, blocks[i], blocks[i + 1], rng, n_edges=2)
    return _permute_prog(prog, scramble_seed)


def build_pipelines_dag(
    n_pipes: int = 4,
    block_size: int = 8,
    seed: int = 103,
    scramble_seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """n_pipes disjoint 2-stage directed pipelines (A_i -> B_i)."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    cursor = 0
    for _ in range(n_pipes):
        a_end = min(cursor + block_size, CONST_LANE)
        a = list(range(cursor, a_end))
        cursor = a_end
        b_end = min(cursor + block_size, CONST_LANE)
        b = list(range(cursor, b_end))
        cursor = b_end
        if not a or not b:
            break
        _add_scc_block(prog, a, rng)
        _add_scc_block(prog, b, rng)
        _add_directed_coupling(prog, a, b, rng, n_edges=2)
    return _permute_prog(prog, scramble_seed)


def build_tree_dag(
    seed: int = 104,
    scramble_seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """3-level directed tree: 2 roots -> 2 mid -> 4 leaves (8 SCCs, d=63)."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    sizes = [8, 8, 8, 8, 8, 8, 8, 7]
    blocks: List[List[int]] = []
    c = 0
    for sz in sizes:
        blk = list(range(c, c + sz))
        blocks.append(blk)
        _add_scc_block(prog, blk, rng)
        c += sz
    # 0->2, 1->3, 2->4, 2->5, 3->6, 3->7
    for s, d in [(0, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)]:
        _add_directed_coupling(prog, blocks[s], blocks[d], rng, n_edges=2)
    return _permute_prog(prog, scramble_seed)


def build_wcc_blocks(
    n_blocks: int = 8,
    block_size: int = 8,
    seed: int = 105,
    scramble_seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """Purely block-diagonal disjoint SCCs (no cross-SCC edges)."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    c = 0
    for _ in range(n_blocks):
        end = min(c + block_size, CONST_LANE)
        blk = list(range(c, end))
        if not blk:
            break
        _add_scc_block(prog, blk, rng)
        c = end
    return _permute_prog(prog, scramble_seed)


def build_monolithic_scc(
    dim: int = 63,
    seed: int = 106,
    scramble_seed: int = 0,
) -> List[Tuple[int, int, int, int]]:
    """Single strongly connected component of size dim (adversarial lower bound)."""
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    regs = list(range(min(dim, CONST_LANE)))
    _add_scc_block(prog, regs, rng)
    for i in range(0, len(regs), 3):
        prog.append((OP_MAC, regs[i], regs[(i + 7) % len(regs)], 5))
    return _permute_prog(prog, scramble_seed)


# ---------------------------------------------------------------------------
# Per-context divergent trip-count distribution generators
# ---------------------------------------------------------------------------

def gen_trip_counts(dist_name: str, batch_size: int = 1024, seed: int = 2026) -> List[int]:
    """Generate deterministic per-context divergent trip counts T_b in [0, 65535]."""
    rng = random.Random(seed)
    if dist_name == "tiny_t0_3":
        return [rng.randint(0, 3) for _ in range(batch_size)]
    if dist_name == "prio4_highpop":
        # 4 priority classes with high popcounts: 15 (4b), 63 (6b), 255 (8b), 1023 (10b)
        classes = [15, 63, 255, 1023]
        return [classes[rng.randrange(4)] for _ in range(batch_size)]
    if dist_name == "prio8_highpop":
        classes = [7, 15, 31, 63, 127, 255, 511, 1023]
        return [classes[rng.randrange(8)] for _ in range(batch_size)]
    if dist_name == "bimodal_2_1023":
        # 80% short (2), 20% long high-popcount (1023)
        return [1023 if rng.random() < 0.20 else 2 for _ in range(batch_size)]
    if dist_name == "heavy_tail_5pct":
        # 95% short [1..8], 5% long [512..1024]
        return [
            rng.randint(512, 1024) if rng.random() < 0.05 else rng.randint(1, 8)
            for _ in range(batch_size)
        ]
    if dist_name == "zipf_1_1024":
        # Heavy-tailed Zipf-like discrete distribution in [1, 1024]
        out = []
        for _ in range(batch_size):
            u = rng.random()
            # Pareto / Zipf inverse CDF mapped to [1, 1024]
            val = int(round(1.0 / ((1.0 - u * 0.999) ** 1.15)))
            out.append(max(1, min(1024, val)))
        return out
    if dist_name == "uniform_1_1023":
        return [rng.randint(1, 1023) for _ in range(batch_size)]
    if dist_name == "uniform_0_63":
        return [rng.randint(0, 63) for _ in range(batch_size)]
    if dist_name == "uniform_0_255":
        return [rng.randint(0, 255) for _ in range(batch_size)]
    if dist_name == "sparse_zero_50pct":
        return [0 if rng.random() < 0.5 else rng.randint(1, 511) for _ in range(batch_size)]
    if dist_name == "high_t_4095":
        classes = [1023, 2047, 4095, 8191]
        return [classes[rng.randrange(4)] for _ in range(batch_size)]
    raise ValueError(f"Unknown trip-count distribution: {dist_name}")
