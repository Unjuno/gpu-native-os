"""Python runtime, ctypes ABI bindings, independent Pure-Python exact mod 2^64
divergent scalar ISA oracle, trip-count distribution generators, and CUDA
reference megakernel emitter for v8.2 GNO-DIVERGENT-TENSOR-ISA.
"""

from __future__ import annotations

import ctypes
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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

MODE_SCALAR_DIV = 0
MODE_SIMT_PRED = 1
MODE_DYADIC_MASKED = 2
MODE_DYADIC_COMPACT = 3
MODE_BUCKET_UNIQUE = 4
MODE_AUTO = 5

MODE_NAMES = {
    MODE_SCALAR_DIV: "scalar_div",
    MODE_SIMT_PRED: "simt_pred",
    MODE_DYADIC_MASKED: "dyadic_masked",
    MODE_DYADIC_COMPACT: "dyadic_compact",
    MODE_BUCKET_UNIQUE: "bucket_unique",
    MODE_AUTO: "auto",
}


class GnoV82Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV82Policy(ctypes.Structure):
    _fields_ = [
        ("density_thresh_permille", ctypes.c_uint32),
        ("compact_thresh_permille", ctypes.c_uint32),
        ("bucket_max_unique", ctypes.c_uint32),
        ("min_mean_t_for_dyadic", ctypes.c_uint32),
        ("delta_rollback", ctypes.c_uint32),
    ]


class GnoV82BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("t_max", ctypes.c_uint32),
        ("n_unique_t", ctypes.c_uint32),
        ("n_dyadic_bits", ctypes.c_uint32),
        ("mat_muls_basis", ctypes.c_uint32),
        ("dirty_regs", ctypes.c_uint32),
        ("mean_t", ctypes.c_double),
        ("eff_passes", ctypes.c_double),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("tx_abort_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
        ("tx_aborted", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class PolicyV82:
    density_thresh_permille: int = 350
    compact_thresh_permille: int = 650
    bucket_max_unique: int = 8
    min_mean_t_for_dyadic: int = 4
    delta_rollback: int = 1

    def to_c(self) -> GnoV82Policy:
        return GnoV82Policy(
            density_thresh_permille=self.density_thresh_permille,
            compact_thresh_permille=self.compact_thresh_permille,
            bucket_max_unique=self.bucket_max_unique,
            min_mean_t_for_dyadic=self.min_mean_t_for_dyadic,
            delta_rollback=self.delta_rollback,
        )


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def build_and_load_lib_v82(extra_cflags: Sequence[str] = ("-march=native",), tag: str = "native") -> ctypes.CDLL:
    if tag in _LIB_CACHE:
        return _LIB_CACHE[tag]

    here = Path(__file__).resolve().parent
    src = here / "gno_v82_divergent_isa.c"
    build_dir = here / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"libgno_v82_{tag}.so"

    cmd = [
        "gcc",
        "-O3",
        "-std=c11",
        "-fPIC",
        "-shared",
        "-Wall",
        "-Wextra",
        "-Werror",
        *extra_cflags,
        str(src),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    lib = ctypes.CDLL(str(so_path))
    lib.gno_v82_run_divergent.argtypes = [
        ctypes.POINTER(GnoV82Instr),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV82Policy),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV82BenchResult),
    ]
    lib.gno_v82_run_divergent.restype = ctypes.c_int
    _LIB_CACHE[tag] = lib
    return lib


def run_v82_divergent(
    instrs: Sequence[Tuple[int, int, int, int]],
    trip_counts: Sequence[int],
    mode: int = MODE_AUTO,
    policy: Optional[PolicyV82] = None,
    tx_abort_every: int = 10,
    seed: int = 42,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV82BenchResult:
    if lib is None:
        lib = build_and_load_lib_v82()
    prog = (GnoV82Instr * len(instrs))()
    for i, (op, dst, src, imm) in enumerate(instrs):
        prog[i].op = op & 0xFF
        prog[i].dst = dst & 0xFF
        prog[i].src = src & 0xFF
        prog[i].pad = 0
        prog[i].imm = imm & MASK64

    tc = (ctypes.c_uint32 * len(trip_counts))(*[t & 0xFFFFFFFF for t in trip_counts])
    c_pol = (policy or PolicyV82()).to_c()
    res = GnoV82BenchResult()
    rc = lib.gno_v82_run_divergent(
        prog,
        len(instrs),
        tc,
        len(trip_counts),
        mode,
        ctypes.byref(c_pol),
        tx_abort_every,
        seed,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v82_run_divergent failed with rc={rc}")
    return res


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def reference_exec_divergent_python(
    instrs: Sequence[Tuple[int, int, int, int]],
    trip_counts: Sequence[int],
    tx_abort_every: int = 10,
    seed: int = 42,
) -> int:
    """Independent Pure-Python exact mod 2^64 divergent scalar ISA oracle."""
    B = len(trip_counts)
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S: List[List[int]] = [[0] * B for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(B):
            rng, v = _splitmix64(rng)
            row[b] = v
    S[CONST_LANE] = [1] * B

    snap = [row[:] for row in S] if tx_abort_every > 0 else None

    for b in range(B):
        T = trip_counts[b]
        if T == 0:
            continue
        reg = [S[r][b] for r in range(DIM)]
        for _ in range(T):
            for op, dst, src, imm in instrs:
                imm &= MASK64
                if dst >= CONST_LANE:
                    continue
                if op == OP_MOV:
                    if src < DIM:
                        reg[dst] = reg[src]
                elif op == OP_ADD:
                    if src < DIM:
                        reg[dst] = (reg[dst] + reg[src]) & MASK64
                elif op == OP_SUB:
                    if src < DIM:
                        reg[dst] = (reg[dst] - reg[src]) & MASK64
                elif op == OP_ADDI:
                    reg[dst] = (reg[dst] + imm) & MASK64
                elif op == OP_MULI:
                    reg[dst] = (reg[dst] * imm) & MASK64
                elif op == OP_MAC:
                    if src < DIM:
                        reg[dst] = (reg[dst] + imm * reg[src]) & MASK64
                elif op == OP_SWAP:
                    if src < CONST_LANE and src != dst:
                        reg[dst], reg[src] = reg[src], reg[dst]
                elif op == OP_LOADI:
                    reg[dst] = imm
        for r in range(CONST_LANE):
            S[r][b] = reg[r]

    if tx_abort_every > 0 and snap is not None:
        for b in range(0, B, tx_abort_every):
            for r in range(DIM):
                S[r][b] = snap[r][b]

    x = 0
    for r in range(DIM):
        row = S[r]
        for b in range(B):
            x = (x ^ ((row[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    return x


def gen_affine_body(n_instr: int, active_regs: int = 16, seed: int = 100) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    reg_hi = max(2, min(CONST_LANE, active_regs))
    for _ in range(n_instr):
        op = rng.choices(
            [OP_ADD, OP_SUB, OP_ADDI, OP_MULI, OP_MAC, OP_SWAP, OP_MOV, OP_LOADI],
            weights=[24, 16, 12, 10, 26, 6, 4, 2],
            k=1,
        )[0]
        dst = rng.randrange(reg_hi)
        src = rng.randrange(reg_hi)
        if op in (OP_ADD, OP_SUB, OP_MAC, OP_SWAP, OP_MOV) and src == dst:
            src = (dst + 1) % reg_hi
        imm = (rng.getrandbits(64) | 1) if op in (OP_MULI, OP_MAC) else rng.getrandbits(64)
        prog.append((op, dst, src, imm))
    return prog


# Trip-count distribution generators modeling realistic divergent OS workloads
def gen_trips_heavy_tail(B: int, tail_frac: float = 0.05, short_hi: int = 4, tail_lo: int = 128, tail_hi: int = 255, seed: int = 1) -> List[int]:
    rng = random.Random(seed)
    return [
        rng.randint(tail_lo, tail_hi) if rng.random() < tail_frac else rng.randint(1, short_hi)
        for _ in range(B)
    ]


def gen_trips_zipf(B: int, t_max: int = 255, alpha: float = 1.6, seed: int = 2) -> List[int]:
    rng = random.Random(seed)
    weights = [1.0 / ((k + 1) ** alpha) for k in range(t_max + 1)]
    return rng.choices(range(t_max + 1), weights=weights, k=B)


def gen_trips_uniform(B: int, t_lo: int = 0, t_hi: int = 255, seed: int = 3) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(t_lo, t_hi) for _ in range(B)]


def gen_trips_quantized_classes(B: int, classes: Sequence[int], weights: Sequence[float], seed: int = 4) -> List[int]:
    rng = random.Random(seed)
    return rng.choices(list(classes), weights=list(weights), k=B)


CUDA_V82_DIVERGENT_MEGAKERNEL = r'''// GNO-DIVERGENT-TENSOR-ISA v8.2 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Reference artifact only; physical_gpu_ready = false in CPU-only sandbox.
//
// Eliminates SIMT warp divergence for data-dependent per-thread affine loop trip
// counts T_b by precomputing the dyadic power basis P_j = M^(2^j) mod 2^64
// (j = 0..L-1) and executing warp-level predicated binary exponentiation in
// O(log T_max) matrix steps instead of O(T_max) divergent scalar steps.

#include <stdint.h>

#define GNO_V82_DIM        64u
#define GNO_V82_CONST_LANE 63u

extern "C" __global__ void gno_v82_dyadic_divergent_megakernel(
    uint64_t *__restrict__ S_global,         // [64][B] SoA task states
    const uint64_t *__restrict__ P_basis,    // [L][64][64] dyadic powers M^(2^j)
    const uint32_t *__restrict__ trip_counts,
    uint32_t n_bits,
    uint32_t batch_size
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    uint32_t T = trip_counts[tid];
    if (T == 0u) return;

    uint64_t reg[GNO_V82_DIM];
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V82_DIM; r++) {
        reg[r] = S_global[(size_t)r * batch_size + tid];
    }

    for (uint32_t j = 0u; j < n_bits; j++) {
        uint32_t active = (T >> j) & 1u;
        // Warp-level early skip if no lane in the warp has bit j set
        if (__all_sync(0xFFFFFFFFu, active == 0u)) continue;
        if (active) {
            const uint64_t *Pj = P_basis + (size_t)j * GNO_V82_DIM * GNO_V82_DIM;
            uint64_t nxt[GNO_V82_DIM];
            for (uint32_t r = 0u; r < GNO_V82_DIM; r++) {
                uint64_t acc = 0ULL;
                const uint64_t *row = Pj + r * GNO_V82_DIM;
                for (uint32_t c = 0u; c < GNO_V82_DIM; c++) {
                    acc += row[c] * reg[c];
                }
                nxt[r] = acc;
            }
            #pragma unroll
            for (uint32_t r = 0u; r < GNO_V82_DIM; r++) reg[r] = nxt[r];
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V82_CONST_LANE; r++) {
        S_global[(size_t)r * batch_size + tid] = reg[r];
    }
}
'''


def emit_cuda_v82_megakernel(out_path: Optional[Path] = None) -> Path:
    if out_path is None:
        out_path = Path(__file__).resolve().parent / "gno_v82_divergent_megakernel.cu"
    out_path.write_text(CUDA_V82_DIVERGENT_MEGAKERNEL, encoding="utf-8")
    return out_path
