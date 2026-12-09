"""Python runtime, ctypes ABI bindings, independent Pure-Python exact mod 2^64
scalar ISA oracle, workload generators, and CUDA hybrid megakernel emitter
for v8.1 GNO-HYBRID-TENSOR-ISA.
"""

from __future__ import annotations

import ctypes
import os
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

MASK64 = (1 << 64) - 1
DIM = 64
CONST_LANE = 63

# Affine opcodes (0..7)
OP_MOV = 0
OP_ADD = 1
OP_SUB = 2
OP_ADDI = 3
OP_MULI = 4
OP_MAC = 5
OP_SWAP = 6
OP_LOADI = 7

# Non-linear opcodes (8..15)
OP_XOR = 8
OP_XORI = 9
OP_AND = 10
OP_ANDI = 11
OP_OR = 12
OP_SHLI = 13
OP_SHRI = 14
OP_CMOV_LT = 15

OP_NAMES = {
    OP_MOV: "MOV",
    OP_ADD: "ADD",
    OP_SUB: "SUB",
    OP_ADDI: "ADDI",
    OP_MULI: "MULI",
    OP_MAC: "MAC",
    OP_SWAP: "SWAP",
    OP_LOADI: "LOADI",
    OP_XOR: "XOR",
    OP_XORI: "XORI",
    OP_AND: "AND",
    OP_ANDI: "ANDI",
    OP_OR: "OR",
    OP_SHLI: "SHLI",
    OP_SHRI: "SHRI",
    OP_CMOV_LT: "CMOV_LT",
}

EXEC_SCALAR = 0
EXEC_SPARSE_CSR = 1
EXEC_DENSE_SIMD = 2
EXEC_AUTO = 3
EXEC_V80_COMPAT = 4

MODE_NAMES = {
    EXEC_SCALAR: "scalar",
    EXEC_SPARSE_CSR: "sparse_csr",
    EXEC_DENSE_SIMD: "dense_simd",
    EXEC_AUTO: "auto",
    EXEC_V80_COMPAT: "v80_compat",
}

POW_OFF = 0
POW_FORCE = 1
POW_AUTO = 2


class GnoV81Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV81Policy(ctypes.Structure):
    _fields_ = [
        ("density_thresh_permille", ctypes.c_uint32),
        ("fillin_bias", ctypes.c_uint32),
        ("pow_mode", ctypes.c_uint32),
        ("pow_min_iters", ctypes.c_uint32),
        ("delta_rollback", ctypes.c_uint32),
    ]


class GnoV81BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("loop_iters", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("n_affine_segments", ctypes.c_uint32),
        ("n_nonlin_ops", ctypes.c_uint32),
        ("used_matrix_pow", ctypes.c_uint32),
        ("mat_pow_muls", ctypes.c_uint32),
        ("nnz", ctypes.c_uint32),
        ("dirty_regs", ctypes.c_uint32),
        ("density", ctypes.c_double),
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
class PolicyConfig:
    density_thresh_permille: int = 350
    fillin_bias: int = 16
    pow_mode: int = POW_AUTO
    pow_min_iters: int = 4
    delta_rollback: int = 1

    def to_c(self) -> GnoV81Policy:
        return GnoV81Policy(
            density_thresh_permille=self.density_thresh_permille,
            fillin_bias=self.fillin_bias,
            pow_mode=self.pow_mode,
            pow_min_iters=self.pow_min_iters,
            delta_rollback=self.delta_rollback,
        )


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def build_and_load_lib(extra_cflags: Sequence[str] = ("-march=native",), tag: str = "native") -> ctypes.CDLL:
    """Compile gno_v81_hybrid_isa.c into a shared library and load via ctypes."""
    if tag in _LIB_CACHE:
        return _LIB_CACHE[tag]

    here = Path(__file__).resolve().parent
    src = here / "gno_v81_hybrid_isa.c"
    build_dir = here / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"libgno_v81_{tag}.so"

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
    lib.gno_v81_run_bench.argtypes = [
        ctypes.POINTER(GnoV81Instr),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV81Policy),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV81BenchResult),
    ]
    lib.gno_v81_run_bench.restype = ctypes.c_int
    _LIB_CACHE[tag] = lib
    return lib


def pack_program(instrs: Sequence[Tuple[int, int, int, int]]) -> ctypes.Array:
    arr = (GnoV81Instr * len(instrs))()
    for i, (op, dst, src, imm) in enumerate(instrs):
        arr[i].op = op & 0xFF
        arr[i].dst = dst & 0xFF
        arr[i].src = src & 0xFF
        arr[i].pad = 0
        arr[i].imm = imm & MASK64
    return arr


def run_v81_bench(
    instrs: Sequence[Tuple[int, int, int, int]],
    loop_iters: int = 1,
    batch_size: int = 1024,
    mode: int = EXEC_AUTO,
    policy: Optional[PolicyConfig] = None,
    tx_abort_every: int = 10,
    seed: int = 42,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV81BenchResult:
    if lib is None:
        lib = build_and_load_lib()
    prog = pack_program(instrs)
    c_pol = (policy or PolicyConfig()).to_c()
    res = GnoV81BenchResult()
    rc = lib.gno_v81_run_bench(
        prog,
        len(instrs),
        loop_iters,
        batch_size,
        mode,
        ctypes.byref(c_pol),
        tx_abort_every,
        seed,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v81_run_bench failed with rc={rc}")
    return res


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def reference_exec_python(
    instrs: Sequence[Tuple[int, int, int, int]],
    loop_iters: int = 1,
    batch_size: int = 64,
    tx_abort_every: int = 10,
    seed: int = 42,
) -> int:
    """Independent Pure-Python exact mod 2^64 scalar ISA oracle.

    Executes every instruction literally over Z / 2^64 Z (and exact 64-bit
    bitwise/unsigned-comparison semantics for opcodes 8..15) with no matrix
    fusion, no exponentiation, and no SIMD, returning the exact 64-bit digest.
    """
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S: List[List[int]] = [[0] * batch_size for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(batch_size):
            rng, v = _splitmix64(rng)
            row[b] = v
    S[CONST_LANE] = [1] * batch_size

    snap = [row[:] for row in S] if tx_abort_every > 0 else None

    for _ in range(loop_iters):
        for op, dst, src, imm in instrs:
            imm &= MASK64
            if dst >= CONST_LANE:
                continue
            row_d = S[dst]
            if op == OP_MOV:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] = row_s[b]
            elif op == OP_ADD:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] = (row_d[b] + row_s[b]) & MASK64
            elif op == OP_SUB:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] = (row_d[b] - row_s[b]) & MASK64
            elif op == OP_ADDI:
                for b in range(batch_size):
                    row_d[b] = (row_d[b] + imm) & MASK64
            elif op == OP_MULI:
                for b in range(batch_size):
                    row_d[b] = (row_d[b] * imm) & MASK64
            elif op == OP_MAC:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] = (row_d[b] + imm * row_s[b]) & MASK64
            elif op == OP_SWAP:
                if src < CONST_LANE and src != dst:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b], row_s[b] = row_s[b], row_d[b]
            elif op == OP_LOADI:
                for b in range(batch_size):
                    row_d[b] = imm
            elif op == OP_XOR:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] ^= row_s[b]
            elif op == OP_XORI:
                for b in range(batch_size):
                    row_d[b] ^= imm
            elif op == OP_AND:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] &= row_s[b]
            elif op == OP_ANDI:
                for b in range(batch_size):
                    row_d[b] &= imm
            elif op == OP_OR:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        row_d[b] |= row_s[b]
            elif op == OP_SHLI:
                sh = imm & 63
                for b in range(batch_size):
                    row_d[b] = (row_d[b] << sh) & MASK64
            elif op == OP_SHRI:
                sh = imm & 63
                for b in range(batch_size):
                    row_d[b] = row_d[b] >> sh
            elif op == OP_CMOV_LT:
                if src < DIM:
                    row_s = S[src]
                    for b in range(batch_size):
                        if row_d[b] < row_s[b]:
                            row_d[b] = imm
            else:
                raise ValueError(f"Unknown opcode: {op}")

    if tx_abort_every > 0 and snap is not None:
        for b in range(0, batch_size, tx_abort_every):
            for r in range(DIM):
                S[r][b] = snap[r][b]

    x = 0
    for r in range(DIM):
        row = S[r]
        for b in range(batch_size):
            x = (x ^ ((row[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    return x


# ---------------------------------------------------------------------------
# Workload Generators
# ---------------------------------------------------------------------------

def gen_affine_block(
    n_instr: int,
    active_regs: int = 63,
    seed: int = 100,
) -> List[Tuple[int, int, int, int]]:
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


def gen_nonlin_barrier(n_ops: int, active_regs: int = 63, seed: int = 500) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    reg_hi = max(2, min(CONST_LANE, active_regs))
    for _ in range(n_ops):
        op = rng.choice([OP_XOR, OP_XORI, OP_AND, OP_ANDI, OP_OR, OP_SHLI, OP_SHRI, OP_CMOV_LT])
        dst = rng.randrange(reg_hi)
        src = (dst + 1 + rng.randrange(reg_hi - 1)) % reg_hi
        if op in (OP_SHLI, OP_SHRI):
            imm = rng.randrange(1, 31)
        else:
            imm = rng.getrandbits(64)
        prog.append((op, dst, src, imm))
    return prog


def gen_mixed_program(
    n_segments: int,
    affine_len: int,
    barrier_len: int,
    active_regs: int = 63,
    seed: int = 700,
) -> List[Tuple[int, int, int, int]]:
    prog: List[Tuple[int, int, int, int]] = []
    for s in range(n_segments):
        prog.extend(gen_affine_block(affine_len, active_regs=active_regs, seed=seed + s * 17))
        if barrier_len > 0:
            prog.extend(gen_nonlin_barrier(barrier_len, active_regs=active_regs, seed=seed + s * 31 + 7))
    return prog


# ---------------------------------------------------------------------------
# CUDA SM80+/SM90+ Hybrid Megakernel Emitter (Reference Artifact)
# ---------------------------------------------------------------------------

CUDA_HYBRID_MEGAKERNEL_SOURCE = r'''// GNO-HYBRID-TENSOR-ISA v8.1 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Generated & syntax-checked as a reference GPU artifact.
// physical_gpu_ready = false in CPU-only sandbox (not executed on physical GPU hardware).
//
// Architecture:
//   - Exact Z / 2^64 Z homogeneous 64-lane task register state (r[0..62], r[63]=1)
//   - Hybrid segment stream: affine segments execute as fused Sparse-CSR or tiled Dense
//     uint64_t GEMM (or pre-powered M^T for pure-affine loops); non-linear barriers
//     (XOR/AND/OR/SHLI/SHRI/CMOV_LT) execute warp-coalesced in-register without host sync.
//   - Dirty-register-mask delta transactional rollback in shared/global checkpoint buffer.

#include <stdint.h>

#define GNO_V81_DIM        64u
#define GNO_V81_CONST_LANE 63u

struct GnoV81CudaInstr {
    uint8_t  op;
    uint8_t  dst;
    uint8_t  src;
    uint8_t  pad;
    uint64_t imm;
};

struct GnoV81CudaSegmentDesc {
    uint32_t is_affine;
    uint32_t tier;       // 0=scalar, 1=sparse_csr, 2=dense
    uint32_t start;
    uint32_t len;
    uint32_t csr_offset;
    uint32_t dense_offset;
};

__device__ __forceinline__ void gno_v81_apply_elem_op(
    uint64_t reg[GNO_V81_DIM],
    const GnoV81CudaInstr &ins
) {
    if (ins.dst >= GNO_V81_CONST_LANE) return;
    switch (ins.op) {
        case 0u:  reg[ins.dst] = reg[ins.src]; break;
        case 1u:  reg[ins.dst] += reg[ins.src]; break;
        case 2u:  reg[ins.dst] -= reg[ins.src]; break;
        case 3u:  reg[ins.dst] += ins.imm; break;
        case 4u:  reg[ins.dst] *= ins.imm; break;
        case 5u:  reg[ins.dst] += ins.imm * reg[ins.src]; break;
        case 6u:  if (ins.src < GNO_V81_CONST_LANE) { uint64_t t = reg[ins.dst]; reg[ins.dst] = reg[ins.src]; reg[ins.src] = t; } break;
        case 7u:  reg[ins.dst] = ins.imm; break;
        case 8u:  reg[ins.dst] ^= reg[ins.src]; break;
        case 9u:  reg[ins.dst] ^= ins.imm; break;
        case 10u: reg[ins.dst] &= reg[ins.src]; break;
        case 11u: reg[ins.dst] &= ins.imm; break;
        case 12u: reg[ins.dst] |= reg[ins.src]; break;
        case 13u: reg[ins.dst] <<= (ins.imm & 63u); break;
        case 14u: reg[ins.dst] >>= (ins.imm & 63u); break;
        case 15u: reg[ins.dst] = (reg[ins.dst] < reg[ins.src]) ? ins.imm : reg[ins.dst]; break;
        default: break;
    }
}

extern "C" __global__ void gno_v81_hybrid_tensor_isa_megakernel(
    uint64_t *__restrict__ S_global,         // [64][B] SoA task states
    uint64_t *__restrict__ S_delta_snap,     // [dirty_count][B] compact delta checkpoint
    const GnoV81CudaInstr *__restrict__ prog,
    const GnoV81CudaSegmentDesc *__restrict__ segs,
    uint32_t n_segs,
    const uint32_t *__restrict__ csr_row_ptr,
    const uint16_t *__restrict__ csr_col_idx,
    const uint64_t *__restrict__ csr_val,
    const uint64_t *__restrict__ dense_mats,
    uint64_t dirty_reg_mask,
    uint32_t loop_iters,
    uint32_t batch_size,
    uint32_t tx_abort_every
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size) return;

    uint64_t reg[GNO_V81_DIM];
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V81_DIM; r++) {
        reg[r] = S_global[(size_t)r * batch_size + tid];
    }

    // Compact delta snapshot (only dirty registers)
    if (tx_abort_every > 0u) {
        uint64_t dm = dirty_reg_mask;
        uint32_t slot = 0u;
        while (dm) {
            uint32_t r = __ffsll((long long)dm) - 1u;
            dm &= (dm - 1ULL);
            S_delta_snap[(size_t)slot * batch_size + tid] = reg[r];
            slot++;
        }
    }

    for (uint32_t it = 0u; it < loop_iters; it++) {
        for (uint32_t s = 0u; s < n_segs; s++) {
            const GnoV81CudaSegmentDesc sg = segs[s];
            if (!sg.is_affine || sg.tier == 0u) {
                for (uint32_t k = 0u; k < sg.len; k++) {
                    gno_v81_apply_elem_op(reg, prog[sg.start + k]);
                }
            } else if (sg.tier == 1u) {
                uint64_t nxt[GNO_V81_DIM];
                const uint32_t *rp = csr_row_ptr + (size_t)s * (GNO_V81_DIM + 1u);
                for (uint32_t r = 0u; r < GNO_V81_DIM; r++) {
                    uint64_t acc = 0ULL;
                    for (uint32_t p = rp[r]; p < rp[r + 1u]; p++) {
                        acc += csr_val[sg.csr_offset + p] * reg[csr_col_idx[sg.csr_offset + p]];
                    }
                    nxt[r] = acc;
                }
                #pragma unroll
                for (uint32_t r = 0u; r < GNO_V81_DIM; r++) reg[r] = nxt[r];
            } else {
                uint64_t nxt[GNO_V81_DIM];
                const uint64_t *M = dense_mats + (size_t)sg.dense_offset * GNO_V81_DIM * GNO_V81_DIM;
                for (uint32_t r = 0u; r < GNO_V81_DIM; r++) {
                    uint64_t acc = 0ULL;
                    const uint64_t *mr = M + r * GNO_V81_DIM;
                    for (uint32_t c = 0u; c < GNO_V81_DIM; c++) {
                        acc += mr[c] * reg[c];
                    }
                    nxt[r] = acc;
                }
                #pragma unroll
                for (uint32_t r = 0u; r < GNO_V81_DIM; r++) reg[r] = nxt[r];
            }
        }
    }

    // Delta rollback for aborted contexts
    if (tx_abort_every > 0u && (tid % tx_abort_every) == 0u) {
        uint64_t dm = dirty_reg_mask;
        uint32_t slot = 0u;
        while (dm) {
            uint32_t r = __ffsll((long long)dm) - 1u;
            dm &= (dm - 1ULL);
            reg[r] = S_delta_snap[(size_t)slot * batch_size + tid];
            slot++;
        }
    }

    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V81_DIM; r++) {
        S_global[(size_t)r * batch_size + tid] = reg[r];
    }
}
'''


def emit_cuda_hybrid_megakernel(out_path: Optional[Path] = None) -> Path:
    if out_path is None:
        out_path = Path(__file__).resolve().parent / "gno_v81_hybrid_tensor_isa_megakernel.cu"
    out_path.write_text(CUDA_HYBRID_MEGAKERNEL_SOURCE, encoding="utf-8")
    return out_path
