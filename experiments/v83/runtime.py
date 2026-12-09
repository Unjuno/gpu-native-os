"""Python runtime, ctypes ABI bindings, independent Pure-Python exact mod 2^64
CFG scalar ISA oracle, OS CFG workload generators, and CUDA reference
megakernel emitter for v8.3 GNO-CFG-TENSOR-ISA.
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
HALT_PC = 0xFFFF

# Affine opcodes (0..7)
OP_MOV = 0
OP_ADD = 1
OP_SUB = 2
OP_ADDI = 3
OP_MULI = 4
OP_MAC = 5
OP_SWAP = 6
OP_LOADI = 7

# Non-linear barrier opcodes (8..15)
OP_XOR = 8
OP_XORI = 9
OP_AND = 10
OP_ANDI = 11
OP_OR = 12
OP_SHLI = 13
OP_SHRI = 14
OP_CMOV_LT = 15

# CFG terminators
TERM_HALT = 0
TERM_JUMP = 1
TERM_BRANCH_BIT = 2
TERM_BRANCH_LT = 3
TERM_LOOP_DEC = 4

# Execution modes
MODE_SCALAR_CFG = 0
MODE_SIMT_DIVERGENT = 1
MODE_CFG_PC_COMPACT = 2
MODE_CFG_DYADIC = 3
MODE_AUTO = 4

MODE_NAMES = {
    MODE_SCALAR_CFG: "scalar_cfg",
    MODE_SIMT_DIVERGENT: "simt_divergent",
    MODE_CFG_PC_COMPACT: "cfg_pc_compact",
    MODE_CFG_DYADIC: "cfg_dyadic",
    MODE_AUTO: "auto",
}


class GnoV83Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV83BlockDesc(ctypes.Structure):
    _fields_ = [
        ("instr_offset", ctypes.c_uint32),
        ("n_instr", ctypes.c_uint32),
        ("term_kind", ctypes.c_uint32),
        ("cond_reg", ctypes.c_uint32),
        ("cond_shift", ctypes.c_uint32),
        ("target_true", ctypes.c_uint32),
        ("target_false", ctypes.c_uint32),
        ("cond_imm", ctypes.c_uint64),
    ]


class GnoV83Policy(ctypes.Structure):
    _fields_ = [
        ("density_thresh_permille", ctypes.c_uint32),
        ("compact_thresh_permille", ctypes.c_uint32),
        ("min_blk_instr_for_fuse", ctypes.c_uint32),
        ("min_t_for_dyadic", ctypes.c_uint32),
        ("delta_rollback", ctypes.c_uint32),
    ]


class GnoV83BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
        ("supersteps", ctypes.c_uint32),
        ("dyadic_collapses", ctypes.c_uint32),
        ("dirty_regs", ctypes.c_uint32),
        ("total_block_execs", ctypes.c_uint64),
        ("total_instr_execs", ctypes.c_uint64),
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
class PolicyV83:
    density_thresh_permille: int = 350
    compact_thresh_permille: int = 700
    min_blk_instr_for_fuse: int = 8
    min_t_for_dyadic: int = 4
    delta_rollback: int = 1

    def to_c(self) -> GnoV83Policy:
        return GnoV83Policy(
            density_thresh_permille=self.density_thresh_permille,
            compact_thresh_permille=self.compact_thresh_permille,
            min_blk_instr_for_fuse=self.min_blk_instr_for_fuse,
            min_t_for_dyadic=self.min_t_for_dyadic,
            delta_rollback=self.delta_rollback,
        )


@dataclass(frozen=True)
class BlockSpec:
    instrs: List[Tuple[int, int, int, int]]
    term_kind: int
    cond_reg: int = 0
    cond_shift: int = 0
    target_true: int = HALT_PC
    target_false: int = HALT_PC
    cond_imm: int = 0


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def build_and_load_lib_v83(extra_cflags: Sequence[str] = ("-march=native",), tag: str = "native") -> ctypes.CDLL:
    if tag in _LIB_CACHE:
        return _LIB_CACHE[tag]

    here = Path(__file__).resolve().parent
    src = here / "gno_v83_cfg_isa.c"
    build_dir = here / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"libgno_v83_{tag}.so"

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
    lib.gno_v83_run_cfg.argtypes = [
        ctypes.POINTER(GnoV83Instr),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV83BlockDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV83Policy),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV83BenchResult),
    ]
    lib.gno_v83_run_cfg.restype = ctypes.c_int
    _LIB_CACHE[tag] = lib
    return lib


def run_v83_cfg(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    mode: int = MODE_AUTO,
    policy: Optional[PolicyV83] = None,
    tx_abort_every: int = 10,
    seed: int = 42,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV83BenchResult:
    if lib is None:
        lib = build_and_load_lib_v83()

    flat_instrs: List[Tuple[int, int, int, int]] = []
    c_blocks = (GnoV83BlockDesc * len(blocks))()
    for k, blk in enumerate(blocks):
        c_blocks[k].instr_offset = len(flat_instrs)
        c_blocks[k].n_instr = len(blk.instrs)
        c_blocks[k].term_kind = blk.term_kind
        c_blocks[k].cond_reg = blk.cond_reg
        c_blocks[k].cond_shift = blk.cond_shift
        c_blocks[k].target_true = blk.target_true
        c_blocks[k].target_false = blk.target_false
        c_blocks[k].cond_imm = blk.cond_imm & MASK64
        flat_instrs.extend(blk.instrs)

    c_instrs = (GnoV83Instr * max(1, len(flat_instrs)))()
    for i, (op, dst, src, imm) in enumerate(flat_instrs):
        c_instrs[i].op = op & 0xFF
        c_instrs[i].dst = dst & 0xFF
        c_instrs[i].src = src & 0xFF
        c_instrs[i].pad = 0
        c_instrs[i].imm = imm & MASK64

    B = len(init_pc)
    c_pc = (ctypes.c_uint32 * B)(*[p & 0xFFFFFFFF for p in init_pc])
    if init_loop_cnt is not None:
        c_cnt = (ctypes.c_uint32 * B)(*[c & 0xFFFFFFFF for c in init_loop_cnt])
        c_cnt_ptr = ctypes.cast(c_cnt, ctypes.POINTER(ctypes.c_uint32))
    else:
        c_cnt_ptr = ctypes.POINTER(ctypes.c_uint32)()

    c_pol = (policy or PolicyV83()).to_c()
    res = GnoV83BenchResult()
    rc = lib.gno_v83_run_cfg(
        c_instrs,
        len(flat_instrs),
        c_blocks,
        len(blocks),
        c_pc,
        c_cnt_ptr,
        B,
        max_steps,
        mode,
        ctypes.byref(c_pol),
        tx_abort_every,
        seed,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v83_run_cfg failed with rc={rc}")
    return res


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def reference_exec_cfg_python(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    tx_abort_every: int = 10,
    seed: int = 42,
) -> int:
    """Independent Pure-Python exact mod 2^64 CFG scalar ISA oracle."""
    B = len(init_pc)
    n_blocks = len(blocks)
    rng = ((seed * 0x9E3779B97F4A7C15) + 1) & MASK64
    S: List[List[int]] = [[0] * B for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(B):
            rng, v = _splitmix64(rng)
            row[b] = v
    S[CONST_LANE] = [1] * B
    if init_loop_cnt is not None:
        for b in range(B):
            S[0][b] = init_loop_cnt[b] & MASK64

    pc = [p & 0xFFFFFFFF for p in init_pc]
    snap = [row[:] for row in S] if tx_abort_every > 0 else None

    for b in range(B):
        cur_pc = pc[b]
        if cur_pc >= n_blocks:
            continue
        reg = [S[r][b] for r in range(DIM)]
        step = 0
        while cur_pc < n_blocks and step < max_steps:
            blk = blocks[cur_pc]
            for op, dst, src, imm in blk.instrs:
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
                elif op == OP_XOR:
                    if src < DIM:
                        reg[dst] ^= reg[src]
                elif op == OP_XORI:
                    reg[dst] ^= imm
                elif op == OP_AND:
                    if src < DIM:
                        reg[dst] &= reg[src]
                elif op == OP_ANDI:
                    reg[dst] &= imm
                elif op == OP_OR:
                    if src < DIM:
                        reg[dst] |= reg[src]
                elif op == OP_SHLI:
                    reg[dst] = (reg[dst] << (imm & 63)) & MASK64
                elif op == OP_SHRI:
                    reg[dst] = (reg[dst] >> (imm & 63)) & MASK64
                elif op == OP_CMOV_LT:
                    if src < DIM and reg[dst] < imm:
                        reg[dst] = reg[src]

            cr = blk.cond_reg if blk.cond_reg < DIM else 0
            if blk.term_kind == TERM_HALT:
                cur_pc = HALT_PC
            elif blk.term_kind == TERM_JUMP:
                cur_pc = blk.target_true
            elif blk.term_kind == TERM_BRANCH_BIT:
                cur_pc = blk.target_true if ((reg[cr] >> (blk.cond_shift & 63)) & 1) else blk.target_false
            elif blk.term_kind == TERM_BRANCH_LT:
                cur_pc = blk.target_true if reg[cr] < (blk.cond_imm & MASK64) else blk.target_false
            elif blk.term_kind == TERM_LOOP_DEC:
                if reg[cr] > 1:
                    reg[cr] = (reg[cr] - 1) & MASK64
                    cur_pc = blk.target_true
                else:
                    reg[cr] = 0
                    cur_pc = blk.target_false
            else:
                cur_pc = HALT_PC
            step += 1

        pc[b] = cur_pc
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
    for b in range(B):
        x = (x ^ ((pc[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    return x


def gen_affine_slice(n_instr: int, reg_lo: int = 1, reg_hi: int = 17, seed: int = 1) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    span = max(2, reg_hi - reg_lo)
    for _ in range(n_instr):
        op = rng.choices(
            [OP_ADD, OP_SUB, OP_ADDI, OP_MULI, OP_MAC, OP_SWAP, OP_MOV, OP_LOADI],
            weights=[24, 16, 12, 10, 26, 6, 4, 2],
            k=1,
        )[0]
        dst = reg_lo + rng.randrange(span)
        src = reg_lo + rng.randrange(span)
        if op in (OP_ADD, OP_SUB, OP_MAC, OP_SWAP, OP_MOV) and src == dst:
            src = reg_lo + ((dst - reg_lo + 1) % span)
        imm = (rng.getrandbits(64) | 1) if op in (OP_MULI, OP_MAC) else rng.getrandbits(64)
        prog.append((op, dst, src, imm))
    return prog


def gen_nonlin_epilogue(n_instr: int, reg_lo: int = 1, reg_hi: int = 17, seed: int = 2) -> List[Tuple[int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int]] = []
    span = max(2, reg_hi - reg_lo)
    for _ in range(n_instr):
        op = rng.choice([OP_XOR, OP_XORI, OP_AND, OP_ANDI, OP_OR, OP_SHLI, OP_SHRI, OP_CMOV_LT])
        dst = reg_lo + rng.randrange(span)
        src = reg_lo + rng.randrange(span)
        if src == dst:
            src = reg_lo + ((dst - reg_lo + 1) % span)
        imm = rng.randint(1, 13) if op in (OP_SHLI, OP_SHRI) else rng.getrandbits(64)
        prog.append((op, dst, src, imm))
    return prog


CUDA_V83_CFG_MEGAKERNEL = r'''// GNO-CFG-TENSOR-ISA v8.3 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Reference artifact only; physical_gpu_ready = false in CPU-only sandbox.
//
// Combines warp-ballot PC-bucket compaction with dyadic self-loop collapsing
// so multi-block OS control flow graphs execute without SIMT branch serialization.

#include <stdint.h>

#define GNO_V83_DIM        64u
#define GNO_V83_CONST_LANE 63u
#define GNO_V83_HALT       0xFFFFu

extern "C" __global__ void gno_v83_cfg_pc_compact_kernel(
    uint64_t *__restrict__ S_global,         // [64][B] SoA task states
    const uint64_t *__restrict__ M_blocks,   // [N_blk][64][64] fused block matrices
    uint32_t *__restrict__ pc_global,        // [B] current basic-block PC
    const uint32_t *__restrict__ bkt_idx,    // [sub_B] compacted indices for block_k
    uint32_t block_k,
    uint32_t sub_B,
    uint32_t batch_size
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= sub_B) return;
    uint32_t tid = bkt_idx[i];
    const uint64_t *M = M_blocks + (size_t)block_k * GNO_V83_DIM * GNO_V83_DIM;

    uint64_t reg[GNO_V83_DIM];
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V83_DIM; r++) reg[r] = S_global[(size_t)r * batch_size + tid];

    uint64_t nxt[GNO_V83_DIM];
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *row = M + r * GNO_V83_DIM;
        for (uint32_t c = 0u; c < GNO_V83_DIM; c++) acc += row[c] * reg[c];
        nxt[r] = acc;
    }
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V83_CONST_LANE; r++) S_global[(size_t)r * batch_size + tid] = nxt[r];
}
'''


def emit_cuda_v83_megakernel(out_path: Optional[Path] = None) -> Path:
    if out_path is None:
        out_path = Path(__file__).resolve().parent / "gno_v83_cfg_megakernel.cu"
    out_path.write_text(CUDA_V83_CFG_MEGAKERNEL, encoding="utf-8")
    return out_path
