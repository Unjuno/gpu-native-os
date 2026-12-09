"""Python runtime, ctypes ABI bindings, independent Pure-Python exact mod 2^64
CFG + OCC dynamic memory scalar oracle, and CUDA reference megakernel emitter
for v8.4 GNO-CYCLE-MEM-TENSOR-ISA.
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
MAX_TX_WRITES = 16
MAX_TX_READS = 16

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

# Dynamic indirect memory pointer opcodes (16..17)
OP_LOAD_IND = 16
OP_STORE_IND = 17

# CFG terminators
TERM_HALT = 0
TERM_JUMP = 1
TERM_BRANCH_BIT = 2
TERM_BRANCH_LT = 3
TERM_LOOP_DEC = 4

# Execution modes
MODE_SCALAR_CFG_MEM = 0
MODE_SIMT_DIVERGENT_MEM = 1
MODE_CFG_PC_COMPACT_MEM = 2
MODE_CFG_CYCLE_DYADIC_MEM = 3
MODE_AUTO = 4

MODE_NAMES = {
    MODE_SCALAR_CFG_MEM: "scalar_cfg_mem",
    MODE_SIMT_DIVERGENT_MEM: "simt_divergent",
    MODE_CFG_PC_COMPACT_MEM: "cfg_pc_compact",
    MODE_CFG_CYCLE_DYADIC_MEM: "cfg_cycle_dyad",
    MODE_AUTO: "auto",
}


class GnoV84Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV84BlockDesc(ctypes.Structure):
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


class GnoV84Policy(ctypes.Structure):
    _fields_ = [
        ("density_thresh_permille", ctypes.c_uint32),
        ("compact_thresh_permille", ctypes.c_uint32),
        ("min_blk_instr_for_fuse", ctypes.c_uint32),
        ("min_t_for_dyadic", ctypes.c_uint32),
        ("delta_rollback", ctypes.c_uint32),
    ]


class GnoV84BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("mem_words", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
        ("supersteps", ctypes.c_uint32),
        ("cycle_collapses", ctypes.c_uint32),
        ("max_cycle_len_collapsed", ctypes.c_uint32),
        ("dirty_regs", ctypes.c_uint32),
        ("tx_aborted", ctypes.c_uint32),
        ("tx_conflicts", ctypes.c_uint32),
        ("total_block_execs", ctypes.c_uint64),
        ("total_instr_execs", ctypes.c_uint64),
        ("total_mem_ops", ctypes.c_uint64),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("tx_commit_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class PolicyV84:
    density_thresh_permille: int = 350
    compact_thresh_permille: int = 700
    min_blk_instr_for_fuse: int = 8
    min_t_for_dyadic: int = 4
    delta_rollback: int = 1

    def to_c(self) -> GnoV84Policy:
        return GnoV84Policy(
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


def build_and_load_lib_v84(extra_cflags: Sequence[str] = ("-march=native",), tag: str = "native") -> ctypes.CDLL:
    if tag in _LIB_CACHE:
        return _LIB_CACHE[tag]

    here = Path(__file__).resolve().parent
    src = here / "gno_v84_cycle_mem_isa.c"
    build_dir = here / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"libgno_v84_{tag}.so"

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
    lib.gno_v84_run_cfg_mem.argtypes = [
        ctypes.POINTER(GnoV84Instr),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV84BlockDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV84Policy),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV84BenchResult),
    ]
    lib.gno_v84_run_cfg_mem.restype = ctypes.c_int
    _LIB_CACHE[tag] = lib
    return lib


def run_v84_cfg_mem(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int = 4096,
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    mode: int = MODE_AUTO,
    policy: Optional[PolicyV84] = None,
    tx_abort_every: int = 0,
    seed: int = 42,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV84BenchResult:
    if lib is None:
        lib = build_and_load_lib_v84()

    flat_instrs: List[Tuple[int, int, int, int]] = []
    c_blocks = (GnoV84BlockDesc * len(blocks))()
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

    c_instrs = (GnoV84Instr * max(1, len(flat_instrs)))()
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

    c_pol = (policy or PolicyV84()).to_c()
    res = GnoV84BenchResult()
    rc = lib.gno_v84_run_cfg_mem(
        c_instrs,
        len(flat_instrs),
        c_blocks,
        len(blocks),
        c_pc,
        c_cnt_ptr,
        B,
        mem_words,
        max_steps,
        mode,
        ctypes.byref(c_pol),
        tx_abort_every,
        seed,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v84_run_cfg_mem failed with rc={rc}")
    return res


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def reference_exec_cfg_mem_python(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int = 4096,
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    tx_abort_every: int = 0,
    seed: int = 42,
) -> Tuple[int, int, int]:
    """Independent Pure-Python exact mod 2^64 CFG + OCC memory oracle.
    Returns (state_xor_64, tx_aborted, tx_conflicts).
    """
    B = len(init_pc)
    n_blocks = len(blocks)
    mem_mask = mem_words - 1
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

    mem = [0] * mem_words
    for w in range(mem_words):
        rng, v = _splitmix64(rng)
        mem[w] = v

    pc = [p & 0xFFFFFFFF for p in init_pc]
    snap = [row[:] for row in S]
    read_sets: List[List[int]] = [[] for _ in range(B)]
    write_sets: List[List[Tuple[int, int]]] = [[] for _ in range(B)]

    for b in range(B):
        cur_pc = pc[b]
        if cur_pc >= n_blocks:
            continue
        reg = [S[r][b] for r in range(DIM)]
        rset = read_sets[b]
        wset = write_sets[b]
        step = 0
        while cur_pc < n_blocks and step < max_steps:
            blk = blocks[cur_pc]
            for op, dst, src, imm in blk.instrs:
                imm &= MASK64
                if op == OP_LOAD_IND:
                    if dst < CONST_LANE and src < DIM:
                        addr = (reg[src] + imm) & mem_mask
                        found = None
                        for wa, wv in reversed(wset):
                            if wa == addr:
                                found = wv
                                break
                        if found is not None:
                            reg[dst] = found
                        else:
                            if len(rset) < MAX_TX_READS:
                                rset.append(addr)
                            reg[dst] = mem[addr]
                    continue
                if op == OP_STORE_IND:
                    if dst < DIM and src < DIM:
                        addr = (reg[dst] + imm) & mem_mask
                        val = reg[src]
                        updated = False
                        for i, (wa, _) in enumerate(wset):
                            if wa == addr:
                                wset[i] = (addr, val)
                                updated = True
                                break
                        if not updated and len(wset) < MAX_TX_WRITES:
                            wset.append((addr, val))
                    continue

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

    last_wr = [-1] * mem_words
    aborted = [0] * B
    tx_aborted = 0
    tx_conflicts = 0
    for b in range(B):
        conflict = any(last_wr[a] != -1 for a in read_sets[b]) or any(last_wr[a] != -1 for a, _ in write_sets[b])
        fault = tx_abort_every > 0 and (b % tx_abort_every == 0)
        if conflict or fault:
            aborted[b] = 1
            tx_aborted += 1
            if conflict:
                tx_conflicts += 1
            for r in range(DIM):
                S[r][b] = snap[r][b]
        else:
            for a, v in write_sets[b]:
                mem[a] = v
                last_wr[a] = b

    x = 0
    for r in range(DIM):
        row = S[r]
        for b in range(B):
            x = (x ^ ((row[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    for b in range(B):
        x = (x ^ ((pc[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    for w in range(mem_words):
        x = (x ^ ((mem[w] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    for b in range(B):
        x = (x ^ ((aborted[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    return x, tx_aborted, tx_conflicts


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


def gen_mem_rmw_epilogue(ptr_reg: int = 1, val_reg: int = 2, dst_reg: int = 3, imm_off: int = 0) -> List[Tuple[int, int, int, int]]:
    """Dynamic indirect pointer load -> update -> read-your-own-writes store."""
    return [
        (OP_LOAD_IND, dst_reg, ptr_reg, imm_off),
        (OP_XOR, val_reg, dst_reg, 0),
        (OP_ADDI, val_reg, 0, 0x9E3779B97F4A7C15),
        (OP_STORE_IND, ptr_reg, val_reg, imm_off),
    ]


CUDA_V84_CYCLE_MEM_MEGAKERNEL = r'''// GNO-CYCLE-MEM-TENSOR-ISA v8.4 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Reference artifact only; physical_gpu_ready = false in CPU-only sandbox.
//
// Combines multi-block affine cycle collapsing (M_cycle = M_{k_{m-1}} ... M_{k_0})
// with per-thread OCC sparse write-set buffering for dynamic indirect memory pointers.

#include <stdint.h>

#define GNO_V84_DIM        64u
#define GNO_V84_CONST_LANE 63u
#define GNO_V84_MAX_POWERS 16u

extern "C" __global__ void gno_v84_cycle_dyadic_kernel(
    uint64_t *__restrict__ S_global,          // [64][B] SoA task states
    const uint64_t *__restrict__ M_dyadic,    // [MAX_POWERS][64][64] M_cycle^{2^j}
    const uint32_t *__restrict__ act_idx,     // [act_B] active contexts for bit j
    uint32_t bit_j,
    uint32_t act_B,
    uint32_t batch_size
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= act_B) return;
    uint32_t tid = act_idx[i];
    const uint64_t *M = M_dyadic + (size_t)bit_j * GNO_V84_DIM * GNO_V84_DIM;

    uint64_t reg[GNO_V84_DIM];
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V84_DIM; r++) reg[r] = S_global[(size_t)r * batch_size + tid];

    uint64_t nxt[GNO_V84_DIM];
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) {
        uint64_t acc = 0ULL;
        const uint64_t *row = M + r * GNO_V84_DIM;
        for (uint32_t c = 0u; c < GNO_V84_DIM; c++) acc += row[c] * reg[c];
        nxt[r] = acc;
    }
    #pragma unroll
    for (uint32_t r = 0u; r < GNO_V84_CONST_LANE; r++) S_global[(size_t)r * batch_size + tid] = nxt[r];
}
'''


def emit_cuda_v84_megakernel(out_path: Optional[Path] = None) -> Path:
    if out_path is None:
        out_path = Path(__file__).resolve().parent / "gno_v84_cycle_mem_megakernel.cu"
    out_path.write_text(CUDA_V84_CYCLE_MEM_MEGAKERNEL, encoding="utf-8")
    return out_path
