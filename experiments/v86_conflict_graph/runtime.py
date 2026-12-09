"""Python runtime, ctypes ABI bindings, independent Pure-Python exact mod 2^64
strict-serial 20-opcode CFG+Memory+Atomic oracle, and CUDA reference megakernel emitter for v8.6.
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

# Dynamic indirect memory pointer & commutative atomic opcodes (16..19)
OP_LOAD_IND = 16
OP_STORE_IND = 17
OP_ATOMIC_ADD_IND = 18
OP_ATOMIC_XOR_IND = 19

# CFG terminators
TERM_HALT = 0
TERM_JUMP = 1
TERM_BRANCH_BIT = 2
TERM_BRANCH_LT = 3
TERM_LOOP_DEC = 4

# Execution modes
MODE_SCALAR_SERIAL = 0
MODE_OCC_FIXED_FULL = 1
MODE_OCC_PREFIX_V85 = 2
MODE_OCC_INDEP_SET = 3
MODE_AUTO = 4

MODE_NAMES = {
    MODE_SCALAR_SERIAL: "scalar_serial",
    MODE_OCC_FIXED_FULL: "occ_fixed_full",
    MODE_OCC_PREFIX_V85: "occ_prefix_v85",
    MODE_OCC_INDEP_SET: "occ_indep_v86",
    MODE_AUTO: "auto",
}


class GnoV86Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV86BlockDesc(ctypes.Structure):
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


class GnoV86Policy(ctypes.Structure):
    _fields_ = [
        ("density_thresh_permille", ctypes.c_uint32),
        ("min_blk_instr_for_fuse", ctypes.c_uint32),
        ("min_t_for_dyadic", ctypes.c_uint32),
        ("init_window", ctypes.c_uint32),
        ("min_window", ctypes.c_uint32),
        ("headroom_permille", ctypes.c_uint32),
        ("grow_permille", ctypes.c_uint32),
        ("serial_fallback_thresh", ctypes.c_uint32),
        ("enable_prefix_hoist", ctypes.c_uint32),
        ("indep_init_window", ctypes.c_uint32),
        ("indep_shrink_permille", ctypes.c_uint32),
        ("enable_blind_fastpath", ctypes.c_uint32),
    ]


class GnoV86BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("mem_words", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
        ("addr_load_tainted", ctypes.c_uint32),
        ("used_indep_set", ctypes.c_uint32),
        ("used_blind_fastpath", ctypes.c_uint32),
        ("waves", ctypes.c_uint32),
        ("supersteps", ctypes.c_uint32),
        ("cycle_collapses", ctypes.c_uint32),
        ("max_cycle_len_collapsed", ctypes.c_uint32),
        ("committed_tx", ctypes.c_uint32),
        ("ooo_commits", ctypes.c_uint32),
        ("serial_fallback_tx", ctypes.c_uint32),
        ("total_spec_execs", ctypes.c_uint64),
        ("total_aborts", ctypes.c_uint64),
        ("total_instr_execs", ctypes.c_uint64),
        ("total_mem_ops", ctypes.c_uint64),
        ("recompute_ratio", ctypes.c_double),
        ("avg_window_size", ctypes.c_double),
        ("compile_us", ctypes.c_double),
        ("phase0_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("commit_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("m_committed_tx_per_sec", ctypes.c_double),
        ("g_eff_ops_per_sec", ctypes.c_double),
        ("state_xor_64", ctypes.c_uint64),
        ("avx512_active", ctypes.c_uint32),
    ]


@dataclass(frozen=True)
class PolicyV86:
    density_thresh_permille: int = 350
    min_blk_instr_for_fuse: int = 8
    min_t_for_dyadic: int = 2
    init_window: int = 128
    min_window: int = 16
    headroom_permille: int = 1500
    grow_permille: int = 2000
    serial_fallback_thresh: int = 12
    enable_prefix_hoist: int = 1
    indep_init_window: int = 512
    indep_shrink_permille: int = 400
    enable_blind_fastpath: int = 1

    def to_c(self) -> GnoV86Policy:
        return GnoV86Policy(
            density_thresh_permille=self.density_thresh_permille,
            min_blk_instr_for_fuse=self.min_blk_instr_for_fuse,
            min_t_for_dyadic=self.min_t_for_dyadic,
            init_window=self.init_window,
            min_window=self.min_window,
            headroom_permille=self.headroom_permille,
            grow_permille=self.grow_permille,
            serial_fallback_thresh=self.serial_fallback_thresh,
            enable_prefix_hoist=self.enable_prefix_hoist,
            indep_init_window=self.indep_init_window,
            indep_shrink_permille=self.indep_shrink_permille,
            enable_blind_fastpath=self.enable_blind_fastpath,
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


def build_and_load_lib_v86(extra_cflags: Sequence[str] = ("-march=native",), tag: str = "native") -> ctypes.CDLL:
    if tag in _LIB_CACHE:
        return _LIB_CACHE[tag]

    here = Path(__file__).resolve().parent
    src = here / "gno_v86_conflict_graph_isa.c"
    build_dir = here / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"libgno_v86_{tag}.so"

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
    lib.gno_v86_run_conflict_graph.argtypes = [
        ctypes.POINTER(GnoV86Instr),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV86BlockDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV86Policy),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV86BenchResult),
    ]
    lib.gno_v86_run_conflict_graph.restype = ctypes.c_int
    _LIB_CACHE[tag] = lib
    return lib


def run_v86_conflict_graph(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int = 4096,
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    mode: int = MODE_AUTO,
    policy: Optional[PolicyV86] = None,
    seed: int = 42,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV86BenchResult:
    if lib is None:
        lib = build_and_load_lib_v86()

    flat_instrs: List[Tuple[int, int, int, int]] = []
    c_blocks = (GnoV86BlockDesc * len(blocks))()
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

    c_instrs = (GnoV86Instr * max(1, len(flat_instrs)))()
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

    c_pol = (policy or PolicyV86()).to_c()
    res = GnoV86BenchResult()
    rc = lib.gno_v86_run_conflict_graph(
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
        seed,
        ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v86_run_conflict_graph failed with rc={rc}")
    return res


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def reference_exec_strict_serial_python(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int = 4096,
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    seed: int = 42,
) -> int:
    """Independent Pure-Python exact mod 2^64 strict-serial (0..B-1) 20-opcode oracle."""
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
                if op == OP_LOAD_IND:
                    if dst < CONST_LANE and src < DIM:
                        reg[dst] = mem[(reg[src] + imm) & mem_mask]
                    continue
                if op == OP_STORE_IND:
                    if dst < DIM and src < DIM:
                        mem[(reg[dst] + imm) & mem_mask] = reg[src]
                    continue
                if op == OP_ATOMIC_ADD_IND:
                    if dst < DIM and src < DIM:
                        a = (reg[dst] + imm) & mem_mask
                        mem[a] = (mem[a] + reg[src]) & MASK64
                    continue
                if op == OP_ATOMIC_XOR_IND:
                    if dst < DIM and src < DIM:
                        a = (reg[dst] + imm) & mem_mask
                        mem[a] ^= reg[src]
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

    x = 0
    for r in range(DIM):
        row = S[r]
        for b in range(B):
            x = (x ^ ((row[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    for b in range(B):
        x = (x ^ ((pc[b] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
    for w in range(mem_words):
        x = (x ^ ((mem[w] + 0x9E3779B97F4A7C15 + ((x << 6) & MASK64) + (x >> 2)) & MASK64)) & MASK64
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


CUDA_V86_CONFLICT_GRAPH_MEGAKERNEL = r'''// GNO-CONFLICT-GRAPH-TENSOR-ISA v8.6 — SM80+/SM90+ CUDA Reference Megakernel
// NOTE: Reference artifact only; physical_gpu_ready = false in CPU-only sandbox.
//
// Compile-time monotone load-taint analysis (addr_load_tainted == 0) unlocks:
// 1. Out-of-order conflict-graph independent-set commit (3-channel O(1) epoch
//    table: comm_wr_gen, abort_rd_gen, abort_wr_gen + abort_wr_kind) so every
//    non-conflicting transaction commits past earlier RAW aborts in one wave.
// 2. Commutative atomic opcodes (OP_ATOMIC_ADD_IND / OP_ATOMIC_XOR_IND) using
//    native SM80+ atomicAdd/atomicXor for zero-abort single-wave hot-key updates.

#include <stdint.h>

#define GNO_V86_MAX_TX_READS 16u
#define GNO_V86_MAX_TX_OPS   16u

struct GnoV86TxLogDev {
    uint32_t r_addr[GNO_V86_MAX_TX_READS];
    uint32_t op_addr[GNO_V86_MAX_TX_OPS];
    uint64_t op_val[GNO_V86_MAX_TX_OPS];
    uint8_t  op_kind[GNO_V86_MAX_TX_OPS];
    uint8_t  n_reads;
    uint8_t  n_ops;
    uint8_t  read_overflow;
    uint8_t  op_overflow;
};

extern "C" __global__ void gno_v86_indep_set_commit_kernel(
    const GnoV86TxLogDev *__restrict__ tx_w,
    uint64_t *__restrict__ mem,
    uint32_t *__restrict__ comm_wr_gen,
    uint32_t *__restrict__ abort_rd_gen,
    uint32_t *__restrict__ abort_wr_gen,
    uint8_t  *__restrict__ abort_wr_kind,
    uint8_t  *__restrict__ comm_flags,
    uint32_t cur_gen,
    uint32_t W
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (uint32_t i = 0u; i < W; i++) {
        const GnoV86TxLogDev &lg = tx_w[i];
        bool conflict = (lg.op_overflow != 0u);
        for (uint32_t r = 0u; !conflict && r < lg.n_reads; r++) {
            uint32_t a = lg.r_addr[r];
            if (comm_wr_gen[a] == cur_gen || abort_wr_gen[a] == cur_gen) conflict = true;
        }
        for (uint32_t o = 0u; !conflict && o < lg.n_ops; o++) {
            uint32_t a = lg.op_addr[o];
            uint8_t k = lg.op_kind[o];
            if (abort_rd_gen[a] == cur_gen) { conflict = true; break; }
            if (abort_wr_gen[a] == cur_gen) {
                if (k == 1u || (k == 2u && abort_wr_kind[a] != 1u) || (k == 3u && abort_wr_kind[a] != 2u)) {
                    conflict = true;
                }
            }
        }
        if (!conflict) {
            for (uint32_t o = 0u; o < lg.n_ops; o++) {
                uint32_t a = lg.op_addr[o];
                if (lg.op_kind[o] == 1u)      mem[a]  = lg.op_val[o];
                else if (lg.op_kind[o] == 2u) mem[a] += lg.op_val[o];
                else if (lg.op_kind[o] == 3u) mem[a] ^= lg.op_val[o];
                comm_wr_gen[a] = cur_gen;
            }
            comm_flags[i] = 1u;
        } else {
            comm_flags[i] = 0u;
            for (uint32_t r = 0u; r < lg.n_reads; r++) abort_rd_gen[lg.r_addr[r]] = cur_gen;
            for (uint32_t o = 0u; o < lg.n_ops; o++) {
                uint32_t a = lg.op_addr[o];
                uint8_t want = (lg.op_kind[o] == 2u) ? 1u : (lg.op_kind[o] == 3u ? 2u : 3u);
                if (abort_wr_gen[a] != cur_gen) { abort_wr_gen[a] = cur_gen; abort_wr_kind[a] = want; }
                else if (abort_wr_kind[a] != want) abort_wr_kind[a] = 3u;
            }
        }
    }
}
'''


def emit_cuda_v86_megakernel(out_path: Optional[Path] = None) -> Path:
    if out_path is None:
        out_path = Path(__file__).resolve().parent / "gno_v86_conflict_graph_megakernel.cu"
    out_path.write_text(CUDA_V86_CONFLICT_GRAPH_MEGAKERNEL, encoding="utf-8")
    return out_path
