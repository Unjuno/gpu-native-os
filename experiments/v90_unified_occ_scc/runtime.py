"""Runtime wrapper, multi-tier C compiler, and independent Pure-Python exact Z/2^64Z oracle for v9.0."""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DIR = Path(__file__).resolve().parent
C_SRC = DIR / "gno_v90_unified_occ_scc.c"
CU_SRC = DIR / "gno_v90_unified_occ_scc_megakernel.cu"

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

# Indirect memory & commutative atomic opcodes (16..19)
OP_LOAD_IND = 16
OP_STORE_IND = 17
OP_ATOMIC_ADD_IND = 18
OP_ATOMIC_XOR_IND = 19

# Block terminators
TERM_HALT = 0
TERM_JUMP = 1
TERM_BRANCH_BIT = 2
TERM_BRANCH_LT = 3
TERM_LOOP_DEC = 4

# Execution modes
MODE_SCALAR_SERIAL = 0
MODE_OCC_FIXED_FULL = 1
MODE_OCC_PREFIX_V85 = 2
MODE_OCC_INDEP_V86 = 3
MODE_UNIFIED_V90 = 4
MODE_AUTO = 5

MODE_NAMES = {
    MODE_SCALAR_SERIAL: "scalar_serial",
    MODE_OCC_FIXED_FULL: "occ_fixed_full",
    MODE_OCC_PREFIX_V85: "occ_prefix_v85",
    MODE_OCC_INDEP_V86: "occ_indep_v86",
    MODE_UNIFIED_V90: "unified_v90",
    MODE_AUTO: "auto",
}


class GnoV90InstrC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV90BlockDescC(ctypes.Structure):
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


class GnoV90PolicyC(ctypes.Structure):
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
        ("enable_scc_ir", ctypes.c_uint32),
        ("max_gather_amp_milli", ctypes.c_uint32),
        ("enable_flow_taint", ctypes.c_uint32),
    ]


class GnoV90BenchResultC(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("mem_words", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
        ("addr_load_tainted_v86", ctypes.c_uint32),
        ("addr_load_tainted_v90", ctypes.c_uint32),
        ("addr_load_tainted", ctypes.c_uint32),
        ("used_indep_set", ctypes.c_uint32),
        ("used_blind_fastpath", ctypes.c_uint32),
        ("scc_fused_applies", ctypes.c_uint32),
        ("scc_staged_applies", ctypes.c_uint32),
        ("max_gather_amp_milli_seen", ctypes.c_uint32),
        ("max_scc_active_dim", ctypes.c_uint32),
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


@dataclass
class BlockSpec:
    instrs: List[Tuple[int, int, int, int]]
    term_kind: int = TERM_HALT
    cond_reg: int = 0
    cond_shift: int = 0
    target_true: int = HALT_PC
    target_false: int = HALT_PC
    cond_imm: int = 0


def default_policy(
    *,
    density_thresh_permille: int = 350,
    min_blk_instr_for_fuse: int = 8,
    min_t_for_dyadic: int = 2,
    init_window: int = 128,
    min_window: int = 16,
    headroom_permille: int = 1500,
    grow_permille: int = 2000,
    serial_fallback_thresh: int = 12,
    enable_prefix_hoist: int = 1,
    indep_init_window: int = 512,
    indep_shrink_permille: int = 400,
    enable_blind_fastpath: int = 1,
    enable_scc_ir: int = 1,
    max_gather_amp_milli: int = 2500,
    enable_flow_taint: int = 1,
) -> GnoV90PolicyC:
    return GnoV90PolicyC(
        density_thresh_permille=density_thresh_permille,
        min_blk_instr_for_fuse=min_blk_instr_for_fuse,
        min_t_for_dyadic=min_t_for_dyadic,
        init_window=init_window,
        min_window=min_window,
        headroom_permille=headroom_permille,
        grow_permille=grow_permille,
        serial_fallback_thresh=serial_fallback_thresh,
        enable_prefix_hoist=enable_prefix_hoist,
        indep_init_window=indep_init_window,
        indep_shrink_permille=indep_shrink_permille,
        enable_blind_fastpath=enable_blind_fastpath,
        enable_scc_ir=enable_scc_ir,
        max_gather_amp_milli=max_gather_amp_milli,
        enable_flow_taint=enable_flow_taint,
    )


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def load_v90_lib(tier: str = "native") -> ctypes.CDLL:
    if tier in _LIB_CACHE:
        return _LIB_CACHE[tier]
    tier_flags = {
        "native": ["-O3", "-march=native"],
        "avx2": ["-O3", "-mavx2", "-mno-avx512f"],
        "scalar": ["-O3", "-mno-avx", "-mno-avx2", "-mno-avx512f"],
    }
    if tier not in tier_flags:
        raise ValueError(f"Unknown tier: {tier}")
    so_path = DIR / f"libgno_v90_{tier}.so"
    if not so_path.exists() or so_path.stat().st_mtime < C_SRC.stat().st_mtime:
        cmd = [
            "gcc",
            *tier_flags[tier],
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(C_SRC),
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.gno_v90_run_unified_occ_scc.argtypes = [
        ctypes.POINTER(GnoV90InstrC),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV90BlockDescC),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV90PolicyC),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV90BenchResultC),
    ]
    lib.gno_v90_run_unified_occ_scc.restype = ctypes.c_int
    _LIB_CACHE[tier] = lib
    return lib


def run_v90(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int,
    max_steps: int,
    mode: int,
    *,
    init_loop_cnt: Optional[Sequence[int]] = None,
    policy: Optional[GnoV90PolicyC] = None,
    seed: int = 42,
    tier: str = "native",
) -> GnoV90BenchResultC:
    lib = load_v90_lib(tier)
    flat_instrs: List[GnoV90InstrC] = []
    c_blocks = (GnoV90BlockDescC * len(blocks))()
    for idx, blk in enumerate(blocks):
        off = len(flat_instrs)
        for op, dst, src, imm in blk.instrs:
            flat_instrs.append(GnoV90InstrC(op, dst, src, 0, imm & MASK64))
        c_blocks[idx] = GnoV90BlockDescC(
            instr_offset=off,
            n_instr=len(blk.instrs),
            term_kind=blk.term_kind,
            cond_reg=blk.cond_reg,
            cond_shift=blk.cond_shift,
            target_true=blk.target_true,
            target_false=blk.target_false,
            cond_imm=blk.cond_imm & MASK64,
        )
    if not flat_instrs:
        flat_instrs.append(GnoV90InstrC(OP_ADDI, 0, 0, 0, 0))
    c_instrs = (GnoV90InstrC * len(flat_instrs))(*flat_instrs)
    B = len(init_pc)
    c_pc = (ctypes.c_uint32 * B)(*init_pc)
    c_lc = (ctypes.c_uint32 * B)(*init_loop_cnt) if init_loop_cnt is not None else None
    pol_ptr = ctypes.byref(policy) if policy is not None else None
    out = GnoV90BenchResultC()
    rc = lib.gno_v90_run_unified_occ_scc(
        c_instrs,
        len(flat_instrs),
        c_blocks,
        len(blocks),
        c_pc,
        c_lc,
        B,
        mem_words,
        max_steps,
        mode,
        pol_ptr,
        seed,
        ctypes.byref(out),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v90_run_unified_occ_scc failed with rc={rc}")
    return out


# =========================================================================
# Independent Pure-Python Bit-Exact Z/2^64Z Strict-Serial Oracle
# =========================================================================
def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    z = (z ^ (z >> 31)) & MASK64
    return z, state


def _rol64(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


def pure_python_oracle_hash(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int,
    max_steps: int,
    *,
    init_loop_cnt: Optional[Sequence[int]] = None,
    seed: int = 42,
) -> int:
    B = len(init_pc)
    mem_mask = mem_words - 1
    rng = (0x123456789ABCDEF0 ^ ((seed * 0x9E3779B97F4A7C15) & MASK64)) & MASK64

    S = [[0] * B for _ in range(DIM)]
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(B):
            val, rng = _splitmix64(rng)
            row[b] = val
    for b in range(B):
        S[CONST_LANE][b] = 1
    if init_loop_cnt is not None:
        for b in range(B):
            S[0][b] = init_loop_cnt[b] & MASK64

    mem = [0] * mem_words
    for w in range(mem_words):
        val, rng = _splitmix64(rng)
        mem[w] = val
    pc = list(init_pc)
    n_blocks = len(blocks)

    for b in range(B):
        reg = [S[r][b] for r in range(DIM)]
        reg[CONST_LANE] = 1
        cur_pc = pc[b]
        steps = 0
        while cur_pc < n_blocks and steps < max_steps:
            blk = blocks[cur_pc]
            for op, dst, src, imm in blk.instrs:
                imm64 = imm & MASK64
                if op == OP_LOAD_IND:
                    if src < DIM:
                        addr = (reg[src] + imm64) & mem_mask
                        if dst < CONST_LANE:
                            reg[dst] = mem[addr]
                elif op == OP_STORE_IND:
                    if dst < DIM and src < DIM:
                        addr = (reg[dst] + imm64) & mem_mask
                        mem[addr] = reg[src]
                elif op == OP_ATOMIC_ADD_IND:
                    if dst < DIM and src < DIM:
                        addr = (reg[dst] + imm64) & mem_mask
                        mem[addr] = (mem[addr] + reg[src]) & MASK64
                elif op == OP_ATOMIC_XOR_IND:
                    if dst < DIM and src < DIM:
                        addr = (reg[dst] + imm64) & mem_mask
                        mem[addr] = (mem[addr] ^ reg[src]) & MASK64
                elif dst < CONST_LANE:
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
                        reg[dst] = (reg[dst] + imm64) & MASK64
                    elif op == OP_MULI:
                        reg[dst] = (reg[dst] * imm64) & MASK64
                    elif op == OP_MAC:
                        if src < DIM:
                            reg[dst] = (reg[dst] + imm64 * reg[src]) & MASK64
                    elif op == OP_SWAP:
                        if src < CONST_LANE and src != dst:
                            reg[dst], reg[src] = reg[src], reg[dst]
                    elif op == OP_LOADI:
                        reg[dst] = imm64
                    elif op == OP_XOR:
                        if src < DIM:
                            reg[dst] ^= reg[src]
                    elif op == OP_XORI:
                        reg[dst] ^= imm64
                    elif op == OP_AND:
                        if src < DIM:
                            reg[dst] &= reg[src]
                    elif op == OP_ANDI:
                        reg[dst] &= imm64
                    elif op == OP_OR:
                        if src < DIM:
                            reg[dst] |= reg[src]
                    elif op == OP_SHLI:
                        reg[dst] = (reg[dst] << (imm64 & 63)) & MASK64
                    elif op == OP_SHRI:
                        reg[dst] = (reg[dst] >> (imm64 & 63)) & MASK64
                    elif op == OP_CMOV_LT:
                        if src < DIM and reg[dst] < reg[src]:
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
            steps += 1

        for r in range(CONST_LANE):
            S[r][b] = reg[r]
        pc[b] = cur_pc

    h = 0x517CC1B727220A95
    for r in range(CONST_LANE):
        row = S[r]
        for b in range(B):
            x = row[b] ^ (((r * 0x9E3779B97F4A7C15) + (b * 0xBF58476D1CE4E5B9)) & MASK64)
            h ^= x
            h = _rol64(h, 13)
            h = (h * 0x94D049BB133111EB) & MASK64
    for b in range(B):
        h ^= (pc[b] + 0xD1B54A32D192ED03 * (b + 1)) & MASK64
        h = _rol64(h, 7)
    for w in range(mem_words):
        h ^= (mem[w] + 0x9E3779B97F4A7C15 * (w + 1)) & MASK64
        h = _rol64(h, 11)
        h = (h * 0xBF58476D1CE4E5B9) & MASK64
    return h
