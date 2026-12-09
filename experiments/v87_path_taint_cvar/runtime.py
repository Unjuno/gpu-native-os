"""Python runtime, ctypes ABI bindings, independent Pure-Python exact mod 2^64
strict-serial 23-opcode CFG+Memory+Atomic+CAS oracle, and workload builders for v8.7.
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
MAX_BLOCKS = 32
MAX_CYCLE_LEN = 8
MAX_POWERS = 16
HALT_PC = 0xFFFF
MAX_TX_OPS = 16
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

# Dynamic indirect memory, 4 commutative atomics & lock-free CAS opcodes (16..22)
OP_LOAD_IND = 16
OP_STORE_IND = 17
OP_ATOMIC_ADD_IND = 18
OP_ATOMIC_XOR_IND = 19
OP_ATOMIC_MIN_IND = 20
OP_ATOMIC_MAX_IND = 21
OP_CAS_IND = 22

# CFG block terminator kinds
TERM_HALT = 0
TERM_JUMP = 1
TERM_BRANCH_BIT = 2
TERM_BRANCH_LT = 3
TERM_LOOP_DEC = 4

# Execution modes (all 6 produce bit-identical strict-serial 0..B-1 final state)
MODE_SCALAR_SERIAL = 0
MODE_OCC_FIXED_FULL = 1
MODE_OCC_PREFIX_V85 = 2
MODE_OCC_INDEP_V86 = 3
MODE_OCC_PATH_TAINT = 4
MODE_AUTO = 5

ALL_MODES: Tuple[int, ...] = (
    MODE_SCALAR_SERIAL,
    MODE_OCC_FIXED_FULL,
    MODE_OCC_PREFIX_V85,
    MODE_OCC_INDEP_V86,
    MODE_OCC_PATH_TAINT,
    MODE_AUTO,
)

MODE_NAMES: Dict[int, str] = {
    MODE_SCALAR_SERIAL: "scalar_serial",
    MODE_OCC_FIXED_FULL: "occ_fixed_full",
    MODE_OCC_PREFIX_V85: "occ_prefix_v85",
    MODE_OCC_INDEP_V86: "occ_indep_v86",
    MODE_OCC_PATH_TAINT: "occ_path_taint_v87",
    MODE_AUTO: "auto",
}


class GnoV87Instr(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV87BlockDesc(ctypes.Structure):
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


class GnoV87Policy(ctypes.Structure):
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
        ("enable_path_taint", ctypes.c_uint32),
        ("direct_serial_mem_thresh", ctypes.c_uint32),
    ]


class GnoV87BenchResult(ctypes.Structure):
    _fields_ = [
        ("mode_requested", ctypes.c_uint32),
        ("mode_selected", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("mem_words", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
        ("static_taint_v86", ctypes.c_uint32),
        ("static_taint_refined", ctypes.c_uint32),
        ("used_indep_set", ctypes.c_uint32),
        ("used_path_taint", ctypes.c_uint32),
        ("used_blind_fastpath", ctypes.c_uint32),
        ("used_direct_serial_gate", ctypes.c_uint32),
        ("tainted_barriers_hit", ctypes.c_uint32),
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
class PolicyV87:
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
    enable_path_taint: int = 1
    direct_serial_mem_thresh: int = 64

    def to_c(self) -> GnoV87Policy:
        return GnoV87Policy(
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
            enable_path_taint=self.enable_path_taint,
            direct_serial_mem_thresh=self.direct_serial_mem_thresh,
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


@dataclass(frozen=True)
class WorkloadSpec:
    name: str
    blocks: List[BlockSpec]
    init_pc: List[int]
    mem_words: int
    max_steps: int
    init_loop_cnt: Optional[List[int]] = None
    seed: int = 870


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def build_and_load_lib_v87(
    extra_cflags: Sequence[str] = ("-march=native",),
    tag: str = "native",
) -> ctypes.CDLL:
    """Compile gno_v87_path_taint_cvar_isa.c into libgno_v87_path_taint_cvar.so and load it."""
    if tag in _LIB_CACHE:
        return _LIB_CACHE[tag]

    here = Path(__file__).resolve().parent
    src = here / "gno_v87_path_taint_cvar_isa.c"
    build_dir = here / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_name = (
        "libgno_v87_path_taint_cvar.so"
        if tag == "native"
        else f"libgno_v87_path_taint_cvar_{tag}.so"
    )
    so_path = build_dir / so_name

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
    lib.gno_v87_run_path_taint.argtypes = [
        ctypes.POINTER(GnoV87Instr),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV87BlockDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV87Policy),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV87BenchResult),
    ]
    lib.gno_v87_run_path_taint.restype = ctypes.c_int
    _LIB_CACHE[tag] = lib
    return lib


def run_v87_path_taint(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int = 4096,
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    mode: int = MODE_AUTO,
    policy: Optional[PolicyV87] = None,
    seed: int = 42,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV87BenchResult:
    if lib is None:
        lib = build_and_load_lib_v87()

    flat_instrs: List[Tuple[int, int, int, int]] = []
    c_blocks = (GnoV87BlockDesc * len(blocks))()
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

    c_instrs = (GnoV87Instr * max(1, len(flat_instrs)))()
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

    c_pol = (policy or PolicyV87()).to_c()
    res = GnoV87BenchResult()
    rc = lib.gno_v87_run_path_taint(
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
        raise RuntimeError(f"gno_v87_run_path_taint failed with rc={rc}")
    return res


def run_workload_v87(
    wl: WorkloadSpec,
    mode: int = MODE_AUTO,
    policy: Optional[PolicyV87] = None,
    lib: Optional[ctypes.CDLL] = None,
) -> GnoV87BenchResult:
    return run_v87_path_taint(
        blocks=wl.blocks,
        init_pc=wl.init_pc,
        mem_words=wl.mem_words,
        max_steps=wl.max_steps,
        init_loop_cnt=wl.init_loop_cnt,
        mode=mode,
        policy=policy,
        seed=wl.seed,
        lib=lib,
    )


def _splitmix64(state: int) -> Tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def run_python_oracle_v87(
    blocks: Sequence[BlockSpec],
    init_pc: Sequence[int],
    mem_words: int = 4096,
    max_steps: int = 256,
    init_loop_cnt: Optional[Sequence[int]] = None,
    seed: int = 42,
) -> int:
    """Independent Pure-Python exact mod 2^64 strict-serial (0..B-1) 23-opcode oracle."""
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
                if op == OP_ATOMIC_MIN_IND:
                    if dst < DIM and src < DIM:
                        a = (reg[dst] + imm) & mem_mask
                        if reg[src] < mem[a]:
                            mem[a] = reg[src]
                    continue
                if op == OP_ATOMIC_MAX_IND:
                    if dst < DIM and src < DIM:
                        a = (reg[dst] + imm) & mem_mask
                        if reg[src] > mem[a]:
                            mem[a] = reg[src]
                    continue
                if op == OP_CAS_IND:
                    if dst < DIM and src < DIM:
                        a = (reg[dst] + imm) & mem_mask
                        old = mem[a]
                        if old == reg[src]:
                            mem[a] = reg[(src + 1) & 63]
                        if src < CONST_LANE:
                            reg[src] = old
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


# Alias for backward compatibility with v8.6 naming conventions
reference_exec_strict_serial_python = run_python_oracle_v87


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


# ---------------------------------------------------------------------------
# Workload Builders (v8.7)
# ---------------------------------------------------------------------------


def build_kv_untainted(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 871,
) -> WorkloadSpec:
    """Untainted RMW KV workload (static_taint_v86 == 0, static_taint_refined == 0)."""
    blocks = [
        BlockSpec(
            gen_affine_slice(16, 1, 16, 701)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_XOR, 20, 2, 0),
                (OP_ADDI, 20, 0, 0x9E3779B97F4A7C15),
                (OP_STORE_IND, 1, 20, 0),
                (OP_ATOMIC_ADD_IND, 4, 20, 1),
            ],
            TERM_BRANCH_BIT,
            cond_reg=2,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(
            gen_affine_slice(12, 1, 16, 702)
            + [
                (OP_LOAD_IND, 21, 4, 1),
                (OP_ATOMIC_XOR_IND, 5, 21, 2),
            ],
            TERM_HALT,
        ),
        BlockSpec(
            gen_affine_slice(12, 1, 16, 703)
            + [
                (OP_ATOMIC_ADD_IND, 4, 3, 1),
                (OP_LOAD_IND, 22, 4, 1),
                (OP_STORE_IND, 6, 22, 0),
            ],
            TERM_HALT,
        ),
    ]
    pattern = [0, 0, 1, 2, HALT_PC]
    init_pc = [pattern[i % len(pattern)] for i in range(batch_size)]
    return WorkloadSpec(
        name="kv_untainted",
        blocks=blocks,
        init_pc=init_pc,
        mem_words=mem_words,
        max_steps=8,
        seed=seed,
    )


def build_kv_post_load_compute_branch(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 872,
) -> WorkloadSpec:
    """Load-tainted branch whose BOTH targets are pure-register compute with NO memory ops.

    Proves static_taint_v86 == 1 while static_taint_refined == 0.
    """
    blocks = [
        BlockSpec(
            gen_affine_slice(12, 1, 16, 711)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_ADD, 20, 2, 0),
                (OP_STORE_IND, 1, 20, 0),
            ],
            TERM_BRANCH_BIT,
            cond_reg=20,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(
            gen_affine_slice(14, 20, 32, 712) + gen_nonlin_epilogue(4, 20, 32, 713),
            TERM_HALT,
        ),
        BlockSpec(
            gen_affine_slice(14, 20, 32, 714) + gen_nonlin_epilogue(4, 20, 32, 715),
            TERM_HALT,
        ),
    ]
    return WorkloadSpec(
        name="kv_post_load_compute_branch",
        blocks=blocks,
        init_pc=[0] * batch_size,
        mem_words=mem_words,
        max_steps=8,
        seed=seed,
    )


def build_kv_tainted_mem_branch(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 873,
) -> WorkloadSpec:
    """Load-tainted branch where one target writes memory (static_taint_refined == 1).

    Exercises per-context dynamic path-taint OOO commit and sound tainted-abort barrier.
    """
    blocks = [
        BlockSpec(
            gen_affine_slice(12, 1, 16, 721)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_XOR, 20, 2, 0),
                (OP_STORE_IND, 1, 20, 0),
            ],
            TERM_BRANCH_BIT,
            cond_reg=20,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(
            gen_affine_slice(10, 1, 16, 722)
            + [
                (OP_ATOMIC_ADD_IND, 4, 20, 1),
                (OP_STORE_IND, 5, 20, 0),
            ],
            TERM_HALT,
        ),
        BlockSpec(
            gen_affine_slice(10, 20, 32, 723),
            TERM_HALT,
        ),
    ]
    return WorkloadSpec(
        name="kv_tainted_mem_branch",
        blocks=blocks,
        init_pc=[0] * batch_size,
        mem_words=mem_words,
        max_steps=8,
        seed=seed,
    )


def build_kv_cold_tainted_mixed(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 874,
) -> WorkloadSpec:
    """Untainted branch selects hot untainted RMW path (~85%) vs cold load-tainted memory-branch (~15%).

    Unlocks OOO commits in MODE_OCC_PATH_TAINT where v8.6 fell back to prefix commit.
    """
    cold_threshold = 0x2666666666666666  # ~15% of 2^64
    blocks = [
        BlockSpec(
            gen_affine_slice(10, 4, 16, 731),
            TERM_BRANCH_LT,
            cond_reg=3,
            cond_imm=cold_threshold,
            target_true=2,   # Cold ~15% tainted path
            target_false=1,  # Hot ~85% untainted RMW path
        ),
        BlockSpec(
            gen_affine_slice(14, 4, 16, 732)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_XOR, 20, 4, 0),
                (OP_ADDI, 20, 0, 0x9E3779B97F4A7C15),
                (OP_STORE_IND, 1, 20, 0),
                (OP_ATOMIC_ADD_IND, 2, 20, 1),
            ],
            TERM_HALT,
        ),
        BlockSpec(
            gen_affine_slice(10, 4, 16, 733)
            + [
                (OP_LOAD_IND, 25, 1, 0),
                (OP_STORE_IND, 25, 4, 0),
            ],
            TERM_BRANCH_BIT,
            cond_reg=25,
            cond_shift=0,
            target_true=3,
            target_false=4,
        ),
        BlockSpec(
            [(OP_ATOMIC_ADD_IND, 2, 25, 0)],
            TERM_HALT,
        ),
        BlockSpec(
            [(OP_ATOMIC_XOR_IND, 2, 25, 1)],
            TERM_HALT,
        ),
    ]
    return WorkloadSpec(
        name="kv_cold_tainted_mixed",
        blocks=blocks,
        init_pc=[0] * batch_size,
        mem_words=mem_words,
        max_steps=8,
        seed=seed,
    )


def build_atomic_min_max_watermark(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 875,
) -> WorkloadSpec:
    """Blind ATOMIC_MIN_IND + ATOMIC_MAX_IND + ATOMIC_ADD_IND watermark/telemetry kernel.

    Contains zero LOAD_IND / CAS_IND ops -> zero-abort L1-tiled blind fast path.
    """
    blocks = [
        BlockSpec(
            gen_affine_slice(16, 1, 16, 741)
            + [
                (OP_ATOMIC_MIN_IND, 1, 2, 0),
                (OP_ATOMIC_MAX_IND, 1, 3, 1),
                (OP_ATOMIC_ADD_IND, 4, 5, 0),
            ],
            TERM_BRANCH_LT,
            cond_reg=6,
            cond_imm=(1 << 63),
            target_true=1,
            target_false=2,
        ),
        BlockSpec(
            gen_affine_slice(10, 1, 16, 742)
            + [
                (OP_ATOMIC_MIN_IND, 2, 7, 0),
                (OP_ATOMIC_XOR_IND, 3, 8, 2),
            ],
            TERM_HALT,
        ),
        BlockSpec(
            gen_affine_slice(10, 1, 16, 743)
            + [
                (OP_ATOMIC_MAX_IND, 2, 9, 0),
                (OP_ATOMIC_ADD_IND, 4, 10, 1),
            ],
            TERM_HALT,
        ),
    ]
    return WorkloadSpec(
        name="atomic_min_max_watermark",
        blocks=blocks,
        init_pc=[0] * batch_size,
        mem_words=mem_words,
        max_steps=8,
        seed=seed,
    )


def build_cas_lockfree_claim(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 876,
) -> WorkloadSpec:
    """Lock-free OP_CAS_IND slot claim + stale-CAS read-your-own-write + fallback counter update."""
    blocks = [
        BlockSpec(
            gen_affine_slice(10, 1, 16, 751)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_MOV, 22, 20, 0),
                (OP_MOV, 21, 20, 0),
                (OP_ADD, 21, 2, 0),
                (OP_ADDI, 21, 0, 1),
                (OP_CAS_IND, 1, 20, 0),
                (OP_MOV, 23, 3, 0),
                (OP_CAS_IND, 1, 22, 0),
                (OP_ATOMIC_ADD_IND, 4, 22, 1),
            ],
            TERM_BRANCH_BIT,
            cond_reg=22,
            cond_shift=0,
            target_true=1,
            target_false=2,
        ),
        BlockSpec(
            [
                (OP_LOAD_IND, 24, 1, 0),
                (OP_MOV, 25, 24, 0),
                (OP_ADDI, 25, 0, 0x517CC1B727220A95),
                (OP_CAS_IND, 1, 24, 0),
                (OP_STORE_IND, 5, 24, 0),
            ],
            TERM_HALT,
        ),
        BlockSpec(
            [
                (OP_ATOMIC_MAX_IND, 5, 22, 0),
                (OP_ATOMIC_ADD_IND, 4, 20, 2),
            ],
            TERM_HALT,
        ),
    ]
    return WorkloadSpec(
        name="cas_lockfree_claim",
        blocks=blocks,
        init_pc=[0] * batch_size,
        mem_words=mem_words,
        max_steps=8,
        seed=seed,
    )


def build_cycle3_untainted(
    mem_words: int = 4096,
    batch_size: int = 128,
    seed: int = 877,
) -> WorkloadSpec:
    """3-block affine cycle + indirect RMW epilogue (untainted)."""
    blocks = [
        BlockSpec(gen_affine_slice(14, 1, 16, 761), TERM_JUMP, target_true=1),
        BlockSpec(gen_affine_slice(14, 1, 16, 762), TERM_JUMP, target_true=2),
        BlockSpec(gen_affine_slice(14, 1, 16, 763), TERM_LOOP_DEC, cond_reg=0, target_true=0, target_false=3),
        BlockSpec(
            gen_nonlin_epilogue(4, 1, 16, 764)
            + [
                (OP_LOAD_IND, 20, 1, 0),
                (OP_XOR, 20, 2, 0),
                (OP_STORE_IND, 1, 20, 0),
                (OP_ATOMIC_ADD_IND, 3, 20, 1),
            ],
            TERM_HALT,
        ),
    ]
    loop_pattern = [0, 1, 2, 5, 13, 14, 25, 60]
    loop_cnts = [loop_pattern[i % len(loop_pattern)] for i in range(batch_size)]
    return WorkloadSpec(
        name="cycle3_untainted",
        blocks=blocks,
        init_pc=[0] * batch_size,
        mem_words=mem_words,
        max_steps=41,
        init_loop_cnt=loop_cnts,
        seed=seed,
    )
