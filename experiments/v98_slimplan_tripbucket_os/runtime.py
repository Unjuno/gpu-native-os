"""Python runtime, multi-tier compiler, and independent Pure-Python persistent OS stream oracle for v9.7."""

from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DIR = Path(__file__).resolve().parent
C_SRC = DIR / "gno_v98_slimplan_tripbucket.c"
C_DEPS = (
    C_SRC,
    DIR / "gno_v98_slimplan_tripbucket.h",
    DIR / "gno_v98_scc_kernels.inc",
    DIR / "gno_v98_cache_arena.inc",
)
CU_SRC = DIR / "gno_v98_slimplan_tripbucket_megakernel.cu"

MASK64 = (1 << 64) - 1
DIM = 64
CONST_LANE = 63
HALT_PC = 0xFFFF
NO_LC = 0xFFFFFFFF

# Opcodes (0..19)
OP_MOV = 0
OP_ADD = 1
OP_SUB = 2
OP_ADDI = 3
OP_MULI = 4
OP_MAC = 5
OP_SWAP = 6
OP_LOADI = 7
OP_XOR = 8
OP_XORI = 9
OP_AND = 10
OP_ANDI = 11
OP_OR = 12
OP_SHLI = 13
OP_SHRI = 14
OP_CMOV_LT = 15
OP_LOAD_IND = 16
OP_STORE_IND = 17
OP_ATOMIC_ADD_IND = 18
OP_ATOMIC_XOR_IND = 19

# Terminators
TERM_HALT = 0
TERM_JUMP = 1
TERM_BRANCH_BIT = 2
TERM_BRANCH_LT = 3
TERM_LOOP_DEC = 4

# Controlled Modes (all bit-exact identical in Z/2^64Z)
MODE_M0_SCALAR_SERIAL = 0
MODE_M1_V90_UNIFIED_NOCACHE = 1
MODE_M2_V93_COSTMODEL_JIT = 2
MODE_M3_V97_REG4SCC_DIRECT = 3
MODE_M4_V98_SLIMPLAN_BUCKET = 4


class GnoV98InstrC(ctypes.Structure):
    _fields_ = [
        ("op", ctypes.c_uint8),
        ("dst", ctypes.c_uint8),
        ("src", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
        ("imm", ctypes.c_uint64),
    ]


class GnoV98BlockDescC(ctypes.Structure):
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


class GnoV98ProgramDescC(ctypes.Structure):
    _fields_ = [
        ("prog_id", ctypes.c_uint32),
        ("prog_version", ctypes.c_uint32),
        ("block_offset", ctypes.c_uint32),
        ("n_blocks", ctypes.c_uint32),
        ("max_steps", ctypes.c_uint32),
    ]


class GnoV98DispatchCmdC(ctypes.Structure):
    _fields_ = [
        ("catalog_idx", ctypes.c_uint32),
        ("batch_size", ctypes.c_uint32),
        ("seed", ctypes.c_uint32),
        ("init_pc_offset", ctypes.c_uint32),
        ("init_lc_offset", ctypes.c_uint32),
    ]


class GnoV98PolicyC(ctypes.Structure):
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
        ("max_gather_amp_milli", ctypes.c_uint32),
        ("l1_cap", ctypes.c_uint32),
        ("l2_cap", ctypes.c_uint32),
        ("promote_hits", ctypes.c_uint32),
        ("cold_scc_batch_thresh", ctypes.c_uint32),
        ("init_window_permille", ctypes.c_uint32),
        ("indep_window_permille", ctypes.c_uint32),
        ("cold_scc_bk_thresh", ctypes.c_uint32),
        ("cold_scc_min_b", ctypes.c_uint32),
        ("wcc_cost_budget_milli", ctypes.c_uint32),
        ("enable_sticky_tier1_hotpatch", ctypes.c_uint32),
        ("wcc_min_depth_milli", ctypes.c_uint32),
        ("sticky_min_prev_hits", ctypes.c_uint32),
        ("churn_epoch_thresh", ctypes.c_uint32),
        ("churn_cool_hits", ctypes.c_uint32),
        ("direct_pow_min_w", ctypes.c_uint32),
        ("enable_zerocopy_blind", ctypes.c_uint32),
        ("trip_bucket_min_w", ctypes.c_uint32),
        ("enable_occ_narrow_mask", ctypes.c_uint32),
    ]


class GnoV98StreamResultC(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_uint32),
        ("n_dispatches", ctypes.c_uint32),
        ("mem_words", ctypes.c_uint32),
        ("l1_hits", ctypes.c_uint32),
        ("l2_hits", ctypes.c_uint32),
        ("cache_misses", ctypes.c_uint32),
        ("version_invalidations", ctypes.c_uint32),
        ("workspace_allocs", ctypes.c_uint32),
        ("tier0_compiles", ctypes.c_uint32),
        ("tier1_upgrades", ctypes.c_uint32),
        ("tier1_direct_compiles", ctypes.c_uint32),
        ("total_waves", ctypes.c_uint32),
        ("total_ooo_commits", ctypes.c_uint32),
        ("total_scc_fused", ctypes.c_uint32),
        ("total_scc_staged", ctypes.c_uint32),
        ("wcc_relaxed_fusions", ctypes.c_uint32),
        ("sticky_tier1_recompiles", ctypes.c_uint32),
        ("cycle_power_macs_monolithic", ctypes.c_uint64),
        ("cycle_power_macs_wcc", ctypes.c_uint64),
        ("wcc_depth_rejected", ctypes.c_uint32),
        ("wcc_cycle_unlocked", ctypes.c_uint32),
        ("sticky_churn_skipped", ctypes.c_uint32),
        ("scc_inplace_1reg_ops", ctypes.c_uint64),
        ("scc_tmp_copyback_saved", ctypes.c_uint64),
        ("scc_inplace_2reg_ops", ctypes.c_uint64),
        ("churn_epoch_suppressed", ctypes.c_uint32),
        ("cycle_scc_bits_built", ctypes.c_uint32),
        ("cycle_scc_bits_skipped", ctypes.c_uint32),
        ("scc_inplace_1reg_fused_ops", ctypes.c_uint64),
        ("scc_inplace_3reg_ops", ctypes.c_uint64),
        ("scc_inplace_4reg_ops", ctypes.c_uint64),
        ("direct_pow_compiles", ctypes.c_uint32),
        ("direct_pow_hits", ctypes.c_uint32),
        ("direct_pow_passes_saved", ctypes.c_uint32),
        ("cycle_pow_incremental_exts", ctypes.c_uint32),
        ("zerocopy_blind_elems_saved", ctypes.c_uint64),
        ("slim_plan_bytes_saved", ctypes.c_uint64),
        ("trip_bucket_dispatches", ctypes.c_uint32),
        ("trip_bucket_passes_saved", ctypes.c_uint32),
        ("common_prefix_collapses", ctypes.c_uint32),
        ("occ_narrow_elems_saved", ctypes.c_uint64),
        ("occ_contig_waves", ctypes.c_uint32),
        ("total_tx_committed", ctypes.c_uint64),
        ("total_aborts", ctypes.c_uint64),
        ("total_instr_execs", ctypes.c_uint64),
        ("compile_us", ctypes.c_double),
        ("exec_us", ctypes.c_double),
        ("commit_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("m_tx_per_sec", ctypes.c_double),
        ("stream_xor_64", ctypes.c_uint64),
        ("final_mem_xor_64", ctypes.c_uint64),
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


@dataclass
class ProgramSpec:
    prog_id: int
    prog_version: int
    blocks: List[BlockSpec]
    max_steps: int


@dataclass
class DispatchSpec:
    catalog_idx: int
    init_pc: List[int]
    init_loop_cnt: Optional[List[int]]
    seed: int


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
    indep_init_window: int = 256,
    indep_shrink_permille: int = 400,
    enable_blind_fastpath: int = 1,
    max_gather_amp_milli: int = 2500,
    l1_cap: int = 4,
    l2_cap: int = 16,
    promote_hits: int = 2,
    cold_scc_batch_thresh: int = 512,
    init_window_permille: int = 500,
    indep_window_permille: int = 1000,
    cold_scc_bk_thresh: int = 2048,
    cold_scc_min_b: int = 64,
    wcc_cost_budget_milli: int = 2000,
    enable_sticky_tier1_hotpatch: int = 1,
    wcc_min_depth_milli: int = 4000,
    sticky_min_prev_hits: int = 2,
    churn_epoch_thresh: int = 2,
    churn_cool_hits: int = 8,
    direct_pow_min_w: int = 32,
    enable_zerocopy_blind: int = 1,
    trip_bucket_min_w: int = 16,
    enable_occ_narrow_mask: int = 1,
) -> GnoV98PolicyC:
    return GnoV98PolicyC(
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
        max_gather_amp_milli=max_gather_amp_milli,
        l1_cap=l1_cap,
        l2_cap=l2_cap,
        promote_hits=promote_hits,
        cold_scc_batch_thresh=cold_scc_batch_thresh,
        init_window_permille=init_window_permille,
        indep_window_permille=indep_window_permille,
        cold_scc_bk_thresh=cold_scc_bk_thresh,
        cold_scc_min_b=cold_scc_min_b,
        wcc_cost_budget_milli=wcc_cost_budget_milli,
        enable_sticky_tier1_hotpatch=enable_sticky_tier1_hotpatch,
        wcc_min_depth_milli=wcc_min_depth_milli,
        sticky_min_prev_hits=sticky_min_prev_hits,
        churn_epoch_thresh=churn_epoch_thresh,
        churn_cool_hits=churn_cool_hits,
        direct_pow_min_w=direct_pow_min_w,
        enable_zerocopy_blind=enable_zerocopy_blind,
        trip_bucket_min_w=trip_bucket_min_w,
        enable_occ_narrow_mask=enable_occ_narrow_mask,
    )


_LIB_CACHE: Dict[str, ctypes.CDLL] = {}


def load_v98_lib(tier: str = "native") -> ctypes.CDLL:
    if tier in _LIB_CACHE:
        return _LIB_CACHE[tier]
    tier_flags = {
        "native": ["-O3", "-march=native"],
        "avx2": ["-O3", "-mavx2", "-mno-avx512f"],
        "scalar": ["-O3", "-mno-avx", "-mno-avx2", "-mno-avx512f"],
    }
    so_path = DIR / f"libgno_v98_{tier}.so"
    latest_src = max(p.stat().st_mtime for p in C_DEPS)
    if not so_path.exists() or so_path.stat().st_mtime < latest_src:
        subprocess.run(
            ["gcc", *tier_flags[tier], "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", str(C_SRC), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.gno_v98_run_os_stream.argtypes = [
        ctypes.POINTER(GnoV98InstrC),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV98BlockDescC),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV98ProgramDescC),
        ctypes.c_uint32,
        ctypes.POINTER(GnoV98DispatchCmdC),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(GnoV98PolicyC),
        ctypes.POINTER(GnoV98StreamResultC),
    ]
    lib.gno_v98_run_os_stream.restype = ctypes.c_int
    _LIB_CACHE[tier] = lib
    return lib


class PreparedStream:
    """Pre-marshaled ctypes buffers so benchmark timing excludes Python marshaling."""

    def __init__(
        self,
        programs: Sequence[ProgramSpec],
        dispatches: Sequence[DispatchSpec],
        mem_words: int,
        mem_seed: int = 9700,
    ) -> None:
        self.programs = list(programs)
        self.dispatches = list(dispatches)
        self.mem_words = mem_words
        self.mem_seed = mem_seed

        flat_instrs: List[GnoV98InstrC] = []
        flat_blocks: List[GnoV98BlockDescC] = []
        c_progs = (GnoV98ProgramDescC * len(programs))()
        for pi, pr in enumerate(programs):
            boff = len(flat_blocks)
            for blk in pr.blocks:
                ioff = len(flat_instrs)
                for op, dst, src, imm in blk.instrs:
                    flat_instrs.append(GnoV98InstrC(op, dst, src, 0, imm & MASK64))
                flat_blocks.append(
                    GnoV98BlockDescC(
                        ioff,
                        len(blk.instrs),
                        blk.term_kind,
                        blk.cond_reg,
                        blk.cond_shift,
                        blk.target_true,
                        blk.target_false,
                        blk.cond_imm & MASK64,
                    )
                )
            c_progs[pi] = GnoV98ProgramDescC(pr.prog_id, pr.prog_version, boff, len(pr.blocks), pr.max_steps)

        if not flat_instrs:
            flat_instrs.append(GnoV98InstrC(OP_ADDI, 0, 0, 0, 0))
        self.c_instrs = (GnoV98InstrC * len(flat_instrs))(*flat_instrs)
        self.c_blocks = (GnoV98BlockDescC * len(flat_blocks))(*flat_blocks)
        self.c_progs = c_progs
        self.n_instrs = len(flat_instrs)
        self.n_blocks = len(flat_blocks)
        self.n_progs = len(programs)

        flat_pc: List[int] = []
        flat_lc: List[int] = []
        c_cmds = (GnoV98DispatchCmdC * len(dispatches))()
        for di, dp in enumerate(dispatches):
            pcoff = len(flat_pc)
            flat_pc.extend(dp.init_pc)
            if dp.init_loop_cnt is not None:
                lcoff = len(flat_lc)
                flat_lc.extend(dp.init_loop_cnt)
            else:
                lcoff = NO_LC
            c_cmds[di] = GnoV98DispatchCmdC(dp.catalog_idx, len(dp.init_pc), dp.seed, pcoff, lcoff)

        self.c_cmds = c_cmds
        self.n_cmds = len(dispatches)
        self.c_pc = (ctypes.c_uint32 * len(flat_pc))(*flat_pc)
        self.c_lc = (ctypes.c_uint32 * len(flat_lc))(*flat_lc) if flat_lc else None

    def run(self, mode: int, *, policy: Optional[GnoV98PolicyC] = None, tier: str = "native") -> GnoV98StreamResultC:
        lib = load_v98_lib(tier)
        pol_ptr = ctypes.byref(policy) if policy is not None else None
        out = GnoV98StreamResultC()
        rc = lib.gno_v98_run_os_stream(
            self.c_instrs,
            self.n_instrs,
            self.c_blocks,
            self.n_blocks,
            self.c_progs,
            self.n_progs,
            self.c_cmds,
            self.n_cmds,
            self.c_pc,
            self.c_lc,
            self.mem_words,
            self.mem_seed,
            mode,
            pol_ptr,
            ctypes.byref(out),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v98_run_os_stream failed rc={rc}")
        return out


# =========================================================================
# Independent Pure-Python Bit-Exact Multi-Program Stream Oracle (Z/2^64Z)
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


def pure_python_stream_oracle(
    programs: Sequence[ProgramSpec],
    dispatches: Sequence[DispatchSpec],
    mem_words: int,
    mem_seed: int = 9700,
) -> Tuple[int, int]:
    """Returns (stream_xor_64, final_mem_xor_64) matching C bit-for-bit."""
    mem_mask = mem_words - 1
    mrng = (0x123456789ABCDEF0 ^ ((mem_seed * 0x9E3779B97F4A7C15) & MASK64)) & MASK64
    mem = [0] * mem_words
    for w in range(mem_words):
        mem[w], mrng = _splitmix64(mrng)

    stream_hash = 0xD1B54A32D192ED03
    for ci, dp in enumerate(dispatches):
        pr = programs[dp.catalog_idx]
        B = len(dp.init_pc)
        rng = (0x123456789ABCDEF0 ^ ((dp.seed * 0x9E3779B97F4A7C15) & MASK64)) & MASK64
        S = [[0] * B for _ in range(DIM)]
        for r in range(CONST_LANE):
            for b in range(B):
                S[r][b], rng = _splitmix64(rng)
        for b in range(B):
            S[CONST_LANE][b] = 1
        if dp.init_loop_cnt is not None:
            for b in range(B):
                S[0][b] = dp.init_loop_cnt[b] & MASK64
        pc = list(dp.init_pc)
        n_blocks = len(pr.blocks)

        for b in range(B):
            reg = [S[r][b] for r in range(DIM)]
            reg[CONST_LANE] = 1
            cur_pc = pc[b]
            steps = 0
            while cur_pc < n_blocks and steps < pr.max_steps:
                blk = pr.blocks[cur_pc]
                for op, dst, src, imm in blk.instrs:
                    imm64 = imm & MASK64
                    if op == OP_LOAD_IND:
                        if src < DIM:
                            val = mem[(reg[src] + imm64) & mem_mask]
                            if dst < CONST_LANE:
                                reg[dst] = val
                    elif op == OP_STORE_IND:
                        if dst < DIM and src < DIM:
                            mem[(reg[dst] + imm64) & mem_mask] = reg[src]
                    elif op == OP_ATOMIC_ADD_IND:
                        if dst < DIM and src < DIM:
                            a = (reg[dst] + imm64) & mem_mask
                            mem[a] = (mem[a] + reg[src]) & MASK64
                    elif op == OP_ATOMIC_XOR_IND:
                        if dst < DIM and src < DIM:
                            a = (reg[dst] + imm64) & mem_mask
                            mem[a] = (mem[a] ^ reg[src]) & MASK64
                    elif dst < CONST_LANE:
                        if op == OP_MOV and src < DIM:
                            reg[dst] = reg[src]
                        elif op == OP_ADD and src < DIM:
                            reg[dst] = (reg[dst] + reg[src]) & MASK64
                        elif op == OP_SUB and src < DIM:
                            reg[dst] = (reg[dst] - reg[src]) & MASK64
                        elif op == OP_ADDI:
                            reg[dst] = (reg[dst] + imm64) & MASK64
                        elif op == OP_MULI:
                            reg[dst] = (reg[dst] * imm64) & MASK64
                        elif op == OP_MAC and src < DIM:
                            reg[dst] = (reg[dst] + imm64 * reg[src]) & MASK64
                        elif op == OP_SWAP and src < CONST_LANE and src != dst:
                            reg[dst], reg[src] = reg[src], reg[dst]
                        elif op == OP_LOADI:
                            reg[dst] = imm64
                        elif op == OP_XOR and src < DIM:
                            reg[dst] ^= reg[src]
                        elif op == OP_XORI:
                            reg[dst] ^= imm64
                        elif op == OP_AND and src < DIM:
                            reg[dst] &= reg[src]
                        elif op == OP_ANDI:
                            reg[dst] &= imm64
                        elif op == OP_OR and src < DIM:
                            reg[dst] |= reg[src]
                        elif op == OP_SHLI:
                            reg[dst] = (reg[dst] << (imm64 & 63)) & MASK64
                        elif op == OP_SHRI:
                            reg[dst] = (reg[dst] >> (imm64 & 63)) & MASK64
                        elif op == OP_CMOV_LT and src < DIM and reg[dst] < reg[src]:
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

        bh = 0x517CC1B727220A95
        for r in range(CONST_LANE):
            for b in range(B):
                x = S[r][b] ^ (((r * 0x9E3779B97F4A7C15) + (b * 0xBF58476D1CE4E5B9)) & MASK64)
                bh ^= x
                bh = _rol64(bh, 13)
                bh = (bh * 0x94D049BB133111EB) & MASK64
        for b in range(B):
            bh ^= (pc[b] + 0xD1B54A32D192ED03 * (b + 1)) & MASK64
            bh = _rol64(bh, 7)

        stream_hash ^= (bh + 0x9E3779B97F4A7C15 * (ci + 1)) & MASK64
        stream_hash = _rol64(stream_hash, 17)
        stream_hash = (stream_hash * 0xBF58476D1CE4E5B9) & MASK64

    mh = 0x9E3779B97F4A7C15
    for w in range(mem_words):
        mh ^= (mem[w] + 0x9E3779B97F4A7C15 * (w + 1)) & MASK64
        mh = _rol64(mh, 11)
        mh = (mh * 0xBF58476D1CE4E5B9) & MASK64
    return (stream_hash ^ mh) & MASK64, mh
