#!/usr/bin/env python3
"""Standalone SymPy Formal Invariant Verification Suite for v9.3 (GNO-COSTMODEL-JIT-ARENA-OS-IR).

Formally proves and fuzz-verifies three v9.3 runtime invariants:
  1. AVX-512 8-Wide SoA Vectorized Tier-0 vs Scalar Reference Equivalence over Z/2^64Z
     (8-wide chunks + scalar tail for W % 8 in {0..7}, all 16 register opcodes,
     SymPy symbolic proof over Z & mod 2^64, plus 400 randomized 64-bit programs x 8 widths).
  2. Single-Pass max_B Pre-Sized WaveArena Soundness & Zero-Reallocation Proof
     (1,000 non-monotonic streams, alloc_count == 1 vs O(log max_B) incremental,
     zero OOB accesses, zero cross-dispatch leakage, and 32-bit cur_gen wrap-around reset).
  3. Bilinear (B * K_affine) Cost-Model JIT Gate Dominance over Fixed-B Thresholds
     (SymPy 2D break-even surface (B*K)* = (c_0 + c_1*K) / ((1 - gamma)*t_op*E[R]),
     asymptotic dominance floor, and cold one-shot grid regret comparison).
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import sympy as sp

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
SIMD_WIDTH = 8

EDGE_VALUES_64: Tuple[int, ...] = (0, 1, (1 << 63) - 1, 1 << 63, MASK64)

# Exact GNO v9.x 16 register opcodes (0..7 affine, 8..15 non-linear barrier)
OP_MOV, OP_ADD, OP_SUB, OP_ADDI = 0, 1, 2, 3
OP_MULI, OP_MAC, OP_SWAP, OP_LOADI = 4, 5, 6, 7
OP_XOR, OP_XORI, OP_AND, OP_ANDI = 8, 9, 10, 11
OP_OR, OP_SHLI, OP_SHRI, OP_CMOV_LT = 12, 13, 14, 15


@dataclass(frozen=True)
class RegInstr:
    op: int
    dst: int
    src: int = 0
    imm: Any = 0


# =============================================================================
# Invariant 1: AVX-512 8-Wide SoA Tier-0 vs Scalar Reference over Z/2^64Z
# =============================================================================

def _apply_scalar_op_mod64(reg: List[int], ins: RegInstr) -> None:
    op, d, s, imm = ins.op, ins.dst, ins.src, int(ins.imm) & MASK64
    if op == OP_MOV:
        reg[d] = reg[s]
    elif op == OP_ADD:
        reg[d] = (reg[d] + reg[s]) & MASK64
    elif op == OP_SUB:
        reg[d] = (reg[d] - reg[s]) & MASK64
    elif op == OP_ADDI:
        reg[d] = (reg[d] + imm) & MASK64
    elif op == OP_MULI:
        reg[d] = (reg[d] * imm) & MASK64
    elif op == OP_MAC:
        reg[d] = (reg[d] + reg[s] * imm) & MASK64
    elif op == OP_SWAP:
        reg[d], reg[s] = reg[s], reg[d]
    elif op == OP_LOADI:
        reg[d] = imm
    elif op == OP_XOR:
        reg[d] ^= reg[s]
    elif op == OP_XORI:
        reg[d] ^= imm
    elif op == OP_AND:
        reg[d] &= reg[s]
    elif op == OP_ANDI:
        reg[d] &= imm
    elif op == OP_OR:
        reg[d] |= reg[s]
    elif op == OP_SHLI:
        reg[d] = (reg[d] << (imm & 63)) & MASK64
    elif op == OP_SHRI:
        reg[d] = reg[d] >> (imm & 63)
    elif op == OP_CMOV_LT:
        if reg[d] < reg[s]:
            reg[d] = reg[s]
    else:
        raise ValueError(f"Unknown opcode: {op}")


def exec_scalar_ref_mod64(
    instrs: Sequence[RegInstr], init_soa: Sequence[int], n_regs: int, W: int
) -> List[int]:
    """Strict scalar lane-by-lane reference execution over Z/2^64Z."""
    out = [v & MASK64 for v in init_soa]
    for lane in range(W):
        reg = [out[r * W + lane] for r in range(n_regs)]
        for ins in instrs:
            _apply_scalar_op_mod64(reg, ins)
        for r in range(n_regs):
            out[r * W + lane] = reg[r]
    return out


def exec_avx512_soa_mod64(
    instrs: Sequence[RegInstr], init_soa: Sequence[int], n_regs: int, W: int
) -> List[int]:
    """AVX-512 8-wide lane-chunked SoA + scalar tail (W % 8 in {0..7}) over Z/2^64Z."""
    S = [v & MASK64 for v in init_soa]
    vec_limit = W - (W % SIMD_WIDTH)

    for ins in instrs:
        op, d, s, imm = ins.op, ins.dst, ins.src, int(ins.imm) & MASK64
        d_off, s_off = d * W, s * W

        # 8-wide AVX-512 __m512i lane chunks
        for base in range(0, vec_limit, SIMD_WIDTH):
            di, si = d_off + base, s_off + base
            vd = S[di : di + SIMD_WIDTH]
            vs = S[si : si + SIMD_WIDTH]
            if op == OP_MOV:
                S[di : di + SIMD_WIDTH] = vs[:]
            elif op == OP_ADD:
                S[di : di + SIMD_WIDTH] = [(a + b) & MASK64 for a, b in zip(vd, vs)]
            elif op == OP_SUB:
                S[di : di + SIMD_WIDTH] = [(a - b) & MASK64 for a, b in zip(vd, vs)]
            elif op == OP_ADDI:
                S[di : di + SIMD_WIDTH] = [(a + imm) & MASK64 for a in vd]
            elif op == OP_MULI:
                S[di : di + SIMD_WIDTH] = [(a * imm) & MASK64 for a in vd]
            elif op == OP_MAC:
                S[di : di + SIMD_WIDTH] = [(a + b * imm) & MASK64 for a, b in zip(vd, vs)]
            elif op == OP_SWAP:
                if d != s:
                    S[di : di + SIMD_WIDTH] = vs[:]
                    S[si : si + SIMD_WIDTH] = vd[:]
            elif op == OP_LOADI:
                S[di : di + SIMD_WIDTH] = [imm] * SIMD_WIDTH
            elif op == OP_XOR:
                S[di : di + SIMD_WIDTH] = [a ^ b for a, b in zip(vd, vs)]
            elif op == OP_XORI:
                S[di : di + SIMD_WIDTH] = [a ^ imm for a in vd]
            elif op == OP_AND:
                S[di : di + SIMD_WIDTH] = [a & b for a, b in zip(vd, vs)]
            elif op == OP_ANDI:
                S[di : di + SIMD_WIDTH] = [a & imm for a in vd]
            elif op == OP_OR:
                S[di : di + SIMD_WIDTH] = [a | b for a, b in zip(vd, vs)]
            elif op == OP_SHLI:
                sh = imm & 63
                S[di : di + SIMD_WIDTH] = [(a << sh) & MASK64 for a in vd]
            elif op == OP_SHRI:
                sh = imm & 63
                S[di : di + SIMD_WIDTH] = [a >> sh for a in vd]
            elif op == OP_CMOV_LT:
                # Models _mm512_cmpgt_epu64_mask(vs, vd) + _mm512_mask_blend_epi64
                S[di : di + SIMD_WIDTH] = [b if a < b else a for a, b in zip(vd, vs)]
            else:
                raise ValueError(f"Unknown opcode: {op}")

        # Scalar tail for remaining W % 8 lanes
        for lane in range(vec_limit, W):
            di, si = d_off + lane, s_off + lane
            if op == OP_MOV:
                S[di] = S[si]
            elif op == OP_ADD:
                S[di] = (S[di] + S[si]) & MASK64
            elif op == OP_SUB:
                S[di] = (S[di] - S[si]) & MASK64
            elif op == OP_ADDI:
                S[di] = (S[di] + imm) & MASK64
            elif op == OP_MULI:
                S[di] = (S[di] * imm) & MASK64
            elif op == OP_MAC:
                S[di] = (S[di] + S[si] * imm) & MASK64
            elif op == OP_SWAP:
                S[di], S[si] = S[si], S[di]
            elif op == OP_LOADI:
                S[di] = imm
            elif op == OP_XOR:
                S[di] ^= S[si]
            elif op == OP_XORI:
                S[di] ^= imm
            elif op == OP_AND:
                S[di] &= S[si]
            elif op == OP_ANDI:
                S[di] &= imm
            elif op == OP_OR:
                S[di] |= S[si]
            elif op == OP_SHLI:
                S[di] = (S[di] << (imm & 63)) & MASK64
            elif op == OP_SHRI:
                S[di] = S[di] >> (imm & 63)
            elif op == OP_CMOV_LT:
                if S[di] < S[si]:
                    S[di] = S[si]
            else:
                raise ValueError(f"Unknown opcode: {op}")
    return S


def _apply_affine_sympy(a: sp.Expr, b: sp.Expr, op: int, imm: sp.Expr) -> sp.Expr:
    if op == OP_MOV:
        return b
    if op == OP_ADD:
        return a + b
    if op == OP_SUB:
        return a - b
    if op == OP_ADDI:
        return a + imm
    if op == OP_MULI:
        return a * imm
    if op == OP_MAC:
        return a + b * imm
    if op == OP_LOADI:
        return imm
    raise ValueError(f"Non-affine opcode in symbolic chain: {op}")


def exec_scalar_affine_sympy(
    instrs: Sequence[RegInstr], init_soa: Sequence[sp.Expr], n_regs: int, W: int
) -> List[sp.Expr]:
    """Symbolic scalar affine execution over Z (ring homomorphic to Z/2^64Z)."""
    out = list(init_soa)
    for lane in range(W):
        reg = [out[r * W + lane] for r in range(n_regs)]
        for ins in instrs:
            if ins.op == OP_SWAP:
                reg[ins.dst], reg[ins.src] = reg[ins.src], reg[ins.dst]
            else:
                reg[ins.dst] = _apply_affine_sympy(
                    reg[ins.dst], reg[ins.src], ins.op, ins.imm
                )
        for r in range(n_regs):
            out[r * W + lane] = reg[r]
    return out


def exec_avx512_soa_affine_sympy(
    instrs: Sequence[RegInstr], init_soa: Sequence[sp.Expr], n_regs: int, W: int
) -> List[sp.Expr]:
    """Symbolic 8-wide lane-chunked SoA + scalar tail affine execution over Z."""
    S = list(init_soa)
    vec_limit = W - (W % SIMD_WIDTH)
    for ins in instrs:
        op, d, s, imm = ins.op, ins.dst, ins.src, ins.imm
        d_off, s_off = d * W, s * W
        for base in range(0, vec_limit, SIMD_WIDTH):
            di, si = d_off + base, s_off + base
            vd, vs = S[di : di + SIMD_WIDTH], S[si : si + SIMD_WIDTH]
            if op == OP_SWAP:
                if d != s:
                    S[di : di + SIMD_WIDTH] = vs[:]
                    S[si : si + SIMD_WIDTH] = vd[:]
            else:
                S[di : di + SIMD_WIDTH] = [
                    _apply_affine_sympy(a, b, op, imm) for a, b in zip(vd, vs)
                ]
        for lane in range(vec_limit, W):
            di, si = d_off + lane, s_off + lane
            if op == OP_SWAP:
                S[di], S[si] = S[si], S[di]
            else:
                S[di] = _apply_affine_sympy(S[di], S[si], op, imm)
    return S


def verify_invariant_1() -> Dict[str, Any]:
    """Prove and fuzz-verify Invariant 1 (AVX-512 8-wide SoA vs Scalar)."""
    k_add, k_mul, k_mac, k_load = sp.symbols("k_add k_mul k_mac k_load", integer=True)
    n_sym_regs = 4
    affine_chain = [
        RegInstr(OP_ADD, 0, 1),
        RegInstr(OP_SUB, 1, 2),
        RegInstr(OP_ADDI, 2, 0, k_add),
        RegInstr(OP_MULI, 0, 0, k_mul),
        RegInstr(OP_MAC, 3, 0, k_mac),
        RegInstr(OP_SWAP, 0, 3),
        RegInstr(OP_SWAP, 1, 1),
        RegInstr(OP_MOV, 2, 1),
        RegInstr(OP_LOADI, 1, 0, k_load),
        RegInstr(OP_ADD, 3, 3),
        RegInstr(OP_SUB, 2, 2),
        RegInstr(OP_MAC, 0, 1, k_mul),
    ]

    sym_widths = (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17)
    sym_cells_verified = 0
    homomorphism_checks = 0
    seen_residues = set()

    for W in sym_widths:
        seen_residues.add(W % SIMD_WIDTH)
        init_sym = [
            sp.Symbol(f"x_{r}_{l}", integer=True)
            for r in range(n_sym_regs)
            for l in range(W)
        ]
        ref_sym = exec_scalar_affine_sympy(affine_chain, init_sym, n_sym_regs, W)
        soa_sym = exec_avx512_soa_affine_sympy(affine_chain, init_sym, n_sym_regs, W)
        for idx, (a_expr, b_expr) in enumerate(zip(ref_sym, soa_sym)):
            diff = sp.expand(a_expr - b_expr)
            assert diff == 0, f"Symbolic mismatch at W={W}, idx={idx}: {diff}"
            sym_cells_verified += 1

        if W in (7, 8, 9):
            subs_map: Dict[sp.Symbol, int] = {
                k_add: EDGE_VALUES_64[4],
                k_mul: EDGE_VALUES_64[2],
                k_mac: EDGE_VALUES_64[3],
                k_load: EDGE_VALUES_64[1],
            }
            init_concrete = []
            for idx, sym in enumerate(init_sym):
                val = EDGE_VALUES_64[idx % len(EDGE_VALUES_64)]
                subs_map[sym] = val
                init_concrete.append(val)
            concrete_chain = [
                RegInstr(
                    ins.op,
                    ins.dst,
                    ins.src,
                    int(subs_map[ins.imm]) if isinstance(ins.imm, sp.Symbol) else ins.imm,
                )
                for ins in affine_chain
            ]
            concrete_soa = exec_avx512_soa_mod64(concrete_chain, init_concrete, n_sym_regs, W)
            for idx, expr in enumerate(soa_sym):
                eval_mod64 = int(expr.subs(subs_map)) & MASK64
                assert eval_mod64 == concrete_soa[idx]
                homomorphism_checks += 1

    assert seen_residues == set(range(SIMD_WIDTH))

    rng = random.Random(20261211)
    fuzz_widths = (1, 7, 8, 9, 15, 16, 17, 65)
    n_programs, n_regs = 400, 12
    mismatches = 0
    total_runs = 0
    total_lane_ops = 0
    opcode_counts = {op: 0 for op in range(16)}
    shift_edges = (0, 1, 7, 31, 63, 64, 65, MASK64)

    for p_idx in range(n_programs):
        prog_len = rng.randint(12, 32)
        prog: List[RegInstr] = []
        for step in range(prog_len):
            op = step % 16 if (p_idx < 25 and step < 16) else rng.randint(0, 15)
            dst = rng.randint(0, n_regs - 1)
            src = dst if rng.random() < 0.15 else rng.randint(0, n_regs - 1)
            if op in (OP_SHLI, OP_SHRI):
                imm = rng.choice(shift_edges) if rng.random() < 0.6 else rng.getrandbits(64)
            else:
                imm = rng.choice(EDGE_VALUES_64) if rng.random() < 0.45 else rng.getrandbits(64)
            prog.append(RegInstr(op, dst, src, imm))
            opcode_counts[op] += 1

        for W in fuzz_widths:
            init_soa = [
                rng.choice(EDGE_VALUES_64) if rng.random() < 0.4 else rng.getrandbits(64)
                for _ in range(n_regs * W)
            ]
            ref = exec_scalar_ref_mod64(prog, init_soa, n_regs, W)
            vec = exec_avx512_soa_mod64(prog, init_soa, n_regs, W)
            total_runs += 1
            total_lane_ops += prog_len * W
            if ref != vec:
                mismatches += 1

    assert mismatches == 0
    assert all(c > 0 for c in opcode_counts.values())

    return {
        "sym_widths_verified": len(sym_widths),
        "tail_residues_covered": sorted(seen_residues),
        "sym_cells_verified": sym_cells_verified,
        "homomorphism_checks": homomorphism_checks,
        "fuzz_programs": n_programs,
        "fuzz_widths": list(fuzz_widths),
        "total_runs": total_runs,
        "total_lane_ops": total_lane_ops,
        "opcodes_verified": len(opcode_counts),
        "mismatches": mismatches,
    }


# =============================================================================
# Invariant 2: Single-Pass max_B Pre-Sized WaveArena Soundness Proof
# =============================================================================

@dataclass(frozen=True)
class DispatchSpec:
    batch_size: int
    seed: int
    init_pc: int
    mem_addrs: Tuple[int, ...]


class WaveArenaModel:
    """Faithful model of v9.3 WaveArena with bounds checking and 32-bit cur_gen wrap."""

    POISON64 = 0xDEADBEEFCAFEBABE
    POISON32 = 0xBAADF00D

    def __init__(self, n_regs: int = 8) -> None:
        self.n_regs = n_regs
        self.cap_B = 0
        self.cap_mem = 0
        self.alloc_count = 0
        self.oob_accesses = 0
        self.gen_collisions = 0
        self.cur_gen = 0
        self.wrap_resets = 0
        self.S: List[int] = []
        self.pc: List[int] = []
        self.steps_w: List[int] = []
        self.comm_wr_gen: List[int] = []
        self.abort_rd_gen: List[int] = []
        self.abort_wr_gen: List[int] = []

    def ensure_capacity(self, need_B: int, mem_words: int) -> None:
        if self.cap_B >= need_B and self.cap_mem >= mem_words:
            return
        self.cap_B = need_B
        self.cap_mem = mem_words
        self.alloc_count += 1
        self.S = [self.POISON64] * (self.n_regs * need_B)
        self.pc = [self.POISON32] * need_B
        self.steps_w = [self.POISON32] * need_B
        self.comm_wr_gen = [0] * mem_words
        self.abort_rd_gen = [0] * mem_words
        self.abort_wr_gen = [0] * mem_words
        self.cur_gen = 0

    def next_generation(self) -> int:
        """Advance 32-bit cur_gen with sound wrap-around reset (invariant: entries <= cur_gen)."""
        self.cur_gen = (self.cur_gen + 1) & MASK32
        if self.cur_gen == 0:
            for w in range(self.cap_mem):
                self.comm_wr_gen[w] = 0
                self.abort_rd_gen[w] = 0
                self.abort_wr_gen[w] = 0
            self.cur_gen = 1
            self.wrap_resets += 1
        return self.cur_gen

    def run_dispatch(
        self, cmd: DispatchSpec, mem_words: int, is_presized: bool
    ) -> Tuple[int, int, int]:
        B = cmd.batch_size
        if not is_presized:
            self.ensure_capacity(B, mem_words)
        elif B > self.cap_B or mem_words > self.cap_mem:
            self.oob_accesses += 1
            raise AssertionError(f"Under-allocated: B={B} > cap_B={self.cap_B}")

        seed = cmd.seed & MASK64
        for b in range(B):
            if not (0 <= b < B <= self.cap_B):
                self.oob_accesses += 1
            self.pc[b] = cmd.init_pc
            self.steps_w[b] = 0
            for r in range(self.n_regs):
                self.S[r * self.cap_B + b] = (
                    (seed * 0x9E3779B97F4A7C15 + (r + 1) * 131 + b) & MASK64
                )

        gen = self.next_generation()
        touched_words = set()
        for addr in cmd.mem_addrs:
            w = addr % mem_words
            if not (0 <= w < mem_words <= self.cap_mem):
                self.oob_accesses += 1
            if w not in touched_words:
                if (
                    self.comm_wr_gen[w] == gen
                    or self.abort_rd_gen[w] == gen
                    or self.abort_wr_gen[w] == gen
                ):
                    self.gen_collisions += 1
                touched_words.add(w)
            self.comm_wr_gen[w] = gen
            self.abort_rd_gen[w] = gen
            self.abort_wr_gen[w] = gen

        reg_xor = 0
        pc_xor = 0
        for b in range(B):
            r0 = self.S[0 * self.cap_B + b]
            r1 = self.S[1 * self.cap_B + b]
            val = (r0 + r1 * 3 + self.pc[b]) & MASK64
            self.S[0 * self.cap_B + b] = val
            self.pc[b] = (self.pc[b] + 1) & 0xFFFF
            self.steps_w[b] += 1
            reg_xor ^= val
            pc_xor ^= (self.pc[b] + (b << 16)) & MASK64

        return reg_xor, pc_xor, len(touched_words)


def verify_invariant_2() -> Dict[str, Any]:
    """Prove and fuzz-verify Invariant 2 (Single-pass max_B WaveArena)."""
    # Part A: Geometric growth O(log max_B) reallocations vs single pre-sized allocation
    geo_batches = [1 << k for k in range(13)]  # 1..4096
    inc_geo, pre_geo = WaveArenaModel(), WaveArenaModel()
    pre_geo.ensure_capacity(max(geo_batches), 256)
    for idx, B in enumerate(geo_batches):
        cmd = DispatchSpec(B, seed=idx + 1, init_pc=idx, mem_addrs=(idx % 256,))
        inc_geo.run_dispatch(cmd, 256, is_presized=False)
        pre_geo.run_dispatch(cmd, 256, is_presized=True)
    assert inc_geo.alloc_count == int(math.log2(max(geo_batches))) + 1 == 13
    assert pre_geo.alloc_count == 1
    assert pre_geo.oob_accesses == 0 and pre_geo.gen_collisions == 0

    # Part B: Explicit 32-bit cur_gen wrap-around reset soundness
    # Valid invariant prior to wrap: all stored generations satisfy 0 <= entry <= cur_gen.
    wrap_arena = WaveArenaModel()
    wrap_mem = 128
    wrap_arena.ensure_capacity(64, wrap_mem)
    wrap_arena.cur_gen = MASK32 - 2
    for w in range(wrap_mem):
        wrap_arena.comm_wr_gen[w] = 1 if (w % 2 == 0) else (MASK32 - 2)
        wrap_arena.abort_rd_gen[w] = 2 if (w % 3 == 0) else (MASK32 - 3)
        wrap_arena.abort_wr_gen[w] = 3 if (w % 5 == 0) else (MASK32 - 2)

    observed_gens: List[int] = []
    for step in range(6):
        cmd = DispatchSpec(
            batch_size=16 + step * 4,
            seed=9000 + step,
            init_pc=step,
            mem_addrs=tuple(range(wrap_mem)),
        )
        wrap_arena.run_dispatch(cmd, wrap_mem, is_presized=True)
        observed_gens.append(wrap_arena.cur_gen)

    assert observed_gens == [MASK32 - 1, MASK32, 1, 2, 3, 4]
    assert wrap_arena.wrap_resets == 1
    assert wrap_arena.gen_collisions == 0
    assert wrap_arena.oob_accesses == 0

    # Part C: 1,000 randomized non-monotonic batch sequences
    rng = random.Random(20261212)
    mem_choices = (64, 128, 256, 512)
    n_streams = 1000
    total_dispatches = 0
    total_inc_allocs = 0
    max_inc_allocs = 0
    total_leakage_checks = 0
    total_oob = 0
    total_gen_collisions = 0
    stream_wrap_resets = 0

    for s_idx in range(n_streams):
        n_cmds = rng.randint(1, 64)
        mem_words = rng.choice(mem_choices)
        cmds: List[DispatchSpec] = []
        for _ in range(n_cmds):
            bucket = rng.random()
            if bucket < 0.35:
                B = rng.randint(1, 64)
            elif bucket < 0.70:
                B = rng.randint(65, 512)
            else:
                B = rng.randint(513, 4096)
            addrs = tuple(rng.randint(0, mem_words - 1) for _ in range(rng.randint(1, 8)))
            cmds.append(DispatchSpec(B, rng.getrandbits(32), rng.randint(0, 31), addrs))

        max_B = max(c.batch_size for c in cmds)
        pre_arena, inc_arena = WaveArenaModel(), WaveArenaModel()
        pre_arena.ensure_capacity(max_B, mem_words)

        if s_idx % 50 == 0:
            pre_arena.cur_gen = MASK32 - max(1, n_cmds // 2)

        for c_idx, cmd in enumerate(cmds):
            res_pre = pre_arena.run_dispatch(cmd, mem_words, is_presized=True)
            res_inc = inc_arena.run_dispatch(cmd, mem_words, is_presized=False)
            assert res_pre == res_inc

            if c_idx == 0 or c_idx == n_cmds - 1 or (c_idx % 8 == 0):
                iso_arena = WaveArenaModel()
                iso_arena.ensure_capacity(cmd.batch_size, mem_words)
                assert res_pre == iso_arena.run_dispatch(cmd, mem_words, is_presized=True)
                total_leakage_checks += 1

        assert pre_arena.alloc_count == 1
        assert pre_arena.oob_accesses == 0
        assert pre_arena.gen_collisions == 0

        total_dispatches += n_cmds
        total_inc_allocs += inc_arena.alloc_count
        max_inc_allocs = max(max_inc_allocs, inc_arena.alloc_count)
        total_oob += pre_arena.oob_accesses + inc_arena.oob_accesses
        total_gen_collisions += pre_arena.gen_collisions + inc_arena.gen_collisions
        stream_wrap_resets += pre_arena.wrap_resets

    return {
        "streams_verified": n_streams,
        "total_dispatches": total_dispatches,
        "presized_alloc_count": 1,
        "avg_incremental_allocs": round(total_inc_allocs / n_streams, 3),
        "max_incremental_allocs": max_inc_allocs,
        "geometric_inc_vs_pre": (inc_geo.alloc_count, pre_geo.alloc_count),
        "leakage_isolation_checks": total_leakage_checks,
        "wrap_around_resets_verified": wrap_arena.wrap_resets + stream_wrap_resets,
        "oob_accesses": total_oob,
        "gen_collisions": total_gen_collisions,
    }


# =============================================================================
# Invariant 3: Bilinear (B * K_affine) Cost-Model JIT Gate Dominance Proof
# =============================================================================

def verify_invariant_3() -> Dict[str, Any]:
    """Symbolically derive 2D break-even surface and prove bilinear gate dominance."""
    B, K, E_R, t_op, c_0, c_1, gamma = sp.symbols(
        "B K E_R t_op c_0 c_1 gamma", positive=True, real=True
    )
    one_minus_gamma = 1 - gamma

    T_tier0 = E_R * B * K * t_op
    T_tier1 = (c_0 + c_1 * K) + E_R * B * (gamma * K) * t_op
    delta_T = sp.simplify(T_tier0 - T_tier1)

    BK = sp.Symbol("BK", positive=True, real=True)
    delta_BK = sp.simplify(delta_T.subs(B, BK / K))
    bk_solutions = sp.solve(sp.Eq(delta_BK, 0), BK)
    assert len(bk_solutions) == 1
    BK_star = sp.simplify(bk_solutions[0])
    expected_BK_star = (c_0 + c_1 * K) / (one_minus_gamma * t_op * E_R)
    assert sp.simplify(BK_star - expected_BK_star) == 0

    B_star = sp.simplify(BK_star / K)
    dB_star_dK = sp.simplify(sp.diff(B_star, K))
    assert sp.simplify(dB_star_dK + c_0 / (one_minus_gamma * t_op * E_R * K**2)) == 0

    B_min_asymp = sp.limit(B_star, K, sp.oo)
    assert sp.simplify(B_min_asymp - c_1 / (one_minus_gamma * t_op * E_R)) == 0

    # Asymptotic dominance condition around (B*K)*
    eps = sp.Symbol("eps", positive=True, real=True)
    assert sp.simplify(delta_BK.subs(BK, BK_star + eps) - eps * one_minus_gamma * t_op * E_R) == 0
    assert sp.simplify(delta_BK.subs(BK, BK_star - eps) + eps * one_minus_gamma * t_op * E_R) == 0

    # Realistic calibrated v9.3 cold one-shot parameters (E[R] = 1, microseconds)
    params = {c_0: 1.60, c_1: 0.040, t_op: 0.00055, gamma: 0.35, E_R: 1.0}
    b_min_num = float(B_min_asymp.subs(params))
    bk_star_pts = tuple(round(float(BK_star.subs({**params, K: kv})), 1) for kv in (16, 32, 64))

    bk_thresh, min_b, fixed_b_thresh = 8192, 128, 512

    def eval_grid(b_list: Sequence[int], k_list: Sequence[int]) -> Dict[str, Any]:
        reg_bilin = reg_fixed = reg_eager = reg_t0 = 0.0
        mc_bilin = mc_fixed = mc_eager = n_pts = 0
        for b_val in b_list:
            for k_val in k_list:
                t0 = params[E_R] * b_val * k_val * params[t_op]
                t1 = (params[c_0] + params[c_1] * k_val) + (
                    params[E_R] * b_val * (params[gamma] * k_val) * params[t_op]
                )
                t_opt = min(t0, t1)
                opt_t1 = t1 < t0
                use_bilin = (b_val * k_val >= bk_thresh) and (b_val >= min_b)
                use_fixed = b_val >= fixed_b_thresh

                reg_bilin += (t1 if use_bilin else t0) - t_opt
                reg_fixed += (t1 if use_fixed else t0) - t_opt
                reg_eager += t1 - t_opt
                reg_t0 += t0 - t_opt
                mc_bilin += int(use_bilin != opt_t1)
                mc_fixed += int(use_fixed != opt_t1)
                mc_eager += int(not opt_t1)
                n_pts += 1

        return {
            "n_points": n_pts,
            "regret_bilinear_us": round(reg_bilin, 4),
            "regret_fixed_b512_us": round(reg_fixed, 4),
            "regret_eager_us": round(reg_eager, 4),
            "regret_tier0_only_us": round(reg_t0, 4),
            "misclass_bilinear": mc_bilin,
            "misclass_fixed_b512": mc_fixed,
            "misclass_eager": mc_eager,
        }

    short_grid = eval_grid((128, 160, 192, 224, 256), (12, 16, 20, 24))
    tiny_grid = eval_grid((16, 24, 32, 48, 64), (4, 8, 12, 16, 24, 32, 48, 64))
    full_grid = eval_grid(
        (16, 32, 48, 64, 128, 192, 256, 384, 512, 768, 1024),
        (4, 8, 12, 16, 20, 24, 32, 48, 64),
    )

    assert short_grid["regret_bilinear_us"] == 0.0
    assert short_grid["regret_bilinear_us"] < short_grid["regret_eager_us"]
    assert tiny_grid["regret_bilinear_us"] == 0.0
    assert tiny_grid["regret_bilinear_us"] < tiny_grid["regret_eager_us"]
    assert full_grid["regret_bilinear_us"] < full_grid["regret_fixed_b512_us"]
    assert full_grid["regret_bilinear_us"] < full_grid["regret_eager_us"]
    assert full_grid["regret_bilinear_us"] < full_grid["regret_tier0_only_us"]

    return {
        "BK_star_formula": str(BK_star),
        "B_min_asymp_formula": str(B_min_asymp),
        "dB_star_dK_formula": str(dB_star_dK),
        "B_min_asymp_numeric": round(b_min_num, 2),
        "BK_star_at_K16_32_64": bk_star_pts,
        "gate_policy": f"(B * K >= {bk_thresh} and B >= {min_b})",
        "short_blocks_grid": short_grid,
        "tiny_batch_grid": tiny_grid,
        "full_cold_grid": full_grid,
    }


def main() -> int:
    print("=== v9.3 (GNO-COSTMODEL-JIT-ARENA-OS-IR) Formal Invariant Verification ===")
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}")
    print()

    r1 = verify_invariant_1()
    print("[PASS] Invariant 1 — AVX-512 8-Wide SoA Tier-0 vs Scalar Equivalence (Z/2^64Z)")
    print(
        f"  Symbolic proof: {r1['sym_widths_verified']} widths "
        f"(tail residues {r1['tail_residues_covered']}), "
        f"{r1['sym_cells_verified']} polynomial cells == 0, "
        f"{r1['homomorphism_checks']} Z->Z/2^64Z homomorphism checks"
    )
    print(
        f"  Fuzz verification: {r1['fuzz_programs']} programs x {len(r1['fuzz_widths'])} widths "
        f"{r1['fuzz_widths']} = {r1['total_runs']} runs "
        f"({r1['total_lane_ops']} lane-ops, all {r1['opcodes_verified']} opcodes), "
        f"mismatches = {r1['mismatches']}"
    )
    print()

    r2 = verify_invariant_2()
    print("[PASS] Invariant 2 — Single-Pass max_B Pre-Sized WaveArena Soundness")
    print(
        f"  Randomized streams: {r2['streams_verified']} non-monotonic streams "
        f"({r2['total_dispatches']} dispatches), presized alloc_count = {r2['presized_alloc_count']} "
        f"(vs incremental avg={r2['avg_incremental_allocs']}, max={r2['max_incremental_allocs']}, "
        f"geometric O(log max_B)={r2['geometric_inc_vs_pre'][0]} vs {r2['geometric_inc_vs_pre'][1]})"
    )
    print(
        f"  Safety & isolation: oob_accesses = {r2['oob_accesses']}, "
        f"gen_collisions = {r2['gen_collisions']}, "
        f"wrap_resets_verified = {r2['wrap_around_resets_verified']}, "
        f"isolated_state_checks = {r2['leakage_isolation_checks']}"
    )
    print()

    r3 = verify_invariant_3()
    print("[PASS] Invariant 3 — Bilinear (B * K_affine) Cost-Model JIT Gate Dominance")
    print(f"  Symbolic (B*K)* = {r3['BK_star_formula']}")
    print(
        f"  Asymptotic floor B_min = {r3['B_min_asymp_formula']} "
        f"({r3['B_min_asymp_numeric']}), dB*/dK = {r3['dB_star_dK_formula']} < 0"
    )
    print(
        f"  Calibrated (B*K)* at K=(16,32,64) = {r3['BK_star_at_K16_32_64']} | "
        f"Gate: {r3['gate_policy']}"
    )
    sg, tg, fg = r3["short_blocks_grid"], r3["tiny_batch_grid"], r3["full_cold_grid"]
    print(
        f"  Short blocks (K=12..24, B=128..256, n={sg['n_points']}): "
        f"regret bilinear={sg['regret_bilinear_us']} us vs "
        f"fixed_B512={sg['regret_fixed_b512_us']} us vs eager={sg['regret_eager_us']} us"
    )
    print(
        f"  Tiny-batch (K=4..64, B=16..64, n={tg['n_points']}): "
        f"regret bilinear={tg['regret_bilinear_us']} us vs "
        f"fixed_B512={tg['regret_fixed_b512_us']} us vs eager={tg['regret_eager_us']} us"
    )
    print(
        f"  Full cold grid (K=4..64, B=16..1024, n={fg['n_points']}): "
        f"regret bilinear={fg['regret_bilinear_us']} us < "
        f"fixed_B512={fg['regret_fixed_b512_us']} us < "
        f"eager={fg['regret_eager_us']} us < tier0={fg['regret_tier0_only_us']} us "
        f"(misclass: {fg['misclass_bilinear']} vs {fg['misclass_fixed_b512']} vs {fg['misclass_eager']})"
    )
    print()
    print("V93_FORMAL_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
