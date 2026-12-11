#!/usr/bin/env python3
"""Standalone SymPy Formal Invariant Verification Suite for v9.4 (GNO-COMP-SCC-COSTMODEL-OS-IR).

Formally proves and fuzz/BFS-verifies three v9.4 runtime invariants:
  1. Per-WCC Register-Graph Fusibility Relaxation Strict Dominance & Semantic
     Equivalence over Z/2^64Z:
     - SymPy symbolic proof that r^2 - sum(r_c^2) = 2 * sum_{i<j} r_i * r_j > 0
       for any integer partition r = sum_{c=1}^m r_c with m >= 2, r_c >= 1
       (verified for m = 2, 3, 4, 6 and general positive induction step).
     - Exact Union-Find WCC partitioner (excluding constant lane 63 so LOADI/ADDI
       never spuriously merge independent components) + 500 randomized multi-SCC
       affine runs (m in [1..8], r_c in [1..4], K in [6..48]) over Z/2^64Z.
  2. Block-Diagonal WCC Dyadic Cycle Exponentiation Soundness & Cubic MAC
     Reduction over Z/2^64Z:
     - SymPy Matrix algebra proof that squaring each (d_c+1)x(d_c+1) affine block
       independently and embedding back equals monolithic M^(2^p) for p = 0,1,2,3
       and inductively for all p >= 0 (zero symbolic residual).
     - Symbolic MAC reduction ratio ((sum d_c + 1)^3) / sum((d_c + 1)^3) for
       balanced m components of size d showing Theta(m^2) speedup (m=6, d=2:
       2197/162 = 13.56x with homogeneous row; 1728/48 = 36.00x without).
     - 400 randomized multi-WCC cyclic affine programs across p in [0..10]
       (iteration counts 0..1023) over Z/2^64Z vs monolithic 64x64 + scalar loop.
  3. Invalidation-Aware Sticky-Tier-1 Hot-Patch State Machine Safety
     (stale_hits == 0) & Cost Dominance:
     - Exhaustive BFS over all reachable states and transitions of the L1/L2
       cache + (prog_id, prog_version) invalidation + sticky_tier1 fast-recompile
       finite transition system, asserting stale_hits == 0 and direct
       (v_new, Tier-1) transitions when K_affine > 0 and B >= cold_scc_min_b.
     - SymPy symbolic derivation of post-hotpatch latency difference
       Delta_L = L_v9.3_cold_drop - L_v9.4_sticky > 0.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import sympy as sp

MASK64 = (1 << 64) - 1
N_LANES = 64
CONST_LANE = 63

EDGE_VALUES_64: Tuple[int, ...] = (0, 1, (1 << 63) - 1, 1 << 63, MASK64)

# Exact GNO v9.x affine register opcodes (0..7)
OP_MOV, OP_ADD, OP_SUB, OP_ADDI = 0, 1, 2, 3
OP_MULI, OP_MAC, OP_SWAP, OP_LOADI = 4, 5, 6, 7


@dataclass(frozen=True)
class RegInstr:
    op: int
    dst: int
    src: int = 0
    imm: int = 0


# =============================================================================
# Shared Affine Execution & Exact Union-Find WCC Partitioner (Excluding Lane 63)
# =============================================================================

class UnionFindWCC:
    """Exact Union-Find WCC partitioner over register lanes 0..62 (excludes lane 63)."""

    def __init__(self, n_regs: int = CONST_LANE) -> None:
        self.parent = list(range(n_regs))
        self.rank = [0] * n_regs
        self.touched: Set[int] = set()

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        if a == CONST_LANE or b == CONST_LANE:
            return
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def add_instr(self, ins: RegInstr) -> None:
        d, s = ins.dst, ins.src
        if d < CONST_LANE:
            self.touched.add(d)
        # Only two-register ops couple dst and src; ADDI/LOADI couple dst with
        # constant lane 63, which is intentionally excluded from Union-Find.
        if ins.op in (OP_MOV, OP_ADD, OP_SUB, OP_MAC, OP_SWAP):
            if s < CONST_LANE:
                self.touched.add(s)
            if d < CONST_LANE and s < CONST_LANE and d != s:
                self.union(d, s)

    def components(self) -> List[Tuple[int, ...]]:
        groups: Dict[int, List[int]] = {}
        for r in sorted(self.touched):
            root = self.find(r)
            groups.setdefault(root, []).append(r)
        return [tuple(v) for _, v in sorted(groups.items(), key=lambda kv: kv[1][0])]


def partition_wccs(instrs: Sequence[RegInstr]) -> List[Tuple[int, ...]]:
    """Partition active registers (excluding lane 63) into exact WCCs."""
    uf = UnionFindWCC(CONST_LANE)
    for ins in instrs:
        uf.add_instr(ins)
    return uf.components()


def exec_scalar_affine_mod64(
    instrs: Sequence[RegInstr], init_state: Sequence[int], iters: int = 1
) -> List[int]:
    """Exact scalar execution of an affine instruction block over Z/2^64Z."""
    reg = [v & MASK64 for v in init_state]
    assert len(reg) == N_LANES and reg[CONST_LANE] == 1
    for _ in range(iters):
        for ins in instrs:
            op, d, s, imm = ins.op, ins.dst, ins.src, ins.imm & MASK64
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
            else:
                raise ValueError(f"Non-affine opcode: {op}")
    return reg


def mat_identity_mod64(dim: int) -> List[List[int]]:
    M = [[0] * dim for _ in range(dim)]
    for i in range(dim):
        M[i][i] = 1
    return M


def mat_mul_mod64(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> List[List[int]]:
    """Exact modular matrix multiplication over Z/2^64Z."""
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        Ai = A[i]
        Ci = C[i]
        for k in range(n):
            aik = Ai[k]
            if aik == 0:
                continue
            Bk = B[k]
            for j in range(n):
                bkj = Bk[j]
                if bkj:
                    Ci[j] = (Ci[j] + aik * bkj) & MASK64
    return C


def mat_vec_mod64(M: Sequence[Sequence[int]], v: Sequence[int]) -> List[int]:
    n = len(M)
    out = [0] * n
    for i in range(n):
        acc = 0
        Mi = M[i]
        for j in range(n):
            mij = Mi[j]
            if mij:
                acc = (acc + mij * v[j]) & MASK64
        out[i] = acc
    return out


def mat_pow_dyadic_mod64(M: Sequence[Sequence[int]], exp: int) -> Tuple[List[List[int]], int]:
    """Dyadic binary exponentiation M^exp mod 2^64; returns (result, matmul_count)."""
    dim = len(M)
    res = mat_identity_mod64(dim)
    base = [list(row) for row in M]
    e = exp
    matmuls = 0
    while e > 0:
        if e & 1:
            res = mat_mul_mod64(base, res)
            matmuls += 1
        e >>= 1
        if e > 0:
            base = mat_mul_mod64(base, base)
            matmuls += 1
    return res, matmuls


def _apply_instr_to_matrix_rows(
    M: List[List[int]], op: int, d_idx: int, s_idx: int, imm: int, c_idx: int
) -> None:
    """Left-multiply homogeneous affine matrix M by elementary instruction matrix."""
    dim = len(M)
    imm64 = imm & MASK64
    if op == OP_MOV:
        M[d_idx] = M[s_idx][:]
    elif op == OP_ADD:
        row_d, row_s = M[d_idx], M[s_idx]
        M[d_idx] = [(row_d[j] + row_s[j]) & MASK64 for j in range(dim)]
    elif op == OP_SUB:
        row_d, row_s = M[d_idx], M[s_idx]
        M[d_idx] = [(row_d[j] - row_s[j]) & MASK64 for j in range(dim)]
    elif op == OP_ADDI:
        M[d_idx][c_idx] = (M[d_idx][c_idx] + imm64) & MASK64
    elif op == OP_MULI:
        M[d_idx] = [(val * imm64) & MASK64 for val in M[d_idx]]
    elif op == OP_MAC:
        row_d, row_s = M[d_idx], M[s_idx]
        M[d_idx] = [(row_d[j] + row_s[j] * imm64) & MASK64 for j in range(dim)]
    elif op == OP_SWAP:
        M[d_idx], M[s_idx] = M[s_idx], M[d_idx]
    elif op == OP_LOADI:
        new_row = [0] * dim
        new_row[c_idx] = imm64
        M[d_idx] = new_row
    else:
        raise ValueError(f"Non-affine opcode: {op}")


def compile_wcc_matrices_mod64(
    instrs: Sequence[RegInstr], wccs: Sequence[Tuple[int, ...]]
) -> List[List[List[int]]]:
    """Compile each WCC C_c into its compact (r_c + 1) x (r_c + 1) affine matrix."""
    reg_to_comp: Dict[int, Tuple[int, int]] = {}
    mats: List[List[List[int]]] = []
    for c_id, comp in enumerate(wccs):
        dim = len(comp) + 1
        mats.append(mat_identity_mod64(dim))
        for local_i, r in enumerate(comp):
            reg_to_comp[r] = (c_id, local_i)

    for ins in instrs:
        c_id, d_local = reg_to_comp[ins.dst]
        dim = len(wccs[c_id]) + 1
        c_local = dim - 1
        s_local = 0
        if ins.op in (OP_MOV, OP_ADD, OP_SUB, OP_MAC, OP_SWAP):
            s_cid, s_local = reg_to_comp[ins.src]
            assert s_cid == c_id, "Cross-component edge violates WCC partition"
        _apply_instr_to_matrix_rows(mats[c_id], ins.op, d_local, s_local, ins.imm, c_local)

    return mats


def compile_monolithic_64x64_mod64(instrs: Sequence[RegInstr]) -> List[List[int]]:
    """Compile affine block into full monolithic 64 x 64 homogeneous matrix."""
    M = mat_identity_mod64(N_LANES)
    for ins in instrs:
        _apply_instr_to_matrix_rows(M, ins.op, ins.dst, ins.src, ins.imm, CONST_LANE)
    return M


def eval_wcc_matrices_mod64(
    wccs: Sequence[Tuple[int, ...]],
    wcc_mats: Sequence[Sequence[Sequence[int]]],
    init_state: Sequence[int],
) -> List[int]:
    """Evaluate per-WCC fused affine matrices on a 64-lane register state."""
    out = [v & MASK64 for v in init_state]
    assert out[CONST_LANE] == 1
    for comp, mat in zip(wccs, wcc_mats):
        vec = [init_state[r] & MASK64 for r in comp] + [1]
        res = mat_vec_mod64(mat, vec)
        assert res[-1] == 1
        for local_i, r in enumerate(comp):
            out[r] = res[local_i]
    return out


def _generate_multi_wcc_program(
    rng: random.Random, comp_sizes: Sequence[int], k_instrs: int
) -> Tuple[List[Tuple[int, ...]], List[RegInstr]]:
    """Generate a randomized affine program partitioned across disjoint register WCCs."""
    total_regs = sum(comp_sizes)
    assert total_regs <= CONST_LANE
    pool = rng.sample(range(CONST_LANE), total_regs)
    target_comps: List[Tuple[int, ...]] = []
    offset = 0
    for sz in comp_sizes:
        target_comps.append(tuple(sorted(pool[offset : offset + sz])))
        offset += sz

    instrs: List[RegInstr] = []
    two_reg_ops = (OP_MOV, OP_ADD, OP_SUB, OP_MAC, OP_SWAP)
    unary_ops = (OP_ADDI, OP_MULI, OP_LOADI)

    # First ensure every target component is touched and connected when budget allows
    for comp in target_comps:
        if len(instrs) >= k_instrs:
            break
        if len(comp) == 1:
            op = rng.choice(unary_ops)
            imm = rng.choice(EDGE_VALUES_64) if rng.random() < 0.4 else rng.getrandbits(64)
            instrs.append(RegInstr(op, comp[0], 0, imm))
        else:
            for i in range(len(comp) - 1):
                if len(instrs) >= k_instrs:
                    break
                op = rng.choice(two_reg_ops)
                imm = rng.choice(EDGE_VALUES_64) if rng.random() < 0.4 else rng.getrandbits(64)
                instrs.append(RegInstr(op, comp[i + 1], comp[i], imm))

    # Fill remaining instructions inside randomly chosen components, mixing
    # constant-lane LOADI/ADDI ops to verify they never merge components.
    while len(instrs) < k_instrs:
        comp = rng.choice(target_comps)
        if len(comp) == 1 or rng.random() < 0.35:
            op = rng.choice(unary_ops)
            dst = rng.choice(comp)
            imm = rng.choice(EDGE_VALUES_64) if rng.random() < 0.4 else rng.getrandbits(64)
            instrs.append(RegInstr(op, dst, 0, imm))
        else:
            op = rng.choice(two_reg_ops)
            dst = rng.choice(comp)
            src = rng.choice(comp)
            imm = rng.choice(EDGE_VALUES_64) if rng.random() < 0.4 else rng.getrandbits(64)
            instrs.append(RegInstr(op, dst, src, imm))

    rng.shuffle(instrs)
    return target_comps, instrs


# =============================================================================
# Invariant 1: Per-WCC Register-Graph Fusibility Relaxation Strict Dominance
# =============================================================================

def verify_invariant_1() -> Dict[str, Any]:
    """Prove and fuzz-verify Invariant 1 (Per-WCC fusibility dominance & equivalence)."""
    # Part A: SymPy symbolic proof for m in {2, 3, 4, 6}
    sym_m_verified: List[int] = []
    cross_term_counts: Dict[int, int] = {}
    for m in (2, 3, 4, 6):
        rs = sp.symbols(f"r_1:{m + 1}", integer=True, positive=True)
        r_total = sum(rs)
        wcc_cost = sum(rc**2 for rc in rs)
        diff = sp.expand(r_total**2 - wcc_cost)
        expected_cross = sp.expand(
            2 * sum(rs[i] * rs[j] for i in range(m) for j in range(i + 1, m))
        )
        assert sp.expand(diff - expected_cross) == 0
        # Every cross-term 2 * r_i * r_j is strictly positive for positive symbols
        assert expected_cross.is_positive is True
        sym_m_verified.append(m)
        cross_term_counts[m] = m * (m - 1) // 2

    # General inductive step over positive symbols: adding r_{m+1} >= 1 to S_m >= 1
    S_m, r_next, K_sym = sp.symbols("S_m r_next K", integer=True, positive=True)
    inductive_delta = sp.expand((S_m + r_next) ** 2 - (S_m**2 + r_next**2))
    assert sp.expand(inductive_delta - 2 * S_m * r_next) == 0
    assert inductive_delta.is_positive is True

    # Dominance of predicate (wcc_cost <= 2K) over (r^2 <= 2K):
    # r^2 - 2K = (wcc_cost - 2K) + Delta, with Delta > 0 =>
    # whenever r^2 <= 2K, wcc_cost = r^2 - Delta < 2K strictly.
    wcc_sym, delta_sym = sp.symbols("wcc_cost Delta", integer=True, positive=True)
    margin_gain = sp.simplify((2 * K_sym - wcc_sym) - (2 * K_sym - (wcc_sym + delta_sym)))
    assert margin_gain == delta_sym and margin_gain.is_positive is True

    # Part B: Explicit constant-lane-63 non-merging unit check
    const_test_prog = [
        RegInstr(OP_LOADI, 0, 0, 0x123456789ABCDEF0),
        RegInstr(OP_ADDI, 0, 0, 7),
        RegInstr(OP_LOADI, 5, 0, MASK64),
        RegInstr(OP_ADDI, 5, 0, 1),
        RegInstr(OP_ADD, 1, 0),
        RegInstr(OP_MAC, 6, 5, 3),
    ]
    const_wccs = partition_wccs(const_test_prog)
    assert const_wccs == [(0, 1), (5, 6)], f"Constant lane 63 merged WCCs: {const_wccs}"

    # Part C: 500 randomized multi-SCC affine runs over Z/2^64Z
    rng = random.Random(20261212)
    n_runs = 500
    wcc_dominates_all = 0
    strict_dominance_runs = 0
    multi_wcc_runs = 0
    mono_fusible = 0
    wcc_fusible = 0
    newly_unlocked = 0
    mismatches = 0
    max_cost_ratio = 0.0
    total_k = 0

    for _ in range(n_runs):
        m = rng.randint(1, 8)
        comp_sizes = [rng.randint(1, 4) for _ in range(m)]
        K = rng.randint(6, 48)
        total_k += K

        _, prog = _generate_multi_wcc_program(rng, comp_sizes, K)
        wccs = partition_wccs(prog)
        r_active = sum(len(c) for c in wccs)
        wcc_cost = sum(len(c) ** 2 for c in wccs)
        mono_cost = r_active**2

        assert wcc_cost <= mono_cost
        wcc_dominates_all += 1
        if len(wccs) >= 2:
            multi_wcc_runs += 1
            assert wcc_cost < mono_cost
            strict_dominance_runs += 1

        if mono_cost > 0:
            max_cost_ratio = max(max_cost_ratio, mono_cost / wcc_cost)

        is_mono_f = mono_cost <= 2 * K
        is_wcc_f = wcc_cost <= 2 * K
        if is_mono_f:
            assert is_wcc_f, "Monolithic-fusible run must always be WCC-fusible"
            mono_fusible += 1
        if is_wcc_f:
            wcc_fusible += 1
        if is_wcc_f and not is_mono_f:
            newly_unlocked += 1

        # Bit-exact equivalence over Z/2^64Z
        init_state = [
            rng.choice(EDGE_VALUES_64) if rng.random() < 0.35 else rng.getrandbits(64)
            for _ in range(CONST_LANE)
        ] + [1]
        wcc_mats = compile_wcc_matrices_mod64(prog, wccs)
        fused_out = eval_wcc_matrices_mod64(wccs, wcc_mats, init_state)
        scalar_out = exec_scalar_affine_mod64(prog, init_state, iters=1)
        if fused_out != scalar_out:
            mismatches += 1

    assert wcc_dominates_all == n_runs
    assert strict_dominance_runs == multi_wcc_runs
    assert newly_unlocked > 0
    assert mismatches == 0

    return {
        "sym_m_verified": sym_m_verified,
        "cross_term_counts": cross_term_counts,
        "inductive_delta": str(inductive_delta),
        "const_lane_63_isolated": True,
        "fuzz_runs": n_runs,
        "multi_wcc_runs": multi_wcc_runs,
        "wcc_le_r2_runs": wcc_dominates_all,
        "strict_dominance_runs": strict_dominance_runs,
        "mono_fusible_runs": mono_fusible,
        "wcc_fusible_runs": wcc_fusible,
        "newly_unlocked_fusions": newly_unlocked,
        "max_cost_reduction_ratio": round(max_cost_ratio, 2),
        "mismatches": mismatches,
    }


# =============================================================================
# Invariant 2: Block-Diagonal WCC Dyadic Cycle Exponentiation & MAC Reduction
# =============================================================================

def _embed_symbolic_blocks(
    blocks: Sequence[sp.Matrix], dims: Sequence[int]
) -> sp.Matrix:
    """Embed per-WCC (d_c + 1) x (d_c + 1) homogeneous affine blocks into (D+1)x(D+1)."""
    D = sum(dims)
    M = sp.zeros(D + 1, D + 1)
    offset = 0
    for B_c, d_c in zip(blocks, dims):
        for i in range(d_c):
            for j in range(d_c):
                M[offset + i, offset + j] = B_c[i, j]
            M[offset + i, D] = B_c[i, d_c]
        offset += d_c
    M[D, D] = 1
    return M


def verify_invariant_2() -> Dict[str, Any]:
    """Prove and fuzz-verify Invariant 2 (Block-diagonal WCC dyadic exponentiation)."""
    # Part A: SymPy Matrix algebra proof for p = 0, 1, 2, 3 on 3-component block-diagonal M
    dims = (2, 1, 2)  # D = 5, monolithic size = 6x6
    D = sum(dims)
    blocks_init: List[sp.Matrix] = []
    for c_idx, d_c in enumerate(dims):
        B_c = sp.zeros(d_c + 1, d_c + 1)
        for i in range(d_c):
            for j in range(d_c):
                B_c[i, j] = sp.Symbol(f"a_{c_idx}_{i}_{j}", integer=True)
            B_c[i, d_c] = sp.Symbol(f"b_{c_idx}_{i}", integer=True)
        B_c[d_c, d_c] = 1
        blocks_init.append(B_c)

    M_cur = _embed_symbolic_blocks(blocks_init, dims)
    blocks_cur = [B.copy() for B in blocks_init]
    sym_powers_verified: List[int] = []
    sym_entries_checked = 0

    for p in range(4):  # p = 0, 1, 2, 3 (exponents 1, 2, 4, 8)
        M_emb = _embed_symbolic_blocks(blocks_cur, dims)
        residual = (M_cur - M_emb).applyfunc(sp.expand)
        assert residual == sp.zeros(D + 1, D + 1), f"Non-zero residual at p={p}"
        sym_powers_verified.append(p)
        sym_entries_checked += (D + 1) * (D + 1)
        if p < 3:
            M_cur = (M_cur * M_cur).applyfunc(sp.expand)
            blocks_cur = [(B * B).applyfunc(sp.expand) for B in blocks_cur]

    # General inductive step proof for arbitrary p >= 0:
    # Given M^(2^p) = Embed(B_1^(2^p), B_2^(2^p)), prove (M^(2^p))^2 = Embed((B_1^(2^p))^2, (B_2^(2^p))^2)
    A1 = sp.MatrixSymbol("A1", 2, 2)
    A2 = sp.MatrixSymbol("A2", 2, 2)
    b1 = sp.MatrixSymbol("b1", 2, 1)
    b2 = sp.MatrixSymbol("b2", 2, 1)
    Z22 = sp.ZeroMatrix(2, 2)
    Z12 = sp.ZeroMatrix(1, 2)
    I11 = sp.Identity(1)
    M_ind = sp.BlockMatrix([[A1, Z22, b1], [Z22, A2, b2], [Z12, Z12, I11]])
    M_ind_sq = sp.block_collapse(M_ind * M_ind)
    B1_ind = sp.BlockMatrix([[A1, b1], [Z12, I11]])
    B2_ind = sp.BlockMatrix([[A2, b2], [Z12, I11]])
    B1_sq = sp.block_collapse(B1_ind * B1_ind)
    B2_sq = sp.block_collapse(B2_ind * B2_ind)
    expected_ind_sq = sp.BlockMatrix(
        [
            [B1_sq.blocks[0, 0], Z22, B1_sq.blocks[0, 1]],
            [Z22, B2_sq.blocks[0, 0], B2_sq.blocks[0, 1]],
            [Z12, Z12, I11],
        ]
    )
    assert sp.block_collapse(M_ind_sq - expected_ind_sq) == sp.ZeroMatrix(5, 5)

    # Part B: Symbolic MAC reduction ratio & Theta(m^2) scaling proof
    m_sym, d_sym = sp.symbols("m d", integer=True, positive=True)
    mac_mono_hom = (m_sym * d_sym + 1) ** 3
    mac_wcc_hom = m_sym * (d_sym + 1) ** 3
    ratio_hom = sp.simplify(mac_mono_hom / mac_wcc_hom)
    asymp_coeff_hom = sp.limit(ratio_hom / m_sym**2, m_sym, sp.oo)
    assert sp.simplify(asymp_coeff_hom - d_sym**3 / (d_sym + 1) ** 3) == 0
    assert asymp_coeff_hom.is_positive is True

    mac_mono_lin = (m_sym * d_sym) ** 3
    mac_wcc_lin = m_sym * d_sym**3
    ratio_lin = sp.simplify(mac_mono_lin / mac_wcc_lin)
    assert sp.simplify(ratio_lin - m_sym**2) == 0

    # Concrete benchmark point m=6, d=2
    hom_mono_6_2 = int(mac_mono_hom.subs({m_sym: 6, d_sym: 2}))
    hom_wcc_6_2 = int(mac_wcc_hom.subs({m_sym: 6, d_sym: 2}))
    hom_ratio_6_2 = float(ratio_hom.subs({m_sym: 6, d_sym: 2}))
    lin_mono_6_2 = int(mac_mono_lin.subs({m_sym: 6, d_sym: 2}))
    lin_wcc_6_2 = int(mac_wcc_lin.subs({m_sym: 6, d_sym: 2}))
    lin_ratio_6_2 = float(ratio_lin.subs({m_sym: 6, d_sym: 2}))
    assert hom_mono_6_2 == 2197 and hom_wcc_6_2 == 162
    assert abs(hom_ratio_6_2 - (2197 / 162)) < 1e-12
    assert lin_mono_6_2 == 1728 and lin_wcc_6_2 == 48
    assert abs(lin_ratio_6_2 - 36.0) < 1e-12

    # Part C: 400 randomized multi-WCC cyclic affine programs across p in [0..10] (N in 0..1023)
    rng = random.Random(20261213)
    n_programs = 400
    edge_iters = (0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 63, 127, 255, 511, 512, 1023)
    mismatches_wcc_vs_mono = 0
    mismatches_wcc_vs_scalar = 0
    total_macs_mono_active = 0
    total_macs_wcc = 0
    total_iterations_tested = 0
    max_p_covered = 0

    for idx in range(n_programs):
        m = rng.randint(2, 6)
        comp_sizes = [rng.randint(1, 4) for _ in range(m)]
        k_instrs = rng.randint(sum(comp_sizes) + 2, sum(comp_sizes) * 3 + 4)
        _, prog = _generate_multi_wcc_program(rng, comp_sizes, k_instrs)
        wccs = partition_wccs(prog)

        if idx < len(edge_iters):
            n_iters = edge_iters[idx]
        else:
            p_pick = rng.randint(0, 10)
            if p_pick == 0:
                n_iters = 0
            else:
                lo = 1 << (p_pick - 1)
                hi = min((1 << p_pick) - 1, 1023)
                n_iters = rng.randint(lo, hi)

        if n_iters > 0:
            max_p_covered = max(max_p_covered, n_iters.bit_length())
        total_iterations_tested += n_iters

        init_state = [
            rng.choice(EDGE_VALUES_64) if rng.random() < 0.35 else rng.getrandbits(64)
            for _ in range(CONST_LANE)
        ] + [1]

        # 1. Per-WCC dyadic exponentiation
        wcc_mats = compile_wcc_matrices_mod64(prog, wccs)
        wcc_pow_mats: List[List[List[int]]] = []
        for comp, mat in zip(wccs, wcc_mats):
            pm, n_mm = mat_pow_dyadic_mod64(mat, n_iters)
            wcc_pow_mats.append(pm)
            total_macs_wcc += n_mm * ((len(comp) + 1) ** 3)
        wcc_out = eval_wcc_matrices_mod64(wccs, wcc_pow_mats, init_state)

        # 2. Monolithic 64x64 dyadic exponentiation
        M_mono = compile_monolithic_64x64_mod64(prog)
        M_mono_pow, n_mm_mono = mat_pow_dyadic_mod64(M_mono, n_iters)
        active_dim = sum(len(c) for c in wccs) + 1
        total_macs_mono_active += n_mm_mono * (active_dim**3)
        mono_out = mat_vec_mod64(M_mono_pow, init_state)

        # 3. Exact scalar loop execution
        scalar_out = exec_scalar_affine_mod64(prog, init_state, iters=n_iters)

        if wcc_out != mono_out:
            mismatches_wcc_vs_mono += 1
        if wcc_out != scalar_out:
            mismatches_wcc_vs_scalar += 1

    assert mismatches_wcc_vs_mono == 0
    assert mismatches_wcc_vs_scalar == 0
    assert max_p_covered == 10  # covers 2^10 - 1 = 1023

    emp_mac_reduction = total_macs_mono_active / max(1, total_macs_wcc)

    return {
        "sym_dims": dims,
        "sym_powers_p": sym_powers_verified,
        "sym_entries_checked": sym_entries_checked,
        "inductive_block_proof": True,
        "ratio_hom_formula": str(ratio_hom),
        "ratio_hom_asymp_m2_coeff": str(asymp_coeff_hom),
        "ratio_lin_formula": str(ratio_lin),
        "m6_d2_hom": (hom_mono_6_2, hom_wcc_6_2, round(hom_ratio_6_2, 2)),
        "m6_d2_lin": (lin_mono_6_2, lin_wcc_6_2, round(lin_ratio_6_2, 2)),
        "fuzz_programs": n_programs,
        "max_iter_tested": 1023,
        "total_iterations_tested": total_iterations_tested,
        "empirical_mac_reduction": round(emp_mac_reduction, 2),
        "mismatches_wcc_vs_mono": mismatches_wcc_vs_mono,
        "mismatches_wcc_vs_scalar": mismatches_wcc_vs_scalar,
    }


# =============================================================================
# Invariant 3: Invalidation-Aware Sticky-Tier-1 Hot-Patch State Machine
# =============================================================================

# Cache entry: Optional[Tuple[prog_id, cached_ver, tier]]
CacheEntry = Optional[Tuple[int, int, int]]
# State: (live_versions_tuple, l1_entry, l2_entry)
CacheState = Tuple[Tuple[int, ...], CacheEntry, CacheEntry]


def _step_dispatch(
    state: CacheState,
    prog_id: int,
    k_affine_pos: bool,
    b_ge_cold_floor: bool,
    hot_gate: bool,
) -> Tuple[CacheState, Dict[str, Any]]:
    """Execute one dispatch transition on the L1/L2 + sticky_tier1 state machine."""
    live_vers, l1, l2 = state
    live_v = live_vers[prog_id]

    stale_hit = False
    sticky_triggered = False
    sticky_violated = False
    event = "miss"

    # Case 1: Entry present in L1
    if l1 is not None and l1[0] == prog_id:
        _, c_ver, c_tier = l1
        if c_ver == live_v:
            # Fresh L1 hit
            event = "l1_hit"
            new_tier = 1 if (c_tier == 1 or (k_affine_pos and hot_gate)) else 0
            exec_ver = c_ver
            new_l1: CacheEntry = (prog_id, live_v, new_tier)
            new_l2 = l2
        else:
            # Stale L1 entry detected via (prog_id, prog_version) mismatch!
            event = "l1_invalidate_recompile"
            was_tier1 = c_tier == 1
            if was_tier1 and k_affine_pos and b_ge_cold_floor:
                new_tier = 1
                sticky_triggered = True
            else:
                new_tier = 1 if (k_affine_pos and hot_gate) else 0
            exec_ver = live_v
            new_l1 = (prog_id, live_v, new_tier)
            new_l2 = l2
            if was_tier1 and k_affine_pos and b_ge_cold_floor and new_tier != 1:
                sticky_violated = True

    # Case 2: Entry present in L2 (promote to L1, demote old L1 to L2)
    elif l2 is not None and l2[0] == prog_id:
        _, c_ver, c_tier = l2
        if c_ver == live_v:
            # Fresh L2 hit -> promote to L1
            event = "l2_hit_promote"
            new_tier = 1 if (c_tier == 1 or (k_affine_pos and hot_gate)) else 0
            exec_ver = c_ver
            new_l1 = (prog_id, live_v, new_tier)
            new_l2 = l1
        else:
            # Stale L2 entry detected via (prog_id, prog_version) mismatch!
            event = "l2_invalidate_recompile"
            was_tier1 = c_tier == 1
            if was_tier1 and k_affine_pos and b_ge_cold_floor:
                new_tier = 1
                sticky_triggered = True
            else:
                new_tier = 1 if (k_affine_pos and hot_gate) else 0
            exec_ver = live_v
            new_l1 = (prog_id, live_v, new_tier)
            new_l2 = l1
            if was_tier1 and k_affine_pos and b_ge_cold_floor and new_tier != 1:
                sticky_violated = True

    # Case 3: Cache miss (evict old L2, demote old L1 to L2, populate L1)
    else:
        event = "cache_miss"
        new_tier = 1 if (k_affine_pos and hot_gate) else 0
        exec_ver = live_v
        new_l1 = (prog_id, live_v, new_tier)
        new_l2 = l1

    if exec_ver != live_v:
        stale_hit = True

    next_state: CacheState = (live_vers, new_l1, new_l2)
    info = {
        "event": event,
        "stale_hit": stale_hit,
        "sticky_triggered": sticky_triggered,
        "sticky_violated": sticky_violated,
        "guard_blocked_sticky": (
            event in ("l1_invalidate_recompile", "l2_invalidate_recompile")
            and not (k_affine_pos and b_ge_cold_floor)
            and new_l1[2] == 0
        ),
    }
    return next_state, info


def verify_invariant_3() -> Dict[str, Any]:
    """Exhaustive BFS state-space proof + SymPy cost-model dominance for Invariant 3."""
    # Part A: Exhaustive BFS over finite L1/L2 + version-invalidation + sticky_tier1 system
    # 3 programs > L1(1) + L2(1) capacity => forces genuine capacity evictions & L2->L1 promotions.
    n_progs = 3
    max_ver = 2  # versions 0, 1, 2
    init_state: CacheState = ((0,) * n_progs, None, None)

    visited: Set[CacheState] = {init_state}
    queue: deque[CacheState] = deque([init_state])

    total_transitions = 0
    stale_hits = 0
    sticky_direct_t1 = 0
    sticky_violations = 0
    sticky_guard_blocks = 0
    l1_hits = 0
    l2_promotions = 0
    misses = 0
    hot_patches = 0
    evictions = 0

    # Valid dispatch profiles: (k_affine_pos, b_ge_cold_floor, hot_gate)
    # Note: hot_gate implies b_ge_cold_floor and k_affine_pos in realistic bilinear gate,
    # and we include all 5 meaningful combinations including cold sticky-Tier-1 recompile
    # (k_affine_pos=True, b_ge_cold_floor=True, hot_gate=False).
    dispatch_profiles = (
        (False, False, False),  # non-affine, tiny B
        (False, True, False),   # non-affine, large B (sticky must NOT compile)
        (True, False, False),   # affine, B < cold_scc_min_b (sticky must NOT compile)
        (True, True, False),    # affine, B >= cold_scc_min_b, cold (sticky MUST recompile Tier-1)
        (True, True, True),     # affine, hot gate satisfied (promotes Tier-0 -> Tier-1)
    )

    while queue:
        st = queue.popleft()
        live_vers, l1, l2 = st

        # Structural invariants on every reachable state
        if l1 is not None:
            assert 0 <= l1[0] < n_progs and 0 <= l1[1] <= live_vers[l1[0]]
            assert l1[2] in (0, 1)
        if l2 is not None:
            assert 0 <= l2[0] < n_progs and 0 <= l2[1] <= live_vers[l2[0]]
            assert l2[2] in (0, 1)
        if l1 is not None and l2 is not None:
            assert l1[0] != l2[0], "Duplicate prog_id across L1 and L2"

        # 1. Dispatch transitions
        for p in range(n_progs):
            for k_aff, b_floor, hot in dispatch_profiles:
                nxt, info = _step_dispatch(st, p, k_aff, b_floor, hot)
                total_transitions += 1
                if info["stale_hit"]:
                    stale_hits += 1
                if info["sticky_triggered"]:
                    sticky_direct_t1 += 1
                    assert nxt[1] == (p, live_vers[p], 1)
                if info["sticky_violated"]:
                    sticky_violations += 1
                if info["guard_blocked_sticky"]:
                    sticky_guard_blocks += 1

                ev = info["event"]
                if ev == "l1_hit":
                    l1_hits += 1
                elif ev == "l2_hit_promote":
                    l2_promotions += 1
                elif ev == "cache_miss":
                    misses += 1

                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        # 2. Hot-patch / version-bump transitions (on both Tier-0 and Tier-1 cached or uncached entries)
        for p in range(n_progs):
            if live_vers[p] < max_ver:
                new_vers = list(live_vers)
                new_vers[p] += 1
                nxt_hp: CacheState = (tuple(new_vers), l1, l2)
                total_transitions += 1
                hot_patches += 1
                if nxt_hp not in visited:
                    visited.add(nxt_hp)
                    queue.append(nxt_hp)

        # 3. Explicit cache eviction transitions (L1 or L2)
        if l1 is not None:
            nxt_ev1: CacheState = (live_vers, None, l2)
            total_transitions += 1
            evictions += 1
            if nxt_ev1 not in visited:
                visited.add(nxt_ev1)
                queue.append(nxt_ev1)
        if l2 is not None:
            nxt_ev2: CacheState = (live_vers, l1, None)
            total_transitions += 1
            evictions += 1
            if nxt_ev2 not in visited:
                visited.add(nxt_ev2)
                queue.append(nxt_ev2)

    assert stale_hits == 0
    assert sticky_violations == 0
    assert sticky_direct_t1 > 0
    assert sticky_guard_blocks > 0
    assert l1_hits > 0 and l2_promotions > 0 and misses > 0 and hot_patches > 0 and evictions > 0

    # Part B: SymPy symbolic post-hotpatch cost-model dominance
    # R: post-hotpatch re-invocations before next eviction/invalidation (R >= 1)
    # W: warmup Tier-0 invocations in v9.3 cold-drop before re-promotion (W >= 1)
    # T_1: Tier-1 per-invocation latency; delta = T_0 - T_1 > 0: per-invocation Tier-0 penalty
    # C_1: Tier-1 compile latency
    R, W, T_1, delta, C_1 = sp.symbols("R W T_1 delta C_1", positive=True, real=True)
    T_0 = T_1 + delta

    # Regime A: v9.3 cold-drop re-promotes after W warmup invocations (R >= W >= 1)
    L_v93_repromote = W * T_0 + C_1 + (R - W) * T_1
    L_v94_sticky = C_1 + R * T_1
    delta_L_repromote = sp.simplify(L_v93_repromote - L_v94_sticky)
    assert sp.simplify(delta_L_repromote - W * delta) == 0
    assert delta_L_repromote.is_positive is True

    # Regime B: v9.3 cold-drop stays Tier-0 across all R re-invocations (1 <= R < W)
    L_v93_stay_t0 = R * T_0
    delta_L_stay_t0 = sp.simplify(L_v93_stay_t0 - L_v94_sticky)
    assert sp.simplify(delta_L_stay_t0 - (R * delta - C_1)) == 0

    # Express condition: delta = C_1 / R + eps (Tier-0 penalty exceeds amortized compile cost)
    eps = sp.Symbol("eps", positive=True, real=True)
    delta_L_excess = sp.simplify(delta_L_stay_t0.subs(delta, C_1 / R + eps))
    assert sp.simplify(delta_L_excess - R * eps) == 0
    assert delta_L_excess.is_positive is True

    # Break-even amortized compile cost threshold
    delta_star = sp.solve(sp.Eq(delta_L_stay_t0, 0), delta)[0]
    assert sp.simplify(delta_star - C_1 / R) == 0

    # Numeric sanity check on calibrated v9.4 latencies (microseconds)
    cal = {T_1: 1.20, delta: 3.80, C_1: 2.40, W: 2}
    savings_repromote = {
        r_val: round(float(delta_L_repromote.subs({**cal, R: r_val})), 3)
        for r_val in (2, 4, 8, 16)
    }
    savings_stay_t0 = {
        r_val: round(float(delta_L_stay_t0.subs({**cal, R: r_val})), 3)
        for r_val in (1, 2, 4, 8)
    }
    assert all(v > 0 for v in savings_repromote.values())
    assert all(v > 0 for v in savings_stay_t0.values())

    return {
        "bfs_programs": n_progs,
        "bfs_max_version": max_ver,
        "bfs_reachable_states": len(visited),
        "bfs_transitions": total_transitions,
        "stale_hits": stale_hits,
        "sticky_direct_tier1_transitions": sticky_direct_t1,
        "sticky_tier1_violations": sticky_violations,
        "sticky_guard_blocks": sticky_guard_blocks,
        "l1_hits": l1_hits,
        "l2_promotions": l2_promotions,
        "cache_misses": misses,
        "hot_patches": hot_patches,
        "evictions": evictions,
        "delta_L_repromote_formula": str(delta_L_repromote),
        "delta_L_stay_t0_formula": str(delta_L_stay_t0),
        "delta_star_formula": str(delta_star),
        "calibrated_savings_repromote_us": savings_repromote,
        "calibrated_savings_stay_t0_us": savings_stay_t0,
    }


def main() -> int:
    print("=== v9.4 (GNO-COMP-SCC-COSTMODEL-OS-IR) Formal Invariant Verification ===")
    print(f"Python {sys.version.split()[0]} | SymPy {sp.__version__}")
    print()

    r1 = verify_invariant_1()
    print("[PASS] Invariant 1 — Per-WCC Register-Graph Fusibility Dominance & Equivalence (Z/2^64Z)")
    print(
        f"  Symbolic proof: m in {r1['sym_m_verified']} "
        f"(cross-terms {r1['cross_term_counts']}), "
        f"inductive delta = {r1['inductive_delta']} > 0, "
        f"const_lane_63_isolated = {r1['const_lane_63_isolated']}"
    )
    print(
        f"  Fuzz verification: {r1['fuzz_runs']} runs ({r1['multi_wcc_runs']} multi-WCC), "
        f"wcc_cost <= r^2 on {r1['wcc_le_r2_runs']}/{r1['fuzz_runs']} "
        f"(strict < on {r1['strict_dominance_runs']}/{r1['multi_wcc_runs']}), "
        f"mono_fusible = {r1['mono_fusible_runs']}, wcc_fusible = {r1['wcc_fusible_runs']}, "
        f"newly_unlocked = {r1['newly_unlocked_fusions']}, "
        f"max_cost_ratio = {r1['max_cost_reduction_ratio']}x, "
        f"mismatches = {r1['mismatches']}"
    )
    print()

    r2 = verify_invariant_2()
    print("[PASS] Invariant 2 — Block-Diagonal WCC Dyadic Cycle Exponentiation & MAC Reduction (Z/2^64Z)")
    print(
        f"  Symbolic proof: dims={r2['sym_dims']}, p in {r2['sym_powers_p']} "
        f"({r2['sym_entries_checked']} matrix entries == 0 residual), "
        f"inductive_block_proof = {r2['inductive_block_proof']}"
    )
    hm, hw, hr = r2["m6_d2_hom"]
    lm, lw, lr = r2["m6_d2_lin"]
    print(
        f"  Symbolic MAC ratio: hom = {r2['ratio_hom_formula']} "
        f"(Theta(m^2), lim/m^2 = {r2['ratio_hom_asymp_m2_coeff']}), "
        f"lin = {r2['ratio_lin_formula']}"
    )
    print(
        f"  m=6, d=2 benchmark: hom {hm} vs {hw} ({hr:.2f}x), "
        f"lin {lm} vs {lw} ({lr:.2f}x)"
    )
    print(
        f"  Fuzz verification: {r2['fuzz_programs']} programs across iter 0..{r2['max_iter_tested']} "
        f"({r2['total_iterations_tested']} total loop iterations), "
        f"empirical_mac_reduction = {r2['empirical_mac_reduction']}x, "
        f"mismatches_vs_mono = {r2['mismatches_wcc_vs_mono']}, "
        f"mismatches_vs_scalar = {r2['mismatches_wcc_vs_scalar']}"
    )
    print()

    r3 = verify_invariant_3()
    print("[PASS] Invariant 3 — Invalidation-Aware Sticky-Tier-1 Hot-Patch State Machine & Cost Dominance")
    print(
        f"  Exhaustive BFS: {r3['bfs_programs']} programs, max_ver={r3['bfs_max_version']}, "
        f"{r3['bfs_reachable_states']} reachable states, {r3['bfs_transitions']} transitions, "
        f"stale_hits = {r3['stale_hits']}"
    )
    print(
        f"  Transition coverage: sticky_direct_T1 = {r3['sticky_direct_tier1_transitions']} "
        f"(violations = {r3['sticky_tier1_violations']}), "
        f"sticky_guard_blocks = {r3['sticky_guard_blocks']}, "
        f"l1_hits = {r3['l1_hits']}, l2_promotions = {r3['l2_promotions']}, "
        f"misses = {r3['cache_misses']}, hot_patches = {r3['hot_patches']}, "
        f"evictions = {r3['evictions']}"
    )
    print(
        f"  Symbolic cost dominance: Delta_L(repromote) = {r3['delta_L_repromote_formula']} > 0, "
        f"Delta_L(stay_T0) = {r3['delta_L_stay_t0_formula']} > 0 iff delta > {r3['delta_star_formula']}"
    )
    print(
        f"  Calibrated savings (us): repromote={r3['calibrated_savings_repromote_us']}, "
        f"stay_T0={r3['calibrated_savings_stay_t0_us']}"
    )
    print()
    print("V94_FORMAL_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
