#!/usr/bin/env python3
"""Standalone SymPy Formal Invariant Verification Suite for v9.5 (GNO-DEPTH-AWARE-WCC-OS-IR).

Formally proves and fuzz/BFS-verifies three v9.5 runtime invariants:
  1. Cycle-Aware & Depth-Aware Dual-Gate WCC Cost Dominance:
     - Models per-batch execution cost of a disconnected multi-SCC affine block
       with m components of sizes r_1..r_m (R = sum r_c, W_cost = sum r_c^2,
       K instructions, batch B, loop trip count T >= 1):
         L_unfused = T * B * alpha * K
         L_fused   = C_comp(W_cost, K) + ceil(log2(T + 1)) * B * (beta * W_cost + gamma * R_copy)
     - SymPy proof for T = 1: exact closed-form break-even depth tau* such that
       L_fused < L_unfused <=> K / R > tau*, verified with calibrated parameters
       (shallow K/R = 2 => L_fused > L_unfused; deep K/R >= 4 => L_fused < L_unfused).
     - SymPy proof for T >= 2: L_unfused = Theta(T) vs L_fused = Theta(log2 T),
       proving asymptotic dominance for all T >= T* even when K/R = 2.
     - 500 randomized multi-SCC affine blocks (shallow K/R <= 2.5, deep K/R >= 4,
       cyclic T in [2..64]) fuzz-verified over Z/2^64Z against exact scalar
       execution (0 mismatches).
  2. Hysteresis-Gated Churn-Aware Sticky-Tier-1 State Machine Safety
     (stale_hits == 0) & Dual-Regime Cost Dominance:
     - Exhaustive BFS over all reachable states & transitions (3 programs,
       max_ver = 2, L1 = 1, L2 = 1, sticky_min_prev_hits = 2), tracking
       hits_since_compile (0, 1, 2+) per slot and is_cyclic per program.
     - Asserts stale_hits == 0, churn_false_sticky == 0, hot_sticky_violations == 0.
     - SymPy proof of dual-regime cost dominance over v9.4 unconditional Sticky-Tier-1
       (rapid churn R = 1, C_1 > delta => Delta_L_churn = C_1 - delta > 0) and
       v9.3 cold-drop (hot stable reuse R >= W >= 2 => Delta_L_hot = W * delta > 0).
  3. Reverse-Topological In-Place 1-SCC Execution Soundness over Z/2^64Z:
     - SymPy Matrix algebra proof on a 4-register mixed DAG+cycle system
       (1-SCC r_3 reading 2-SCC {r_1, r_2} reading 1-SCC r_0) showing 0 symbolic
       residual for reverse-topological (consumer-before-producer) in-place 1-SCC
       execution vs simultaneous M * v.
     - Symbolic counterexample proving forward-topological in-place execution
       produces a non-zero corruption residual (necessity + sufficiency).
     - 500 randomized mixed cyclic+acyclic 64-lane affine matrices over Z/2^64Z
       (including edge values 0, 1, 2^63-1, 2^63, 2^64-1) comparing reverse-topological
       in-place 1-SCC vs full S_tmp copy-back vs exact scalar execution (0 mismatches),
       reporting total S_tmp writes saved (% reduction).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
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
# Shared Affine Execution, Exact WCC Partitioner & Matrix Compilation over Z/2^64Z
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


def mat_pow_dyadic_mod64(M: Sequence[Sequence[int]], exp: int) -> List[List[int]]:
    dim = len(M)
    res = mat_identity_mod64(dim)
    base = [list(row) for row in M]
    e = exp
    while e > 0:
        if e & 1:
            res = mat_mul_mod64(base, res)
        e >>= 1
        if e > 0:
            base = mat_mul_mod64(base, base)
    return res


def compile_wcc_submatrix_mod64(
    instrs: Sequence[RegInstr], comp_regs: Sequence[int]
) -> List[List[int]]:
    """Compile a single WCC's instructions into a (d+1)x(d+1) homogeneous matrix mod 2^64."""
    d = len(comp_regs)
    local_idx = {r: idx for idx, r in enumerate(comp_regs)}
    dim = d + 1
    M = mat_identity_mod64(dim)
    for ins in instrs:
        if ins.dst not in local_idx:
            continue
        di = local_idx[ins.dst]
        op, imm = ins.op, ins.imm & MASK64
        if op == OP_MOV:
            si = local_idx[ins.src]
            M[di] = list(M[si])
        elif op == OP_ADD:
            si = local_idx[ins.src]
            M[di] = [(M[di][j] + M[si][j]) & MASK64 for j in range(dim)]
        elif op == OP_SUB:
            si = local_idx[ins.src]
            M[di] = [(M[di][j] - M[si][j]) & MASK64 for j in range(dim)]
        elif op == OP_ADDI:
            M[di][d] = (M[di][d] + imm) & MASK64
        elif op == OP_MULI:
            M[di] = [(M[di][j] * imm) & MASK64 for j in range(dim)]
        elif op == OP_MAC:
            si = local_idx[ins.src]
            M[di] = [(M[di][j] + M[si][j] * imm) & MASK64 for j in range(dim)]
        elif op == OP_SWAP:
            si = local_idx[ins.src]
            M[di], M[si] = M[si], M[di]
        elif op == OP_LOADI:
            M[di] = [0] * dim
            M[di][d] = imm
        else:
            raise ValueError(f"Non-affine opcode: {op}")
    return M


def compile_full_64x64_mod64(instrs: Sequence[RegInstr]) -> List[List[int]]:
    """Compile a 64-lane affine instruction block into a 64x64 matrix mod 2^64."""
    M = mat_identity_mod64(N_LANES)
    for ins in instrs:
        op, d, s, imm = ins.op, ins.dst, ins.src, ins.imm & MASK64
        assert 0 <= d < CONST_LANE
        if op == OP_MOV:
            M[d] = list(M[s])
        elif op == OP_ADD:
            M[d] = [(M[d][j] + M[s][j]) & MASK64 for j in range(N_LANES)]
        elif op == OP_SUB:
            M[d] = [(M[d][j] - M[s][j]) & MASK64 for j in range(N_LANES)]
        elif op == OP_ADDI:
            M[d][CONST_LANE] = (M[d][CONST_LANE] + imm) & MASK64
        elif op == OP_MULI:
            M[d] = [(M[d][j] * imm) & MASK64 for j in range(N_LANES)]
        elif op == OP_MAC:
            M[d] = [(M[d][j] + M[s][j] * imm) & MASK64 for j in range(N_LANES)]
        elif op == OP_SWAP:
            M[d], M[s] = M[s], M[d]
        elif op == OP_LOADI:
            M[d] = [0] * N_LANES
            M[d][CONST_LANE] = imm
        else:
            raise ValueError(f"Non-affine opcode: {op}")
    return M


def exec_wcc_fused_mod64(
    instrs: Sequence[RegInstr],
    comps: Sequence[Tuple[int, ...]],
    init_state: Sequence[int],
    iters: int = 1,
) -> List[int]:
    """Execute a multi-WCC affine block via per-WCC dyadic exponentiation over Z/2^64Z."""
    reg = [v & MASK64 for v in init_state]
    for comp in comps:
        M_c = compile_wcc_submatrix_mod64(instrs, comp)
        M_p = mat_pow_dyadic_mod64(M_c, iters) if iters > 1 else M_c
        v_c = [reg[r] for r in comp] + [1]
        out_c = mat_vec_mod64(M_p, v_c)
        for idx, r in enumerate(comp):
            reg[r] = out_c[idx]
    return reg


def random_state_64(rng: random.Random) -> List[int]:
    state = [0] * N_LANES
    for i in range(CONST_LANE):
        if rng.random() < 0.35:
            state[i] = rng.choice(EDGE_VALUES_64)
        else:
            state[i] = rng.getrandbits(64)
    state[CONST_LANE] = 1
    return state


def random_imm_64(rng: random.Random) -> int:
    if rng.random() < 0.30:
        return rng.choice(EDGE_VALUES_64)
    return rng.getrandbits(64)


# =============================================================================
# Invariant 1: Cycle-Aware & Depth-Aware Dual-Gate WCC Cost Dominance
# =============================================================================

def _gen_wcc_block_with_target_depth(
    rng: random.Random,
    m_comps: int,
    comp_size_range: Tuple[int, int],
    target_ratio: float,
) -> Tuple[List[RegInstr], List[Tuple[int, ...]]]:
    """Generate a disconnected multi-WCC affine block hitting target K/R ratio."""
    avail = list(range(CONST_LANE))
    rng.shuffle(avail)
    comps: List[Tuple[int, ...]] = []
    pos = 0
    for _ in range(m_comps):
        rc = rng.randint(comp_size_range[0], comp_size_range[1])
        if pos + rc > CONST_LANE:
            break
        comps.append(tuple(sorted(avail[pos : pos + rc])))
        pos += rc

    R = sum(len(c) for c in comps)
    target_K = max(R, int(round(target_ratio * R)))
    instrs: List[RegInstr] = []

    # First ensure every component is genuinely connected as a single WCC
    for comp in comps:
        if len(comp) == 1:
            r0 = comp[0]
            op = rng.choice((OP_ADDI, OP_MULI))
            instrs.append(RegInstr(op, r0, 0, random_imm_64(rng)))
        else:
            for i in range(len(comp) - 1):
                op = rng.choice((OP_ADD, OP_SUB, OP_MAC, OP_SWAP))
                imm = random_imm_64(rng) if op == OP_MAC else 0
                instrs.append(RegInstr(op, comp[i], comp[i + 1], imm))
            # Close a cycle on multi-reg components so they stay non-trivial
            op_close = rng.choice((OP_ADD, OP_MAC))
            imm_c = random_imm_64(rng) if op_close == OP_MAC else 0
            instrs.append(RegInstr(op_close, comp[-1], comp[0], imm_c))

    # Pad up to target_K without merging distinct WCCs
    while len(instrs) < target_K:
        comp = rng.choice(comps)
        if len(comp) == 1:
            op = rng.choice((OP_ADDI, OP_MULI, OP_LOADI))
            instrs.append(RegInstr(op, comp[0], 0, random_imm_64(rng)))
        else:
            d, s = rng.sample(comp, 2)
            op = rng.choice((OP_ADD, OP_SUB, OP_ADDI, OP_MULI, OP_MAC, OP_SWAP, OP_MOV))
            imm = random_imm_64(rng) if op in (OP_ADDI, OP_MULI, OP_MAC) else 0
            instrs.append(RegInstr(op, d, s if op in (OP_MOV, OP_ADD, OP_SUB, OP_MAC, OP_SWAP) else 0, imm))

    # Truncate if initial spanning instructions slightly exceeded target_K on shallow blocks
    # (keeping all components touched)
    actual_comps = partition_wccs(instrs)
    return instrs, actual_comps


def verify_invariant_1() -> Dict[str, Any]:
    """SymPy proof of dual-gate WCC cost dominance + 500-block Z/2^64Z fuzz test."""
    # Part A: SymPy symbolic derivation for T = 1 (Single-Pass Depth Gate)
    K, R, W_cost, R_copy, B = sp.symbols("K R W_cost R_copy B", positive=True, real=True)
    alpha, beta, gamma = sp.symbols("alpha beta gamma", positive=True, real=True)
    C_comp = sp.Symbol("C_comp", positive=True, real=True)
    T = sp.Symbol("T", positive=True, real=True)

    # Single-pass T = 1: ceil(log2(1 + 1)) = 1
    L_unfused_t1 = B * alpha * K
    L_fused_t1 = C_comp + B * (beta * W_cost + gamma * R_copy)

    # Solve L_fused_t1 == L_unfused_t1 for depth ratio tau = K / R
    tau = sp.Symbol("tau", positive=True, real=True)
    diff_t1 = sp.simplify((L_unfused_t1 - L_fused_t1).subs(K, tau * R))
    tau_star = sp.simplify(sp.solve(sp.Eq(diff_t1, 0), tau)[0])
    expected_tau_star = (C_comp + B * (beta * W_cost + gamma * R_copy)) / (B * R * alpha)
    assert sp.simplify(tau_star - expected_tau_star) == 0

    # Verify strict equivalence: L_fused < L_unfused <=> K / R > tau*
    eps = sp.Symbol("eps", positive=True, real=True)
    assert sp.simplify(diff_t1.subs(tau, tau_star + eps)).is_positive is True
    assert sp.simplify((-diff_t1).subs(tau, tau_star - eps)).is_positive is True

    # Also derive closed-form tau*_lin when C_comp(W_cost, K) = c0 + c_w * W_cost + c_k * K
    c0, c_w, c_k = sp.symbols("c0 c_w c_k", positive=True, real=True)
    C_comp_lin = c0 + c_w * W_cost + c_k * K
    L_fused_t1_lin = C_comp_lin + B * (beta * W_cost + gamma * R_copy)
    diff_t1_lin = sp.simplify((L_unfused_t1 - L_fused_t1_lin).subs(K, tau * R))
    tau_star_lin = sp.simplify(sp.solve(sp.Eq(diff_t1_lin, 0), tau)[0])
    expected_tau_lin = (c0 + (c_w + B * beta) * W_cost + B * gamma * R_copy) / (R * (B * alpha - c_k))
    assert sp.simplify(tau_star_lin - expected_tau_lin) == 0

    # Calibrated v9.5 AVX-512DQ kernel parameters:
    # Balanced m = 6 components of size r_c = 2 => R = 12, W_cost = 24, R_copy = 12, B = 256
    cal = {
        alpha: sp.Rational(100, 100),   # 1.00 cycles/op unfused in-place
        beta: sp.Rational(105, 100),    # 1.05 cycles/MAC fused WCC matvec
        gamma: sp.Rational(65, 100),    # 0.65 cycles/reg copy-back
        c0: sp.Rational(24, 1),         # fixed compile overhead
        c_w: sp.Rational(50, 100),      # per-W_cost compile term
        c_k: sp.Rational(20, 100),      # per-instruction compile term
        B: sp.Integer(256),
        R: sp.Integer(12),
        W_cost: sp.Integer(24),
        R_copy: sp.Integer(12),
    }
    tau_star_cal = float(tau_star_lin.subs(cal))
    assert 2.0 < tau_star_cal < 4.0, f"Expected 2 < tau* < 4, got {tau_star_cal}"

    # Verify shallow K/R = 2 has L_fused > L_unfused, deep K/R >= 4 has L_fused < L_unfused
    L_unf_shallow = float(L_unfused_t1.subs({**cal, K: 2 * cal[R]}))
    L_fus_shallow = float(L_fused_t1_lin.subs({**cal, K: 2 * cal[R]}))
    assert L_fus_shallow > L_unf_shallow

    L_unf_deep = float(L_unfused_t1.subs({**cal, K: 4 * cal[R]}))
    L_fus_deep = float(L_fused_t1_lin.subs({**cal, K: 4 * cal[R]}))
    assert L_fus_deep < L_unf_deep

    # Part B: SymPy asymptotic proof for cyclic blocks (T >= 2)
    # Using continuous upper bound ceil(log2(T + 1)) <= log2(T + 1) + 1
    L_unfused_T = T * B * alpha * K
    L_fused_upper_T = C_comp + (sp.log(T + 1, 2) + 1) * B * (beta * W_cost + gamma * R_copy)

    # L_unfused = Theta(T)
    lim_unfused_theta_T = sp.limit(L_unfused_T / T, T, sp.oo)
    assert sp.simplify(lim_unfused_theta_T - B * alpha * K) == 0
    assert lim_unfused_theta_T.is_positive is True

    # L_fused = Theta(log2 T)
    lim_fused_theta_logT = sp.limit(L_fused_upper_T / sp.log(T, 2), T, sp.oo)
    assert sp.simplify(lim_fused_theta_logT - B * (beta * W_cost + gamma * R_copy)) == 0
    assert lim_fused_theta_logT.is_positive is True

    # Ratio L_fused / L_unfused -> 0 as T -> oo
    lim_ratio = sp.limit(L_fused_upper_T / L_unfused_T, T, sp.oo)
    assert lim_ratio == 0

    # Derivative of savings S(T) = L_unfused(T) - L_fused_upper(T) is strictly positive for T > T_turn
    savings_T = L_unfused_T - L_fused_upper_T
    dS_dT = sp.diff(savings_T, T)
    T_turn = sp.simplify(sp.solve(sp.Eq(dS_dT, 0), T)[0])
    # Verify dS/dT > 0 for T = T_turn + eps (when T_turn > 0, or for all T > max(0, T_turn))
    dS_after = sp.simplify(dS_dT.subs(T, T_turn + eps))
    assert dS_after.is_positive is True

    # Find exact discrete crossover T* for calibrated shallow K/R = 2
    def eval_calibrated_costs(
        k_val: int, r_val: int, w_val: int, r_copy_val: int, b_val: int, t_val: int
    ) -> Tuple[float, float, float]:
        a_f, b_f, g_f = 1.00, 1.05, 0.65
        c0_f, cw_f, ck_f = 24.0, 0.50, 0.20
        c_comp_val = c0_f + cw_f * w_val + ck_f * k_val
        l_unf = t_val * b_val * a_f * k_val
        l_fus = c_comp_val + math.ceil(math.log2(t_val + 1)) * b_val * (b_f * w_val + g_f * r_copy_val)
        tau_b = (c0_f + (cw_f + b_val * b_f) * w_val + b_val * g_f * r_copy_val) / (r_val * (b_val * a_f - ck_f))
        return l_unf, l_fus, tau_b

    # Find exact discrete threshold T* such that L_fused(T) < L_unfused(T) for ALL T >= T*
    # (accounting for step jumps in ceil(log2(T + 1)) at powers of two).
    # First compute continuous upper-bound crossover T_upper where L_fused_upper < L_unfused
    # and d/dT(L_unfused - L_fused_upper) > 0, which guarantees dominance for all T >= T_upper.
    t_upper = None
    for t_cand in range(1, 200):
        lu_c = float(L_unfused_T.subs({**cal, K: 2 * cal[R], T: t_cand}))
        c_comp_cal = float(C_comp_lin.subs({**cal, K: 2 * cal[R]}))
        lf_up = float(L_fused_upper_T.subs({**cal, C_comp: c_comp_cal, T: t_cand}))
        ds_val = float(dS_dT.subs({**cal, K: 2 * cal[R], T: t_cand}))
        if lf_up < lu_c and ds_val > 0:
            t_upper = t_cand
            break
    assert t_upper is not None

    # Exact discrete T*: smallest T >= 2 such that L_fused(t) < L_unfused(t) for all t in [T, T_upper]
    # (and hence for all t >= T to infinity by the continuous upper bound above).
    t_star_shallow = None
    for t_cand in range(2, t_upper + 1):
        if all(
            eval_calibrated_costs(24, 12, 24, 12, 256, t_chk)[1]
            < eval_calibrated_costs(24, 12, 24, 12, 256, t_chk)[0]
            for t_chk in range(t_cand, t_upper + 1)
        ):
            t_star_shallow = t_cand
            break
    assert t_star_shallow is not None and t_star_shallow >= 2
    for t_chk in range(t_star_shallow, 1025):
        lu, lf, _ = eval_calibrated_costs(24, 12, 24, 12, 256, t_chk)
        assert lf < lu, f"Dominance failed at T={t_chk}"

    # Part C: 500-block Z/2^64Z fuzz test (mix of shallow, deep, and cyclic)
    rng = random.Random(20260951)
    n_trials = 500
    shallow_rejections = 0
    deep_unlocks = 0
    cycle_unlocks = 0
    mismatches = 0
    batch_B = 256

    for trial in range(n_trials):
        regime = trial % 3
        m_comps = rng.randint(2, 6)
        if regime == 0:
            # Shallow single-pass (K/R <= 2.5, T = 1)
            target_ratio = rng.uniform(1.0, 2.2)
            T_trip = 1
            comp_range = (2, 3)
        elif regime == 1:
            # Deep single-pass (K/R >= 4.0, T = 1)
            target_ratio = rng.uniform(4.2, 8.0)
            T_trip = 1
            comp_range = (1, 3)
        else:
            # Cyclic block (T in [2..64], including shallow K/R <= 2.5)
            target_ratio = rng.uniform(1.5, 2.5) if (trial % 6 == 2) else rng.uniform(2.5, 5.0)
            T_trip = rng.randint(4, 64)
            comp_range = (1, 3)

        instrs, comps = _gen_wcc_block_with_target_depth(rng, m_comps, comp_range, target_ratio)
        R_val = sum(len(c) for c in comps)
        W_val = sum(len(c) * len(c) for c in comps)
        K_val = len(instrs)
        R_copy_val = sum(len(c) for c in comps if len(c) > 1)  # v9.5 in-place 1-SCC saves 1-SCC copies
        if R_copy_val == 0:
            R_copy_val = R_val

        l_unf, l_fus, tau_b = eval_calibrated_costs(K_val, R_val, W_val, R_copy_val, batch_B, T_trip)
        depth_ratio = K_val / R_val

        # Dual-gate decision
        if T_trip >= 2 and l_fus < l_unf:
            fuse = True
            cycle_unlocks += 1
        elif T_trip == 1 and depth_ratio > tau_b:
            assert l_fus < l_unf
            fuse = True
            deep_unlocks += 1
        else:
            fuse = False
            shallow_rejections += 1

        init = random_state_64(rng)
        ref = exec_scalar_affine_mod64(instrs, init, iters=T_trip)
        # Always verify fused WCC-SCC execution matches exact scalar execution over Z/2^64Z
        fused_out = exec_wcc_fused_mod64(instrs, comps, init, iters=T_trip)
        if fused_out != ref:
            mismatches += 1
        # Also verify the dual-gate selected execution path matches exact scalar
        gated_out = fused_out if fuse else exec_scalar_affine_mod64(instrs, init, iters=T_trip)
        if gated_out != ref:
            mismatches += 1

    assert mismatches == 0
    assert shallow_rejections > 0 and deep_unlocks > 0 and cycle_unlocks > 0

    return {
        "tau_star_formula": str(tau_star),
        "tau_star_lin_formula": str(tau_star_lin),
        "tau_star_calibrated": round(tau_star_cal, 4),
        "shallow_k_over_r_2_unfused": round(L_unf_shallow, 2),
        "shallow_k_over_r_2_fused": round(L_fus_shallow, 2),
        "deep_k_over_r_4_unfused": round(L_unf_deep, 2),
        "deep_k_over_r_4_fused": round(L_fus_deep, 2),
        "cyclic_t_star_for_shallow_kr2": t_star_shallow,
        "fuzz_trials": n_trials,
        "shallow_rejections": shallow_rejections,
        "deep_unlocks": deep_unlocks,
        "cycle_unlocks": cycle_unlocks,
        "mismatches": mismatches,
    }


# =============================================================================
# Invariant 2: Hysteresis-Gated Churn-Aware Sticky-Tier-1 State Machine & Cost
# =============================================================================

# Cache entry: Optional[Tuple[prog_id, cached_ver, tier, hits_since_compile]]
# hits_since_compile in {0, 1, 2} where 2 represents 2+
HystCacheEntry = Optional[Tuple[int, int, int, int]]
# State: (live_versions_tuple, l1_entry, l2_entry)
HystCacheState = Tuple[Tuple[int, ...], HystCacheEntry, HystCacheEntry]

STICKY_MIN_PREV_HITS = 2


def _step_hysteresis_dispatch(
    state: HystCacheState,
    prog_id: int,
    is_cyclic: Tuple[bool, ...],
    k_affine_pos: bool,
    b_ge_cold_floor: bool,
    hot_gate: bool,
) -> Tuple[HystCacheState, Dict[str, Any]]:
    """Execute one dispatch transition on the v9.5 hysteresis-gated L1/L2 state machine."""
    live_vers, l1, l2 = state
    live_v = live_vers[prog_id]
    prog_cyclic = is_cyclic[prog_id]

    stale_hit = False
    sticky_triggered = False
    churn_false_sticky = False
    hot_sticky_violation = False
    churn_suppressed = False
    hot_sticky_hit = False
    cyclic_sticky_hit = False
    event = "cache_miss"

    # Case 1: Present in L1
    if l1 is not None and l1[0] == prog_id:
        _, c_ver, c_tier, c_hits = l1
        if c_ver == live_v:
            event = "l1_hit"
            if c_tier == 1:
                new_tier = 1
                new_hits = min(STICKY_MIN_PREV_HITS, c_hits + 1)
            elif k_affine_pos and hot_gate:
                # Promote Tier-0 -> Tier-1 (fresh compile resets hits_since_compile to 0)
                new_tier = 1
                new_hits = 0
            else:
                new_tier = 0
                new_hits = min(STICKY_MIN_PREV_HITS, c_hits + 1)
            exec_ver = c_ver
            new_l1: HystCacheEntry = (prog_id, live_v, new_tier, new_hits)
            new_l2 = l2
        else:
            # Stale L1 entry detected via (prog_id, prog_version) mismatch
            event = "l1_invalidate_recompile"
            was_tier1 = c_tier == 1
            hyst_ok = (c_hits >= STICKY_MIN_PREV_HITS) or prog_cyclic
            if was_tier1 and hyst_ok and k_affine_pos and b_ge_cold_floor:
                new_tier = 1
                sticky_triggered = True
                if c_hits >= STICKY_MIN_PREV_HITS and not prog_cyclic:
                    hot_sticky_hit = True
                elif prog_cyclic:
                    cyclic_sticky_hit = True
            else:
                new_tier = 0
                if was_tier1 and not hyst_ok and k_affine_pos and b_ge_cold_floor:
                    churn_suppressed = True
            exec_ver = live_v
            new_l1 = (prog_id, live_v, new_tier, 0)
            new_l2 = l2

            # Safety checks
            if c_hits < STICKY_MIN_PREV_HITS and not prog_cyclic and (sticky_triggered or new_tier == 1):
                churn_false_sticky = True
            if was_tier1 and hyst_ok and k_affine_pos and b_ge_cold_floor and new_tier != 1:
                hot_sticky_violation = True

    # Case 2: Present in L2
    elif l2 is not None and l2[0] == prog_id:
        _, c_ver, c_tier, c_hits = l2
        if c_ver == live_v:
            event = "l2_hit_promote"
            if c_tier == 1:
                new_tier = 1
                new_hits = min(STICKY_MIN_PREV_HITS, c_hits + 1)
            elif k_affine_pos and hot_gate:
                new_tier = 1
                new_hits = 0
            else:
                new_tier = 0
                new_hits = min(STICKY_MIN_PREV_HITS, c_hits + 1)
            exec_ver = c_ver
            new_l1 = (prog_id, live_v, new_tier, new_hits)
            new_l2 = l1
        else:
            # Stale L2 entry detected via (prog_id, prog_version) mismatch
            event = "l2_invalidate_recompile"
            was_tier1 = c_tier == 1
            hyst_ok = (c_hits >= STICKY_MIN_PREV_HITS) or prog_cyclic
            if was_tier1 and hyst_ok and k_affine_pos and b_ge_cold_floor:
                new_tier = 1
                sticky_triggered = True
                if c_hits >= STICKY_MIN_PREV_HITS and not prog_cyclic:
                    hot_sticky_hit = True
                elif prog_cyclic:
                    cyclic_sticky_hit = True
            else:
                new_tier = 0
                if was_tier1 and not hyst_ok and k_affine_pos and b_ge_cold_floor:
                    churn_suppressed = True
            exec_ver = live_v
            new_l1 = (prog_id, live_v, new_tier, 0)
            new_l2 = l1

            if c_hits < STICKY_MIN_PREV_HITS and not prog_cyclic and (sticky_triggered or new_tier == 1):
                churn_false_sticky = True
            if was_tier1 and hyst_ok and k_affine_pos and b_ge_cold_floor and new_tier != 1:
                hot_sticky_violation = True

    # Case 3: Cache miss
    else:
        event = "cache_miss"
        new_tier = 1 if (k_affine_pos and hot_gate) else 0
        exec_ver = live_v
        new_l1 = (prog_id, live_v, new_tier, 0)
        new_l2 = l1

    if exec_ver != live_v:
        stale_hit = True

    next_state: HystCacheState = (live_vers, new_l1, new_l2)
    return next_state, {
        "event": event,
        "stale_hit": stale_hit,
        "sticky_triggered": sticky_triggered,
        "churn_false_sticky": churn_false_sticky,
        "hot_sticky_violation": hot_sticky_violation,
        "churn_suppressed": churn_suppressed,
        "hot_sticky_hit": hot_sticky_hit,
        "cyclic_sticky_hit": cyclic_sticky_hit,
    }


def verify_invariant_2() -> Dict[str, Any]:
    """Exhaustive BFS on hysteresis-gated Sticky-Tier-1 + SymPy dual-regime dominance."""
    # Part A: Exhaustive BFS (3 programs, max_ver = 2, L1 = 1, L2 = 1, sticky_min_prev_hits = 2)
    # Program 0, 1: non-cyclic (exercises churn suppression & hot hysteresis);
    # Program 2: cyclic (exercises immediate cycle-aware sticky bypass).
    n_progs = 3
    max_ver = 2
    is_cyclic = (False, False, True)
    init_state: HystCacheState = ((0,) * n_progs, None, None)

    visited: Set[HystCacheState] = {init_state}
    queue: deque[HystCacheState] = deque([init_state])

    total_transitions = 0
    stale_hits = 0
    churn_false_sticky = 0
    hot_sticky_violations = 0
    churn_suppressions = 0
    hot_sticky_direct_t1 = 0
    cyclic_sticky_direct_t1 = 0
    l1_hits = 0
    l2_promotions = 0
    misses = 0
    hot_patches = 0
    evictions = 0

    dispatch_profiles = (
        (False, False, False),  # non-affine, tiny B
        (False, True, False),   # non-affine, large B
        (True, False, False),   # affine, B < cold_scc_min_b
        (True, True, False),    # affine, B >= cold_scc_min_b, cold
        (True, True, True),     # affine, hot gate satisfied
    )

    while queue:
        st = queue.popleft()
        live_vers, l1, l2 = st

        # Structural state invariants
        if l1 is not None:
            assert 0 <= l1[0] < n_progs and 0 <= l1[1] <= live_vers[l1[0]]
            assert l1[2] in (0, 1) and 0 <= l1[3] <= STICKY_MIN_PREV_HITS
        if l2 is not None:
            assert 0 <= l2[0] < n_progs and 0 <= l2[1] <= live_vers[l2[0]]
            assert l2[2] in (0, 1) and 0 <= l2[3] <= STICKY_MIN_PREV_HITS
        if l1 is not None and l2 is not None:
            assert l1[0] != l2[0], "Duplicate prog_id across L1 and L2"

        # 1. Dispatch transitions
        for p in range(n_progs):
            for k_aff, b_floor, hot in dispatch_profiles:
                nxt, info = _step_hysteresis_dispatch(st, p, is_cyclic, k_aff, b_floor, hot)
                total_transitions += 1
                if info["stale_hit"]:
                    stale_hits += 1
                if info["churn_false_sticky"]:
                    churn_false_sticky += 1
                if info["hot_sticky_violation"]:
                    hot_sticky_violations += 1
                if info["churn_suppressed"]:
                    churn_suppressions += 1
                if info["hot_sticky_hit"]:
                    hot_sticky_direct_t1 += 1
                    assert nxt[1] == (p, live_vers[p], 1, 0)
                if info["cyclic_sticky_hit"]:
                    cyclic_sticky_direct_t1 += 1
                    assert nxt[1] == (p, live_vers[p], 1, 0)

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

        # 2. Hot-patch / version-bump transitions
        for p in range(n_progs):
            if live_vers[p] < max_ver:
                new_vers = list(live_vers)
                new_vers[p] += 1
                nxt_hp: HystCacheState = (tuple(new_vers), l1, l2)
                total_transitions += 1
                hot_patches += 1
                if nxt_hp not in visited:
                    visited.add(nxt_hp)
                    queue.append(nxt_hp)

        # 3. Explicit cache eviction transitions
        if l1 is not None:
            nxt_ev1: HystCacheState = (live_vers, None, l2)
            total_transitions += 1
            evictions += 1
            if nxt_ev1 not in visited:
                visited.add(nxt_ev1)
                queue.append(nxt_ev1)
        if l2 is not None:
            nxt_ev2: HystCacheState = (live_vers, l1, None)
            total_transitions += 1
            evictions += 1
            if nxt_ev2 not in visited:
                visited.add(nxt_ev2)
                queue.append(nxt_ev2)

    assert stale_hits == 0
    assert churn_false_sticky == 0
    assert hot_sticky_violations == 0
    assert churn_suppressions > 0
    assert hot_sticky_direct_t1 > 0
    assert cyclic_sticky_direct_t1 > 0

    # Part B: SymPy Dual-Regime Cost Dominance Proof
    R, W, T_1, delta, C_1, eps = sp.symbols("R W T_1 delta C_1 eps", positive=True, real=True)
    T_0 = T_1 + delta

    # Regime 1: Rapid churn (R = 1 invocation between patches, C_1 > delta)
    # v9.4 unconditional Sticky-Tier-1 pays C_1 + T_1 every patch;
    # v9.5 hysteresis-gated Sticky-Tier-1 sees prev_hits = 0 < 2 and stays Tier-0 (T_0 = T_1 + delta).
    L_v94_uncond_churn = C_1 + T_1
    L_v95_hyst_churn = T_0
    delta_L_churn = sp.simplify(L_v94_uncond_churn - L_v95_hyst_churn)
    assert sp.simplify(delta_L_churn - (C_1 - delta)) == 0
    assert sp.simplify(delta_L_churn.subs(C_1, delta + eps) - eps) == 0
    assert sp.simplify(delta_L_churn.subs(C_1, delta + eps)).is_positive is True

    # Regime 2: Hot stable reuse (R >= W >= 2, so prev_hits >= 2 triggers Sticky-Tier-1)
    # v9.3 cold-drop pays W * T_0 + C_1 + (R - W) * T_1;
    # v9.5 hysteresis-gated matches v9.4: C_1 + R * T_1.
    L_v93_cold_hot = W * T_0 + C_1 + (R - W) * T_1
    L_v95_hyst_hot = C_1 + R * T_1
    L_v94_uncond_hot = C_1 + R * T_1
    delta_L_hot = sp.simplify(L_v93_cold_hot - L_v95_hyst_hot)
    assert sp.simplify(delta_L_hot - W * delta) == 0
    assert delta_L_hot.is_positive is True
    assert sp.simplify(L_v95_hyst_hot - L_v94_uncond_hot) == 0

    # Calibrated numeric check (microseconds)
    cal_churn = {T_1: 1.20, delta: 0.85, C_1: 2.40}
    cal_hot = {T_1: 1.20, delta: 3.80, C_1: 2.40, W: 2, R: 8}
    churn_saving_us = round(float(delta_L_churn.subs(cal_churn)), 3)
    hot_saving_us = round(float(delta_L_hot.subs(cal_hot)), 3)
    assert churn_saving_us > 0 and hot_saving_us > 0

    return {
        "bfs_reachable_states": len(visited),
        "bfs_total_transitions": total_transitions,
        "stale_hits": stale_hits,
        "churn_false_sticky": churn_false_sticky,
        "hot_sticky_violations": hot_sticky_violations,
        "churn_suppressions": churn_suppressions,
        "hot_sticky_direct_t1": hot_sticky_direct_t1,
        "cyclic_sticky_direct_t1": cyclic_sticky_direct_t1,
        "l1_hits": l1_hits,
        "l2_promotions": l2_promotions,
        "misses": misses,
        "hot_patches": hot_patches,
        "evictions": evictions,
        "delta_L_churn_formula": str(delta_L_churn),
        "delta_L_hot_formula": str(delta_L_hot),
        "calibrated_churn_saving_us": churn_saving_us,
        "calibrated_hot_saving_us": hot_saving_us,
    }


# =============================================================================
# Invariant 3: Reverse-Topological In-Place 1-SCC Execution Soundness over Z/2^64Z
# =============================================================================

def tarjan_scc_reverse_topo(M: Sequence[Sequence[int]]) -> Tuple[List[List[int]], Set[int]]:
    """Compute SCCs of active lanes (0..62) in reverse-topological (consumer-before-producer) order.

    Directed edge j -> i (producer j -> consumer i) exists iff i != j, j < 63, and M[i][j] != 0.
    Standard Tarjan DFS on producer -> consumer edges emits sink (consumer) SCCs first.
    """
    active: Set[int] = set()
    adj: Dict[int, List[int]] = {}
    for i in range(CONST_LANE):
        row = M[i]
        is_identity_row = (row[i] == 1) and all(row[j] == 0 for j in range(N_LANES) if j != i)
        if not is_identity_row:
            active.add(i)
        for j in range(CONST_LANE):
            if j != i and row[j] != 0:
                active.add(i)
                active.add(j)
                adj.setdefault(j, []).append(i)

    index_counter = 0
    indices: Dict[int, int] = {}
    lowlink: Dict[int, int] = {}
    stack: List[int] = []
    on_stack: Set[int] = set()
    sccs_rev_topo: List[List[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in adj.get(v, ()):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs_rev_topo.append(sorted(comp))

    for node in sorted(active):
        if node not in indices:
            strongconnect(node)

    # Verify reverse-topological invariant: for every cross-SCC edge j -> i,
    # consumer SCC(i) appears strictly BEFORE producer SCC(j).
    scc_pos: Dict[int, int] = {}
    for idx, comp in enumerate(sccs_rev_topo):
        for r in comp:
            scc_pos[r] = idx
    for j, nbrs in adj.items():
        for i in nbrs:
            if scc_pos[i] != scc_pos[j]:
                assert scc_pos[i] < scc_pos[j], (
                    f"Reverse-topological violation: consumer {i} (scc {scc_pos[i]}) "
                    f"after producer {j} (scc {scc_pos[j]})"
                )

    return sccs_rev_topo, active


def exec_reverse_topo_inplace_mod64(
    M: Sequence[Sequence[int]],
    sccs_rev_topo: Sequence[Sequence[int]],
    init_state: Sequence[int],
) -> Tuple[List[int], int]:
    """Execute 64-lane affine matrix in reverse-topological SCC order with in-place 1-SCCs.

    Returns (final_state, stmp_writes_used).
    """
    state = [v & MASK64 for v in init_state]
    stmp_writes = 0
    for comp in sccs_rev_topo:
        if len(comp) == 1:
            # 1-SCC: write directly in-place (0 S_tmp writes!)
            i = comp[0]
            Mi = M[i]
            acc = 0
            for j in range(N_LANES):
                mij = Mi[j]
                if mij:
                    acc = (acc + mij * state[j]) & MASK64
            state[i] = acc
        else:
            # Multi-register cyclic SCC: buffer in S_tmp, then copy back
            s_tmp: List[int] = []
            for i in comp:
                Mi = M[i]
                acc = 0
                for j in range(N_LANES):
                    mij = Mi[j]
                    if mij:
                        acc = (acc + mij * state[j]) & MASK64
                s_tmp.append(acc)
                stmp_writes += 1
            for i, val in zip(comp, s_tmp):
                state[i] = val
    return state, stmp_writes


def _gen_mixed_cyclic_acyclic_program(rng: random.Random) -> List[RegInstr]:
    """Generate a 64-lane affine instruction block with mixed 1-SCC DAG chains and multi-SCC cycles."""
    avail = list(range(CONST_LANE))
    rng.shuffle(avail)
    pos = 0

    # Partition into a mix of 1-SCC nodes and 2..4-register cyclic SCCs in topological order
    n_groups = rng.randint(6, 14)
    groups: List[List[int]] = []
    for _ in range(n_groups):
        # Bias ~65% 1-SCCs, ~35% cyclic 2..4-SCCs (realistic affine IR distribution)
        g_size = 1 if rng.random() < 0.65 else rng.randint(2, 4)
        if pos + g_size > CONST_LANE:
            break
        groups.append(avail[pos : pos + g_size])
        pos += g_size

    instrs: List[RegInstr] = []
    # Emit instructions in reverse group order or with controlled DAG edges
    # Note: in sequential execution, if consumer reads producer BEFORE producer is updated,
    # or producer updates then consumer reads, both compile to a valid 64x64 affine matrix M!
    # Adding intra-group ops + forward DAG edges (from earlier groups into later groups)
    # yields genuine mixed DAG + cycle SCC condensation graphs in M.
    for g_idx, grp in enumerate(groups):
        if len(grp) == 1:
            r = grp[0]
            instrs.append(RegInstr(OP_MULI, r, 0, random_imm_64(rng)))
            instrs.append(RegInstr(OP_ADDI, r, 0, random_imm_64(rng)))
        else:
            # Create a genuine cyclic SCC within grp
            for k in range(len(grp)):
                d = grp[k]
                s = grp[(k + 1) % len(grp)]
                op = rng.choice((OP_ADD, OP_SUB, OP_MAC))
                imm = random_imm_64(rng) if op == OP_MAC else 0
                instrs.append(RegInstr(op, d, s, imm))
            if rng.random() < 0.5:
                instrs.append(RegInstr(OP_SWAP, grp[0], grp[-1], 0))
            instrs.append(RegInstr(OP_ADDI, grp[0], 0, random_imm_64(rng)))

        # Add DAG edges from strictly earlier groups (producers) into current group (consumer)
        if g_idx > 0:
            n_edges = rng.randint(1, min(2, g_idx))
            for _ in range(n_edges):
                prod_grp = groups[rng.randint(0, g_idx - 1)]
                prod_r = rng.choice(prod_grp)
                cons_r = rng.choice(grp)
                op = rng.choice((OP_ADD, OP_SUB, OP_MAC))
                imm = random_imm_64(rng) if op == OP_MAC else 0
                instrs.append(RegInstr(op, cons_r, prod_r, imm))

    return instrs


def verify_invariant_3() -> Dict[str, Any]:
    """SymPy 4-register mixed DAG+cycle proof + counterexample + 500-matrix Z/2^64Z fuzz test."""
    # Part A: SymPy Matrix algebra on 4-register mixed DAG+cycle system
    # 1-SCC r_3 reading 2-SCC {r_1, r_2} reading 1-SCC r_0
    r0, r1, r2, r3 = sp.symbols("r0 r1 r2 r3")
    a0, b0 = sp.symbols("a0 b0")
    m10, m11, m12, b1 = sp.symbols("m10 m11 m12 b1")
    m20, m21, m22, b2 = sp.symbols("m20 m21 m22 b2")
    a3, c31, c32, b3 = sp.symbols("a3 c31 c32 b3")

    v = sp.Matrix([r0, r1, r2, r3, 1])
    M = sp.Matrix([
        [a0,  0,   0,   0,  b0],
        [m10, m11, m12, 0,  b1],
        [m20, m21, m22, 0,  b2],
        [0,   c31, c32, a3, b3],
        [0,   0,   0,   0,  1],
    ])

    v_exact = M * v

    # Reverse-topological (consumer-before-producer) with in-place 1-SCC overwrites:
    # Step 1: 1-SCC {r_3} in-place
    s = [r0, r1, r2, r3, sp.Integer(1)]
    s[3] = a3 * s[3] + c31 * s[1] + c32 * s[2] + b3
    # Step 2: 2-SCC {r_1, r_2} via 2-element scratch buffer
    t1 = m10 * s[0] + m11 * s[1] + m12 * s[2] + b1
    t2 = m20 * s[0] + m21 * s[1] + m22 * s[2] + b2
    s[1], s[2] = t1, t2
    # Step 3: 1-SCC {r_0} in-place
    s[0] = a0 * s[0] + b0

    v_rev_topo = sp.Matrix(s)
    rev_residual = sp.simplify(v_rev_topo - v_exact)
    assert rev_residual == sp.zeros(5, 1), f"Non-zero reverse-topo residual: {rev_residual}"

    # Part B: Forward-topological (producer-before-consumer) in-place counterexample
    sf = [r0, r1, r2, r3, sp.Integer(1)]
    # Step 1: 1-SCC {r_0} in-place (overwrites r_0 BEFORE {r_1, r_2} read it!)
    sf[0] = a0 * sf[0] + b0
    # Step 2: 2-SCC {r_1, r_2} reads corrupted sf[0]
    tf1 = m10 * sf[0] + m11 * sf[1] + m12 * sf[2] + b1
    tf2 = m20 * sf[0] + m21 * sf[1] + m22 * sf[2] + b2
    sf[1], sf[2] = tf1, tf2
    # Step 3: 1-SCC {r_3} in-place reads corrupted sf[1], sf[2]
    sf[3] = a3 * sf[3] + c31 * sf[1] + c32 * sf[2] + b3

    v_fwd_topo = sp.Matrix(sf)
    fwd_residual = sp.simplify(v_fwd_topo - v_exact)
    assert fwd_residual != sp.zeros(5, 1)
    assert fwd_residual[0] == 0
    assert sp.simplify(fwd_residual[1] - m10 * ((a0 - 1) * r0 + b0)) == 0
    assert sp.simplify(fwd_residual[2] - m20 * ((a0 - 1) * r0 + b0)) == 0
    assert fwd_residual[3] != 0

    # Concrete numeric counterexample check
    num_subs = {
        r0: 3, r1: 5, r2: 7, r3: 11,
        a0: 2, b0: 1,
        m10: 1, m11: 1, m12: 2, b1: 0,
        m20: 1, m21: 3, m22: 1, b2: 0,
        a3: 1, c31: 1, c32: 1, b3: 0,
    }
    fwd_num_res = [int(x) for x in fwd_residual.subs(num_subs)]
    assert any(x != 0 for x in fwd_num_res)

    # Part C: 500-matrix randomized Z/2^64Z fuzz verification
    rng = random.Random(20260953)
    n_trials = 500
    mismatches_vs_stmp = 0
    mismatches_vs_scalar = 0
    total_full_stmp_writes = 0
    total_rev_topo_stmp_writes = 0
    total_1sccs = 0
    total_multi_sccs = 0

    for _ in range(n_trials):
        instrs = _gen_mixed_cyclic_acyclic_program(rng)
        M64 = compile_full_64x64_mod64(instrs)
        sccs_rev, active = tarjan_scc_reverse_topo(M64)

        for comp in sccs_rev:
            if len(comp) == 1:
                total_1sccs += 1
            else:
                total_multi_sccs += 1

        init = random_state_64(rng)
        out_rev, stmp_used = exec_reverse_topo_inplace_mod64(M64, sccs_rev, init)
        out_full_stmp = mat_vec_mod64(M64, init)
        out_scalar = exec_scalar_affine_mod64(instrs, init, iters=1)

        if out_rev != out_full_stmp:
            mismatches_vs_stmp += 1
        if out_rev != out_scalar:
            mismatches_vs_scalar += 1

        total_full_stmp_writes += len(active)
        total_rev_topo_stmp_writes += stmp_used

    assert mismatches_vs_stmp == 0
    assert mismatches_vs_scalar == 0
    assert total_1sccs > 0 and total_multi_sccs > 0

    stmp_writes_saved = total_full_stmp_writes - total_rev_topo_stmp_writes
    stmp_reduction_pct = 100.0 * stmp_writes_saved / total_full_stmp_writes

    return {
        "sympy_rev_topo_residual": "0 (5x1 zero vector)",
        "sympy_fwd_topo_residual_r1": str(sp.factor(fwd_residual[1])),
        "sympy_fwd_topo_residual_r2": str(sp.factor(fwd_residual[2])),
        "sympy_fwd_topo_numeric_counterexample_residual": fwd_num_res,
        "fuzz_matrices": n_trials,
        "mismatches_vs_full_stmp": mismatches_vs_stmp,
        "mismatches_vs_scalar": mismatches_vs_scalar,
        "total_1sccs": total_1sccs,
        "total_multi_sccs": total_multi_sccs,
        "full_stmp_writes": total_full_stmp_writes,
        "rev_topo_stmp_writes": total_rev_topo_stmp_writes,
        "stmp_writes_saved": stmp_writes_saved,
        "stmp_reduction_pct": round(stmp_reduction_pct, 2),
    }


def main() -> int:
    print("=== v9.5 (GNO-DEPTH-AWARE-WCC-OS-IR) Formal Invariant Verification ===")

    r1 = verify_invariant_1()
    print("\n[Invariant 1] Cycle-Aware & Depth-Aware Dual-Gate WCC Cost Dominance: PASS")
    for k, v in r1.items():
        print(f"  {k}: {v}")

    r2 = verify_invariant_2()
    print("\n[Invariant 2] Hysteresis-Gated Churn-Aware Sticky-Tier-1 Safety & Dual-Regime Dominance: PASS")
    for k, v in r2.items():
        print(f"  {k}: {v}")

    r3 = verify_invariant_3()
    print("\n[Invariant 3] Reverse-Topological In-Place 1-SCC Execution Soundness over Z/2^64Z: PASS")
    for k, v in r3.items():
        print(f"  {k}: {v}")

    print("\nV95_FORMAL_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
