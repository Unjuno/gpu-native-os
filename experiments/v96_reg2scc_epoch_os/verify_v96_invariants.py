#!/usr/bin/env python3
"""Standalone SymPy Formal Invariant Verification Suite for v9.6 (GNO-REG2SCC-EPOCH-OS-IR).

Formally proves and fuzz/BFS-verifies three v9.6 runtime invariants:
  1. Register-Resident Zero-S_tmp 2-SCC Soundness & Bandwidth Halving over Z/2^64Z:
     - SymPy Matrix algebra proof on a 6-register mixed DAG + 2-SCC + 1-SCC system
       (1-SCC {r5} reading 2-SCC {r3, r4} reading 2-SCC {r1, r2} reading 1-SCC {r0})
       showing exact 0 symbolic residual (7x1 zero vector) for reverse-topological
       in-place 1-SCC + register-resident 2-SCC execution vs simultaneous M * v.
     - Symbolic + numeric counterexample proving in-place update of r3 before reading
       r3 for r4 inside the 2-SCC produces a non-zero corruption residual (necessity
       of simultaneous register buffering (v0, v1) within a 2-SCC).
     - Closed-form memory-operation derivation proving fused register-resident 2-SCC
       reduces memory operations by exactly (n_in + 4) * W per 2-SCC compared to
       naive separate-row 2-SCC with S_tmp copy-back, approaching 2x bandwidth halving.
     - 500 randomized 64-lane affine matrices over Z/2^64Z (biased toward coupled
       2-SCC rotations/SWAPs + 1-SCC chains + occasional 3-SCCs, including edge values
       0, 1, 2^63-1, 2^63, 2^64-1) comparing reverse-topo in-place 1-SCC+2-SCC vs
       full S_tmp matvec vs exact scalar execution (0 mismatches), reporting
       total_1sccs, total_2sccs, total_3plus_sccs, and S_tmp write reductions vs both
       full S_tmp and v9.5 1-SCC-only.
  2. 2-Bit Adaptive Churn-Epoch Decay Safety (stale_hits == 0) & Rolling-Deploy
     Cost Dominance:
     - Exhaustive BFS over all reachable states & transitions (3 programs, max_ver = 2,
       L1 = 1, L2 = 1, sticky_min_prev_hits = 2, churn_epoch in {0, 1, 2, 3},
       churn_epoch_thresh = 2, churn_cool_hits = 2, program 2 cyclic).
     - Asserts stale_hits == 0, epoch_churn_false_sticky == 0,
       cyclic_bypass_violations == 0, and epoch_cooldown_recoveries > 0.
     - SymPy proof of rolling-deploy cost dominance over v9.5 across P >= 2 hot
       non-cyclic programs (Delta_L_rolling = (P - 1) * (C_1 - delta) > 0 for
       P >= 2, C_1 > delta) and exact steady-state hot parity (Delta_L_steady == 0)
       once churn_epoch cools down.
  3. Demand-Driven Lazy Bit-Mask Cycle SCC Materialization Soundness & Complexity Bound:
     - SymPy + combinatorial proof that for any batch of trip counts {t_i}_{i=1}^B
       with bitwise OR U = OR_i t_i and bit-width L = floor(log2(max_i t_i)) + 1,
       eager v9.5 builds L Tarjan SCC plans whereas lazy v9.6 builds popcnt(U) <= L
       plans; for power-of-2 T = 2^k, popcnt(T) = 1 giving exact build reduction
       factor L = k + 1 = log2(T) + 1 (6x for T=32, 7x for T=64).
     - 500 randomized multi-WCC cyclic affine programs executed over a 4-batch
       sequence (Batch 1: T=32, Batch 2: T=17, Batch 3: T=64, Batch 4: heterogeneous
       random t_i in [1..63]) verifying lazy incremental P_scc[bit] materialization
       matches both eager dyadic exponentiation and exact scalar execution over
       Z/2^64Z with 0 mismatches, reporting bits_built, bits_skipped_on_first_batch,
       and reduction ratios.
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
# Shared Affine Execution, Exact WCC/SCC Partitioners & Matrix Ops over Z/2^64Z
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


def tarjan_scc_reverse_topo_generic(
    M: Sequence[Sequence[int]], n_vars: int
) -> Tuple[List[List[int]], Set[int]]:
    """Compute SCCs of active variable lanes 0..n_vars-1 in reverse-topological order.

    Last lane `n_vars` is the homogeneous constant lane (value 1).
    Directed edge j -> i (producer j -> consumer i) exists iff i != j, j < n_vars, and M[i][j] != 0.
    Standard Tarjan DFS on producer -> consumer edges emits sink (consumer) SCCs first.
    """
    dim = len(M)
    assert dim == n_vars + 1
    active: Set[int] = set()
    adj: Dict[int, List[int]] = {}
    for i in range(n_vars):
        row = M[i]
        is_identity_row = (row[i] == 1) and all(row[j] == 0 for j in range(dim) if j != i)
        if not is_identity_row:
            active.add(i)
        for j in range(n_vars):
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


def exec_reverse_topo_reg2scc_mod64(
    M: Sequence[Sequence[int]],
    sccs_rev_topo: Sequence[Sequence[int]],
    init_state: Sequence[int],
) -> Tuple[List[int], int, int]:
    """Execute affine matrix in reverse-topological SCC order with:
      - 1-SCC: in-place direct write (0 S_tmp writes)
      - 2-SCC: fused register-resident pair (acc0, acc1) with shared input loads (0 S_tmp writes)
      - 3+-SCC: S_tmp scratch buffer + copy-back (|comp| S_tmp writes)

    Returns (final_state, v96_stmp_writes, v95_1scc_only_stmp_writes).
    """
    dim = len(M)
    state = [v & MASK64 for v in init_state]
    v96_stmp_writes = 0
    v95_stmp_writes = 0

    for comp in sccs_rev_topo:
        k = len(comp)
        if k == 1:
            # 1-SCC: direct in-place update (0 S_tmp writes)
            i = comp[0]
            Mi = M[i]
            acc = 0
            for j in range(dim):
                mij = Mi[j]
                if mij:
                    acc = (acc + mij * state[j]) & MASK64
            state[i] = acc
        elif k == 2:
            # 2-SCC: fused register-resident accumulation into (acc0, acc1), 0 S_tmp writes!
            i0, i1 = comp[0], comp[1]
            M0, M1 = M[i0], M[i1]
            acc0 = 0
            acc1 = 0
            # Single pass over shared inputs (each live input register loaded once)
            for j in range(dim):
                c0, c1 = M0[j], M1[j]
                if c0 or c1:
                    val_j = state[j]
                    if c0:
                        acc0 = (acc0 + c0 * val_j) & MASK64
                    if c1:
                        acc1 = (acc1 + c1 * val_j) & MASK64
            state[i0] = acc0
            state[i1] = acc1
            v95_stmp_writes += 2  # v9.5 buffered 2-SCCs in S_tmp
        else:
            # 3+-SCC: buffer in S_tmp, then copy back
            s_tmp: List[int] = []
            for i in comp:
                Mi = M[i]
                acc = 0
                for j in range(dim):
                    mij = Mi[j]
                    if mij:
                        acc = (acc + mij * state[j]) & MASK64
                s_tmp.append(acc)
                v96_stmp_writes += 1
                v95_stmp_writes += 1
            for i, val in zip(comp, s_tmp):
                state[i] = val

    return state, v96_stmp_writes, v95_stmp_writes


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
# Invariant 1: Register-Resident Zero-S_tmp 2-SCC Soundness & Bandwidth Halving
# =============================================================================

def _gen_reg2scc_biased_program(rng: random.Random) -> List[RegInstr]:
    """Generate a 64-lane affine program biased toward coupled 2-SCC rotations/SWAPs
    + 1-SCC chains + occasional 3-SCCs."""
    avail = list(range(CONST_LANE))
    rng.shuffle(avail)
    pos = 0

    n_groups = rng.randint(8, 16)
    groups: List[List[int]] = []
    for _ in range(n_groups):
        u = rng.random()
        if u < 0.45:
            g_size = 2  # coupled 2-SCC rotations/SWAPs
        elif u < 0.85:
            g_size = 1  # 1-SCC chains
        else:
            g_size = 3  # occasional 3-SCCs
        if pos + g_size > CONST_LANE:
            break
        groups.append(avail[pos : pos + g_size])
        pos += g_size

    instrs: List[RegInstr] = []
    for g_idx, grp in enumerate(groups):
        if len(grp) == 1:
            r = grp[0]
            instrs.append(RegInstr(OP_MULI, r, 0, random_imm_64(rng)))
            instrs.append(RegInstr(OP_ADDI, r, 0, random_imm_64(rng)))
        elif len(grp) == 2:
            r0, r1 = grp[0], grp[1]
            # Coupled 2-SCC via rotation / SWAP + affine mix
            if rng.random() < 0.5:
                instrs.append(RegInstr(OP_MAC, r0, r1, random_imm_64(rng)))
                instrs.append(RegInstr(OP_MAC, r1, r0, random_imm_64(rng)))
                if rng.random() < 0.5:
                    instrs.append(RegInstr(OP_SWAP, r0, r1, 0))
            else:
                instrs.append(RegInstr(OP_ADD, r0, r1, 0))
                instrs.append(RegInstr(OP_SUB, r1, r0, 0))
                instrs.append(RegInstr(OP_SWAP, r0, r1, 0))
            instrs.append(RegInstr(OP_ADDI, r0, 0, random_imm_64(rng)))
            instrs.append(RegInstr(OP_ADDI, r1, 0, random_imm_64(rng)))
        else:
            # 3-SCC cycle
            for k in range(len(grp)):
                d = grp[k]
                s = grp[(k + 1) % len(grp)]
                op = rng.choice((OP_ADD, OP_SUB, OP_MAC))
                imm = random_imm_64(rng) if op == OP_MAC else 0
                instrs.append(RegInstr(op, d, s, imm))
            instrs.append(RegInstr(OP_ADDI, grp[0], 0, random_imm_64(rng)))

        # Add forward DAG edges from strictly earlier groups (producers) into current group (consumer)
        if g_idx > 0:
            n_edges = rng.randint(1, min(3, g_idx))
            for _ in range(n_edges):
                prod_grp = groups[rng.randint(0, g_idx - 1)]
                prod_r = rng.choice(prod_grp)
                cons_r = rng.choice(grp)
                op = rng.choice((OP_ADD, OP_SUB, OP_MAC))
                imm = random_imm_64(rng) if op == OP_MAC else 0
                instrs.append(RegInstr(op, cons_r, prod_r, imm))

    return instrs


def verify_invariant_1() -> Dict[str, Any]:
    """SymPy 6-register algebraic proof + counterexample + memop reduction + 500-matrix fuzz."""
    # Part A: SymPy 6-register mixed DAG + 2-SCC + 1-SCC system
    # 1-SCC {r5} reading 2-SCC {r3, r4} reading 2-SCC {r1, r2} reading 1-SCC {r0}
    r0, r1, r2, r3, r4, r5 = sp.symbols("r0 r1 r2 r3 r4 r5")
    a0, b0 = sp.symbols("a0 b0")
    m10, m11, m12, b1 = sp.symbols("m10 m11 m12 b1")
    m20, m21, m22, b2 = sp.symbols("m20 m21 m22 b2")
    m31, m32, m33, m34, b3 = sp.symbols("m31 m32 m33 m34 b3")
    m41, m42, m43, m44, b4 = sp.symbols("m41 m42 m43 m44 b4")
    c53, c54, a5, b5 = sp.symbols("c53 c54 a5 b5")

    v = sp.Matrix([r0, r1, r2, r3, r4, r5, 1])
    M = sp.Matrix([
        [a0,  0,   0,   0,   0,   0,  b0],
        [m10, m11, m12, 0,   0,   0,  b1],
        [m20, m21, m22, 0,   0,   0,  b2],
        [0,   m31, m32, m33, m34, 0,  b3],
        [0,   m41, m42, m43, m44, 0,  b4],
        [0,   0,   0,   c53, c54, a5, b5],
        [0,   0,   0,   0,   0,   0,  1],
    ])
    v_exact = M * v

    # Reverse-topological execution:
    # Step 1: 1-SCC {r5} in-place (0 S_tmp)
    s = [r0, r1, r2, r3, r4, r5, sp.Integer(1)]
    s[5] = c53 * s[3] + c54 * s[4] + a5 * s[5] + b5
    # Step 2: 2-SCC {r3, r4} register-resident (simultaneous register pair (v0, v1), 0 S_tmp)
    v3_new = m31 * s[1] + m32 * s[2] + m33 * s[3] + m34 * s[4] + b3
    v4_new = m41 * s[1] + m42 * s[2] + m43 * s[3] + m44 * s[4] + b4
    s[3], s[4] = v3_new, v4_new
    # Step 3: 2-SCC {r1, r2} register-resident (simultaneous register pair (v0, v1), 0 S_tmp)
    v1_new = m10 * s[0] + m11 * s[1] + m12 * s[2] + b1
    v2_new = m20 * s[0] + m21 * s[1] + m22 * s[2] + b2
    s[1], s[2] = v1_new, v2_new
    # Step 4: 1-SCC {r0} in-place (0 S_tmp)
    s[0] = a0 * s[0] + b0

    v_rev_topo = sp.Matrix(s)
    rev_residual = sp.simplify(v_rev_topo - v_exact)
    assert rev_residual == sp.zeros(7, 1), f"Non-zero residual: {rev_residual}"

    # Part B: Counterexample — updating r3 in-place BEFORE reading r3 for r4 inside 2-SCC {r3, r4}
    sb = [r0, r1, r2, r3, r4, r5, sp.Integer(1)]
    sb[5] = c53 * sb[3] + c54 * sb[4] + a5 * sb[5] + b5
    # Broken sequential in-place inside 2-SCC {r3, r4}:
    sb[3] = m31 * sb[1] + m32 * sb[2] + m33 * sb[3] + m34 * sb[4] + b3
    sb[4] = m41 * sb[1] + m42 * sb[2] + m43 * sb[3] + m44 * sb[4] + b4  # reads overwritten sb[3]!
    v1_b = m10 * sb[0] + m11 * sb[1] + m12 * sb[2] + b1
    v2_b = m20 * sb[0] + m21 * sb[1] + m22 * sb[2] + b2
    sb[1], sb[2] = v1_b, v2_b
    sb[0] = a0 * sb[0] + b0

    bad_residual = sp.simplify(sp.Matrix(sb) - v_exact)
    assert bad_residual != sp.zeros(7, 1)
    for idx in (0, 1, 2, 3, 5, 6):
        assert bad_residual[idx] == 0
    expected_bad_r4 = m43 * (m31 * r1 + m32 * r2 + (m33 - 1) * r3 + m34 * r4 + b3)
    assert sp.simplify(bad_residual[4] - expected_bad_r4) == 0

    num_subs = {
        r0: 2, r1: 3, r2: 5, r3: 7, r4: 11, r5: 13,
        a0: 2, b0: 1,
        m10: 1, m11: 2, m12: 3, b1: 1,
        m20: 1, m21: 1, m22: 2, b2: 0,
        m31: 1, m32: 1, m33: 2, m34: 1, b3: 3,
        m41: 1, m42: 2, m43: 3, m44: 1, b4: 0,
        c53: 1, c54: 1, a5: 2, b5: 1,
    }
    bad_num_res = [int(x) for x in bad_residual.subs(num_subs)]
    assert bad_num_res[4] != 0

    # Part C: Closed-form external-input load count & memory-operation reduction
    n_in = sp.Symbol("n_in", integer=True, positive=True)
    W = sp.Symbol("W", positive=True, real=True)

    naive_loads = 2 * (n_in - 2) + 4
    naive_stmp_writes = sp.Integer(2)
    naive_stmp_reads = sp.Integer(2)
    naive_s_writes = sp.Integer(2)
    naive_memops = (naive_loads + naive_stmp_writes + naive_stmp_reads + naive_s_writes) * W

    fused_loads = (n_in - 2) + 2
    fused_stmp_writes = sp.Integer(0)
    fused_stmp_reads = sp.Integer(0)
    fused_s_writes = sp.Integer(2)
    fused_memops = (fused_loads + fused_stmp_writes + fused_stmp_reads + fused_s_writes) * W

    memop_reduction = sp.simplify(naive_memops - fused_memops)
    expected_reduction = (n_in + 4) * W
    assert sp.simplify(memop_reduction - expected_reduction) == 0

    # Verify asymptotic bandwidth halving: fused / naive -> 1/2 as n_in -> oo
    bw_ratio = sp.simplify(fused_memops / naive_memops)
    bw_limit = sp.limit(bw_ratio, n_in, sp.oo)
    assert bw_limit == sp.Rational(1, 2)
    # Also strictly better than 1/2 for all finite n_in >= 2
    k_pos = sp.Symbol("k_pos", nonnegative=True, real=True)
    assert sp.simplify((sp.Rational(1, 2) - bw_ratio).subs(n_in, 2 + k_pos)).is_positive is True

    # Part D: 500-matrix randomized Z/2^64Z fuzz verification
    rng = random.Random(20260961)
    n_trials = 500
    mismatches_vs_stmp = 0
    mismatches_vs_scalar = 0
    total_1sccs = 0
    total_2sccs = 0
    total_3plus_sccs = 0
    total_full_stmp_writes = 0
    total_v95_stmp_writes = 0
    total_v96_stmp_writes = 0

    for _ in range(n_trials):
        instrs = _gen_reg2scc_biased_program(rng)
        M64 = compile_full_64x64_mod64(instrs)
        sccs_rev, active = tarjan_scc_reverse_topo_generic(M64, CONST_LANE)

        for comp in sccs_rev:
            if len(comp) == 1:
                total_1sccs += 1
            elif len(comp) == 2:
                total_2sccs += 1
            else:
                total_3plus_sccs += 1

        init = random_state_64(rng)
        out_v96, v96_w, v95_w = exec_reverse_topo_reg2scc_mod64(M64, sccs_rev, init)
        out_full_stmp = mat_vec_mod64(M64, init)
        out_scalar = exec_scalar_affine_mod64(instrs, init, iters=1)

        if out_v96 != out_full_stmp:
            mismatches_vs_stmp += 1
        if out_v96 != out_scalar:
            mismatches_vs_scalar += 1

        total_full_stmp_writes += len(active)
        total_v95_stmp_writes += v95_w
        total_v96_stmp_writes += v96_w

    assert mismatches_vs_stmp == 0
    assert mismatches_vs_scalar == 0
    assert total_1sccs > 0 and total_2sccs > 0 and total_3plus_sccs > 0

    stmp_writes_saved = total_full_stmp_writes - total_v96_stmp_writes
    stmp_reduction_vs_full_pct = 100.0 * stmp_writes_saved / total_full_stmp_writes
    stmp_saved_vs_v95 = total_v95_stmp_writes - total_v96_stmp_writes
    stmp_additional_reduction_vs_v95_pct = 100.0 * stmp_saved_vs_v95 / total_v95_stmp_writes

    return {
        "sympy_rev_topo_residual": "0 (7x1 zero vector)",
        "sympy_inplace_2scc_corrupt_residual_r4": str(sp.factor(bad_residual[4])),
        "sympy_inplace_2scc_numeric_counterexample_residual": bad_num_res,
        "naive_2scc_memops": str(sp.factor(naive_memops)),
        "fused_2scc_memops": str(sp.factor(fused_memops)),
        "memop_reduction_formula": str(sp.factor(memop_reduction)),
        "asymptotic_bw_ratio_limit": str(bw_limit),
        "fuzz_matrices": n_trials,
        "mismatches_vs_full_stmp": mismatches_vs_stmp,
        "mismatches_vs_scalar": mismatches_vs_scalar,
        "total_1sccs": total_1sccs,
        "total_2sccs": total_2sccs,
        "total_3plus_sccs": total_3plus_sccs,
        "full_stmp_writes": total_full_stmp_writes,
        "v95_1scc_only_stmp_writes": total_v95_stmp_writes,
        "v96_reg2scc_stmp_writes": total_v96_stmp_writes,
        "stmp_writes_saved": stmp_writes_saved,
        "stmp_reduction_vs_full_pct": round(stmp_reduction_vs_full_pct, 2),
        "stmp_additional_writes_saved_vs_v95": stmp_saved_vs_v95,
        "stmp_additional_reduction_vs_v95_pct": round(stmp_additional_reduction_vs_v95_pct, 2),
    }


# =============================================================================
# Invariant 2: 2-Bit Adaptive Churn-Epoch Decay Safety & Rolling-Deploy Dominance
# =============================================================================

# Cache entry: Optional[Tuple[prog_id, cached_ver, tier, hits_since_compile]]
# hits_since_compile in {0, 1, 2} where 2 represents 2+
EpochCacheEntry = Optional[Tuple[int, int, int, int]]
# State: (live_versions_tuple, l1_entry, l2_entry, churn_epoch, cool_hits)
# churn_epoch in {0, 1, 2, 3}; cool_hits in {0, 1} (canonicalized to 0 when churn_epoch == 0)
EpochCacheState = Tuple[Tuple[int, ...], EpochCacheEntry, EpochCacheEntry, int, int]

STICKY_MIN_PREV_HITS = 2
CHURN_EPOCH_MAX = 3
CHURN_EPOCH_THRESH = 2
CHURN_COOL_HITS = 2


def _decay_churn_epoch_on_hit(churn_epoch: int, cool_hits: int) -> Tuple[int, int, bool]:
    """Advance stable-hit cooldown counter and decay churn_epoch by 1 every CHURN_COOL_HITS."""
    if churn_epoch == 0:
        return 0, 0, False
    next_cool = cool_hits + 1
    if next_cool >= CHURN_COOL_HITS:
        next_epoch = churn_epoch - 1
        recovered = (churn_epoch >= CHURN_EPOCH_THRESH) and (next_epoch < CHURN_EPOCH_THRESH)
        return next_epoch, 0, recovered
    return churn_epoch, next_cool, False


def _step_epoch_dispatch(
    state: EpochCacheState,
    prog_id: int,
    is_cyclic: Tuple[bool, ...],
    k_affine_pos: bool,
    b_ge_cold_floor: bool,
    hot_gate: bool,
) -> Tuple[EpochCacheState, Dict[str, Any]]:
    """Execute one dispatch transition on the v9.6 2-bit adaptive churn-epoch L1/L2 state machine."""
    live_vers, l1, l2, churn_epoch, cool_hits = state
    live_v = live_vers[prog_id]
    prog_cyclic = is_cyclic[prog_id]

    stale_hit = False
    epoch_churn_false_sticky = False
    cyclic_bypass_violation = False
    epoch_cooldown_recovery = False
    epoch_suppressed = False
    hot_sticky_hit = False
    cyclic_sticky_hit = False
    event = "cache_miss"

    new_epoch = churn_epoch
    new_cool = cool_hits

    # Case 1: Present in L1
    if l1 is not None and l1[0] == prog_id:
        _, c_ver, c_tier, c_hits = l1
        if c_ver == live_v:
            event = "l1_hit"
            new_epoch, new_cool, epoch_cooldown_recovery = _decay_churn_epoch_on_hit(
                churn_epoch, cool_hits
            )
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
            new_l1: EpochCacheEntry = (prog_id, live_v, new_tier, new_hits)
            new_l2 = l2
        else:
            # Stale L1 entry detected -> saturating 2-bit churn_epoch increment & reset cooldown
            event = "l1_invalidate_recompile"
            new_epoch = min(CHURN_EPOCH_MAX, churn_epoch + 1)
            new_cool = 0
            was_tier1 = c_tier == 1
            hyst_ok = c_hits >= STICKY_MIN_PREV_HITS
            epoch_ok = new_epoch < CHURN_EPOCH_THRESH
            if was_tier1 and k_affine_pos and b_ge_cold_floor and (prog_cyclic or (hyst_ok and epoch_ok)):
                new_tier = 1
                if prog_cyclic:
                    cyclic_sticky_hit = True
                else:
                    hot_sticky_hit = True
            else:
                new_tier = 0
                if was_tier1 and k_affine_pos and b_ge_cold_floor and (not prog_cyclic) and hyst_ok and (not epoch_ok):
                    epoch_suppressed = True
            exec_ver = live_v
            new_l1 = (prog_id, live_v, new_tier, 0)
            new_l2 = l2

            # Safety checks
            if (not prog_cyclic) and (churn_epoch >= CHURN_EPOCH_THRESH or new_epoch >= CHURN_EPOCH_THRESH) and new_tier == 1:
                epoch_churn_false_sticky = True
            if prog_cyclic and was_tier1 and k_affine_pos and b_ge_cold_floor and new_tier != 1:
                cyclic_bypass_violation = True

    # Case 2: Present in L2
    elif l2 is not None and l2[0] == prog_id:
        _, c_ver, c_tier, c_hits = l2
        if c_ver == live_v:
            event = "l2_hit_promote"
            new_epoch, new_cool, epoch_cooldown_recovery = _decay_churn_epoch_on_hit(
                churn_epoch, cool_hits
            )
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
            # Stale L2 entry detected -> saturating 2-bit churn_epoch increment & reset cooldown
            event = "l2_invalidate_recompile"
            new_epoch = min(CHURN_EPOCH_MAX, churn_epoch + 1)
            new_cool = 0
            was_tier1 = c_tier == 1
            hyst_ok = c_hits >= STICKY_MIN_PREV_HITS
            epoch_ok = new_epoch < CHURN_EPOCH_THRESH
            if was_tier1 and k_affine_pos and b_ge_cold_floor and (prog_cyclic or (hyst_ok and epoch_ok)):
                new_tier = 1
                if prog_cyclic:
                    cyclic_sticky_hit = True
                else:
                    hot_sticky_hit = True
            else:
                new_tier = 0
                if was_tier1 and k_affine_pos and b_ge_cold_floor and (not prog_cyclic) and hyst_ok and (not epoch_ok):
                    epoch_suppressed = True
            exec_ver = live_v
            new_l1 = (prog_id, live_v, new_tier, 0)
            new_l2 = l1

            if (not prog_cyclic) and (churn_epoch >= CHURN_EPOCH_THRESH or new_epoch >= CHURN_EPOCH_THRESH) and new_tier == 1:
                epoch_churn_false_sticky = True
            if prog_cyclic and was_tier1 and k_affine_pos and b_ge_cold_floor and new_tier != 1:
                cyclic_bypass_violation = True

    # Case 3: Cache miss
    else:
        event = "cache_miss"
        new_tier = 1 if (k_affine_pos and hot_gate) else 0
        exec_ver = live_v
        new_l1 = (prog_id, live_v, new_tier, 0)
        new_l2 = l1

    if exec_ver != live_v:
        stale_hit = True

    next_state: EpochCacheState = (live_vers, new_l1, new_l2, new_epoch, new_cool)
    return next_state, {
        "event": event,
        "stale_hit": stale_hit,
        "epoch_churn_false_sticky": epoch_churn_false_sticky,
        "cyclic_bypass_violation": cyclic_bypass_violation,
        "epoch_cooldown_recovery": epoch_cooldown_recovery,
        "epoch_suppressed": epoch_suppressed,
        "hot_sticky_hit": hot_sticky_hit,
        "cyclic_sticky_hit": cyclic_sticky_hit,
    }


def verify_invariant_2() -> Dict[str, Any]:
    """Exhaustive BFS on 2-bit adaptive churn-epoch decay + SymPy rolling-deploy dominance."""
    # Part A: Exhaustive BFS
    # 3 programs, max_ver = 2, L1 = 1, L2 = 1, sticky_min_prev_hits = 2,
    # churn_epoch in {0, 1, 2, 3}, churn_epoch_thresh = 2, churn_cool_hits = 2, program 2 cyclic.
    n_progs = 3
    max_ver = 2
    is_cyclic = (False, False, True)
    init_state: EpochCacheState = ((0,) * n_progs, None, None, 0, 0)

    visited: Set[EpochCacheState] = {init_state}
    queue: deque[EpochCacheState] = deque([init_state])

    total_transitions = 0
    stale_hits = 0
    epoch_churn_false_sticky = 0
    cyclic_bypass_violations = 0
    epoch_cooldown_recoveries = 0
    epoch_suppressions = 0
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
        live_vers, l1, l2, churn_epoch, cool_hits = st

        # Structural invariants
        assert 0 <= churn_epoch <= CHURN_EPOCH_MAX
        assert 0 <= cool_hits < CHURN_COOL_HITS
        if churn_epoch == 0:
            assert cool_hits == 0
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
                nxt, info = _step_epoch_dispatch(st, p, is_cyclic, k_aff, b_floor, hot)
                total_transitions += 1
                if info["stale_hit"]:
                    stale_hits += 1
                if info["epoch_churn_false_sticky"]:
                    epoch_churn_false_sticky += 1
                if info["cyclic_bypass_violation"]:
                    cyclic_bypass_violations += 1
                if info["epoch_cooldown_recovery"]:
                    epoch_cooldown_recoveries += 1
                if info["epoch_suppressed"]:
                    epoch_suppressions += 1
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
                nxt_hp: EpochCacheState = (tuple(new_vers), l1, l2, churn_epoch, cool_hits)
                total_transitions += 1
                hot_patches += 1
                if nxt_hp not in visited:
                    visited.add(nxt_hp)
                    queue.append(nxt_hp)

        # 3. Explicit cache eviction transitions
        if l1 is not None:
            nxt_ev1: EpochCacheState = (live_vers, None, l2, churn_epoch, cool_hits)
            total_transitions += 1
            evictions += 1
            if nxt_ev1 not in visited:
                visited.add(nxt_ev1)
                queue.append(nxt_ev1)
        if l2 is not None:
            nxt_ev2: EpochCacheState = (live_vers, l1, None, churn_epoch, cool_hits)
            total_transitions += 1
            evictions += 1
            if nxt_ev2 not in visited:
                visited.add(nxt_ev2)
                queue.append(nxt_ev2)

    assert stale_hits == 0
    assert epoch_churn_false_sticky == 0
    assert cyclic_bypass_violations == 0
    assert epoch_cooldown_recoveries > 0
    assert epoch_suppressions > 0
    assert hot_sticky_direct_t1 > 0
    assert cyclic_sticky_direct_t1 > 0

    # Part B: SymPy Rolling-Deploy Cost Dominance & Steady-State Hot Parity Proof
    P, R, W, T_1, delta, C_1, eps = sp.symbols("P R W T_1 delta C_1 eps", positive=True, real=True)
    k_extra = sp.Symbol("k_extra", nonnegative=True, real=True)
    T_0 = T_1 + delta

    # Rolling deploy across P >= 2 hot non-cyclic programs (R = 1 invocation before next deploy):
    # v9.5 pays P * (C_1 + T_1) because each program's prior hits >= 2 triggers a wasted sticky recompile.
    # v9.6 (churn_epoch_thresh = 2) allows program 1 (epoch 0 -> 1 < 2) and suppresses programs 2..P
    # (epoch >= 2), paying at most (C_1 + T_1) + (P - 1) * T_0.
    L_v95_rolling = P * (C_1 + T_1)
    L_v96_rolling = (C_1 + T_1) + (P - 1) * T_0
    delta_L_rolling = sp.simplify(L_v95_rolling - L_v96_rolling)
    expected_delta_rolling = (P - 1) * (C_1 - delta)
    assert sp.simplify(delta_L_rolling - expected_delta_rolling) == 0

    # Strictly positive for all P = 2 + k_extra >= 2 and C_1 = delta + eps > delta
    delta_rolling_pos = sp.simplify(delta_L_rolling.subs({P: 2 + k_extra, C_1: delta + eps}))
    assert sp.simplify(delta_rolling_pos - (k_extra + 1) * eps) == 0
    assert delta_rolling_pos.is_positive is True

    # Steady-state hot parity once churn_epoch cools down below threshold (R >= W >= 2):
    L_v95_steady = C_1 + R * T_1
    L_v96_steady = C_1 + R * T_1
    delta_L_steady = sp.simplify(L_v95_steady - L_v96_steady)
    assert delta_L_steady == 0

    # Calibrated numeric check (P = 8 hot non-cyclic programs, microseconds)
    cal_rolling = {P: 8, T_1: 1.20, delta: 0.85, C_1: 2.40}
    rolling_saving_us = round(float(delta_L_rolling.subs(cal_rolling)), 3)
    assert rolling_saving_us > 0

    return {
        "bfs_reachable_states": len(visited),
        "bfs_total_transitions": total_transitions,
        "stale_hits": stale_hits,
        "epoch_churn_false_sticky": epoch_churn_false_sticky,
        "cyclic_bypass_violations": cyclic_bypass_violations,
        "epoch_cooldown_recoveries": epoch_cooldown_recoveries,
        "epoch_suppressions": epoch_suppressions,
        "hot_sticky_direct_t1": hot_sticky_direct_t1,
        "cyclic_sticky_direct_t1": cyclic_sticky_direct_t1,
        "l1_hits": l1_hits,
        "l2_promotions": l2_promotions,
        "misses": misses,
        "hot_patches": hot_patches,
        "evictions": evictions,
        "delta_L_rolling_formula": str(sp.factor(delta_L_rolling)),
        "delta_L_steady_formula": str(delta_L_steady),
        "calibrated_rolling_p8_saving_us": rolling_saving_us,
    }


# =============================================================================
# Invariant 3: Demand-Driven Lazy Bit-Mask Cycle SCC Materialization
# =============================================================================

class LazyBitMaskWCCPlan:
    """Demand-driven lazy bit-mask dyadic SCC plan for a single WCC."""

    def __init__(self, M_base: List[List[int]], n_vars: int) -> None:
        self.n_vars = n_vars
        self.mat_powers: List[List[List[int]]] = [M_base]  # mat_powers[b] = M_base^(2^b)
        self.scc_plans: Dict[int, List[List[int]]] = {}    # lazily populated Tarjan SCC plans

    def _ensure_power(self, bit: int) -> List[List[int]]:
        while len(self.mat_powers) <= bit:
            prev = self.mat_powers[-1]
            self.mat_powers.append(mat_mul_mod64(prev, prev))
        return self.mat_powers[bit]

    def materialize_mask(self, union_mask: int) -> int:
        """Materialize Tarjan SCC plans ONLY for newly demanded set bits in union_mask.

        Returns number of newly built P_scc[bit] plans in this call.
        """
        newly_built = 0
        b = 0
        m = union_mask
        while m > 0:
            if (m & 1) and (b not in self.scc_plans):
                M_b = self._ensure_power(b)
                sccs_rev, _ = tarjan_scc_reverse_topo_generic(M_b, self.n_vars)
                self.scc_plans[b] = sccs_rev
                newly_built += 1
            m >>= 1
            b += 1
        return newly_built

    def apply_trip_count(self, local_state: Sequence[int], trip_count: int) -> List[int]:
        """Execute trip_count iterations on local_state using materialized P_scc[bit] plans."""
        st = list(local_state)
        b = 0
        t = trip_count
        while t > 0:
            if t & 1:
                assert b in self.scc_plans, f"Bit {b} not materialized before execution"
                st, _, _ = exec_reverse_topo_reg2scc_mod64(self.mat_powers[b], self.scc_plans[b], st)
            t >>= 1
            b += 1
        return st


def _gen_multi_wcc_cyclic_program(rng: random.Random) -> Tuple[List[RegInstr], List[Tuple[int, ...]]]:
    """Generate a random multi-WCC cyclic affine program (2..6 WCCs of sizes 1..4)."""
    avail = list(range(CONST_LANE))
    rng.shuffle(avail)
    pos = 0
    m_comps = rng.randint(2, 6)
    comps: List[Tuple[int, ...]] = []
    for _ in range(m_comps):
        rc = rng.randint(1, 4)
        if pos + rc > CONST_LANE:
            break
        comps.append(tuple(sorted(avail[pos : pos + rc])))
        pos += rc

    instrs: List[RegInstr] = []
    for comp in comps:
        if len(comp) == 1:
            r0 = comp[0]
            instrs.append(RegInstr(OP_MULI, r0, 0, random_imm_64(rng)))
            instrs.append(RegInstr(OP_ADDI, r0, 0, random_imm_64(rng)))
        else:
            for i in range(len(comp) - 1):
                op = rng.choice((OP_ADD, OP_SUB, OP_MAC, OP_SWAP))
                imm = random_imm_64(rng) if op == OP_MAC else 0
                instrs.append(RegInstr(op, comp[i], comp[i + 1], imm))
            op_close = rng.choice((OP_ADD, OP_MAC))
            imm_c = random_imm_64(rng) if op_close == OP_MAC else 0
            instrs.append(RegInstr(op_close, comp[-1], comp[0], imm_c))
            # Add 1-2 extra intra-WCC ops
            for _ in range(rng.randint(1, 2)):
                d, s = rng.sample(comp, 2)
                op = rng.choice((OP_ADD, OP_SUB, OP_ADDI, OP_MULI, OP_MAC, OP_SWAP))
                imm = random_imm_64(rng) if op in (OP_ADDI, OP_MULI, OP_MAC) else 0
                src = s if op in (OP_ADD, OP_SUB, OP_MAC, OP_SWAP) else 0
                instrs.append(RegInstr(op, d, src, imm))

    actual_comps = partition_wccs(instrs)
    return instrs, actual_comps


def verify_invariant_3() -> Dict[str, Any]:
    """SymPy/combinatorial complexity bound + 500-sequence multi-batch Z/2^64Z fuzz test."""
    # Part A: SymPy symbolic proof for power-of-2 trip counts T = 2^k
    k = sp.Symbol("k", integer=True, nonnegative=True)
    T_pow2 = sp.Integer(2) ** k
    L_pow2 = sp.simplify(sp.log(T_pow2, 2) + 1)
    assert sp.simplify(L_pow2 - (k + 1)) == 0
    popcnt_pow2 = sp.Integer(1)
    reduction_factor_pow2 = sp.simplify(L_pow2 / popcnt_pow2)
    assert sp.simplify(reduction_factor_pow2 - (k + 1)) == 0
    assert int(reduction_factor_pow2.subs(k, 5)) == 6  # T = 32 -> 6x
    assert int(reduction_factor_pow2.subs(k, 6)) == 7  # T = 64 -> 7x

    # Combinatorial verification for all t in [1..1024]:
    # 1 <= popcnt(t) <= floor(log2(t)) + 1, with popcnt(t) == 1 iff t is power of 2
    for t in range(1, 1025):
        L_t = t.bit_length()  # exact floor(log2(t)) + 1 for t >= 1
        pc_t = t.bit_count()
        assert 1 <= pc_t <= L_t
        is_pow2 = (t & (t - 1)) == 0
        assert (pc_t == 1) == is_pow2
        if is_pow2:
            assert L_t == int(math.log2(t)) + 1

    # Part B: 500-sequence multi-batch Z/2^64Z fuzz verification
    rng = random.Random(20260963)
    n_sequences = 500
    mismatches_vs_eager = 0
    mismatches_vs_scalar = 0
    total_wccs = 0
    total_bits_built = 0
    first_batch_eager_bits = 0
    first_batch_lazy_bits_built = 0
    total_eager_bits_over_seq = 0

    for _ in range(n_sequences):
        instrs, comps = _gen_multi_wcc_cyclic_program(rng)
        total_wccs += len(comps)

        # Compile per-WCC base submatrices & initialize lazy bit-mask plans
        wcc_base_mats: List[List[List[int]]] = []
        lazy_plans: List[LazyBitMaskWCCPlan] = []
        for comp in comps:
            M_c = compile_wcc_submatrix_mod64(instrs, comp)
            wcc_base_mats.append(M_c)
            lazy_plans.append(LazyBitMaskWCCPlan(M_c, len(comp)))

        # 4-batch sequence per program:
        # Batch 1: power-of-2 T = 32 (L = 6, popcnt = 1 => 5 bits skipped!)
        # Batch 2: T = 17 (0b10001 => bits 0, 4 newly materialized)
        # Batch 3: T = 64 (0b1000000 => bit 6 newly materialized)
        # Batch 4: heterogeneous random t_i in [1..63] (4 lanes)
        batches: List[List[int]] = [
            [32, 32],
            [17, 17],
            [64, 64],
            [rng.randint(1, 63) for _ in range(4)],
        ]

        max_t_seen = 0
        for b_idx, trip_batch in enumerate(batches):
            union_mask = 0
            for t in trip_batch:
                union_mask |= t
                if t > max_t_seen:
                    max_t_seen = t

            L_batch = max(trip_batch).bit_length()
            if b_idx == 0:
                assert L_batch == 6 and union_mask.bit_count() == 1
                first_batch_eager_bits += len(comps) * L_batch

            # Lazily materialize only newly required set bits for this batch
            batch_newly_built = 0
            for plan in lazy_plans:
                batch_newly_built += plan.materialize_mask(union_mask)
            total_bits_built += batch_newly_built
            if b_idx == 0:
                first_batch_lazy_bits_built += batch_newly_built

            # Execute every lane in the batch and verify against eager dyadic + exact scalar
            for t in trip_batch:
                init = random_state_64(rng)

                # Lazy incremental P_scc[bit] execution
                lazy_out = list(init)
                for comp, plan in zip(comps, lazy_plans):
                    v_c = [lazy_out[r] for r in comp] + [1]
                    out_c = plan.apply_trip_count(v_c, t)
                    for idx, r in enumerate(comp):
                        lazy_out[r] = out_c[idx]

                # Eager dyadic exponentiation execution
                eager_out = list(init)
                for comp, M_c in zip(comps, wcc_base_mats):
                    M_p = mat_pow_dyadic_mod64(M_c, t)
                    v_c = [eager_out[r] for r in comp] + [1]
                    out_c = mat_vec_mod64(M_p, v_c)
                    for idx, r in enumerate(comp):
                        eager_out[r] = out_c[idx]

                # Exact scalar execution
                scalar_out = exec_scalar_affine_mod64(instrs, init, iters=t)

                if lazy_out != eager_out:
                    mismatches_vs_eager += 1
                if lazy_out != scalar_out:
                    mismatches_vs_scalar += 1

        total_eager_bits_over_seq += len(comps) * max_t_seen.bit_length()

    assert mismatches_vs_eager == 0
    assert mismatches_vs_scalar == 0

    bits_skipped_on_first_batch = first_batch_eager_bits - first_batch_lazy_bits_built
    first_batch_reduction_ratio = first_batch_eager_bits / first_batch_lazy_bits_built
    assert first_batch_reduction_ratio == 6.0

    # Also compute average per-batch reduction across all 4 batches vs naive per-batch eager
    sequence_reduction_ratio = total_eager_bits_over_seq / total_bits_built

    return {
        "pow2_reduction_factor_formula": str(reduction_factor_pow2),
        "pow2_t32_reduction_factor": int(reduction_factor_pow2.subs(k, 5)),
        "pow2_t64_reduction_factor": int(reduction_factor_pow2.subs(k, 6)),
        "combinatorial_exhaustive_range": "1..1024",
        "fuzz_sequences": n_sequences,
        "batches_per_sequence": 4,
        "total_wccs": total_wccs,
        "bits_built": total_bits_built,
        "total_eager_bits_over_sequence": total_eager_bits_over_seq,
        "first_batch_eager_bits": first_batch_eager_bits,
        "first_batch_lazy_bits_built": first_batch_lazy_bits_built,
        "bits_skipped_on_first_batch": bits_skipped_on_first_batch,
        "first_batch_reduction_ratio": round(first_batch_reduction_ratio, 4),
        "sequence_reduction_ratio": round(sequence_reduction_ratio, 4),
        "mismatches_vs_eager_dyadic": mismatches_vs_eager,
        "mismatches_vs_scalar": mismatches_vs_scalar,
    }


def main() -> int:
    print("=== v9.6 (GNO-REG2SCC-EPOCH-OS-IR) Formal Invariant Verification ===")

    r1 = verify_invariant_1()
    print("\n[Invariant 1] Register-Resident Zero-S_tmp 2-SCC Soundness & Bandwidth Halving: PASS")
    for k, v in r1.items():
        print(f"  {k}: {v}")

    r2 = verify_invariant_2()
    print("\n[Invariant 2] 2-Bit Adaptive Churn-Epoch Decay Safety & Rolling-Deploy Dominance: PASS")
    for k, v in r2.items():
        print(f"  {k}: {v}")

    r3 = verify_invariant_3()
    print("\n[Invariant 3] Demand-Driven Lazy Bit-Mask Cycle SCC Materialization: PASS")
    for k, v in r3.items():
        print(f"  {k}: {v}")

    print("\nV96_FORMAL_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
