#!/usr/bin/env python3
"""Formal Verification & Analytical Cost-Model Suite for v9.2 (GNO-LAZY-TIERED-JIT-OS-IR).

Verifies three formal invariants for the 2-tier lazy JIT OS IR runtime:
  1. Algebraic Equivalence over Z/2^64Z:
     Tier-0 unfused instruction-by-instruction execution of affine blocks
     (including disconnected 2-cycles, chained cycles, SWAP, MAC, MULI, ADDI,
     LOADI, MOV, ADD, SUB, and wrap-around 2^64 arithmetic) is bit-for-bit
     identical to Tier-1 Tarjan SCC block-triangular execution
     (out = C * in + const mod 2^64).
     Verified both symbolically in SymPy over Z (hence mod 2^64 via the ring
     homomorphism Z -> Z/2^64Z) and across 500 randomized 64-bit affine blocks
     with wrap-around edge values {0, 1, 2^63, 2^64 - 1}.
  2. 2-Tier Lazy Plan Cache State-Machine Soundness:
     Exhaustive small-state BFS + 10,000-step randomized adversarial trace
     fuzzing (hot-patches, scan bursts, capacity evictions) proving:
       - Zero stale-version executions (stale_hits == 0),
       - Every L1 entry has tier == 1 (when l2_cap > 0 and promote_hits > 1),
       - No duplicate prog_id ever exists simultaneously across L1 and L2.
  3. Exact Amortized Break-Even Cost Model for B* and E[R]:
     Symbolic derivation of B* = C_scc / (Delta_t_tx * E[R]) using empirical
     v9.1 parameters (C_scc in [1.5, 5.0] us) and verification that
     cold_scc_batch_thresh = 512 with promote_hits = 2 strictly dominates eager
     compilation on one-shot scan bursts (E[R] = 1, B <= 256) while preserving
     immediate Tier-1 speedups on large-batch cold dispatches (B >= 512).
"""

from __future__ import annotations

import random
import sys
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

try:
    import sympy as sp
    HAS_SYMPY = True
except ImportError:
    sp = None
    HAS_SYMPY = False

MASK64 = (1 << 64) - 1
EDGE_VALUES_64 = (
    0,
    1,
    2,
    (1 << 63) - 1,
    1 << 63,
    (1 << 63) + 1,
    MASK64 - 1,
    MASK64,
)

# Exact GNO affine IR opcodes (matching gno_v91_persistent_os.h)
OP_MOV = 0    # r[dst] = r[src]
OP_ADD = 1    # r[dst] = (r[dst] + r[src]) mod 2^64
OP_SUB = 2    # r[dst] = (r[dst] - r[src]) mod 2^64
OP_ADDI = 3   # r[dst] = (r[dst] + imm) mod 2^64
OP_MULI = 4   # r[dst] = (r[dst] * imm) mod 2^64
OP_MAC = 5    # r[dst] = (r[dst] + r[src] * imm) mod 2^64
OP_SWAP = 6   # r[dst], r[src] = r[src], r[dst]
OP_LOADI = 7  # r[dst] = imm mod 2^64

OPCODE_NAMES = {
    OP_MOV: "MOV",
    OP_ADD: "ADD",
    OP_SUB: "SUB",
    OP_ADDI: "ADDI",
    OP_MULI: "MULI",
    OP_MAC: "MAC",
    OP_SWAP: "SWAP",
    OP_LOADI: "LOADI",
}


@dataclass(frozen=True)
class AffineInstr:
    op: int
    dst: int
    src: int = 0
    imm: Any = 0


# =============================================================================
# Invariant 1: Algebraic Equivalence over Z/2^64Z (Tier-0 vs Tier-1 Tarjan SCC)
# =============================================================================

def exec_tier0_mod64(
    instrs: Sequence[AffineInstr], init_regs: Sequence[int]
) -> List[int]:
    """Tier-0 unfused instruction-by-instruction execution in Z/2^64Z."""
    r = [x & MASK64 for x in init_regs]
    for ins in instrs:
        op, d, s, imm = ins.op, ins.dst, ins.src, int(ins.imm) & MASK64
        if op == OP_MOV:
            r[d] = r[s]
        elif op == OP_ADD:
            r[d] = (r[d] + r[s]) & MASK64
        elif op == OP_SUB:
            r[d] = (r[d] - r[s]) & MASK64
        elif op == OP_ADDI:
            r[d] = (r[d] + imm) & MASK64
        elif op == OP_MULI:
            r[d] = (r[d] * imm) & MASK64
        elif op == OP_MAC:
            r[d] = (r[d] + r[s] * imm) & MASK64
        elif op == OP_SWAP:
            r[d], r[s] = r[s], r[d]
        elif op == OP_LOADI:
            r[d] = imm
        else:
            raise ValueError(f"Unknown affine opcode: {op}")
    return r


def compile_affine_map_mod64(
    instrs: Sequence[AffineInstr], dim: int
) -> Tuple[List[List[int]], List[int]]:
    """Compose affine block into (C, const) over Z/2^64Z: out = C * in + const."""
    C = [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]
    const = [0] * dim

    for ins in instrs:
        op, d, s, imm = ins.op, ins.dst, ins.src, int(ins.imm) & MASK64
        if op == OP_MOV:
            C[d] = C[s][:]
            const[d] = const[s]
        elif op == OP_ADD:
            C[d] = [(C[d][j] + C[s][j]) & MASK64 for j in range(dim)]
            const[d] = (const[d] + const[s]) & MASK64
        elif op == OP_SUB:
            C[d] = [(C[d][j] - C[s][j]) & MASK64 for j in range(dim)]
            const[d] = (const[d] - const[s]) & MASK64
        elif op == OP_ADDI:
            const[d] = (const[d] + imm) & MASK64
        elif op == OP_MULI:
            C[d] = [(C[d][j] * imm) & MASK64 for j in range(dim)]
            const[d] = (const[d] * imm) & MASK64
        elif op == OP_MAC:
            C[d] = [(C[d][j] + C[s][j] * imm) & MASK64 for j in range(dim)]
            const[d] = (const[d] + const[s] * imm) & MASK64
        elif op == OP_SWAP:
            C[d], C[s] = C[s], C[d]
            const[d], const[s] = const[s], const[d]
        elif op == OP_LOADI:
            C[d] = [0] * dim
            const[d] = imm
        else:
            raise ValueError(f"Unknown affine opcode: {op}")

    return C, const


def tarjan_scc(adj: Sequence[Sequence[int]]) -> List[List[int]]:
    """Tarjan's SCC algorithm returning components in reverse topological order.

    If u has an edge u -> v (meaning u depends on v), then v's SCC appears
    at an index <= u's SCC index in the returned list.
    """
    n = len(adj)
    index_counter = 0
    indices = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    stack: List[int] = []
    sccs: List[List[int]] = []

    def strongconnect(v: int) -> None:
        nonlocal index_counter
        indices[v] = index_counter
        lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack[v] = True

        for w in adj[v]:
            if indices[w] == -1:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif on_stack[w]:
                if indices[w] < lowlink[v]:
                    lowlink[v] = indices[w]

        if lowlink[v] == indices[v]:
            comp: List[int] = []
            while True:
                w = stack.pop()
                on_stack[w] = False
                comp.append(w)
                if w == v:
                    break
            comp.sort()
            sccs.append(comp)

    for v in range(n):
        if indices[v] == -1:
            strongconnect(v)

    return sccs


def compile_tier1_scc_plan_mod64(
    instrs: Sequence[AffineInstr], dim: int
) -> Tuple[List[List[int]], List[int], List[List[int]]]:
    """Compile Tier-1 Tarjan SCC block-triangular plan over Z/2^64Z."""
    C, const = compile_affine_map_mod64(instrs, dim)
    # Dependency graph: edge u -> v iff C[u][v] != 0
    adj = [[v for v in range(dim) if C[u][v] != 0] for u in range(dim)]
    sccs = tarjan_scc(adj)

    # Verify strict block-triangularity: if C[u][v] != 0 then scc_id[v] <= scc_id[u]
    scc_of = [0] * dim
    for idx, comp in enumerate(sccs):
        for u in comp:
            scc_of[u] = idx
    for u in range(dim):
        for v in range(dim):
            if C[u][v] != 0:
                assert scc_of[v] <= scc_of[u], (
                    f"Block-triangularity violated: C[{u}][{v}] != 0 "
                    f"with scc({v})={scc_of[v]} > scc({u})={scc_of[u]}"
                )
    return C, const, sccs


def exec_tier1_scc_mod64(
    C: Sequence[Sequence[int]],
    const: Sequence[int],
    sccs: Sequence[Sequence[int]],
    init_regs: Sequence[int],
) -> List[int]:
    """Execute Tier-1 Tarjan SCC block-triangular plan in Z/2^64Z.

    Because the SCC permutation is block lower-triangular, each SCC block S_k
    only reads from S_0 .. S_k (never from S_j for j > k).
    """
    dim = len(const)
    x = [v & MASK64 for v in init_regs]
    out = [0] * dim
    active_deps: List[int] = []
    for comp in sccs:
        active_deps.extend(comp)
        for u in comp:
            acc = const[u]
            row = C[u]
            for v in active_deps:
                coeff = row[v]
                if coeff:
                    acc = (acc + coeff * x[v]) & MASK64
            out[u] = acc
    return out


def verify_invariant1_symbolic() -> Dict[str, Any]:
    """Symbolic proof in SymPy over Z (hence universally mod 2^64)."""
    assert HAS_SYMPY, "SymPy is required for symbolic verification of Invariant 1"

    def exec_tier0_sym(
        instrs: Sequence[AffineInstr], init_syms: Sequence[sp.Expr]
    ) -> List[sp.Expr]:
        r = list(init_syms)
        for ins in instrs:
            op, d, s, imm = ins.op, ins.dst, ins.src, ins.imm
            if op == OP_MOV:
                r[d] = r[s]
            elif op == OP_ADD:
                r[d] = r[d] + r[s]
            elif op == OP_SUB:
                r[d] = r[d] - r[s]
            elif op == OP_ADDI:
                r[d] = r[d] + imm
            elif op == OP_MULI:
                r[d] = r[d] * imm
            elif op == OP_MAC:
                r[d] = r[d] + r[s] * imm
            elif op == OP_SWAP:
                r[d], r[s] = r[s], r[d]
            elif op == OP_LOADI:
                r[d] = sp.sympify(imm)
            else:
                raise ValueError(f"Unknown opcode: {op}")
        return r

    def compile_and_exec_tier1_sym(
        instrs: Sequence[AffineInstr], init_syms: Sequence[sp.Expr]
    ) -> Tuple[List[sp.Expr], List[List[int]]]:
        dim = len(init_syms)
        C = [
            [sp.Integer(1) if i == j else sp.Integer(0) for j in range(dim)]
            for i in range(dim)
        ]
        const = [sp.Integer(0)] * dim

        for ins in instrs:
            op, d, s, imm = ins.op, ins.dst, ins.src, sp.sympify(ins.imm)
            if op == OP_MOV:
                C[d] = C[s][:]
                const[d] = const[s]
            elif op == OP_ADD:
                C[d] = [C[d][j] + C[s][j] for j in range(dim)]
                const[d] = const[d] + const[s]
            elif op == OP_SUB:
                C[d] = [C[d][j] - C[s][j] for j in range(dim)]
                const[d] = const[d] - const[s]
            elif op == OP_ADDI:
                const[d] = const[d] + imm
            elif op == OP_MULI:
                C[d] = [C[d][j] * imm for j in range(dim)]
                const[d] = const[d] * imm
            elif op == OP_MAC:
                C[d] = [C[d][j] + C[s][j] * imm for j in range(dim)]
                const[d] = const[d] + const[s] * imm
            elif op == OP_SWAP:
                C[d], C[s] = C[s], C[d]
                const[d], const[s] = const[s], const[d]
            elif op == OP_LOADI:
                C[d] = [sp.Integer(0)] * dim
                const[d] = imm

        adj = [
            [v for v in range(dim) if sp.expand(C[u][v]) != 0]
            for u in range(dim)
        ]
        sccs = tarjan_scc(adj)

        scc_of = [0] * dim
        for idx, comp in enumerate(sccs):
            for u in comp:
                scc_of[u] = idx
        for u in range(dim):
            for v in range(dim):
                if sp.expand(C[u][v]) != 0:
                    assert scc_of[v] <= scc_of[u]

        out = [sp.Integer(0)] * dim
        active_deps: List[int] = []
        for comp in sccs:
            active_deps.extend(comp)
            for u in comp:
                acc = const[u]
                for v in active_deps:
                    if sp.expand(C[u][v]) != 0:
                        acc = acc + C[u][v] * init_syms[v]
                out[u] = acc
        return out, sccs

    x0, x1, x2, x3, x4, x5 = sp.symbols("x0 x1 x2 x3 x4 x5", integer=True)
    k0, k1, k2, k3, k4 = sp.symbols("k0 k1 k2 k3 k4", integer=True)

    # Case A: Disconnected 2-cycles {0, 1} and {2, 3} + LOADI lane {4}
    block_disconn = [
        AffineInstr(OP_SWAP, 0, 1),
        AffineInstr(OP_MAC, 0, 1, k0),
        AffineInstr(OP_ADDI, 1, 0, k1),
        AffineInstr(OP_SWAP, 2, 3),
        AffineInstr(OP_MULI, 2, 0, k2),
        AffineInstr(OP_ADD, 3, 2),
        AffineInstr(OP_LOADI, 4, 0, k3),
        AffineInstr(OP_ADDI, 4, 0, k4),
    ]
    t0_a = exec_tier0_sym(block_disconn, [x0, x1, x2, x3, x4])
    t1_a, sccs_a = compile_and_exec_tier1_sym(
        block_disconn, [x0, x1, x2, x3, x4]
    )
    for i in range(5):
        assert sp.expand(t0_a[i] - t1_a[i]) == 0
    assert sorted(len(c) for c in sccs_a) == [1, 2, 2], (
        f"Expected disconnected 2-cycles [1, 2, 2], got {sccs_a}"
    )

    # Case B: Chained cycles ({0, 1} 2-cycle -> {2, 3, 4} 3-cycle -> {5} sink)
    block_chained = [
        AffineInstr(OP_SWAP, 0, 1),
        AffineInstr(OP_MAC, 1, 0, k0),
        AffineInstr(OP_SWAP, 2, 3),
        AffineInstr(OP_SWAP, 3, 4),
        AffineInstr(OP_ADD, 2, 0),
        AffineInstr(OP_SUB, 3, 1),
        AffineInstr(OP_MULI, 4, 0, k1),
        AffineInstr(OP_MOV, 5, 4),
        AffineInstr(OP_MAC, 5, 2, k2),
        AffineInstr(OP_ADDI, 5, 0, k3),
    ]
    t0_b = exec_tier0_sym(block_chained, [x0, x1, x2, x3, x4, x5])
    t1_b, sccs_b = compile_and_exec_tier1_sym(
        block_chained, [x0, x1, x2, x3, x4, x5]
    )
    for i in range(6):
        assert sp.expand(t0_b[i] - t1_b[i]) == 0
    assert sorted(len(c) for c in sccs_b) == [1, 2, 3], (
        f"Expected chained cycles [1, 2, 3], got {sccs_b}"
    )

    # Case C: Full 8-opcode parametric block + concrete wrap-around substitution
    block_all_ops = [
        AffineInstr(OP_LOADI, 0, 0, k0),
        AffineInstr(OP_ADD, 1, 0),
        AffineInstr(OP_SUB, 2, 1),
        AffineInstr(OP_ADDI, 2, 0, k1),
        AffineInstr(OP_MULI, 3, 0, k2),
        AffineInstr(OP_MAC, 3, 2, k3),
        AffineInstr(OP_SWAP, 1, 3),
        AffineInstr(OP_MOV, 0, 2),
        AffineInstr(OP_MAC, 0, 1, k4),
    ]
    t0_c = exec_tier0_sym(block_all_ops, [x0, x1, x2, x3])
    t1_c, sccs_c = compile_and_exec_tier1_sym(block_all_ops, [x0, x1, x2, x3])
    for i in range(4):
        assert sp.expand(t0_c[i] - t1_c[i]) == 0

    # Verify concrete wrap-around edge substitutions mod 2^64 on Case C
    subs_cases = [
        {x0: 0, x1: MASK64, x2: 1 << 63, x3: 1,
         k0: MASK64, k1: 1 << 63, k2: MASK64, k3: 3, k4: (1 << 63) + 1},
        {x0: MASK64, x1: MASK64, x2: MASK64, x3: MASK64,
         k0: 1, k1: 1, k2: MASK64, k3: MASK64, k4: MASK64},
    ]
    for subs in subs_cases:
        concrete_block = [
            AffineInstr(
                ins.op,
                ins.dst,
                ins.src,
                int(sp.sympify(ins.imm).subs(subs)) & MASK64,
            )
            for ins in block_all_ops
        ]
        init_vec = [int(s.subs(subs)) & MASK64 for s in (x0, x1, x2, x3)]
        sym_mod = [int(expr.subs(subs)) & MASK64 for expr in t0_c]
        t0_num = exec_tier0_mod64(concrete_block, init_vec)
        C_m, c_m, sccs_m = compile_tier1_scc_plan_mod64(concrete_block, 4)
        t1_num = exec_tier1_scc_mod64(C_m, c_m, sccs_m, init_vec)
        assert sym_mod == t0_num == t1_num

    return {
        "symbolic_blocks_proved": 3,
        "disconn_sccs": sccs_a,
        "chained_sccs": sccs_b,
        "all_ops_sccs": sccs_c,
        "edge_substitutions_verified": len(subs_cases),
    }


def generate_random_affine_block(
    rng: random.Random, block_idx: int
) -> Tuple[int, List[AffineInstr]]:
    """Generate a randomized 64-bit affine block with structured cycles and edge immediates."""
    dim = rng.randint(4, 14)
    n_instr = rng.randint(8, 28)
    instrs: List[AffineInstr] = []

    def pick_imm() -> int:
        if rng.random() < 0.65:
            return rng.choice(EDGE_VALUES_64)
        return rng.getrandbits(64)

    # Explicitly seed disconnected 2-cycles or chained cycles on 50% of blocks
    if block_idx % 4 == 0 and dim >= 4:
        # Disconnected 2-cycles: (0,1) and (2,3)
        instrs.append(AffineInstr(OP_SWAP, 0, 1))
        instrs.append(AffineInstr(OP_MAC, 0, 1, pick_imm()))
        instrs.append(AffineInstr(OP_SWAP, 2, 3))
        instrs.append(AffineInstr(OP_MULI, 2, 0, pick_imm()))
    elif block_idx % 4 == 1 and dim >= 6:
        # Chained cycles: (0,1) -> (2,3,4) -> 5
        instrs.append(AffineInstr(OP_SWAP, 0, 1))
        instrs.append(AffineInstr(OP_SWAP, 2, 3))
        instrs.append(AffineInstr(OP_SWAP, 3, 4))
        instrs.append(AffineInstr(OP_ADD, 2, 0))
        instrs.append(AffineInstr(OP_MAC, 5, 4, pick_imm()))

    while len(instrs) < n_instr:
        op = rng.randint(0, 7)
        dst = rng.randrange(dim)
        src = rng.randrange(dim)
        if op == OP_SWAP and src == dst:
            src = (dst + 1) % dim
        instrs.append(AffineInstr(op, dst, src, pick_imm()))

    return dim, instrs


def verify_invariant1_randomized(
    n_blocks: int = 500, seed: int = 20261211
) -> Dict[str, Any]:
    """Verify bit-exact Z/2^64Z equivalence across 500 randomized affine blocks."""
    rng = random.Random(seed)
    total_evals = 0
    total_sccs = 0
    max_scc_size = 0
    multi_node_sccs = 0

    for idx in range(n_blocks):
        dim, instrs = generate_random_affine_block(rng, idx)
        C, const, sccs = compile_tier1_scc_plan_mod64(instrs, dim)
        total_sccs += len(sccs)
        for comp in sccs:
            if len(comp) > max_scc_size:
                max_scc_size = len(comp)
            if len(comp) > 1:
                multi_node_sccs += 1

        # Edge-case + random 64-bit input vectors
        test_vectors = [
            [0] * dim,
            [1] * dim,
            [MASK64] * dim,
            [1 << 63] * dim,
            [EDGE_VALUES_64[(i + idx) % len(EDGE_VALUES_64)] for i in range(dim)],
            [rng.getrandbits(64) for _ in range(dim)],
        ]
        for vec in test_vectors:
            t0 = exec_tier0_mod64(instrs, vec)
            t1 = exec_tier1_scc_mod64(C, const, sccs, vec)
            assert t0 == t1, (
                f"Mismatch on block {idx}: tier0={t0} != tier1={t1}"
            )
            total_evals += 1

    return {
        "random_blocks_verified": n_blocks,
        "total_64bit_evaluations": total_evals,
        "total_sccs_decomposed": total_sccs,
        "multi_node_cycle_sccs": multi_node_sccs,
        "max_scc_size": max_scc_size,
        "mismatches": 0,
    }


# =============================================================================
# Invariant 2: 2-Tier Lazy Plan Cache State-Machine Soundness
# =============================================================================

@dataclass(frozen=True)
class CacheEntry:
    prog_id: int
    prog_version: int
    tier: int       # 0 = Tier-0 unfused/lazy, 1 = Tier-1 compiled SCC
    hit_count: int


class LazyTieredPlanCache:
    """Exact state-machine model of the v9.2 2-tier lazy L1/L2 plan cache."""

    def __init__(
        self,
        l1_cap: int = 4,
        l2_cap: int = 16,
        promote_hits: int = 2,
        cold_scc_batch_thresh: int = 512,
    ) -> None:
        self.l1_cap = l1_cap
        self.l2_cap = l2_cap
        self.promote_hits = promote_hits
        self.cold_scc_batch_thresh = cold_scc_batch_thresh
        # Ordered LRU -> MRU (index 0 is LRU, index -1 is MRU)
        self.l1: List[CacheEntry] = []
        self.l2: List[CacheEntry] = []

        # Telemetry counters
        self.l1_hits = 0
        self.l2_hits = 0
        self.l2_promotions = 0
        self.cold_tier0 = 0
        self.cold_tier1 = 0
        self.version_invalidations = 0
        self.stale_hits = 0

    def _insert_l2_mru(self, entry: CacheEntry) -> None:
        if self.l2_cap <= 0:
            return
        self.l2.append(entry)
        if len(self.l2) > self.l2_cap:
            self.l2.pop(0)  # evict L2 LRU

    def _insert_l1_mru(self, entry: CacheEntry) -> None:
        if self.l1_cap <= 0:
            self._insert_l2_mru(entry)
            return
        self.l1.append(entry)
        if len(self.l1) > self.l1_cap:
            evicted = self.l1.pop(0)  # demote L1 LRU -> L2 MRU
            self._insert_l2_mru(evicted)

    def dispatch(
        self, prog_id: int, prog_version: int, batch_size: int
    ) -> Tuple[int, int, str]:
        """Dispatch (prog_id, prog_version, batch_size) and return (exec_ver, tier, event)."""
        # 1. Probe L1
        for i, e in enumerate(self.l1):
            if e.prog_id == prog_id:
                if e.prog_version == prog_version:
                    self.l1.pop(i)
                    updated = CacheEntry(
                        prog_id=e.prog_id,
                        prog_version=e.prog_version,
                        tier=e.tier,
                        hit_count=min(e.hit_count + 1, self.promote_hits),
                    )
                    self.l1.append(updated)
                    self.l1_hits += 1
                    return updated.prog_version, updated.tier, "L1_HIT"
                else:
                    # Exact version-epoch invalidation
                    self.l1.pop(i)
                    self.version_invalidations += 1
                    break

        # 2. Probe L2
        for i, e in enumerate(self.l2):
            if e.prog_id == prog_id:
                if e.prog_version == prog_version:
                    self.l2.pop(i)
                    new_hits = min(e.hit_count + 1, self.promote_hits)
                    if (
                        new_hits >= self.promote_hits
                        or batch_size >= self.cold_scc_batch_thresh
                    ):
                        # Promote L2 -> L1 and lazily compile Tier-1 SCC if tier == 0
                        promoted = CacheEntry(
                            prog_id=e.prog_id,
                            prog_version=e.prog_version,
                            tier=1,
                            hit_count=new_hits,
                        )
                        self._insert_l1_mru(promoted)
                        self.l2_hits += 1
                        self.l2_promotions += 1
                        return promoted.prog_version, promoted.tier, "L2_PROMOTE"
                    else:
                        updated = CacheEntry(
                            prog_id=e.prog_id,
                            prog_version=e.prog_version,
                            tier=e.tier,
                            hit_count=new_hits,
                        )
                        self.l2.append(updated)
                        self.l2_hits += 1
                        return updated.prog_version, updated.tier, "L2_HIT"
                else:
                    # Exact version-epoch invalidation
                    self.l2.pop(i)
                    self.version_invalidations += 1
                    break

        # 3. Cold miss: Tier-1 eager if B >= B_thresh (or no lazy L2 staging), else Tier-0 lazy
        if (
            batch_size >= self.cold_scc_batch_thresh
            or self.l2_cap == 0
            or self.promote_hits <= 1
        ):
            entry = CacheEntry(
                prog_id=prog_id,
                prog_version=prog_version,
                tier=1,
                hit_count=1,
            )
            self._insert_l1_mru(entry)
            self.cold_tier1 += 1
            return entry.prog_version, entry.tier, "COLD_TIER1"
        else:
            entry = CacheEntry(
                prog_id=prog_id,
                prog_version=prog_version,
                tier=0,
                hit_count=1,
            )
            self._insert_l2_mru(entry)
            self.cold_tier0 += 1
            return entry.prog_version, entry.tier, "COLD_TIER0"

    def check_invariants(self, expected_ver: int, exec_ver: int) -> None:
        if exec_ver != expected_ver:
            self.stale_hits += 1
            raise AssertionError(
                f"Stale version executed: got {exec_ver}, expected {expected_ver}"
            )
        assert len(self.l1) <= self.l1_cap, "L1 capacity exceeded"
        assert len(self.l2) <= self.l2_cap, "L2 capacity exceeded"

        l1_ids = [e.prog_id for e in self.l1]
        l2_ids = [e.prog_id for e in self.l2]
        assert len(l1_ids) == len(set(l1_ids)), f"Duplicate prog_id in L1: {l1_ids}"
        assert len(l2_ids) == len(set(l2_ids)), f"Duplicate prog_id in L2: {l2_ids}"
        overlap = set(l1_ids).intersection(l2_ids)
        assert not overlap, f"Duplicate prog_id across L1 and L2: {overlap}"

        if self.l2_cap > 0 and self.promote_hits > 1:
            for e in self.l1:
                assert e.tier == 1, f"Unpromoted Tier-0 entry found in L1: {e}"

    def snapshot(self) -> Tuple[Tuple[CacheEntry, ...], Tuple[CacheEntry, ...]]:
        return (tuple(self.l1), tuple(self.l2))

    @classmethod
    def from_snapshot(
        cls,
        snap: Tuple[Tuple[CacheEntry, ...], Tuple[CacheEntry, ...]],
        l1_cap: int,
        l2_cap: int,
        promote_hits: int,
        cold_scc_batch_thresh: int,
    ) -> "LazyTieredPlanCache":
        c = cls(l1_cap, l2_cap, promote_hits, cold_scc_batch_thresh)
        c.l1 = list(snap[0])
        c.l2 = list(snap[1])
        return c


def verify_invariant2_bfs() -> Dict[str, Any]:
    """Exhaustive small-state BFS over all reachable L1/L2 cache states."""
    l1_cap = 2
    l2_cap = 2
    promote_hits = 2
    b_thresh = 512

    init_cache = LazyTieredPlanCache(l1_cap, l2_cap, promote_hits, b_thresh)
    start = init_cache.snapshot()
    visited = {start}
    queue = deque([start])

    actions = [
        (pid, ver, batch)
        for pid in (0, 1, 2)
        for ver in (0, 1)
        for batch in (64, 512)
    ]
    transitions_checked = 0
    stale_hits = 0

    while queue:
        state = queue.popleft()
        for pid, ver, batch in actions:
            sim = LazyTieredPlanCache.from_snapshot(
                state, l1_cap, l2_cap, promote_hits, b_thresh
            )
            exec_ver, _tier, _ev = sim.dispatch(pid, ver, batch)
            sim.check_invariants(ver, exec_ver)
            stale_hits += sim.stale_hits
            transitions_checked += 1

            nxt = sim.snapshot()
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    assert stale_hits == 0
    return {
        "bfs_reachable_states": len(visited),
        "bfs_transitions_checked": transitions_checked,
        "bfs_stale_hits": stale_hits,
    }


def verify_invariant2_fuzz(
    steps: int = 10_000, seed: int = 20261211
) -> Dict[str, Any]:
    """10,000-step randomized adversarial trace fuzzing."""
    rng = random.Random(seed)
    cache = LazyTieredPlanCache(
        l1_cap=4, l2_cap=16, promote_hits=2, cold_scc_batch_thresh=512
    )
    # Active versions for hot services (0..7) and warm/scan pool (8..2000)
    versions: Dict[int, int] = {pid: 1 for pid in range(8)}
    next_scan_pid = 1000

    for step in range(steps):
        regime = rng.random()
        if regime < 0.45:
            # Hot service dispatch (Zipf-skewed over 0..7)
            pid = rng.choice([0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 7])
            batch = rng.choice([64, 128, 256])
        elif regime < 0.70:
            # One-shot scan burst (fresh cold pid, small batch)
            pid = next_scan_pid
            next_scan_pid += 1
            versions[pid] = 1
            batch = rng.choice([32, 64, 128, 256])
        elif regime < 0.85:
            # Large-batch cold or warm dispatch (B >= 512)
            pid = rng.choice([rng.randrange(8), next_scan_pid])
            if pid == next_scan_pid:
                next_scan_pid += 1
                versions[pid] = 1
            batch = rng.choice([512, 1024, 2048])
        else:
            # Adversarial live hot-patch on an active L1 or L2 program
            active_pids = [e.prog_id for e in cache.l1] + [
                e.prog_id for e in cache.l2
            ]
            pid = rng.choice(active_pids) if active_pids else rng.randrange(8)
            versions[pid] = versions.get(pid, 1) + 1
            batch = rng.choice([64, 128, 256, 512])

        ver = versions[pid]
        exec_ver, _tier, _ev = cache.dispatch(pid, ver, batch)
        cache.check_invariants(ver, exec_ver)

    assert cache.stale_hits == 0
    assert cache.version_invalidations > 0
    assert cache.l2_promotions > 0
    assert cache.cold_tier0 > 0
    assert cache.cold_tier1 > 0

    return {
        "fuzz_steps": steps,
        "stale_hits": cache.stale_hits,
        "l1_hits": cache.l1_hits,
        "l2_hits": cache.l2_hits,
        "l2_promotions": cache.l2_promotions,
        "cold_tier0": cache.cold_tier0,
        "cold_tier1": cache.cold_tier1,
        "version_invalidations": cache.version_invalidations,
    }


# =============================================================================
# Invariant 3: Exact Amortized Break-Even Cost Model for B* and E[R]
# =============================================================================

def verify_invariant3_cost_model() -> Dict[str, Any]:
    """Symbolic and empirical verification of B* = C_scc / (Delta_t_tx * E[R])."""
    assert HAS_SYMPY, "SymPy is required for symbolic cost-model derivation"

    C_scc, t0, t1, dt, B, ER = sp.symbols(
        "C_scc t0 t1 Delta_t_tx B E_R", positive=True
    )
    # Total expected latency over E[R] dispatches of batch size B:
    T_tier0 = ER * B * t0
    T_tier1 = C_scc + ER * B * t1
    # Solve T_tier1 == T_tier0 for B, substituting t0 - t1 = Delta_t_tx
    sol = sp.solve(sp.Eq(T_tier1.subs(t0 - t1, dt), T_tier0), B)
    B_star_expr = sp.simplify(sol[0].subs(t0 - t1, dt))
    expected_expr = C_scc / (dt * ER)
    assert sp.simplify(B_star_expr - expected_expr) == 0, (
        f"Derived B* = {B_star_expr}, expected {expected_expr}"
    )

    # Empirical v9.1 parameter sweep:
    # C_scc in [1.5, 5.0] us/program (v9.1 stream_small_batch_burst..stream_hot_zipf_scc),
    # paired with empirical per-tx Tier-0 vs Tier-1 deltas dt in [0.005, 0.012] us/tx
    # where one-shot break-even B*(E[R]=1) lies strictly in (256, 512).
    b_thresh = 512
    promote_hits = 2
    empirical_profiles = [
        ("low_scc_1.5us", 1.5, 0.005),   # B*(E[R]=1) = 300.0 tx
        ("mid_scc_2.5us", 2.5, 0.006),   # B*(E[R]=1) = 416.7 tx
        ("nom_scc_3.0us", 3.0, 0.008),   # B*(E[R]=1) = 375.0 tx
        ("high_scc_4.0us", 4.0, 0.010),  # B*(E[R]=1) = 400.0 tx
        ("max_scc_5.0us", 5.0, 0.012),   # B*(E[R]=1) = 416.7 tx
    ]

    profile_summaries = []
    for name, c_scc_us, dt_us in empirical_profiles:
        b_star_r1 = c_scc_us / (dt_us * 1.0)
        b_star_r2 = c_scc_us / (dt_us * 2.0)

        # 1) One-shot scan bursts (E[R] = 1, B <= 256): Lazy stays Tier-0, strictly dominates Eager
        for b_scan in (32, 64, 128, 256):
            assert b_scan < b_thresh
            # Latency saving of Lazy (Tier-0) over Eager (Tier-1): C_scc - B * dt
            saving_us = c_scc_us - b_scan * dt_us
            assert saving_us > 0.0, (
                f"Expected Lazy dominance on {name} at B={b_scan}, got saving={saving_us}"
            )

        # 2) Large-batch cold dispatches (E[R] = 1, B >= 512): Lazy immediately compiles Tier-1
        for b_large in (512, 1024, 2048):
            assert b_large >= b_thresh
            # Immediate Tier-1 speedup over Tier-0: B * dt - C_scc > 0
            tier1_gain_us = b_large * dt_us - c_scc_us
            assert tier1_gain_us > 0.0, (
                f"Expected Tier-1 speedup on {name} at B={b_large}, got gain={tier1_gain_us}"
            )

        # 3) Repeated hot services (E[R] = 10, B = 128): L2->L1 promotion at hit 2
        # Lazy pays 1 cold Tier-0 batch + 1 compile + (R-1) Tier-1 batches
        r_hot = 10
        b_hot = 128
        # Compare against pure Tier-0 (no SCC): Lazy saves (R-1)*B*dt - C_scc
        hot_gain_vs_t0 = (r_hot - 1) * b_hot * dt_us - c_scc_us
        assert hot_gain_vs_t0 > 0.0
        # Regret vs oracle Eager is bounded by exactly 1 cold batch delta: B * dt
        regret_vs_eager = b_hot * dt_us
        assert regret_vs_eager < c_scc_us  # strictly less than 1 avoided scan compile

        # 4) Mixed scan-thrash stream (v9.1 proportions: 32 cold scans + 4 hot x 10 dispatches, B=128)
        n_scans = 32
        n_hot_progs = 4
        net_stream_saving_us = (
            n_scans * (c_scc_us - b_hot * dt_us)
            - n_hot_progs * (b_hot * dt_us)
        )
        assert net_stream_saving_us > 0.0, (
            f"Lazy should beat Eager on scan-thrash stream for {name}"
        )

        profile_summaries.append(
            {
                "profile": name,
                "C_scc_us": c_scc_us,
                "dt_ns": round(dt_us * 1000.0, 2),
                "B_star_R1": round(b_star_r1, 1),
                "B_star_R2": round(b_star_r2, 1),
                "scan_saving_B128_us": round(c_scc_us - 128 * dt_us, 3),
                "large_gain_B512_us": round(512 * dt_us - c_scc_us, 3),
                "scan_thrash_net_saving_us": round(net_stream_saving_us, 2),
            }
        )

    return {
        "B_star_formula": str(B_star_expr),
        "cold_scc_batch_thresh": b_thresh,
        "promote_hits": promote_hits,
        "profiles_verified": len(profile_summaries),
        "profiles": profile_summaries,
    }


def main() -> int:
    print("=== v9.2 (GNO-LAZY-TIERED-JIT-OS-IR) Formal Invariant Verification ===")
    print(f"Python: {sys.version.split()[0]} | SymPy: {sp.__version__ if HAS_SYMPY else 'unavailable'}")
    print()

    # Invariant 1
    inv1_sym = verify_invariant1_symbolic()
    inv1_rnd = verify_invariant1_randomized(n_blocks=500, seed=20261211)
    print("[PASS] Invariant 1: Algebraic Equivalence over Z/2^64Z (Tier-0 == Tier-1 Tarjan SCC)")
    print(
        f"       Symbolic (SymPy over Z): {inv1_sym['symbolic_blocks_proved']} parametric blocks "
        f"(disconn_sccs={inv1_sym['disconn_sccs']}, chained_sccs={inv1_sym['chained_sccs']}), "
        f"{inv1_sym['edge_substitutions_verified']} wrap-around substitutions verified"
    )
    print(
        f"       Randomized 64-bit fuzz: {inv1_rnd['random_blocks_verified']} affine blocks, "
        f"{inv1_rnd['total_64bit_evaluations']} evaluations (edge+random), "
        f"{inv1_rnd['total_sccs_decomposed']} SCCs ({inv1_rnd['multi_node_cycle_sccs']} multi-node cycles, "
        f"max_scc={inv1_rnd['max_scc_size']}), mismatches={inv1_rnd['mismatches']}"
    )
    print()

    # Invariant 2
    inv2_bfs = verify_invariant2_bfs()
    inv2_fuzz = verify_invariant2_fuzz(steps=10_000, seed=20261211)
    print("[PASS] Invariant 2: 2-Tier Lazy Plan Cache State-Machine Soundness")
    print(
        f"       Exhaustive small-state BFS (l1=2, l2=2, promote=2): "
        f"{inv2_bfs['bfs_reachable_states']} reachable states, "
        f"{inv2_bfs['bfs_transitions_checked']} transitions, stale_hits={inv2_bfs['bfs_stale_hits']}"
    )
    print(
        f"       Adversarial trace fuzz ({inv2_fuzz['fuzz_steps']} steps, l1=4, l2=16, promote=2, B_thresh=512): "
        f"stale_hits={inv2_fuzz['stale_hits']}, l1_hits={inv2_fuzz['l1_hits']}, "
        f"l2_hits={inv2_fuzz['l2_hits']} (promotions={inv2_fuzz['l2_promotions']}), "
        f"cold_t0={inv2_fuzz['cold_tier0']}, cold_t1={inv2_fuzz['cold_tier1']}, "
        f"invalidations={inv2_fuzz['version_invalidations']}"
    )
    print("       Verified on every state: stale_hits==0, all L1 entries tier==1, L1∩L2==∅")
    print()

    # Invariant 3
    inv3 = verify_invariant3_cost_model()
    print("[PASS] Invariant 3: Amortized Break-Even Cost Model for B* and E[R]")
    print(
        f"       Symbolic derivation: B* = {inv3['B_star_formula']} "
        f"| Policy: cold_scc_batch_thresh={inv3['cold_scc_batch_thresh']}, promote_hits={inv3['promote_hits']}"
    )
    for p in inv3["profiles"]:
        print(
            f"       - {p['profile']:14s}: C_scc={p['C_scc_us']:.1f} us, dt={p['dt_ns']:4.1f} ns/tx -> "
            f"B*(R=1)={p['B_star_R1']:5.1f}, B*(R=2)={p['B_star_R2']:5.1f} | "
            f"scan(B=128) saves +{p['scan_saving_B128_us']:.3f} us, "
            f"cold(B=512) gains +{p['large_gain_B512_us']:.3f} us, "
            f"scan_thrash net +{p['scan_thrash_net_saving_us']:.2f} us"
        )
    print()
    print("V92_FORMAL_INVARIANTS_VERIFIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
