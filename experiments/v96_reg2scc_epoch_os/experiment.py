"""Multi-program OS stream workloads (15 streams), paired AB/BA benchmarks, and 7v8 CVaR policy search for v9.6."""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .runtime import (
    BlockSpec,
    DispatchSpec,
    GnoV96PolicyC,
    GnoV96StreamResultC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V90_UNIFIED_NOCACHE,
    MODE_M2_V93_COSTMODEL_JIT,
    MODE_M3_V95_DEPTH_WCC,
    MODE_M4_V96_REG2SCC_EPOCH,
    OP_ADD,
    OP_ADDI,
    OP_AND,
    OP_ANDI,
    OP_ATOMIC_ADD_IND,
    OP_ATOMIC_XOR_IND,
    OP_LOAD_IND,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_OR,
    OP_STORE_IND,
    OP_SUB,
    OP_SWAP,
    OP_XOR,
    OP_XORI,
    PreparedStream,
    ProgramSpec,
    TERM_BRANCH_BIT,
    TERM_HALT,
    TERM_LOOP_DEC,
    default_policy,
    pure_python_stream_oracle,
)

DIR = Path(__file__).resolve().parent


# =========================================================================
# Program Builders (OS Service / Syscall Templates)
# =========================================================================
def build_scc_wcc_tx_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Shallow disconnected 6x(2x2) affine SCC clusters (r=12, K=24, K/R=2.0 < 4.0) + OCC KV tx."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for c in range(6):
        r0 = 2 + 2 * c
        r1 = r0 + 1
        k1 = (3 + c * 2 + version * 7 + salt * 11) | 1
        k2 = (5 + c * 4 + version * 13 + salt * 3) | 1
        b0_instrs.extend([
            (OP_MAC, r0, r1, k1),
            (OP_MAC, r1, r0, k2),
            (OP_ADDI, r0, 0, (17 + c + version + salt)),
            (OP_ADDI, r1, 0, (29 + c + version * 3)),
        ])
    b0_instrs.extend([
        (OP_ANDI, 14, 14, 0xFF),
        (OP_LOAD_IND, 15, 14, 0),
        (OP_ADD, 15, 2, 0),
        (OP_ADDI, 15, 0, (101 + version * 17 + salt)),
        (OP_STORE_IND, 14, 15, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_multi_scc_wcc_deep_tx_prog(prog_id: int, version: int = 1, salt: int = 0, n_rounds: int = 2) -> ProgramSpec:
    """Disconnected 6x(2x2) multi-round affine SCCs (r=12, K=24*n_rounds; n_rounds=2 -> K/R=4.0)."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        for c in range(6):
            r0 = 2 + 2 * c
            r1 = r0 + 1
            k1 = (3 + c * 2 + rd * 5 + version * 7 + salt * 11) | 1
            k2 = (5 + c * 4 + rd * 3 + version * 13 + salt * 3) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r0, k2),
                (OP_ADDI, r0, 0, (17 + c + rd * 7 + version + salt)),
                (OP_ADDI, r1, 0, (29 + c + rd * 11 + version * 3)),
            ])
    b0_instrs.extend([
        (OP_ANDI, 14, 14, 0xFF),
        (OP_LOAD_IND, 15, 14, 0),
        (OP_ADD, 15, 2, 0),
        (OP_ADD, 15, 6, 0),
        (OP_STORE_IND, 14, 15, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_deep_multi_scc_2x2_prog(prog_id: int, version: int = 1, salt: int = 0, n_clusters: int = 8, n_rounds: int = 3) -> ProgramSpec:
    """Deep disconnected 8x(2x2) affine SCCs (r=16, K=96, K/R=6.0 >= 4.0, r^2=256 > 192)."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        for c in range(n_clusters):
            r0 = 2 + 2 * c
            r1 = r0 + 1
            k1 = (3 + c * 2 + rd * 5 + version * 7 + salt * 11) | 1
            k2 = (5 + c * 4 + rd * 3 + version * 13 + salt * 3) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r0, k2),
                (OP_ADDI, r0, 0, (17 + c + rd * 7 + version + salt)),
                (OP_ADDI, r1, 0, (29 + c + rd * 11 + version * 3)),
            ])
    b0_instrs.extend([
        (OP_ANDI, 22, 22, 0xFF),
        (OP_LOAD_IND, 23, 22, 0),
        (OP_ADD, 23, 2, 0),
        (OP_ADD, 23, 8, 0),
        (OP_STORE_IND, 22, 23, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_2scc_rotation_prog(prog_id: int, version: int = 1, salt: int = 0, n_clusters: int = 8, n_rounds: int = 3) -> ProgramSpec:
    """Deep disconnected 8x(2x2) coupled rotation/SWAP 2-SCC chains (r=16, K=120, K/R=7.5 >= 4.0) + blind atomic commit.

    All 8 SCCs have n_out == 2: M3 (v9.5) stages every 2-SCC through S_tmp + memcpy copy-back,
    whereas M4 (v9.6) executes 100% of 2-SCCs register-resident in-place (zero S_tmp copy-back).
    """
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        for c in range(n_clusters):
            r0 = 2 + 2 * c
            r1 = r0 + 1
            k1 = (3 + c * 2 + rd * 5 + version * 7 + salt * 11) | 1
            k2 = (5 + c * 4 + rd * 3 + version * 13 + salt * 3) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_SWAP, r0, r1, 0),
                (OP_MAC, r1, r0, k2),
                (OP_ADDI, r0, 0, (17 + c + rd * 7 + version + salt)),
                (OP_ADDI, r1, 0, (29 + c + rd * 11 + version * 3)),
            ])
    b0_instrs.extend([
        (OP_ANDI, 22, 22, 0xFF),
        (OP_ATOMIC_ADD_IND, 22, 2, 0),
        (OP_ATOMIC_XOR_IND, 22, 10, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_deep_1scc_chain_affine_prog(prog_id: int, version: int = 1, salt: int = 0, n_regs: int = 16, n_rounds: int = 3) -> ProgramSpec:
    """Deep disconnected 1-SCC affine lanes (r=16, K=96, K/R=6.0 >= 4.0, r^2=256 > 192, sum(r_c^2)=16 <= 192)."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        for c in range(n_regs):
            r = 2 + c
            k1 = (3 + c * 2 + rd * 7 + version * 5 + salt * 3) | 1
            b0_instrs.extend([
                (OP_MULI, r, 0, k1),
                (OP_ADDI, r, 0, 19 + c * 3 + rd * 11 + version + salt),
            ])
    b0_instrs.extend([
        (OP_ANDI, 22, 22, 0xFF),
        (OP_LOAD_IND, 23, 22, 0),
        (OP_ADD, 23, 2, 0),
        (OP_ADD, 23, 10, 0),
        (OP_STORE_IND, 22, 23, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_multi_scc_cycle_prog(
    prog_id: int,
    version: int = 1,
    salt: int = 0,
    n_clusters: int = 6,
    cluster_dim: int = 2,
) -> ProgramSpec:
    """Affine LOOP_DEC cycle composed of disconnected 2x2 or 3x3 SCCs (r=12..15, K/R=2.0), unlocked by cycle-aware WCC."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    if cluster_dim == 2:
        for c in range(n_clusters):
            r0 = 2 + 2 * c
            r1 = r0 + 1
            k1 = (3 + c * 2 + version * 5 + salt * 7) | 1
            k2 = (5 + c * 4 + version * 11 + salt * 3) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r0, k2),
                (OP_ADDI, r0, 0, 11 + c * 3 + version + salt),
                (OP_ADDI, r1, 0, 19 + c * 5 + version * 2),
            ])
    else:
        for c in range(n_clusters):
            r0 = 2 + 3 * c
            r1 = r0 + 1
            r2 = r0 + 2
            k1 = (3 + c * 2 + version * 5 + salt * 7) | 1
            k2 = (5 + c * 4 + version * 7 + salt * 3) | 1
            k3 = (7 + c * 2 + version * 11 + salt * 5) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r2, k2),
                (OP_MAC, r2, r0, k3),
                (OP_ADDI, r0, 0, 13 + c * 3 + version + salt),
                (OP_ADDI, r1, 0, 23 + c * 5 + version * 2),
                (OP_ADDI, r2, 0, 31 + c * 7 + salt),
            ])
    b0 = BlockSpec(
        instrs=b0_instrs,
        term_kind=TERM_LOOP_DEC,
        cond_reg=0,
        target_true=0,
        target_false=1,
    )
    b1 = BlockSpec(
        instrs=[
            (OP_ANDI, 20, 20, 0xFF),
            (OP_ADD, 21, 2, 0),
            (OP_ADD, 21, 4, 0),
            (OP_ATOMIC_ADD_IND, 20, 21, 0),
        ],
        term_kind=TERM_HALT,
    )
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1], max_steps=96)


def build_scc_chain_tx_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Chained affine SCC cycles (1 connected component, r=11, K=25: r^2=121>50) + OCC KV tx."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for c in range(5):
        r0 = 2 + 2 * c
        r1 = r0 + 1
        r2 = r0 + 2
        b0_instrs.extend([
            (OP_MAC, r0, r1, (5 + c * 2 + version * 3 + salt) | 1),
            (OP_MAC, r1, r0, (7 + c * 2 + version * 5) | 1),
            (OP_ADD, r2, r0, 0),
            (OP_SUB, r1, r2, 0),
            (OP_ADDI, r0, 0, 19 + c + version),
        ])
    b0_instrs.extend([
        (OP_ANDI, 16, 16, 0xFF),
        (OP_LOAD_IND, 17, 16, 0),
        (OP_ADD, 17, 12, 0),
        (OP_ADDI, 17, 0, 53 + version * 7 + salt),
        (OP_STORE_IND, 16, 17, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_kv_postmem_br_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Memory read/write followed by branch on UNTAINTED register (flow-sensitive taint -> 0)."""
    b0 = BlockSpec(
        instrs=[
            (OP_ADDI, 2, 0, 11 + version + salt),
            (OP_MAC, 3, 2, 5),
            (OP_ANDI, 4, 4, 0xFF),
            (OP_LOAD_IND, 5, 4, 0),
            (OP_ADD, 5, 3, 0),
            (OP_STORE_IND, 4, 5, 0),
        ],
        term_kind=TERM_BRANCH_BIT,
        cond_reg=2,
        cond_shift=1,
        target_true=1,
        target_false=2,
    )
    b1 = BlockSpec(
        instrs=[
            (OP_MAC, 6, 3, 7 + version),
            (OP_ADDI, 6, 0, 31 + salt),
            (OP_ANDI, 7, 7, 0xFF),
            (OP_ATOMIC_ADD_IND, 7, 6, 0),
        ],
        term_kind=TERM_HALT,
    )
    b2 = BlockSpec(
        instrs=[
            (OP_MAC, 6, 2, 11 + version),
            (OP_ADDI, 6, 0, 43 + salt),
            (OP_ANDI, 7, 7, 0xFF),
            (OP_ATOMIC_XOR_IND, 7, 6, 0),
        ],
        term_kind=TERM_HALT,
    )
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1, b2], max_steps=6)


def build_kv_killed_taint_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Register loaded from memory then overwritten by LOADI before branch (taint killed -> 0)."""
    b0 = BlockSpec(
        instrs=[
            (OP_ANDI, 4, 4, 0xFF),
            (OP_LOAD_IND, 5, 4, 0),
            (OP_ADD, 6, 5, 0),
            (OP_STORE_IND, 4, 6, 0),
            (OP_LOADI, 5, 0, 42 + version + salt),
            (OP_ADD, 5, 2, 0),
        ],
        term_kind=TERM_BRANCH_BIT,
        cond_reg=5,
        cond_shift=2,
        target_true=1,
        target_false=2,
    )
    b1 = BlockSpec(instrs=[(OP_MULI, 8, 0, 9 + version * 2), (OP_ADDI, 8, 0, 17 + salt)], term_kind=TERM_HALT)
    b2 = BlockSpec(instrs=[(OP_MULI, 8, 0, 13 + version * 2), (OP_ADDI, 8, 0, 23 + salt)], term_kind=TERM_HALT)
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1, b2], max_steps=6)


def build_kv_tainted_br_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Genuine memory-tainted branch (must stay tainted and execute safely)."""
    b0 = BlockSpec(
        instrs=[
            (OP_ANDI, 4, 4, 0xFF),
            (OP_LOAD_IND, 5, 4, 0),
            (OP_ADDI, 5, 0, version + salt),
            (OP_STORE_IND, 4, 5, 0),
        ],
        term_kind=TERM_BRANCH_BIT,
        cond_reg=5,
        cond_shift=0,
        target_true=1,
        target_false=2,
    )
    b1 = BlockSpec(instrs=[(OP_ADDI, 6, 0, 7 + version), (OP_ATOMIC_ADD_IND, 4, 6, 0)], term_kind=TERM_HALT)
    b2 = BlockSpec(instrs=[(OP_ADDI, 6, 0, 13 + version), (OP_ATOMIC_XOR_IND, 4, 6, 0)], term_kind=TERM_HALT)
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1, b2], max_steps=6)


def build_atomic_ledger_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Blind commutative atomic ledger update + dense affine transform."""
    instrs: List[Tuple[int, int, int, int]] = []
    for k in range(4):
        r0 = 2 + 2 * k
        r1 = r0 + 1
        instrs.extend([
            (OP_MAC, r0, r1, (3 + 2 * k + version) | 1),
            (OP_SWAP, r0, r1, 0),
            (OP_ADDI, r0, 0, 5 + k + salt),
        ])
    instrs.extend([
        (OP_ANDI, 12, 12, 0xFF),
        (OP_ATOMIC_ADD_IND, 12, 2, 0),
        (OP_ANDI, 13, 13, 0xFF),
        (OP_ATOMIC_XOR_IND, 13, 4, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)


def build_loop_dyadic_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Counted affine loop (dyadic exponentiation eligible) + atomic writeback."""
    b0 = BlockSpec(
        instrs=[
            (OP_MAC, 2, 3, (3 + version * 2) | 1),
            (OP_MAC, 3, 2, (5 + salt * 2) | 1),
            (OP_ADDI, 2, 0, 7 + version),
            (OP_ADD, 4, 2, 0),
        ],
        term_kind=TERM_LOOP_DEC,
        cond_reg=0,
        target_true=0,
        target_false=1,
    )
    b1 = BlockSpec(instrs=[(OP_ANDI, 5, 5, 0xFF), (OP_ATOMIC_ADD_IND, 5, 4, 0)], term_kind=TERM_HALT)
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1], max_steps=32)


def build_cold_oneshot_prog(prog_id: int, salt: int) -> ProgramSpec:
    """One-shot cold utility program (v9.2..v9.6 parity template)."""
    instrs: List[Tuple[int, int, int, int]] = []
    for c in range(4):
        r0 = 2 + 2 * c
        r1 = r0 + 1
        instrs.extend([
            (OP_MAC, r0, r1, (3 + c * 2 + salt * 5) | 1),
            (OP_MAC, r1, r0, (7 + c * 2 + salt * 3) | 1),
            (OP_ADDI, r0, 0, 11 + c + salt),
        ])
    instrs.extend([
        (OP_ANDI, 14, 14, 0xFF),
        (OP_LOAD_IND, 15, 14, 0),
        (OP_XOR, 15, 2, 0),
        (OP_STORE_IND, 14, 15, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=1, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)


def build_fusible_affine_oneshot_prog(prog_id: int, salt: int, n_rounds: int = 8, version: int = 1) -> ProgramSpec:
    """Compact-subspace fusible affine program (r=4 dirty regs, K_affine = 4*n_rounds, r^2=16 <= 2*K)."""
    instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        k1 = (3 + rd * 2 + salt * 5 + version * 3) | 1
        k2 = (5 + rd * 4 + salt * 7 + version * 5) | 1
        instrs.extend([
            (OP_MAC, 2, 3, k1),
            (OP_MAC, 3, 4, k2),
            (OP_ADD, 4, 5, 0),
            (OP_ADDI, 5, 0, 13 + rd + salt * 3 + version),
        ])
    instrs.extend([
        (OP_XORI, 6, 0, 0x55AA + salt + version),
        (OP_OR, 6, 2, 0),
        (OP_AND, 6, 3, 0),
        (OP_ANDI, 14, 14, 0xFF),
        (OP_LOAD_IND, 15, 14, 0),
        (OP_XOR, 15, 6, 0),
        (OP_STORE_IND, 14, 15, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(instrs, TERM_HALT)], max_steps=4)


# =========================================================================
# Multi-Program OS Stream Generators (12 from v9.5 + 3 new v9.6 Workloads)
# =========================================================================
@dataclass
class StreamCase:
    name: str
    desc: str
    programs: List[ProgramSpec]
    dispatches: List[DispatchSpec]
    mem_words: int
    mem_seed: int


def _make_init_pc(B: int) -> List[int]:
    return [0] * B


def _make_loop_cnt(B: int, seed: int, lo: int = 4, hi: int = 12) -> List[int]:
    rng = random.Random(seed)
    return [rng.randint(lo, hi) for _ in range(B)]


def make_stream_hot_zipf_scc(n_dispatches: int = 64, B: int = 256, mem_words: int = 256) -> StreamCase:
    progs = [
        build_scc_wcc_tx_prog(100, version=1, salt=1),
        build_scc_chain_tx_prog(101, version=1, salt=2),
        build_kv_postmem_br_prog(102, version=1, salt=3),
        build_kv_killed_taint_prog(103, version=1, salt=4),
    ]
    rng = random.Random(9101)
    weights = [0.45, 0.25, 0.18, 0.12]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 1000 + i * 17)
        for i in range(n_dispatches)
    ]
    return StreamCase("stream_hot_zipf_scc", "4 hot SCC+OCC services, Zipfian dispatch", progs, dispatches, mem_words, 9101)


def make_stream_mixed_syscalls(n_dispatches: int = 64, B: int = 256, mem_words: int = 256) -> StreamCase:
    progs = [
        build_scc_wcc_tx_prog(200, 1, 1),
        build_scc_chain_tx_prog(201, 1, 2),
        build_kv_postmem_br_prog(202, 1, 3),
        build_kv_killed_taint_prog(203, 1, 4),
        build_atomic_ledger_prog(204, 1, 5),
        build_loop_dyadic_prog(205, 1, 6),
        build_kv_tainted_br_prog(206, 1, 7),
        build_scc_wcc_tx_prog(207, 1, 8),
    ]
    rng = random.Random(9102)
    weights = [0.24, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05]
    dispatches: List[DispatchSpec] = []
    for i in range(n_dispatches):
        idx = rng.choices(range(len(progs)), weights=weights, k=1)[0]
        lc = _make_loop_cnt(B, 2000 + i) if idx == 5 else None
        dispatches.append(DispatchSpec(idx, _make_init_pc(B), lc, 2000 + i * 19))
    return StreamCase("stream_mixed_syscalls", "8 diverse OS services, L1+L2 active", progs, dispatches, mem_words, 9102)


def make_stream_scan_thrash(n_cycles: int = 8, B: int = 128, mem_words: int = 256) -> StreamCase:
    hot_progs = [
        build_scc_wcc_tx_prog(300, 1, 1),
        build_scc_chain_tx_prog(301, 1, 2),
        build_kv_postmem_br_prog(302, 1, 3),
        build_kv_killed_taint_prog(303, 1, 4),
    ]
    cold_progs = [build_cold_oneshot_prog(1000 + k, salt=k + 1) for k in range(n_cycles * 4)]
    progs = hot_progs + cold_progs
    dispatches: List[DispatchSpec] = []
    seed = 3000
    for _ in range(2):
        for h in range(4):
            dispatches.append(DispatchSpec(h, _make_init_pc(B), None, seed))
            seed += 13
    cold_cursor = 0
    for _ in range(n_cycles):
        for _ in range(4):
            dispatches.append(DispatchSpec(4 + cold_cursor, _make_init_pc(B), None, seed))
            cold_cursor += 1
            seed += 13
        for h in range(4):
            dispatches.append(DispatchSpec(h, _make_init_pc(B), None, seed))
            seed += 13
    return StreamCase("stream_scan_thrash", "4 hot SCC services + 32 one-shot cold scans", progs, dispatches, mem_words, 9103)


def make_stream_hotpatch_churn(n_epochs: int = 4, B: int = 256, mem_words: int = 256) -> StreamCase:
    progs: List[ProgramSpec] = []
    for ep in range(1, n_epochs + 1):
        progs.append(build_scc_wcc_tx_prog(400, version=ep, salt=ep))
        progs.append(build_scc_chain_tx_prog(401, version=ep, salt=ep))
        progs.append(build_kv_postmem_br_prog(402, version=ep, salt=ep))
        progs.append(build_kv_killed_taint_prog(403, version=ep, salt=ep))
    dispatches: List[DispatchSpec] = []
    seed = 4000
    for ep in range(n_epochs):
        base = ep * 4
        for _ in range(4):
            for h in range(4):
                dispatches.append(DispatchSpec(base + h, _make_init_pc(B), None, seed))
                seed += 23
    return StreamCase("stream_hotpatch_churn", "4 hot services with 4 live version-epoch hot-patches", progs, dispatches, mem_words, 9104)


def make_stream_small_batch_burst(n_dispatches: int = 96, B: int = 64, mem_words: int = 256) -> StreamCase:
    progs = [
        build_scc_wcc_tx_prog(500, 1, 1),
        build_scc_chain_tx_prog(501, 1, 2),
        build_kv_postmem_br_prog(502, 1, 3),
        build_atomic_ledger_prog(503, 1, 4),
    ]
    rng = random.Random(9105)
    dispatches = [
        DispatchSpec(rng.randint(0, 3), _make_init_pc(B), None, 5000 + i * 11)
        for i in range(n_dispatches)
    ]
    return StreamCase("stream_small_batch_burst", "96 high-frequency B=64 syscall dispatches", progs, dispatches, mem_words, 9105)


def make_stream_large_batch_compute(n_dispatches: int = 24, B: int = 1024, mem_words: int = 256) -> StreamCase:
    progs = [
        build_scc_wcc_tx_prog(600, 1, 1),
        build_scc_chain_tx_prog(601, 1, 2),
        build_kv_postmem_br_prog(602, 1, 3),
        build_kv_killed_taint_prog(603, 1, 4),
    ]
    dispatches = [
        DispatchSpec(i % 4, _make_init_pc(B), None, 6000 + i * 29)
        for i in range(n_dispatches)
    ]
    return StreamCase("stream_large_batch_compute", "24 compute-heavy B=1024 dispatches", progs, dispatches, mem_words, 9106)


def make_stream_mixed_batch_regime(
    n_rounds: int = 4,
    batch_sizes: Sequence[int] = (64, 128, 256, 512, 1024),
    mem_words: int = 256,
    mem_seed: int = 9207,
) -> StreamCase:
    hot_progs = [
        build_scc_wcc_tx_prog(700, 1, 1),
        build_scc_chain_tx_prog(701, 1, 2),
        build_kv_tainted_br_prog(702, 1, 3),
        build_kv_postmem_br_prog(703, 1, 4),
    ]
    n_cold = n_rounds * 3
    cold_progs = [build_cold_oneshot_prog(2000 + k, salt=k + 1) for k in range(n_cold)]
    progs = hot_progs + cold_progs
    rng = random.Random(mem_seed)
    dispatches: List[DispatchSpec] = []
    seed = 7000
    cold_idx = 0
    for r in range(n_rounds):
        for bi, B in enumerate(batch_sizes):
            h = (r + bi) % 4
            dispatches.append(DispatchSpec(h, _make_init_pc(B), None, seed))
            seed += 31
        for cb in (batch_sizes[0], batch_sizes[1], batch_sizes[-1]):
            dispatches.append(DispatchSpec(4 + cold_idx, _make_init_pc(cb), None, seed))
            cold_idx += 1
            seed += 31
        B_rand = rng.choice(list(batch_sizes))
        dispatches.append(DispatchSpec(rng.randint(0, 3), _make_init_pc(B_rand), None, seed))
        seed += 31
    return StreamCase(
        "stream_mixed_batch_regime",
        "Mixed B=64..1024 stream exercising max_B pre-sized WaveArena + cost-model JIT",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_deep_cold_scans(
    n_rounds: int = 6,
    mem_words: int = 256,
    mem_seed: int = 9308,
) -> StreamCase:
    hot_progs = [
        build_fusible_affine_oneshot_prog(800, salt=1, n_rounds=8),
        build_scc_wcc_tx_prog(801, 1, 2),
        build_kv_postmem_br_prog(802, 1, 3),
        build_kv_killed_taint_prog(803, 1, 4),
    ]
    cold_progs: List[ProgramSpec] = []
    dispatches: List[DispatchSpec] = []
    rng = random.Random(mem_seed)
    seed = 8000
    for _ in range(2):
        for h in range(4):
            dispatches.append(DispatchSpec(h, _make_init_pc(128), None, seed))
            seed += 17
    for rd in range(n_rounds):
        p_hi32 = build_fusible_affine_oneshot_prog(3000 + rd * 4 + 0, salt=rd * 7 + 1, n_rounds=12)
        idx0 = len(hot_progs) + len(cold_progs)
        cold_progs.append(p_hi32)
        dispatches.append(DispatchSpec(idx0, _make_init_pc(32), None, seed))
        seed += 17

        p_hi64 = build_fusible_affine_oneshot_prog(3000 + rd * 4 + 1, salt=rd * 7 + 2, n_rounds=6)
        idx1 = len(hot_progs) + len(cold_progs)
        cold_progs.append(p_hi64)
        dispatches.append(DispatchSpec(idx1, _make_init_pc(64), None, seed))
        seed += 17

        p_m128 = build_fusible_affine_oneshot_prog(3000 + rd * 4 + 2, salt=rd * 7 + 3, n_rounds=6)
        idx2 = len(hot_progs) + len(cold_progs)
        cold_progs.append(p_m128)
        dispatches.append(DispatchSpec(idx2, _make_init_pc(128), None, seed))
        seed += 17

        p_s256 = build_fusible_affine_oneshot_prog(3000 + rd * 4 + 3, salt=rd * 7 + 4, n_rounds=4)
        idx3 = len(hot_progs) + len(cold_progs)
        cold_progs.append(p_s256)
        dispatches.append(DispatchSpec(idx3, _make_init_pc(256), None, seed))
        seed += 17

        for _ in range(3):
            h = rng.choices([0, 1, 2, 3], weights=[0.45, 0.25, 0.18, 0.12], k=1)[0]
            B_h = rng.choice([64, 128, 256])
            dispatches.append(DispatchSpec(h, _make_init_pc(B_h), None, seed))
            seed += 17

    progs = hot_progs + cold_progs
    return StreamCase(
        "stream_deep_cold_scans",
        "High-K_affine cold scans at B=32..64 (Tier-0) + medium/short cold scans at B=128..256 (Direct Tier-1) + hot Zipf",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_multi_scc_wcc_tx(
    n_dispatches: int = 64,
    B: int = 256,
    mem_words: int = 256,
    mem_seed: int = 9409,
) -> StreamCase:
    progs = [
        build_scc_wcc_tx_prog(900, version=1, salt=1),
        build_multi_scc_wcc_deep_tx_prog(901, version=1, salt=2, n_rounds=2),
        build_scc_wcc_tx_prog(902, version=1, salt=3),
        build_multi_scc_wcc_deep_tx_prog(903, version=1, salt=4, n_rounds=2),
    ]
    rng = random.Random(mem_seed)
    weights = [0.30, 0.30, 0.20, 0.20]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 9000 + i * 17)
        for i in range(n_dispatches)
    ]
    return StreamCase(
        "stream_multi_scc_wcc_tx",
        "Disconnected 6x(2x2) multi-SCC transaction blocks (r=12, K=24..48) testing depth-aware WCC gate",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_multi_scc_cycle_burst(
    n_dispatches: int = 48,
    B: int = 256,
    mem_words: int = 256,
    mem_seed: int = 9410,
) -> StreamCase:
    hot_progs = [
        build_multi_scc_cycle_prog(950, version=1, salt=1, n_clusters=6, cluster_dim=2),
        build_multi_scc_cycle_prog(951, version=1, salt=2, n_clusters=5, cluster_dim=3),
        build_multi_scc_cycle_prog(952, version=1, salt=3, n_clusters=6, cluster_dim=2),
        build_multi_scc_cycle_prog(953, version=1, salt=4, n_clusters=4, cluster_dim=3),
    ]
    n_cold = max(4, n_dispatches // 4)
    cold_progs = [
        build_multi_scc_cycle_prog(
            4000 + k,
            version=1,
            salt=k + 1,
            n_clusters=6 if (k % 2 == 0) else 5,
            cluster_dim=2 if (k % 2 == 0) else 3,
        )
        for k in range(n_cold)
    ]
    progs = hot_progs + cold_progs
    rng = random.Random(mem_seed)
    dispatches: List[DispatchSpec] = []
    cold_cursor = 0
    for i in range(n_dispatches):
        if i % 4 == 3 and cold_cursor < n_cold:
            idx = len(hot_progs) + cold_cursor
            cold_cursor += 1
        else:
            idx = rng.choices([0, 1, 2, 3], weights=[0.35, 0.25, 0.20, 0.20], k=1)[0]
        lc = _make_loop_cnt(B, 9500 + i * 13, lo=16, hi=64)
        dispatches.append(DispatchSpec(idx, _make_init_pc(B), lc, 9600 + i * 23))
    return StreamCase(
        "stream_multi_scc_cycle_burst",
        "Disconnected 4..6-cluster 2x2/3x3 affine LOOP_DEC cycles (r=12..15) testing cycle-unlocked WCC + block-diagonal dyadic squaring",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_deep_multi_scc_affine(
    n_dispatches: int = 64,
    B: int = 256,
    mem_words: int = 256,
    mem_seed: int = 9511,
) -> StreamCase:
    progs = [
        build_deep_1scc_chain_affine_prog(960, version=1, salt=1, n_regs=16, n_rounds=3),
        build_deep_multi_scc_2x2_prog(961, version=1, salt=2, n_clusters=8, n_rounds=3),
        build_deep_1scc_chain_affine_prog(962, version=1, salt=3, n_regs=16, n_rounds=3),
        build_deep_multi_scc_2x2_prog(963, version=1, salt=4, n_clusters=8, n_rounds=3),
    ]
    rng = random.Random(mem_seed)
    weights = [0.35, 0.25, 0.25, 0.15]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 9700 + i * 19)
        for i in range(n_dispatches)
    ]
    return StreamCase(
        "stream_deep_multi_scc_affine",
        "Deep non-cycle disconnected multi-SCC affine blocks (r=16, K=96, K/R=6.0) testing depth-aware WCC + in-place 1/2-SCC",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_rapid_hotpatch_churn(
    n_churn_epochs: int = 12,
    B: int = 64,
    mem_words: int = 256,
    mem_seed: int = 9512,
) -> StreamCase:
    progs: List[ProgramSpec] = []
    for ep in range(1, n_churn_epochs + 2):
        for h in range(4):
            progs.append(build_fusible_affine_oneshot_prog(980 + h, salt=ep * 7 + h, n_rounds=6, version=ep))
    dispatches: List[DispatchSpec] = []
    seed = 9800
    for _ in range(3):
        for h in range(4):
            dispatches.append(DispatchSpec(h, _make_init_pc(B), None, seed))
            seed += 17
    for ep in range(1, n_churn_epochs + 1):
        base = ep * 4
        for h in range(4):
            dispatches.append(DispatchSpec(base + h, _make_init_pc(B), None, seed))
            seed += 17
    return StreamCase(
        "stream_rapid_hotpatch_churn",
        "Rapid 1-shot version churn at B=64 testing hysteresis + 2-bit churn-epoch Sticky-Tier-1 protection",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_2scc_rotation_deep(
    n_dispatches: int = 64,
    B: int = 512,
    mem_words: int = 256,
    mem_seed: int = 9613,
) -> StreamCase:
    """13th stream (v9.6 Innovation A): Deep multi-component 2-SCC coupled rotations / SWAP chains.

    100% of SCCs are size-2 coupled pairs (8 clusters per service). M3 (v9.5) stages every 2-SCC through S_tmp
    and memcpy copy-back, whereas M4 (v9.6) executes all 2-SCCs register-resident in-place (zero S_tmp copy-back).
    """
    progs = [
        build_2scc_rotation_prog(970, version=1, salt=1, n_clusters=8, n_rounds=3),
        build_2scc_rotation_prog(971, version=1, salt=2, n_clusters=8, n_rounds=3),
        build_2scc_rotation_prog(972, version=1, salt=3, n_clusters=8, n_rounds=3),
        build_2scc_rotation_prog(973, version=1, salt=4, n_clusters=8, n_rounds=3),
    ]
    rng = random.Random(mem_seed)
    weights = [0.35, 0.25, 0.22, 0.18]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 96130 + i * 23)
        for i in range(n_dispatches)
    ]
    return StreamCase(
        "stream_2scc_rotation_deep",
        "Deep 8x(2x2) coupled rotation/SWAP 2-SCC chains where Innovation A eliminates 100% of S_tmp copy-backs",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_rolling_deploy_churn(
    n_waves: int = 4,
    B: int = 64,
    mem_words: int = 256,
    mem_seed: int = 9614,
) -> StreamCase:
    """14th stream (v9.6 Innovation B): Multi-program rolling version bumps across 4 hot programs after warmup.

    Each wave warms all 4 hot services (3 dispatches each -> Tier-1 with prev_hits=2) then rolls a 1-shot
    version bump across all 4 services. M3 (v9.5) pays 4 wasted Sticky-Tier-1 recompiles per wave, while
    M4 (v9.6) 2-bit churn-epoch suppresses bumps 2..4 (and subsequent rapid waves) onto fast AVX-512DQ Tier-0.
    """
    progs: List[ProgramSpec] = []
    dispatches: List[DispatchSpec] = []
    seed = 96140
    ver = 1
    for _ in range(n_waves):
        warm_base = len(progs)
        for h in range(4):
            progs.append(build_fusible_affine_oneshot_prog(990 + h, salt=ver * 7 + h, n_rounds=6, version=ver))
        for _ in range(3):
            for h in range(4):
                dispatches.append(DispatchSpec(warm_base + h, _make_init_pc(B), None, seed))
                seed += 17
        ver += 1
        bump_base = len(progs)
        for h in range(4):
            progs.append(build_fusible_affine_oneshot_prog(990 + h, salt=ver * 7 + h, n_rounds=6, version=ver))
        for h in range(4):
            dispatches.append(DispatchSpec(bump_base + h, _make_init_pc(B), None, seed))
            seed += 17
        ver += 1
    return StreamCase(
        "stream_rolling_deploy_churn",
        "Multi-program rolling version bumps across 4 hot services after warmup testing 2-bit churn-epoch suppression",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_pow2_cycle_burst(
    n_dispatches: int = 48,
    B: int = 128,
    mem_words: int = 256,
    mem_seed: int = 9615,
) -> StreamCase:
    """15th stream (v9.6 Innovation C): Power-of-2 trip counts (T=32, 64) across cold/versioned cyclic programs.

    M3 (v9.5) eagerly builds Tarjan SCC plans for all 6..7 dyadic power bits, whereas M4 (v9.6) lazily
    materializes only the single set bit (skipping 83..86% of Tarjan SCC builds).
    """
    progs: List[ProgramSpec] = []
    dispatches: List[DispatchSpec] = []
    n_progs = max(8, n_dispatches // 2)
    for k in range(n_progs):
        progs.append(
            build_multi_scc_cycle_prog(
                5000 + k,
                version=1,
                salt=k + 1,
                n_clusters=6 if (k % 2 == 0) else 5,
                cluster_dim=2 if (k % 2 == 0) else 3,
            )
        )
    for i in range(n_dispatches):
        idx = i % n_progs
        trip = 32 if (i % 2 == 0) else 64
        dispatches.append(DispatchSpec(idx, _make_init_pc(B), [trip] * B, 96150 + i * 29))
    return StreamCase(
        "stream_pow2_cycle_burst",
        "Power-of-2 trip counts (T=32, 64) across cold/versioned cyclic programs skipping ~84% of Tarjan SCC builds",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def build_benchmark_streams() -> List[StreamCase]:
    return [
        make_stream_hot_zipf_scc(),
        make_stream_mixed_syscalls(),
        make_stream_scan_thrash(),
        make_stream_hotpatch_churn(),
        make_stream_small_batch_burst(),
        make_stream_large_batch_compute(),
        make_stream_mixed_batch_regime(),
        make_stream_deep_cold_scans(),
        make_stream_multi_scc_wcc_tx(),
        make_stream_multi_scc_cycle_burst(),
        make_stream_deep_multi_scc_affine(),
        make_stream_rapid_hotpatch_churn(),
        make_stream_2scc_rotation_deep(),
        make_stream_rolling_deploy_churn(),
        make_stream_pow2_cycle_burst(),
    ]


# =========================================================================
# Paired AB/BA Benchmark Runner
# =========================================================================
def _wilcoxon_sign_p(wins: int, n: int) -> float:
    if n <= 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def run_paired_stream_benchmark(
    streams: Sequence[StreamCase],
    *,
    reps: int = 9,
    tier: str = "native",
    verify_oracle: bool = True,
) -> List[Dict[str, object]]:
    pol_default = default_policy()
    rows: List[Dict[str, object]] = []

    for sc in streams:
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        if verify_oracle:
            exp_sx, exp_mx = pure_python_stream_oracle(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)
        else:
            exp_sx, exp_mx = None, None

        mode_meta: Dict[int, GnoV96StreamResultC] = {}
        for m in (
            MODE_M0_SCALAR_SERIAL,
            MODE_M1_V90_UNIFIED_NOCACHE,
            MODE_M2_V93_COSTMODEL_JIT,
            MODE_M3_V95_DEPTH_WCC,
            MODE_M4_V96_REG2SCC_EPOCH,
        ):
            res = ps.run(m, policy=pol_default, tier=tier)
            if exp_sx is not None and (res.stream_xor_64 != exp_sx or res.final_mem_xor_64 != exp_mx):
                raise AssertionError(
                    f"Bit-exact mismatch on {sc.name} mode={m}: "
                    f"got ({res.stream_xor_64:#x}, {res.final_mem_xor_64:#x}) "
                    f"expected ({exp_sx:#x}, {exp_mx:#x})"
                )
            mode_meta[m] = res

        times: Dict[int, List[float]] = {m: [] for m in range(5)}
        compile_times: Dict[int, List[float]] = {m: [] for m in range(5)}
        order_fwd = [0, 1, 2, 3, 4]
        order_rev = [4, 3, 2, 1, 0]
        for r in range(reps):
            order = order_fwd if (r % 2 == 0) else order_rev
            for m in order:
                res = ps.run(m, policy=pol_default, tier=tier)
                times[m].append(res.total_us)
                compile_times[m].append(res.compile_us)

        med = {m: statistics.median(times[m]) for m in range(5)}
        comp_med = {m: statistics.median(compile_times[m]) for m in range(5)}

        m4_beats_m1 = sum(1 for a, b in zip(times[4], times[1]) if a < b)
        m4_beats_m2 = sum(1 for a, b in zip(times[4], times[2]) if a < b)
        m4_beats_m3 = sum(1 for a, b in zip(times[4], times[3]) if a < b)

        bsizes = [len(d.init_pc) for d in sc.dispatches]
        b_label = str(bsizes[0]) if min(bsizes) == max(bsizes) else f"{min(bsizes)}..{max(bsizes)}"

        r2, r3, r4 = mode_meta[2], mode_meta[3], mode_meta[4]
        mac_ratio = (
            round(r4.cycle_power_macs_monolithic / r4.cycle_power_macs_wcc, 2)
            if r4.cycle_power_macs_wcc > 0
            else 1.0
        )
        rows.append({
            "stream": sc.name,
            "n_dispatches": len(sc.dispatches),
            "batch_size": b_label,
            "m0_scalar_us": round(med[0], 2),
            "m1_v90_unified_us": round(med[1], 2),
            "m2_v93_costmodel_us": round(med[2], 2),
            "m3_v95_depth_wcc_us": round(med[3], 2),
            "m4_v96_reg2scc_us": round(med[4], 2),
            "m2_compile_us": round(comp_med[2], 2),
            "m3_compile_us": round(comp_med[3], 2),
            "m4_compile_us": round(comp_med[4], 2),
            "speedup_m4_vs_m0": round(med[0] / med[4], 3),
            "speedup_m4_vs_m1": round(med[1] / med[4], 3),
            "speedup_m4_vs_m2": round(med[2] / med[4], 3),
            "speedup_m4_vs_m3": round(med[3] / med[4], 3),
            "m4_vs_m1_wins": f"{m4_beats_m1}/{reps}",
            "p_m4_vs_m1": round(_wilcoxon_sign_p(m4_beats_m1, reps), 5),
            "m4_vs_m2_wins": f"{m4_beats_m2}/{reps}",
            "p_m4_vs_m2": round(_wilcoxon_sign_p(m4_beats_m2, reps), 5),
            "m4_vs_m3_wins": f"{m4_beats_m3}/{reps}",
            "p_m4_vs_m3": round(_wilcoxon_sign_p(m4_beats_m3, reps), 5),
            "m2_allocs": r2.workspace_allocs,
            "m3_allocs": r3.workspace_allocs,
            "m4_allocs": r4.workspace_allocs,
            "m4_tier0": r4.tier0_compiles,
            "m4_tier1_upg": r4.tier1_upgrades,
            "m4_tier1_dir": r4.tier1_direct_compiles,
            "m4_wcc_fusions": r4.wcc_relaxed_fusions,
            "m4_wcc_depth_rej": r4.wcc_depth_rejected,
            "m4_wcc_cyc_unlock": r4.wcc_cycle_unlocked,
            "m4_sticky_t1": r4.sticky_tier1_recompiles,
            "m4_sticky_churn_skip": r4.sticky_churn_skipped,
            "m4_churn_epoch_sup": r4.churn_epoch_suppressed,
            "m4_inplace_1scc_ops": r4.scc_inplace_1reg_ops,
            "m4_inplace_2scc_ops": r4.scc_inplace_2reg_ops,
            "m4_tmp_copy_saved": r4.scc_tmp_copyback_saved,
            "m4_cyc_scc_built": r4.cycle_scc_bits_built,
            "m4_cyc_scc_skipped": r4.cycle_scc_bits_skipped,
            "m4_cyc_mac_red": mac_ratio,
            "avx512": r4.avx512_active,
        })
    return rows


def write_stream_csv(rows: Sequence[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# =========================================================================
# Separated Train (7) vs. Held-Out Test (8) Policy Search (6 Methods, budget=16)
# =========================================================================
def _build_train_test_streams() -> Tuple[List[StreamCase], List[StreamCase]]:
    train = [
        make_stream_hot_zipf_scc(n_dispatches=48, B=192, mem_words=256),
        make_stream_mixed_syscalls(n_dispatches=48, B=192, mem_words=256),
        make_stream_scan_thrash(n_cycles=6, B=128, mem_words=256),
        make_stream_small_batch_burst(n_dispatches=64, B=64, mem_words=256),
        make_stream_multi_scc_wcc_tx(n_dispatches=48, B=192, mem_words=256, mem_seed=9655),
        make_stream_deep_multi_scc_affine(n_dispatches=48, B=192, mem_words=256, mem_seed=9656),
        make_stream_2scc_rotation_deep(n_dispatches=48, B=256, mem_words=256, mem_seed=9657),
    ]
    test = [
        make_stream_hotpatch_churn(n_epochs=4, B=192, mem_words=256),
        make_stream_deep_cold_scans(n_rounds=6, mem_words=256, mem_seed=9688),
        make_stream_mixed_batch_regime(n_rounds=3, batch_sizes=(64, 128, 256, 512, 1024), mem_words=256, mem_seed=9699),
        make_stream_large_batch_compute(n_dispatches=16, B=512, mem_words=256),
        make_stream_multi_scc_cycle_burst(n_dispatches=32, B=192, mem_words=256, mem_seed=9677),
        make_stream_rapid_hotpatch_churn(n_churn_epochs=10, B=64, mem_words=256, mem_seed=9678),
        make_stream_rolling_deploy_churn(n_waves=4, B=64, mem_words=256, mem_seed=9679),
        make_stream_pow2_cycle_burst(n_dispatches=32, B=128, mem_words=256, mem_seed=9680),
    ]
    return train, test


SEARCH_SPACE = {
    "cold_scc_bk_thresh": [1024, 2048, 3072, 4096],
    "cold_scc_min_b": [32, 64, 128],
    "wcc_cost_budget_milli": [1500, 2000, 3000],
    "wcc_min_depth_milli": [3000, 4000, 5000, 6000],
    "sticky_min_prev_hits": [1, 2, 3],
    "churn_epoch_thresh": [1, 2, 3],
    "churn_cool_hits": [4, 8, 12, 16],
    "init_window_permille": [350, 500, 750],
    "indep_window_permille": [750, 1000],
    "indep_shrink_permille": [350, 400, 500],
    "headroom_permille": [1300, 1500, 1800],
    "l1_cap": [4, 8],
    "l2_cap": [12, 16, 24],
    "promote_hits": [2, 3],
}


def _policy_from_cfg(cfg: Tuple[int, ...]) -> GnoV96PolicyC:
    bkt, minb, wcc_b, wcc_d, st_h, ce_t, ce_c, iwp, indwp, isp, hp, l1, l2, ph = cfg
    return default_policy(
        cold_scc_bk_thresh=bkt,
        cold_scc_min_b=minb,
        wcc_cost_budget_milli=wcc_b,
        wcc_min_depth_milli=wcc_d,
        sticky_min_prev_hits=st_h,
        churn_epoch_thresh=ce_t,
        churn_cool_hits=ce_c,
        init_window_permille=iwp,
        indep_window_permille=indwp,
        indep_shrink_permille=isp,
        headroom_permille=hp,
        l1_cap=l1,
        l2_cap=l2,
        promote_hits=ph,
    )


def _sample_cfg(rng: random.Random) -> Tuple[int, ...]:
    return tuple(rng.choice(SEARCH_SPACE[k]) for k in SEARCH_SPACE)


def _mutate_cfg(cfg: Tuple[int, ...], rng: random.Random) -> Tuple[int, ...]:
    keys = list(SEARCH_SPACE.keys())
    out = list(cfg)
    for _ in range(rng.randint(1, 2)):
        idx = rng.randrange(len(keys))
        out[idx] = rng.choice(SEARCH_SPACE[keys[idx]])
    return tuple(out)


def _eval_suite(
    prepared: Sequence[PreparedStream],
    baselines: Sequence[float],
    mode: int,
    pol: GnoV96PolicyC,
    reps: int = 3,
    tier: str = "native",
) -> Tuple[float, float, float]:
    us_list: List[float] = []
    sp_list: List[float] = []
    for ps, base_us in zip(prepared, baselines):
        vals = [ps.run(mode, policy=pol, tier=tier).total_us for _ in range(reps)]
        m = statistics.median(vals)
        us_list.append(m)
        sp_list.append(base_us / m)
    gm_us = math.exp(sum(math.log(x) for x in us_list) / len(us_list))
    gm_sp = math.exp(sum(math.log(x) for x in sp_list) / len(sp_list))
    return gm_us, gm_sp, min(sp_list)


def _record_search_row(
    method: str,
    budget: int,
    cfg_str: str,
    tr_us: float,
    tr_sp: float,
    tr_w: float,
    te_us: float,
    te_sp: float,
    te_w: float,
) -> Dict[str, object]:
    return {
        "method": method,
        "budget": budget,
        "cfg": cfg_str,
        "train_geomean_us": round(tr_us, 2),
        "train_geomean_vs_m0": round(tr_sp, 3),
        "train_worst_vs_m0": round(tr_w, 3),
        "test_geomean_us": round(te_us, 2),
        "test_geomean_vs_m0": round(te_sp, 3),
        "test_worst_vs_m0": round(te_w, 3),
    }


def run_policy_search_compare(budget: int = 16, tier: str = "native") -> List[Dict[str, object]]:
    train_cases, test_cases = _build_train_test_streams()
    train_ps = [PreparedStream(s.programs, s.dispatches, s.mem_words, s.mem_seed) for s in train_cases]
    test_ps = [PreparedStream(s.programs, s.dispatches, s.mem_words, s.mem_seed) for s in test_cases]

    pol_def = default_policy()
    train_m0 = [statistics.median(ps.run(MODE_M0_SCALAR_SERIAL, policy=pol_def, tier=tier).total_us for _ in range(3)) for ps in train_ps]
    test_m0 = [statistics.median(ps.run(MODE_M0_SCALAR_SERIAL, policy=pol_def, tier=tier).total_us for _ in range(5)) for ps in test_ps]

    results: List[Dict[str, object]] = []
    def_cfg = (2048, 64, 2000, 4000, 2, 2, 8, 500, 1000, 400, 1500, 4, 16, 2)

    # 1. v93_default (M2)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M2_V93_COSTMODEL_JIT, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M2_V93_COSTMODEL_JIT, pol_def, reps=5, tier=tier)
    results.append(_record_search_row("v93_default", 0, "M2_default", tr_us, tr_sp, tr_w, te_us, te_sp, te_w))

    # 2. v95_default (M3)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M3_V95_DEPTH_WCC, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M3_V95_DEPTH_WCC, pol_def, reps=5, tier=tier)
    results.append(_record_search_row("v95_default", 0, "M3_default", tr_us, tr_sp, tr_w, te_us, te_sp, te_w))

    # 3. v96_default (M4)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M4_V96_REG2SCC_EPOCH, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V96_REG2SCC_EPOCH, pol_def, reps=5, tier=tier)
    results.append(_record_search_row("v96_default", 0, str(def_cfg), tr_us, tr_sp, tr_w, te_us, te_sp, te_w))

    # 4. random_b16 (M4, equal budget=16, maximizing train_geomean_vs_m0)
    rng_r = random.Random(9611)
    best_r = (-1.0, 1e18, 0.0, def_cfg)
    for _ in range(budget):
        cfg = _sample_cfg(rng_r)
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(cfg), reps=3, tier=tier)
        if sp > best_r[0]:
            best_r = (sp, u, w, cfg)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(best_r[3]), reps=5, tier=tier)
    results.append(_record_search_row(f"random_b{budget}", budget, str(best_r[3]), best_r[1], best_r[0], best_r[2], te_us, te_sp, te_w))

    # 5. evo_geomean_b16 (M4, equal budget=16, maximizing train_geomean_vs_m0)
    rng_e = random.Random(9612)
    pop_g: List[Tuple[float, float, float, Tuple[int, ...]]] = []
    for cfg in [def_cfg] + [_sample_cfg(rng_e) for _ in range(min(5, budget - 1))]:
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(cfg), reps=3, tier=tier)
        pop_g.append((sp, u, w, cfg))
    while len(pop_g) < budget:
        pop_g.sort(key=lambda x: x[0], reverse=True)
        parent = pop_g[rng_e.randrange(min(3, len(pop_g)))][3]
        child = _mutate_cfg(parent, rng_e)
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(child), reps=3, tier=tier)
        pop_g.append((sp, u, w, child))
    pop_g.sort(key=lambda x: x[0], reverse=True)
    bg_sp, bg_u, bg_w, bg_cfg = pop_g[0]
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(bg_cfg), reps=5, tier=tier)
    results.append(_record_search_row(f"evo_geomean_b{budget}", budget, str(bg_cfg), bg_u, bg_sp, bg_w, te_us, te_sp, te_w))

    # 6. evo_cvar_b16 (M4, equal budget=16, maximizing 0.7 * train_geomean_vs_m0 + 0.3 * train_worst_vs_m0)
    rng_c = random.Random(9613)
    pop_c: List[Tuple[float, float, float, float, Tuple[int, ...]]] = []
    for cfg in [def_cfg] + [_sample_cfg(rng_c) for _ in range(min(5, budget - 1))]:
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(cfg), reps=3, tier=tier)
        score = 0.7 * sp + 0.3 * w
        pop_c.append((score, sp, u, w, cfg))
    while len(pop_c) < budget:
        pop_c.sort(key=lambda x: x[0], reverse=True)
        parent = pop_c[rng_c.randrange(min(3, len(pop_c)))][4]
        child = _mutate_cfg(parent, rng_c)
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(child), reps=3, tier=tier)
        score = 0.7 * sp + 0.3 * w
        pop_c.append((score, sp, u, w, child))
    pop_c.sort(key=lambda x: x[0], reverse=True)
    _, bc_sp, bc_u, bc_w, bc_cfg = pop_c[0]
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V96_REG2SCC_EPOCH, _policy_from_cfg(bc_cfg), reps=5, tier=tier)
    results.append(_record_search_row(f"evo_cvar_b{budget}", budget, str(bc_cfg), bc_u, bc_sp, bc_w, te_us, te_sp, te_w))

    return results
