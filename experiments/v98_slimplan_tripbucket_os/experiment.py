"""Multi-program OS stream workloads (18 streams), paired AB/BA benchmarks, and 9v9 CVaR policy search for v9.8."""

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
    GnoV98PolicyC,
    GnoV98StreamResultC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V90_UNIFIED_NOCACHE,
    MODE_M2_V93_COSTMODEL_JIT,
    MODE_M3_V97_REG4SCC_DIRECT,
    MODE_M4_V98_SLIMPLAN_BUCKET,
    OP_ADD,
    OP_ADDI,
    OP_AND,
    OP_ANDI,
    OP_ATOMIC_ADD_IND,
    OP_ATOMIC_XOR_IND,
    OP_CMOV_LT,
    OP_LOAD_IND,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
    OP_OR,
    OP_SHLI,
    OP_SHRI,
    OP_STORE_IND,
    OP_SUB,
    OP_SWAP,
    OP_XOR,
    OP_XORI,
    PreparedStream,
    ProgramSpec,
    TERM_BRANCH_BIT,
    TERM_HALT,
    TERM_JUMP,
    TERM_LOOP_DEC,
    default_policy,
    pure_python_stream_oracle,
)

DIR = Path(__file__).resolve().parent


# =========================================================================
# Program Builders (OS Service / Syscall Templates)
# =========================================================================
def build_scc_wcc_tx_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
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


def build_34scc_coupled_prog(prog_id: int, version: int = 1, salt: int = 0, n_rounds: int = 3) -> ProgramSpec:
    """Deep coupled 3-SCC (3 clusters: r2..r10) + 4-SCC (2 clusters: r11..r18) + fan-in 1-SCC (r19..r20).

    r_dirty = 19, WCC cost = 3*9 + 2*16 + 2*1 = 61, K = 156 -> K/R = 8.2 >= 4.0 and 61 <= 2*156.
    M3 (v9.6) stages all 3-SCCs and 4-SCCs through S_tmp + memcpy copy-back, whereas M4 (v9.8)
    executes 100% of them register-resident in-place + fused single-pass 1-SCCs!
    """
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        # 3x 3-SCC clusters: (2,3,4), (5,6,7), (8,9,10)
        for c in range(3):
            r0 = 2 + 3 * c
            r1, r2 = r0 + 1, r0 + 2
            k1 = (3 + c * 2 + rd * 5 + version * 7 + salt * 3) | 1
            k2 = (5 + c * 4 + rd * 3 + version * 11 + salt * 5) | 1
            k3 = (7 + c * 2 + rd * 7 + version * 13 + salt * 7) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r2, k2),
                (OP_MAC, r2, r0, k3),
                (OP_ADDI, r0, 0, 11 + c + rd * 5 + version),
                (OP_ADDI, r1, 0, 17 + c + rd * 7 + salt),
                (OP_ADDI, r2, 0, 23 + c + rd * 11 + version),
            ])
        # 2x 4-SCC clusters: (11,12,13,14), (15,16,17,18)
        for c in range(2):
            r0 = 11 + 4 * c
            r1, r2, r3 = r0 + 1, r0 + 2, r0 + 3
            k1 = (3 + c * 4 + rd * 3 + version * 5 + salt * 7) | 1
            k2 = (7 + c * 2 + rd * 5 + version * 9 + salt * 3) | 1
            k3 = (11 + c * 2 + rd * 7 + version * 3 + salt * 5) | 1
            k4 = (13 + c * 4 + rd * 9 + version * 7 + salt * 11) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r2, k2),
                (OP_MAC, r2, r3, k3),
                (OP_MAC, r3, r0, k4),
                (OP_ADDI, r0, 0, 29 + c + rd * 3 + salt),
                (OP_ADDI, r1, 0, 31 + c + rd * 5 + version),
                (OP_ADDI, r2, 0, 37 + c + rd * 7 + salt),
                (OP_ADDI, r3, 0, 41 + c + rd * 9 + version),
            ])
    # Fan-in 1-SCC consumers (r19 reads r2, r5, r8, r11; r20 reads r15, r16, r17, r18)
    b0_instrs.extend([
        (OP_MAC, 19, 2, (3 + version) | 1),
        (OP_MAC, 19, 5, (5 + salt) | 1),
        (OP_MAC, 19, 8, (7 + version) | 1),
        (OP_MAC, 19, 11, (11 + salt) | 1),
        (OP_ADDI, 19, 0, 53 + version + salt),
        (OP_MAC, 20, 15, (13 + version) | 1),
        (OP_MAC, 20, 16, (17 + salt) | 1),
        (OP_MAC, 20, 17, (19 + version) | 1),
        (OP_MAC, 20, 18, (23 + salt) | 1),
        (OP_ADDI, 20, 0, 59 + version + salt),
    ])
    # Blind-write atomic ledger commit
    b0_instrs.extend([
        (OP_ANDI, 22, 22, 0xFF),
        (OP_ATOMIC_ADD_IND, 22, 19, 0),
        (OP_ATOMIC_XOR_IND, 22, 20, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_bitwise_blind_zerocopy_prog(prog_id: int, version: int = 1, salt: int = 0, n_rounds: int = 4) -> ProgramSpec:
    """Bitwise/shift/cmov/swap blind-write kernel (has_any_load == 0) exercising Innovation C.

    Heavy unfused SWAP + SHLI + SHRI + CMOV_LT + XOR/AND/OR + blind atomic stores.
    M3 (v9.6) copies S <-> Sw and runs SWAP/SHLI/SHRI/CMOV_LT scalarly;
    M4 (v9.8) runs zero-copy directly on arena.S with full AVX-512 vectorization!
    """
    b0_instrs: List[Tuple[int, int, int, int]] = []
    for rd in range(n_rounds):
        sh1 = 1 + ((rd * 5 + version * 3 + salt) % 19)
        sh2 = 1 + ((rd * 7 + version * 5 + salt) % 23)
        for c in range(4):
            r0 = 2 + 2 * c
            r1 = r0 + 1
            b0_instrs.extend([
                (OP_SHLI, r0, 0, sh1),
                (OP_SHRI, r1, 0, sh2),
                (OP_XOR, r0, r1, 0),
                (OP_CMOV_LT, r0, r1, 0),
                (OP_SWAP, r0, r1, 0),
                (OP_XORI, r0, 0, (0x5A5A5A5A + c * 131 + rd * 17 + version * 7 + salt)),
                (OP_SHLI, r1, 0, (sh1 + c) & 31),
                (OP_CMOV_LT, r1, r0, 0),
            ])
    b0_instrs.extend([
        (OP_ANDI, 12, 12, 0xFF),
        (OP_ATOMIC_ADD_IND, 12, 2, 0),
        (OP_ATOMIC_XOR_IND, 12, 4, 0),
        (OP_ANDI, 13, 13, 0xFF),
        (OP_STORE_IND, 13, 6, 0),
    ])
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[BlockSpec(b0_instrs, TERM_HALT)], max_steps=4)


def build_deep_1scc_chain_affine_prog(prog_id: int, version: int = 1, salt: int = 0, n_regs: int = 16, n_rounds: int = 3) -> ProgramSpec:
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
    elif cluster_dim == 3:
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
    else:
        for c in range(n_clusters):
            r0 = 2 + 4 * c
            r1, r2, r3 = r0 + 1, r0 + 2, r0 + 3
            k1 = (3 + c * 2 + version * 5 + salt * 7) | 1
            k2 = (5 + c * 4 + version * 7 + salt * 3) | 1
            k3 = (7 + c * 2 + version * 11 + salt * 5) | 1
            k4 = (9 + c * 4 + version * 13 + salt * 3) | 1
            b0_instrs.extend([
                (OP_MAC, r0, r1, k1),
                (OP_MAC, r1, r2, k2),
                (OP_MAC, r2, r3, k3),
                (OP_MAC, r3, r0, k4),
                (OP_ADDI, r0, 0, 13 + c * 3 + version + salt),
                (OP_ADDI, r1, 0, 19 + c * 5 + version * 2),
                (OP_ADDI, r2, 0, 29 + c * 7 + salt),
                (OP_ADDI, r3, 0, 37 + c * 11 + version),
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
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1], max_steps=160)


def build_scc_chain_tx_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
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
# Multi-Program OS Stream Generators (15 from v9.6 + 3 new v9.8 Workloads)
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
    return StreamCase("stream_mixed_batch_regime", "Mixed B=64..1024 stream", progs, dispatches, mem_words, mem_seed)


def make_stream_deep_cold_scans(n_rounds: int = 6, mem_words: int = 256, mem_seed: int = 9308) -> StreamCase:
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
        for ci, (nr, bs) in enumerate(((12, 32), (6, 64), (6, 128), (4, 256))):
            p = build_fusible_affine_oneshot_prog(3000 + rd * 4 + ci, salt=rd * 7 + ci + 1, n_rounds=nr)
            idx = len(hot_progs) + len(cold_progs)
            cold_progs.append(p)
            dispatches.append(DispatchSpec(idx, _make_init_pc(bs), None, seed))
            seed += 17
        for _ in range(3):
            h = rng.choices([0, 1, 2, 3], weights=[0.45, 0.25, 0.18, 0.12], k=1)[0]
            B_h = rng.choice([64, 128, 256])
            dispatches.append(DispatchSpec(h, _make_init_pc(B_h), None, seed))
            seed += 17
    return StreamCase("stream_deep_cold_scans", "High-K_affine cold scans at B=32..256 + hot Zipf", hot_progs + cold_progs, dispatches, mem_words, mem_seed)


def make_stream_multi_scc_wcc_tx(n_dispatches: int = 64, B: int = 256, mem_words: int = 256, mem_seed: int = 9409) -> StreamCase:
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
    return StreamCase("stream_multi_scc_wcc_tx", "Disconnected 6x(2x2) multi-SCC transaction blocks", progs, dispatches, mem_words, mem_seed)


def make_stream_multi_scc_cycle_burst(n_dispatches: int = 48, B: int = 256, mem_words: int = 256, mem_seed: int = 9410) -> StreamCase:
    hot_progs = [
        build_multi_scc_cycle_prog(950, version=1, salt=1, n_clusters=6, cluster_dim=2),
        build_multi_scc_cycle_prog(951, version=1, salt=2, n_clusters=5, cluster_dim=3),
        build_multi_scc_cycle_prog(952, version=1, salt=3, n_clusters=6, cluster_dim=2),
        build_multi_scc_cycle_prog(953, version=1, salt=4, n_clusters=4, cluster_dim=3),
    ]
    n_cold = max(4, n_dispatches // 4)
    cold_progs = [
        build_multi_scc_cycle_prog(4000 + k, version=1, salt=k + 1, n_clusters=6 if (k % 2 == 0) else 5, cluster_dim=2 if (k % 2 == 0) else 3)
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
    return StreamCase("stream_multi_scc_cycle_burst", "Disconnected 2x2/3x3 affine LOOP_DEC cycles", progs, dispatches, mem_words, mem_seed)


def make_stream_deep_multi_scc_affine(n_dispatches: int = 64, B: int = 256, mem_words: int = 256, mem_seed: int = 9511) -> StreamCase:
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
    return StreamCase("stream_deep_multi_scc_affine", "Deep non-cycle disconnected multi-SCC affine blocks", progs, dispatches, mem_words, mem_seed)


def make_stream_rapid_hotpatch_churn(n_churn_epochs: int = 12, B: int = 64, mem_words: int = 256, mem_seed: int = 9512) -> StreamCase:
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
    return StreamCase("stream_rapid_hotpatch_churn", "Rapid 1-shot version churn at B=64", progs, dispatches, mem_words, mem_seed)


def make_stream_2scc_rotation_deep(n_dispatches: int = 64, B: int = 512, mem_words: int = 256, mem_seed: int = 9613) -> StreamCase:
    progs = [build_2scc_rotation_prog(970 + k, version=1, salt=k + 1, n_clusters=8, n_rounds=3) for k in range(4)]
    rng = random.Random(mem_seed)
    weights = [0.35, 0.25, 0.22, 0.18]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 96130 + i * 23)
        for i in range(n_dispatches)
    ]
    return StreamCase("stream_2scc_rotation_deep", "Deep 8x(2x2) coupled rotation/SWAP 2-SCC chains", progs, dispatches, mem_words, mem_seed)


def make_stream_rolling_deploy_churn(n_waves: int = 4, B: int = 64, mem_words: int = 256, mem_seed: int = 9614) -> StreamCase:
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
    return StreamCase("stream_rolling_deploy_churn", "Multi-program rolling version bumps across 4 hot services", progs, dispatches, mem_words, mem_seed)


def make_stream_pow2_cycle_burst(n_dispatches: int = 48, B: int = 128, mem_words: int = 256, mem_seed: int = 9615) -> StreamCase:
    progs: List[ProgramSpec] = []
    dispatches: List[DispatchSpec] = []
    n_progs = max(8, n_dispatches // 2)
    for k in range(n_progs):
        progs.append(build_multi_scc_cycle_prog(5000 + k, version=1, salt=k + 1, n_clusters=6 if (k % 2 == 0) else 5, cluster_dim=2 if (k % 2 == 0) else 3))
    for i in range(n_dispatches):
        idx = i % n_progs
        trip = 32 if (i % 2 == 0) else 64
        dispatches.append(DispatchSpec(idx, _make_init_pc(B), [trip] * B, 96150 + i * 29))
    return StreamCase("stream_pow2_cycle_burst", "Power-of-2 trip counts (T=32, 64) across cold cyclic programs", progs, dispatches, mem_words, mem_seed)


def make_stream_34scc_coupled_deep(n_dispatches: int = 64, B: int = 512, mem_words: int = 256, mem_seed: int = 9716) -> StreamCase:
    """16th stream (v9.8 Innovation A): Deep coupled 3-SCC + 4-SCC + fan-in 1-SCC chains."""
    progs = [build_34scc_coupled_prog(9700 + k, version=1, salt=k + 1, n_rounds=3) for k in range(4)]
    rng = random.Random(mem_seed)
    weights = [0.35, 0.25, 0.22, 0.18]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 97160 + i * 23)
        for i in range(n_dispatches)
    ]
    return StreamCase(
        "stream_34scc_coupled_deep",
        "Deep coupled 3x(3-SCC) + 2x(4-SCC) + fan-in 1-SCC blocks testing zero-S_tmp Reg4SCC micro-kernels",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_uniform_composite_cycle_burst(n_dispatches: int = 64, B: int = 256, mem_words: int = 256, mem_seed: int = 9717) -> StreamCase:
    """17th stream (v9.8 Innovation B): Uniform multi-bit composite trip counts (T in {15, 29, 45, 63, 127})."""
    progs = [
        build_multi_scc_cycle_prog(9720, version=1, salt=1, n_clusters=5, cluster_dim=3),
        build_multi_scc_cycle_prog(9721, version=1, salt=2, n_clusters=4, cluster_dim=4),
        build_multi_scc_cycle_prog(9722, version=1, salt=3, n_clusters=5, cluster_dim=3),
        build_multi_scc_cycle_prog(9723, version=1, salt=4, n_clusters=4, cluster_dim=4),
    ]
    trips = (15, 29, 45, 63, 127)
    dispatches: List[DispatchSpec] = []
    for i in range(n_dispatches):
        idx = i % 4
        # Escalate trips cleanly across waves to trigger incremental dyadic extension + 4-slot LRU cache hits
        trip = trips[(i // 4) % len(trips)]
        dispatches.append(DispatchSpec(idx, _make_init_pc(B), [trip] * B, 97170 + i * 29))
    return StreamCase(
        "stream_uniform_composite_cycle_burst",
        "Uniform multi-bit composite trip counts (T=15..127) collapsing popcnt(T) passes into 1 direct M^T pass",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_bitwise_blind_zerocopy(n_dispatches: int = 64, B: int = 256, mem_words: int = 256, mem_seed: int = 9718) -> StreamCase:
    """18th stream (v9.8 Innovation C): Blind-write bitwise/shift/cmov/swap kernels at B=256."""
    progs = [build_bitwise_blind_zerocopy_prog(9740 + k, version=1, salt=k + 1, n_rounds=4) for k in range(4)]
    rng = random.Random(mem_seed)
    weights = [0.35, 0.25, 0.22, 0.18]
    dispatches = [
        DispatchSpec(rng.choices([0, 1, 2, 3], weights=weights, k=1)[0], _make_init_pc(B), None, 97180 + i * 19)
        for i in range(n_dispatches)
    ]
    return StreamCase(
        "stream_bitwise_blind_zerocopy",
        "Blind-write SWAP/SHLI/SHRI/CMOV_LT kernels at B=256 testing zero-copy direct execution + full AVX-512 unfused",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )



def build_postprefix_narrow_occ_prog(prog_id: int, version: int = 1, salt: int = 1) -> ProgramSpec:
    """24-register pure-register affine prefix feeding a narrow 3-register OCC memory suffix."""
    b0: List[Tuple[int, int, int, int]] = []
    # Block 0: pure-register 24-reg coupled affine work (r1..r24)
    for rnd in range(3):
        for r in range(1, 25):
            src_r = 1 + ((r + rnd * 5 + salt) % 24)
            b0.append((OP_MAC, r, src_r, (3 + 2 * ((r + salt + rnd) & 7))))
            b0.append((OP_ADDI, r, 0, (17 * (r + salt + rnd)) & 0xFFFF))
    # Reduce into r1, r2 for narrow OCC suffix
    for r in range(3, 25):
        b0.append((OP_ADD, 1, r, 0))
        b0.append((OP_MAC, 2, r, 3))
    # Block 1: narrow 3-reg OCC memory transaction (reads r1, r2, r3; writes r2, r3)
    b1: List[Tuple[int, int, int, int]] = [
        (OP_LOAD_IND, 3, 1, 0),
        (OP_ADD, 2, 3, 0),
        (OP_ADDI, 2, 0, 11 + salt),
        (OP_STORE_IND, 2, 1, 0),
        (OP_ATOMIC_ADD_IND, 3, 2, 0),
    ]
    return ProgramSpec(
        prog_id=prog_id,
        prog_version=version,
        blocks=[
            BlockSpec(b0, TERM_JUMP, 0, 0, 1, 1, 0),
            BlockSpec(b1, TERM_HALT, 0, 0, 0, 0, 0),
        ],
        max_steps=8,
    )


def make_stream_hetero_trip_bucket_cycle_burst(
    n_dispatches: int = 48, B: int = 256, mem_words: int = 256, mem_seed: int = 9819
) -> StreamCase:
    """19th stream (v9.8 Innovation B1): 4-class heterogeneous composite trip counts T in {15, 29, 43, 61}."""
    progs = [build_multi_scc_cycle_prog(9810 + k, version=1, salt=k + 1, n_clusters=4, cluster_dim=4) for k in range(4)]
    rng = random.Random(mem_seed)
    trip_classes = [15, 29, 43, 61]
    dispatches: List[DispatchSpec] = []
    for i in range(n_dispatches):
        cid = i % 4
        lc = [trip_classes[(lane + i) % 4] for lane in range(B)]
        dispatches.append(DispatchSpec(cid, _make_init_pc(B), lc, 98190 + i * 29))
    return StreamCase(
        "stream_hetero_trip_bucket_cycle_burst",
        "4-class heterogeneous composite trip counts (T in {15,29,43,61}) testing TripBucket direct M^T collapse",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_common_prefix_cycle_burst(
    n_dispatches: int = 48, B: int = 256, mem_words: int = 256, mem_seed: int = 9820
) -> StreamCase:
    """20th stream (v9.8 Innovation B2): 8-class divergent trip counts T in [56, 63] sharing common 3-bit prefix 56 (0b111000)."""
    progs = [build_multi_scc_cycle_prog(9820 + k, version=1, salt=k + 3, n_clusters=4, cluster_dim=4) for k in range(4)]
    rng = random.Random(mem_seed)
    dispatches: List[DispatchSpec] = []
    for i in range(n_dispatches):
        cid = i % 4
        lc = [56 + rng.randrange(8) for _ in range(B)]
        dispatches.append(DispatchSpec(cid, _make_init_pc(B), lc, 98200 + i * 31))
    return StreamCase(
        "stream_common_prefix_cycle_burst",
        "Divergent 8-class trip counts (T in 56..63) sharing common 3-bit prefix 0b111000",
        progs,
        dispatches,
        mem_words,
        mem_seed,
    )


def make_stream_postprefix_narrow_occ_tx(
    n_dispatches: int = 48, B: int = 256, mem_words: int = 256, mem_seed: int = 9821
) -> StreamCase:
    """21st stream (v9.8 Innovation C): 24-reg pure-register affine prefix feeding narrow 3-reg OCC memory suffix."""
    progs = [build_postprefix_narrow_occ_prog(9830 + k, version=1, salt=k + 1) for k in range(4)]
    rng = random.Random(mem_seed)
    dispatches = [
        DispatchSpec(rng.randrange(4), _make_init_pc(B), None, 98210 + i * 37)
        for i in range(n_dispatches)
    ]
    return StreamCase(
        "stream_postprefix_narrow_occ_tx",
        "24-reg hoisted affine prefix -> narrow 3-reg OCC suffix testing post-prefix narrow gather/commit masks",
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
        make_stream_34scc_coupled_deep(),
        make_stream_uniform_composite_cycle_burst(),
        make_stream_bitwise_blind_zerocopy(),
        make_stream_hetero_trip_bucket_cycle_burst(),
        make_stream_common_prefix_cycle_burst(),
        make_stream_postprefix_narrow_occ_tx(),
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

        mode_meta: Dict[int, GnoV98StreamResultC] = {}
        for m in (
            MODE_M0_SCALAR_SERIAL,
            MODE_M1_V90_UNIFIED_NOCACHE,
            MODE_M2_V93_COSTMODEL_JIT,
            MODE_M3_V97_REG4SCC_DIRECT,
            MODE_M4_V98_SLIMPLAN_BUCKET,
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
        rows.append({
            "stream": sc.name,
            "n_dispatches": len(sc.dispatches),
            "batch_size": b_label,
            "m0_scalar_us": round(med[0], 2),
            "m1_v90_unified_us": round(med[1], 2),
            "m2_v93_costmodel_us": round(med[2], 2),
            "m3_v97_reg4scc_us": round(med[3], 2),
            "m4_v98_slimplan_us": round(med[4], 2),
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
            "m4_1scc_fused": r4.scc_inplace_1reg_fused_ops,
            "m4_3scc_ops": r4.scc_inplace_3reg_ops,
            "m4_4scc_ops": r4.scc_inplace_4reg_ops,
            "m4_dpow_comp": r4.direct_pow_compiles,
            "m4_dpow_hits": r4.direct_pow_hits,
            "m4_dpow_saved": r4.direct_pow_passes_saved,
            "m4_incr_ext": r4.cycle_pow_incremental_exts,
            "m4_zc_blind_saved": r4.zerocopy_blind_elems_saved,
            "m4_slim_bytes_saved": r4.slim_plan_bytes_saved,
            "m4_tb_disp": r4.trip_bucket_dispatches,
            "m4_tb_saved": r4.trip_bucket_passes_saved,
            "m4_cpref_coll": r4.common_prefix_collapses,
            "m4_occ_narrow_saved": r4.occ_narrow_elems_saved,
            "m4_occ_contig_waves": r4.occ_contig_waves,
            "m3_tmp_saved": r3.scc_tmp_copyback_saved,
            "m4_tmp_saved": r4.scc_tmp_copyback_saved,
            "m2_allocs": r2.workspace_allocs,
            "m4_allocs": r4.workspace_allocs,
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
# Separated Train (9) vs. Held-Out Test (9) Policy Search (6 Methods, budget=16)
# =========================================================================
def _build_train_test_streams() -> Tuple[List[StreamCase], List[StreamCase]]:
    train = [
        make_stream_hot_zipf_scc(n_dispatches=48, B=192, mem_words=256),
        make_stream_mixed_syscalls(n_dispatches=48, B=192, mem_words=256),
        make_stream_scan_thrash(n_cycles=6, B=128, mem_words=256),
        make_stream_small_batch_burst(n_dispatches=64, B=64, mem_words=256),
        make_stream_multi_scc_wcc_tx(n_dispatches=48, B=192, mem_words=256, mem_seed=9755),
        make_stream_deep_multi_scc_affine(n_dispatches=48, B=192, mem_words=256, mem_seed=9756),
        make_stream_2scc_rotation_deep(n_dispatches=48, B=256, mem_words=256, mem_seed=9757),
        make_stream_34scc_coupled_deep(n_dispatches=48, B=256, mem_words=256, mem_seed=9758),
        make_stream_bitwise_blind_zerocopy(n_dispatches=48, B=256, mem_words=256, mem_seed=9759),
        make_stream_postprefix_narrow_occ_tx(n_dispatches=32, B=256, mem_words=256, mem_seed=9859),
    ]
    test = [
        make_stream_hotpatch_churn(n_epochs=4, B=192, mem_words=256),
        make_stream_deep_cold_scans(n_rounds=6, mem_words=256, mem_seed=9788),
        make_stream_mixed_batch_regime(n_rounds=3, batch_sizes=(64, 128, 256, 512, 1024), mem_words=256, mem_seed=9799),
        make_stream_large_batch_compute(n_dispatches=16, B=512, mem_words=256),
        make_stream_multi_scc_cycle_burst(n_dispatches=32, B=192, mem_words=256, mem_seed=9777),
        make_stream_rapid_hotpatch_churn(n_churn_epochs=10, B=64, mem_words=256, mem_seed=9778),
        make_stream_rolling_deploy_churn(n_waves=4, B=64, mem_words=256, mem_seed=9779),
        make_stream_pow2_cycle_burst(n_dispatches=32, B=128, mem_words=256, mem_seed=9780),
        make_stream_uniform_composite_cycle_burst(n_dispatches=48, B=192, mem_words=256, mem_seed=9781),
        make_stream_hetero_trip_bucket_cycle_burst(n_dispatches=32, B=256, mem_words=256, mem_seed=9881),
        make_stream_common_prefix_cycle_burst(n_dispatches=32, B=256, mem_words=256, mem_seed=9882),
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
    "direct_pow_min_w": [16, 32, 64, 128],
    "enable_zerocopy_blind": [0, 1],
    "trip_bucket_min_w": [8, 16, 32, 64],
    "enable_occ_narrow_mask": [0, 1],
    "init_window_permille": [350, 500, 750],
    "indep_window_permille": [750, 1000],
    "indep_shrink_permille": [350, 400, 500],
    "headroom_permille": [1300, 1500, 1800],
    "l1_cap": [4, 8],
    "l2_cap": [12, 16, 24],
    "promote_hits": [2, 3],
}


def _policy_from_cfg(cfg: Tuple[int, ...]) -> GnoV98PolicyC:
    bkt, minb, wcc_b, wcc_d, st_h, ce_t, ce_c, dpw, zcb, tbw, onm, iwp, indwp, isp, hp, l1, l2, ph = cfg
    return default_policy(
        cold_scc_bk_thresh=bkt,
        cold_scc_min_b=minb,
        wcc_cost_budget_milli=wcc_b,
        wcc_min_depth_milli=wcc_d,
        sticky_min_prev_hits=st_h,
        churn_epoch_thresh=ce_t,
        churn_cool_hits=ce_c,
        direct_pow_min_w=dpw,
        enable_zerocopy_blind=zcb,
        trip_bucket_min_w=tbw,
        enable_occ_narrow_mask=onm,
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
    pol: GnoV98PolicyC,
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
    def_cfg = (2048, 64, 2000, 4000, 2, 2, 8, 32, 1, 16, 1, 500, 1000, 400, 1500, 4, 16, 2)

    # 1. v93_default (M2)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M2_V93_COSTMODEL_JIT, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M2_V93_COSTMODEL_JIT, pol_def, reps=5, tier=tier)
    results.append(_record_search_row("v93_default", 0, "M2_default", tr_us, tr_sp, tr_w, te_us, te_sp, te_w))

    # 2. v96_default (M3)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M3_V97_REG4SCC_DIRECT, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M3_V97_REG4SCC_DIRECT, pol_def, reps=5, tier=tier)
    results.append(_record_search_row("v97_default", 0, "M3_default", tr_us, tr_sp, tr_w, te_us, te_sp, te_w))

    # 3. v97_default (M4)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M4_V98_SLIMPLAN_BUCKET, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V98_SLIMPLAN_BUCKET, pol_def, reps=5, tier=tier)
    results.append(_record_search_row("v98_default", 0, str(def_cfg), tr_us, tr_sp, tr_w, te_us, te_sp, te_w))

    # 4. random_b16 (M4)
    rng_r = random.Random(9711)
    best_r = (-1.0, 1e18, 0.0, def_cfg)
    for _ in range(budget):
        cfg = _sample_cfg(rng_r)
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(cfg), reps=3, tier=tier)
        if sp > best_r[0]:
            best_r = (sp, u, w, cfg)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(best_r[3]), reps=5, tier=tier)
    results.append(_record_search_row(f"random_b{budget}", budget, str(best_r[3]), best_r[1], best_r[0], best_r[2], te_us, te_sp, te_w))

    # 5. evo_geomean_b16 (M4)
    rng_e = random.Random(9712)
    pop_g: List[Tuple[float, float, float, Tuple[int, ...]]] = []
    for cfg in [def_cfg] + [_sample_cfg(rng_e) for _ in range(min(5, budget - 1))]:
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(cfg), reps=3, tier=tier)
        pop_g.append((sp, u, w, cfg))
    while len(pop_g) < budget:
        pop_g.sort(key=lambda x: x[0], reverse=True)
        parent = pop_g[rng_e.randrange(min(3, len(pop_g)))][3]
        child = _mutate_cfg(parent, rng_e)
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(child), reps=3, tier=tier)
        pop_g.append((sp, u, w, child))
    pop_g.sort(key=lambda x: x[0], reverse=True)
    bg_sp, bg_u, bg_w, bg_cfg = pop_g[0]
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(bg_cfg), reps=5, tier=tier)
    results.append(_record_search_row(f"evo_geomean_b{budget}", budget, str(bg_cfg), bg_u, bg_sp, bg_w, te_us, te_sp, te_w))

    # 6. evo_cvar_b16 (M4)
    rng_c = random.Random(9713)
    pop_c: List[Tuple[float, float, float, float, Tuple[int, ...]]] = []
    for cfg in [def_cfg] + [_sample_cfg(rng_c) for _ in range(min(5, budget - 1))]:
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(cfg), reps=3, tier=tier)
        score = 0.7 * sp + 0.3 * w
        pop_c.append((score, sp, u, w, cfg))
    while len(pop_c) < budget:
        pop_c.sort(key=lambda x: x[0], reverse=True)
        parent = pop_c[rng_c.randrange(min(3, len(pop_c)))][4]
        child = _mutate_cfg(parent, rng_c)
        u, sp, w = _eval_suite(train_ps, train_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(child), reps=3, tier=tier)
        score = 0.7 * sp + 0.3 * w
        pop_c.append((score, sp, u, w, child))
    pop_c.sort(key=lambda x: x[0], reverse=True)
    _, bc_sp, bc_u, bc_w, bc_cfg = pop_c[0]
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V98_SLIMPLAN_BUCKET, _policy_from_cfg(bc_cfg), reps=5, tier=tier)
    results.append(_record_search_row(f"evo_cvar_b{budget}", budget, str(bc_cfg), bc_u, bc_sp, bc_w, te_us, te_sp, te_w))

    return results
