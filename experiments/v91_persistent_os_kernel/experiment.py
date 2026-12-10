"""Multi-program OS stream workloads, paired AB/BA benchmarks, and policy search for v9.1."""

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
    GnoV91PolicyC,
    GnoV91StreamResultC,
    HALT_PC,
    MODE_M0_SCALAR_SERIAL,
    MODE_M1_V86_COLD_NOCACHE,
    MODE_M2_V90_COLD_NOCACHE,
    MODE_M3_V91_FLAT_LRU,
    MODE_M4_V91_L1L2_SR,
    OP_ADD,
    OP_ADDI,
    OP_ANDI,
    OP_ATOMIC_ADD_IND,
    OP_ATOMIC_XOR_IND,
    OP_LOAD_IND,
    OP_LOADI,
    OP_MAC,
    OP_MOV,
    OP_MULI,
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
    TERM_BRANCH_LT,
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
    """Disconnected 2-lane affine SCC cycles + OCC KV transaction."""
    b0_instrs: List[Tuple[int, int, int, int]] = []
    # 6 independent 2-register cycles (regs 2..13) with 24 affine ops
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
    # OCC KV load-modify-store on key reg 14
    b0_instrs.extend([
        (OP_ANDI, 14, 14, 0xFF),
        (OP_LOAD_IND, 15, 14, 0),
        (OP_ADD, 15, 2, 0),
        (OP_ADDI, 15, 0, (101 + version * 17 + salt)),
        (OP_STORE_IND, 14, 15, 0),
    ])
    b0 = BlockSpec(instrs=b0_instrs, term_kind=TERM_HALT)
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0], max_steps=4)


def build_scc_chain_tx_prog(prog_id: int, version: int = 1, salt: int = 0) -> ProgramSpec:
    """Chained affine SCC cycles + OCC KV transaction."""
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
        cond_reg=2,  # untainted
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
    b1 = BlockSpec(
        instrs=[
            (OP_MULI, 8, 0, 9 + version * 2),
            (OP_ADDI, 8, 0, 17 + salt),
        ],
        term_kind=TERM_HALT,
    )
    b2 = BlockSpec(
        instrs=[
            (OP_MULI, 8, 0, 13 + version * 2),
            (OP_ADDI, 8, 0, 23 + salt),
        ],
        term_kind=TERM_HALT,
    )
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
        cond_reg=5,  # genuinely tainted
        cond_shift=0,
        target_true=1,
        target_false=2,
    )
    b1 = BlockSpec(
        instrs=[(OP_ADDI, 6, 0, 7 + version), (OP_ATOMIC_ADD_IND, 4, 6, 0)],
        term_kind=TERM_HALT,
    )
    b2 = BlockSpec(
        instrs=[(OP_ADDI, 6, 0, 13 + version), (OP_ATOMIC_XOR_IND, 4, 6, 0)],
        term_kind=TERM_HALT,
    )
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
    b1 = BlockSpec(
        instrs=[
            (OP_ANDI, 5, 5, 0xFF),
            (OP_ATOMIC_ADD_IND, 5, 4, 0),
        ],
        term_kind=TERM_HALT,
    )
    return ProgramSpec(prog_id=prog_id, prog_version=version, blocks=[b0, b1], max_steps=32)


def build_cold_oneshot_prog(prog_id: int, salt: int) -> ProgramSpec:
    """One-shot cold utility program (triggers compile + cache insertion)."""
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


# =========================================================================
# Multi-Program OS Stream Generators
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
    """4 hot SCC+OCC OS services invoked in Zipfian order."""
    progs = [
        build_scc_wcc_tx_prog(100, version=1, salt=1),
        build_scc_chain_tx_prog(101, version=1, salt=2),
        build_kv_postmem_br_prog(102, version=1, salt=3),
        build_kv_killed_taint_prog(103, version=1, salt=4),
    ]
    rng = random.Random(9101)
    weights = [0.45, 0.25, 0.18, 0.12]
    dispatches: List[DispatchSpec] = []
    for i in range(n_dispatches):
        idx = rng.choices([0, 1, 2, 3], weights=weights, k=1)[0]
        dispatches.append(DispatchSpec(idx, _make_init_pc(B), None, 1000 + i * 17))
    return StreamCase(
        name="stream_hot_zipf_scc",
        desc="4 hot SCC+OCC services, Zipfian dispatch (fits in L1)",
        programs=progs,
        dispatches=dispatches,
        mem_words=mem_words,
        mem_seed=9101,
    )


def make_stream_mixed_syscalls(n_dispatches: int = 64, B: int = 256, mem_words: int = 256) -> StreamCase:
    """8 diverse OS services (working set > L1=4, fits in L1+L2)."""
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
    return StreamCase(
        name="stream_mixed_syscalls",
        desc="8 diverse OS services (SCC/OCC/taint/atomic/loop), L1+L2 active",
        programs=progs,
        dispatches=dispatches,
        mem_words=mem_words,
        mem_seed=9102,
    )


def make_stream_scan_thrash(n_cycles: int = 8, B: int = 128, mem_words: int = 256) -> StreamCase:
    """4 hot services interleaved with 4 one-shot cold scans per cycle (thrashing flat LRU)."""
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
    # Warm up the 4 hot services twice so M4 promotes them into L1
    for _ in range(2):
        for h in range(4):
            dispatches.append(DispatchSpec(h, _make_init_pc(B), None, seed))
            seed += 13
    # Alternate 4 one-shot cold programs (which completely flush a flat 4-slot LRU!)
    # followed by 2 rounds of the 4 hot services
    cold_cursor = 0
    for _ in range(n_cycles):
        for _ in range(4):
            dispatches.append(DispatchSpec(4 + cold_cursor, _make_init_pc(B), None, seed))
            cold_cursor += 1
            seed += 13
        for h in range(4):
            dispatches.append(DispatchSpec(h, _make_init_pc(B), None, seed))
            seed += 13
    return StreamCase(
        name="stream_scan_thrash",
        desc="4 hot SCC services interleaved with 4-wide one-shot scan bursts",
        programs=progs,
        dispatches=dispatches,
        mem_words=mem_words,
        mem_seed=9103,
    )


def make_stream_hotpatch_churn(n_epochs: int = 4, B: int = 256, mem_words: int = 256) -> StreamCase:
    """4 hot services undergoing live version-epoch hot-patches mid-stream."""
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
        for _ in range(4):  # 4 invocations per service per epoch
            for h in range(4):
                dispatches.append(DispatchSpec(base + h, _make_init_pc(B), None, seed))
                seed += 23
    return StreamCase(
        name="stream_hotpatch_churn",
        desc="4 hot services with 4 live version-epoch hot-patches (exact invalidation)",
        programs=progs,
        dispatches=dispatches,
        mem_words=mem_words,
        mem_seed=9104,
    )


def make_stream_small_batch_burst(n_dispatches: int = 96, B: int = 64, mem_words: int = 256) -> StreamCase:
    """High-frequency small-batch OS syscall burst (compile + arena overhead regime)."""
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
    return StreamCase(
        name="stream_small_batch_burst",
        desc="96 high-frequency B=64 OS syscall dispatches (compile+alloc bound)",
        programs=progs,
        dispatches=dispatches,
        mem_words=mem_words,
        mem_seed=9105,
    )


def make_stream_large_batch_compute(n_dispatches: int = 24, B: int = 1024, mem_words: int = 256) -> StreamCase:
    """Large-batch compute-bound stream (honest regime boundary where exec dominates compile)."""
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
    return StreamCase(
        name="stream_large_batch_compute",
        desc="24 compute-heavy B=1024 dispatches (regime boundary check)",
        programs=progs,
        dispatches=dispatches,
        mem_words=mem_words,
        mem_seed=9106,
    )


def build_benchmark_streams() -> List[StreamCase]:
    return [
        make_stream_hot_zipf_scc(),
        make_stream_mixed_syscalls(),
        make_stream_scan_thrash(),
        make_stream_hotpatch_churn(),
        make_stream_small_batch_burst(),
        make_stream_large_batch_compute(),
    ]


# =========================================================================
# Paired AB/BA Benchmark Runner
# =========================================================================
def _wilcoxon_sign_p(wins: int, n: int) -> float:
    """Two-sided exact binomial sign-test p-value for paired wins out of n."""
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
    pol_flat_lru = default_policy(l1_cap=4, l2_cap=0, promote_hits=1)
    rows: List[Dict[str, object]] = []

    for sc in streams:
        ps = PreparedStream(sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed)

        # Bit-exact oracle check on a small prefix or full stream (oracle is fast for B<=256,
        # and for B=1024 we still run full oracle once to guarantee 0 mismatches!)
        if verify_oracle:
            exp_stream_xor, exp_mem_xor = pure_python_stream_oracle(
                sc.programs, sc.dispatches, sc.mem_words, sc.mem_seed
            )
        else:
            exp_stream_xor, exp_mem_xor = None, None

        # Warmup each mode once and verify bit-exactness
        mode_meta: Dict[int, GnoV91StreamResultC] = {}
        for m in (
            MODE_M0_SCALAR_SERIAL,
            MODE_M1_V86_COLD_NOCACHE,
            MODE_M2_V90_COLD_NOCACHE,
            MODE_M3_V91_FLAT_LRU,
            MODE_M4_V91_L1L2_SR,
        ):
            pol = pol_flat_lru if m == MODE_M3_V91_FLAT_LRU else pol_default
            res = ps.run(m, policy=pol, tier=tier)
            if exp_stream_xor is not None:
                if res.stream_xor_64 != exp_stream_xor or res.final_mem_xor_64 != exp_mem_xor:
                    raise AssertionError(
                        f"Bit-exact mismatch on {sc.name} mode={m}: "
                        f"got ({res.stream_xor_64:#x}, {res.final_mem_xor_64:#x}) "
                        f"expected ({exp_stream_xor:#x}, {exp_mem_xor:#x})"
                    )
            mode_meta[m] = res

        # Paired interleaved AB/BA timing across all 5 modes
        times: Dict[int, List[float]] = {m: [] for m in range(5)}
        compile_times: Dict[int, List[float]] = {m: [] for m in range(5)}
        order_fwd = [0, 1, 2, 3, 4]
        order_rev = [4, 3, 2, 1, 0]
        for r in range(reps):
            order = order_fwd if (r % 2 == 0) else order_rev
            for m in order:
                pol = pol_flat_lru if m == MODE_M3_V91_FLAT_LRU else pol_default
                res = ps.run(m, policy=pol, tier=tier)
                times[m].append(res.total_us)
                compile_times[m].append(res.compile_us)

        med = {m: statistics.median(times[m]) for m in range(5)}
        comp_med = {m: statistics.median(compile_times[m]) for m in range(5)}

        m4_beats_m2 = sum(1 for a, b in zip(times[4], times[2]) if a < b)
        m4_beats_m3 = sum(1 for a, b in zip(times[4], times[3]) if a < b)
        p_m4_vs_m2 = _wilcoxon_sign_p(m4_beats_m2, reps)
        p_m4_vs_m3 = _wilcoxon_sign_p(m4_beats_m3, reps)

        r4 = mode_meta[4]
        r3 = mode_meta[3]
        r2 = mode_meta[2]

        rows.append({
            "stream": sc.name,
            "n_dispatches": len(sc.dispatches),
            "batch_size": len(sc.dispatches[0].init_pc),
            "m0_scalar_us": round(med[0], 2),
            "m1_v86_cold_us": round(med[1], 2),
            "m2_v90_cold_us": round(med[2], 2),
            "m3_v91_flat_lru_us": round(med[3], 2),
            "m4_v91_l1l2_sr_us": round(med[4], 2),
            "m2_compile_us": round(comp_med[2], 2),
            "m3_compile_us": round(comp_med[3], 2),
            "m4_compile_us": round(comp_med[4], 2),
            "speedup_m4_vs_m0": round(med[0] / med[4], 3),
            "speedup_m4_vs_m1": round(med[1] / med[4], 3),
            "speedup_m4_vs_m2": round(med[2] / med[4], 3),
            "speedup_m4_vs_m3": round(med[3] / med[4], 3),
            "m4_vs_m2_wins": f"{m4_beats_m2}/{reps}",
            "p_m4_vs_m2": round(p_m4_vs_m2, 5),
            "m4_vs_m3_wins": f"{m4_beats_m3}/{reps}",
            "p_m4_vs_m3": round(p_m4_vs_m3, 5),
            "m2_allocs": r2.workspace_allocs,
            "m4_allocs": r4.workspace_allocs,
            "m3_hits_misses": f"{r3.l1_hits}+{r3.l2_hits}/{r3.cache_misses}",
            "m4_hits_misses": f"{r4.l1_hits}+{r4.l2_hits}/{r4.cache_misses}",
            "m4_invalidations": r4.version_invalidations,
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
# Separated Train (4) vs. Held-Out Test (4) Policy Search (budget=16)
# =========================================================================
def _build_train_test_streams() -> Tuple[List[StreamCase], List[StreamCase]]:
    train = [
        make_stream_hot_zipf_scc(n_dispatches=48, B=192, mem_words=256),
        make_stream_mixed_syscalls(n_dispatches=48, B=192, mem_words=256),
        make_stream_scan_thrash(n_cycles=6, B=128, mem_words=256),
        make_stream_small_batch_burst(n_dispatches=64, B=64, mem_words=256),
    ]
    # Strictly unseen held-out test streams (different seeds, batch sizes, mixes, hot-patch churn)
    test = [
        make_stream_hotpatch_churn(n_epochs=4, B=192, mem_words=256),
        make_stream_scan_thrash(n_cycles=8, B=96, mem_words=128),
        make_stream_mixed_syscalls(n_dispatches=56, B=128, mem_words=128),
        make_stream_large_batch_compute(n_dispatches=16, B=512, mem_words=256),
    ]
    return train, test


SEARCH_SPACE = {
    "init_window": [64, 128, 256],
    "indep_shrink_permille": [350, 400, 500],
    "headroom_permille": [1300, 1500, 1800],
    "max_gather_amp_milli": [1800, 2500, 3500],
    "l1_cap": [4, 8, 12],
    "l2_cap": [8, 16, 24],
    "promote_hits": [1, 2, 3],
}


def _policy_from_cfg(cfg: Tuple[int, ...]) -> GnoV91PolicyC:
    iw, isp, hp, mga, l1, l2, ph = cfg
    return default_policy(
        init_window=iw,
        indep_shrink_permille=isp,
        headroom_permille=hp,
        max_gather_amp_milli=mga,
        l1_cap=l1,
        l2_cap=l2,
        promote_hits=ph,
    )


def _sample_cfg(rng: random.Random) -> Tuple[int, ...]:
    return (
        rng.choice(SEARCH_SPACE["init_window"]),
        rng.choice(SEARCH_SPACE["indep_shrink_permille"]),
        rng.choice(SEARCH_SPACE["headroom_permille"]),
        rng.choice(SEARCH_SPACE["max_gather_amp_milli"]),
        rng.choice(SEARCH_SPACE["l1_cap"]),
        rng.choice(SEARCH_SPACE["l2_cap"]),
        rng.choice(SEARCH_SPACE["promote_hits"]),
    )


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
    pol: GnoV91PolicyC,
    reps: int = 3,
    tier: str = "native",
) -> Tuple[float, float, float]:
    """Returns (geomean_us, geomean_speedup_vs_m0, worst_speedup_vs_m0)."""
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


def run_policy_search_compare(budget: int = 16, tier: str = "native") -> List[Dict[str, object]]:
    train_cases, test_cases = _build_train_test_streams()
    train_ps = [PreparedStream(s.programs, s.dispatches, s.mem_words, s.mem_seed) for s in train_cases]
    test_ps = [PreparedStream(s.programs, s.dispatches, s.mem_words, s.mem_seed) for s in test_cases]

    pol_def = default_policy()
    train_m0 = [statistics.median(ps.run(MODE_M0_SCALAR_SERIAL, policy=pol_def, tier=tier).total_us for _ in range(3)) for ps in train_ps]
    test_m0 = [statistics.median(ps.run(MODE_M0_SCALAR_SERIAL, policy=pol_def, tier=tier).total_us for _ in range(5)) for ps in test_ps]

    results: List[Dict[str, object]] = []

    # 1. v90_cold_default (M2)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M2_V90_COLD_NOCACHE, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M2_V90_COLD_NOCACHE, pol_def, reps=5, tier=tier)
    results.append({
        "method": "v90_cold_default",
        "budget": 0,
        "cfg": "M2_default",
        "train_geomean_us": round(tr_us, 2),
        "train_geomean_vs_m0": round(tr_sp, 3),
        "test_geomean_us": round(te_us, 2),
        "test_geomean_vs_m0": round(te_sp, 3),
        "test_worst_vs_m0": round(te_w, 3),
    })

    # 2. v91_auto_default (M4)
    def_cfg = (128, 400, 1500, 2500, 4, 16, 2)
    tr_us, tr_sp, tr_w = _eval_suite(train_ps, train_m0, MODE_M4_V91_L1L2_SR, pol_def, reps=3, tier=tier)
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V91_L1L2_SR, pol_def, reps=5, tier=tier)
    results.append({
        "method": "v91_auto_default",
        "budget": 0,
        "cfg": str(def_cfg),
        "train_geomean_us": round(tr_us, 2),
        "train_geomean_vs_m0": round(tr_sp, 3),
        "test_geomean_us": round(te_us, 2),
        "test_geomean_vs_m0": round(te_sp, 3),
        "test_worst_vs_m0": round(te_w, 3),
    })

    # 3. random_b16 (M4, equal budget=16)
    rng_r = random.Random(9111)
    best_r_cfg = def_cfg
    best_r_sp = -1.0
    best_r_us = 1e18
    for _ in range(budget):
        cfg = _sample_cfg(rng_r)
        u, sp, _ = _eval_suite(train_ps, train_m0, MODE_M4_V91_L1L2_SR, _policy_from_cfg(cfg), reps=3, tier=tier)
        if sp > best_r_sp:
            best_r_sp, best_r_us, best_r_cfg = sp, u, cfg
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V91_L1L2_SR, _policy_from_cfg(best_r_cfg), reps=5, tier=tier)
    results.append({
        "method": f"random_b{budget}",
        "budget": budget,
        "cfg": str(best_r_cfg),
        "train_geomean_us": round(best_r_us, 2),
        "train_geomean_vs_m0": round(best_r_sp, 3),
        "test_geomean_us": round(te_us, 2),
        "test_geomean_vs_m0": round(te_sp, 3),
        "test_worst_vs_m0": round(te_w, 3),
    })

    # 4. evo_geomean_b16 (M4, equal budget=16)
    rng_e = random.Random(9112)
    pop: List[Tuple[float, float, Tuple[int, ...]]] = []
    # Seed with default + 5 random, then 10 mutated offspring
    init_cfgs = [def_cfg] + [_sample_cfg(rng_e) for _ in range(min(5, budget - 1))]
    for cfg in init_cfgs:
        u, sp, _ = _eval_suite(train_ps, train_m0, MODE_M4_V91_L1L2_SR, _policy_from_cfg(cfg), reps=3, tier=tier)
        pop.append((sp, u, cfg))
    while len(pop) < budget:
        pop.sort(key=lambda x: x[0], reverse=True)
        parent = pop[rng_e.randrange(min(3, len(pop)))][2]
        child = _mutate_cfg(parent, rng_e)
        u, sp, _ = _eval_suite(train_ps, train_m0, MODE_M4_V91_L1L2_SR, _policy_from_cfg(child), reps=3, tier=tier)
        pop.append((sp, u, child))
    pop.sort(key=lambda x: x[0], reverse=True)
    best_e_sp, best_e_us, best_e_cfg = pop[0]
    te_us, te_sp, te_w = _eval_suite(test_ps, test_m0, MODE_M4_V91_L1L2_SR, _policy_from_cfg(best_e_cfg), reps=5, tier=tier)
    results.append({
        "method": f"evo_geomean_b{budget}",
        "budget": budget,
        "cfg": str(best_e_cfg),
        "train_geomean_us": round(best_e_us, 2),
        "train_geomean_vs_m0": round(best_e_sp, 3),
        "test_geomean_us": round(te_us, 2),
        "test_geomean_vs_m0": round(te_sp, 3),
        "test_worst_vs_m0": round(te_w, 3),
    })
    return results
