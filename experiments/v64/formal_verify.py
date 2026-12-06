#!/usr/bin/env python3
"""GPU-Native OS v6.4 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies seven core architectural invariants without external SMT solver dependencies:
  (a) Exact 64-bit modular `mix64` bijection + 16-bit exhaustive surjectivity + SIMD-8 XOR equivalence.
  (b) Exhaustive bounded TX atomicity & rollback idempotence across sparse/dense states + 300 fuzz traces.
  (c) Exhaustive 864-state capability non-interference hyperproperty + 20,000 fuzz trials.
  (d) Exhaustive sparse-to-dense promotion bisimulation.
  (e) Union-Slab High-Water-Mark (`slab_hwm_bytes`) partial-zeroing safety + negative-control mutation check.
  (f) Top-Bit Fibonacci Hashing (`GNO_GT_HASH_FIB_HIGH`) bijection, shift-safety & structured dispersion.
  (g) Adaptive `B4 <-> B8` Cross-Mode Soundness, Overflow-Gate Monotonicity & Specialized IPC Equivalence:
      - Proof 1: 200 randomized cross-mode parent(B4, shift_p) + child(B8, shift_c) read/write/undo/recovery
        bisimulation traces across 4 mismatched capacity triples + negative-control shift-aliasing check;
      - Proof 2: Exhaustive 5,140-case overflow-gate monotonicity & zero-false-trigger proof;
      - Proof 3: 20 live `GnoV64NativeKernel` differential checks confirming 0 mismatches vs Python oracle,
        specialized IPC fastpath exactness, and `hot_overwrite` (0) vs `massive_sparse` (>0) B8 gate separation.
"""
from __future__ import annotations

import json
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from experiments.v61.formal_verify import (
    VerifyFailure,
    verify_capability_noninterference,
    verify_mix64_and_simd8,
    verify_tx_atomicity,
)
from experiments.v62.formal_verify import verify_union_slab_hwm
from experiments.v63.formal_verify import (
    FIB_MUL,
    MASK32,
    verify_fib_high_hash_and_live_v63,
)

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


def dump_counterexample_v64(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


def _hash_v64(rk: int, b_mask: int, b_shift: int, hfn: int) -> int:
    if hfn == 3:
        return ((rk * FIB_MUL) & MASK32) >> b_shift
    x = rk & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    x = ((x >> 16) ^ x) & MASK32
    return x & b_mask


class _BucketArenaSim:
    def __init__(self, cap: int, lanes: int, hfn: int) -> None:
        self.cap = cap
        self.lanes = lanes
        self.hfn = hfn
        self.num_buckets = cap // lanes
        self.b_mask = self.num_buckets - 1
        self.b_shift = 32 - (self.num_buckets.bit_length() - 1)
        self.slots: List[List[Optional[Tuple[int, int]]]] = [[None] * lanes for _ in range(self.num_buckets)]

    def probe(self, rk: int, override_shift: Optional[int] = None) -> Optional[int]:
        sh = self.b_shift if override_shift is None else override_shift
        bi = _hash_v64(rk, self.b_mask, sh, self.hfn)
        if bi >= self.num_buckets:
            return None
        for _ in range(self.num_buckets):
            bkt = self.slots[bi]
            for entry in bkt:
                if entry is None:
                    return None
                if entry[0] == rk:
                    return entry[1]
            bi = (bi + 1) & self.b_mask
        return None

    def put(self, rk: int, val: int) -> Tuple[int, int, bool, Optional[int]]:
        bi = _hash_v64(rk, self.b_mask, self.b_shift, self.hfn)
        for _ in range(self.num_buckets):
            bkt = self.slots[bi]
            for lane, entry in enumerate(bkt):
                if entry is None:
                    bkt[lane] = (rk, val)
                    return bi, lane, False, None
                if entry[0] == rk:
                    old = entry[1]
                    bkt[lane] = (rk, val)
                    return bi, lane, True, old
            bi = (bi + 1) & self.b_mask
        raise RuntimeError("arena full")

    def restore_slot(self, bi: int, lane: int, rk: int, val: int) -> None:
        self.slots[bi][lane] = (rk, val)


def _resolve_bmode_model(mode: int, ab8_mode: int, is_phase0: bool, p0_done: int, p0_ovf_sum: int, thresh: int) -> int:
    if mode == 1:
        return 1
    if mode == 2:
        return 2
    if ab8_mode == 0:
        return 1
    if ab8_mode == 1:
        return 2
    if is_phase0 or p0_done == 0:
        return 1
    eff_t = thresh if thresh != 0 else 32
    avg_ovf = p0_ovf_sum // p0_done
    return 2 if avg_ovf >= eff_t else 1


def verify_adapt_b8_and_ipc_v64(seed: int = 6407) -> Dict[str, Any]:
    """Invariant (g): Cross-mode B4/B8 bisimulation, overflow-gate monotonicity & live v6.4 differential."""
    rng = random.Random(seed)
    key_pool = [((pg << 9) | off) for pg in (0, 1, 7, 31, 128) for off in (0, 1, 8, 63)]

    # Proof 1: 200 cross-mode parent(B4, shift_p) + child(B8, shift_c) bisimulation traces
    cap_triples = [(256, 512, 1024), (512, 256, 512), (1024, 2048, 512), (2048, 512, 1024)]
    bisim_traces = 0
    for cap_p, cap_c, cap_r in cap_triples:
        for hfn in (1, 3):
            for _ in range(25):
                root = {rk: rng.getrandbits(64) for rk in key_pool}
                parent = _BucketArenaSim(cap_p, 4, hfn)
                parent_oracle = dict(root)
                for _ in range(12):
                    rk = rng.choice(key_pool)
                    v = rng.getrandbits(64)
                    parent.put(rk, v)
                    parent_oracle[rk] = v

                child = _BucketArenaSim(cap_c, 8, hfn)
                child_oracle = dict(parent_oracle)
                ckpt_log: List[Tuple[int, int]] = []

                def read_child(ar: _BucketArenaSim, rk: int, bad_parent_shift: Optional[int] = None) -> int:
                    v = ar.probe(rk)
                    if v is not None:
                        return v
                    pv = parent.probe(rk, override_shift=bad_parent_shift)
                    return pv if pv is not None else root[rk]

                for _ in range(32):
                    act = rng.randrange(4)
                    if act == 0:
                        rk = rng.choice(key_pool)
                        if read_child(child, rk) != child_oracle[rk]:
                            raise VerifyFailure("cross_mode_read", {"rk": rk, "hfn": hfn, "caps": (cap_p, cap_c)})
                    elif act in (1, 2):
                        commit = (act == 1)
                        undo = []
                        batch = [(rng.choice(key_pool), rng.getrandbits(64)) for _ in range(4)]
                        for rk, nv in batch:
                            bi, lane, ex, ov = child.put(rk, nv)
                            undo.append((bi, lane, rk, ex, ov))
                        if commit:
                            for rk, nv in batch:
                                child_oracle[rk] = nv
                                ckpt_log.append((rk, nv))
                        else:
                            for bi, lane, rk, ex, ov in reversed(undo):
                                rv = ov if ex else (parent.probe(rk) if parent.probe(rk) is not None else root[rk])
                                child.restore_slot(bi, lane, rk, rv)
                    else:
                        rec = _BucketArenaSim(cap_r, 8, hfn)
                        for rk, nv in ckpt_log:
                            rec.put(rk, nv)
                        for rk in key_pool:
                            if read_child(rec, rk) != child_oracle[rk]:
                                raise VerifyFailure("cross_mode_recover", {"rk": rk, "hfn": hfn, "caps": (cap_p, cap_c, cap_r)})
                for rk in key_pool:
                    if read_child(child, rk) != child_oracle[rk]:
                        raise VerifyFailure("cross_mode_final", {"rk": rk, "hfn": hfn})
                bisim_traces += 1

    # Negative control: hashing B4 parent with mismatched B8 child shift MUST diverge
    neg_caught = False
    parent_nc = _BucketArenaSim(256, 4, 3)   # shift = 26
    child_nc = _BucketArenaSim(2048, 8, 3)   # shift = 24
    for rk in key_pool[:16]:
        parent_nc.put(rk, 0xCAFE0000 ^ rk)
    for rk in key_pool[:16]:
        if parent_nc.probe(rk, override_shift=child_nc.b_shift) != (0xCAFE0000 ^ rk):
            neg_caught = True
            break
    if not neg_caught:
        raise VerifyFailure("cross_mode_neg_control", {"reason": "shift aliasing mutation was not detected"})

    # Proof 2: Exhaustive 5,140-case overflow-gate monotonicity & zero-false-trigger proof
    ovf_cases = 0
    for t in (16, 32, 64, 128):
        if _resolve_bmode_model(3, 2, True, 5, 5000, t) != 1:
            raise VerifyFailure("ovf_gate_phase0", {"thresh": t})
        if _resolve_bmode_model(3, 2, False, 0, 5000, t) != 1:
            raise VerifyFailure("ovf_gate_p0_zero", {"thresh": t})
        for p0_done in range(1, 6):
            prev = 1
            for avg_ovf in range(0, 257):
                got = _resolve_bmode_model(3, 2, False, p0_done, avg_ovf * p0_done, t)
                exp = 2 if avg_ovf >= t else 1
                if got != exp:
                    raise VerifyFailure("ovf_gate_boundary", {"t": t, "avg_ovf": avg_ovf, "got": got, "exp": exp})
                if avg_ovf == 0 and got != 1:
                    raise VerifyFailure("ovf_gate_zero_false_trigger", {"t": t})
                if got < prev:
                    raise VerifyFailure("ovf_gate_monotone", {"t": t, "avg_ovf": avg_ovf})
                prev = got
                ovf_cases += 1
        # Override dominance
        if _resolve_bmode_model(1, 2, False, 5, 5000, t) != 1 or _resolve_bmode_model(2, 2, False, 5, 0, t) != 2:
            raise VerifyFailure("ovf_gate_override", {"thresh": t})
        if _resolve_bmode_model(3, 0, False, 5, 5000, t) != 1 or _resolve_bmode_model(3, 1, False, 5, 0, t) != 2:
            raise VerifyFailure("ovf_gate_ab8_override", {"thresh": t})

    # Proof 3: 20 live GnoV64NativeKernel differential, IPC fastpath & regime-gate checks
    from experiments.v64.runtime import GnoV64NativeKernel, eval_adapt_python_oracle

    k = GnoV64NativeKernel()
    live_checks = 0
    try:
        for regime in (0, 1, 2):
            oracle = eval_adapt_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            matrix = [
                ("v64_gt_adapt", 3, 2, 2, 32),
                ("v64_gt_adapt", 1, 2, 2, 16),
                ("v64_gt_b4",    3, 2, 0, 32),
                ("v64_gt_b8",    1, 2, 1, 64),
                ("v64_gt_adapt", 0, 2, 2, 128),
                ("v64_gt_adapt", 3, 1, 2, 32),
            ]
            for mode, hfn, fgran, ab8, bt in matrix:
                r = k.run_gt_bench(
                    mode=mode, workers=2, n_ops=1_920, regime=regime, seed=3101,
                    config={"hash_fn": hfn, "filter_gran": fgran, "adaptive_b8_mode": ab8, "b8_ovf_thresh": bt, "prefetch_mode": 0},
                )
                if (
                    r["read_xor_64"] != oracle["read_xor_64"]
                    or r["ipc_xor_64"] != oracle["ipc_xor_64"]
                    or r["recovered_xor_64"] != oracle["recovered_xor_64"]
                    or r["fault_cnt"] != oracle["fault_cnt"]
                    or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                ):
                    raise VerifyFailure("live_v64_diff", {"regime": regime, "mode": mode, "hfn": hfn, "fgran": fgran})
                if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 27):
                    raise VerifyFailure("live_v64_shift", {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]})
                if fgran == 2 and hfn in (1, 3):
                    if r["ipc_fastpath_slices"] <= 0:
                        raise VerifyFailure("live_v64_ipc_fp_missing", {"mode": mode, "hfn": hfn})
                else:
                    if r["ipc_fastpath_slices"] != 0:
                        raise VerifyFailure("live_v64_ipc_fp_unexpected", {"mode": mode, "hfn": hfn, "fgran": fgran})
                live_checks += 1

        # Regime-gate separation at n_ops=46,080 (hot_overwrite == 0 vs massive_sparse > 0), bit-exact vs POSIX
        cfg_gate = {"hash_fn": 3, "prefetch_mode": 0, "adaptive_b8_mode": 2, "load_factor_pct": 70, "b8_ovf_thresh": 32}
        p_hot = k.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=46_080, regime=2, seed=3101, config=cfg_gate)
        r_hot = k.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=46_080, regime=2, seed=3101, config=cfg_gate)
        p_sp = k.run_gt_bench(mode="posix_pipe_criu", workers=1, n_ops=46_080, regime=1, seed=3101, config=cfg_gate)
        r_sp = k.run_gt_bench(mode="v64_gt_adapt", workers=2, n_ops=46_080, regime=1, seed=3101, config=cfg_gate)
        if (
            r_hot["read_xor_64"] != p_hot["read_xor_64"] or r_hot["recovered_xor_64"] != p_hot["recovered_xor_64"]
            or r_sp["read_xor_64"] != p_sp["read_xor_64"] or r_sp["recovered_xor_64"] != p_sp["recovered_xor_64"]
        ):
            raise VerifyFailure("live_v64_gate_oracle", {})
        if r_hot["b8_gate_triggered"] != 0 or r_sp["b8_gate_triggered"] <= 0:
            raise VerifyFailure(
                "live_v64_gate_separation",
                {"hot": r_hot["b8_gate_triggered"], "sparse": r_sp["b8_gate_triggered"]},
            )
        live_checks += 2
    finally:
        k.close()

    return {
        "cross_mode_bisim_traces": bisim_traces,
        "cross_mode_neg_control_caught": neg_caught,
        "ovf_gate_exhaustive_cases": ovf_cases,
        "live_v64_diff_checks": live_checks,
        "hot_overwrite_b8_gate_triggered": r_hot["b8_gate_triggered"],
        "massive_sparse_b8_gate_triggered": r_sp["b8_gate_triggered"],
    }


def run_all_verifications() -> Dict[str, Any]:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {}
    for name, fn in [
        ("mix64_bijection_and_simd8", verify_mix64_and_simd8),
        ("tx_atomicity_and_rollback", verify_tx_atomicity),
        ("capability_noninterference", verify_capability_noninterference),
        ("union_slab_hwm_safety", verify_union_slab_hwm),
        ("fib_high_hash_and_live_v63", verify_fib_high_hash_and_live_v63),
        ("adapt_b8_and_ipc_v64", verify_adapt_b8_and_ipc_v64),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v64(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
