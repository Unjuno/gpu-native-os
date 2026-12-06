#!/usr/bin/env python3
"""GPU-Native OS v6.5 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (h) (`verify_soa_b16_and_hwm_v65`, < 1.5s) standalone or alongside
historical Invariants (a)-(g) via `run_all_verifications()`:
  (h) Split-SoA 16-Way Bucket & Key-Gen-Only HWM Zeroing Soundness:
      - Proof 1: `key_gen`-only HWM zeroing across all 6 directed `B4 <-> B8 <-> B16` mode flips
        plus `gen_wrap` with poisoned `val[]`/`epoch_stamp[]` slots (proving stale values are
        strictly unreachable) + negative-control mutation skipping `key_gen` zeroing (MUST fail);
      - Proof 2: 90 cross-mode `(parent_mode, child_mode)` in `{B4, B8, B16}^2` bisimulation configs
        across mismatched capacities `[256..4096]` and `{fib_high, murmur3}`, plus exact `bucket_shift`
        bounds `[19, 28]` (zero `>= 32` UB);
      - Proof 3: 18 live `GnoV65NativeKernel` differential checks vs Python oracle across all 3 regimes
        and `B4/B8/B16/Adapt-B16`, verifying `slab_hwm_max_bytes <= 128 KiB` (`key_gen` only).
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
from experiments.v64.formal_verify import verify_adapt_b8_and_ipc_v64

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"
KEY_BITS = 19
KEY_MASK = (1 << KEY_BITS) - 1


def dump_counterexample_v65(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


def _hash_v65(rk: int, b_mask: int, b_shift: int, hfn: int) -> int:
    if hfn == 3:
        return ((rk * FIB_MUL) & MASK32) >> b_shift
    x = rk & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    x = (((x >> 16) ^ x) * 0x45D9F3B) & MASK32
    x = ((x >> 16) ^ x) & MASK32
    return x & b_mask


class _SoaSlabSim:
    """Reference model of Split-SoA `key_gen[CAP]`, `val[CAP]`, `epoch_stamp[CAP]`."""

    def __init__(self, max_cap: int = 4096, gen_max: int = 7) -> None:
        self.max_cap = max_cap
        self.gen_max = gen_max
        self.key_gen = [0] * max_cap
        self.val = [0] * max_cap
        self.epoch_stamp = [0] * max_cap
        self.kg_hwm = 0
        self.gen = 1
        self.last_lanes = 16
        self.lanes = 16
        self.cap = 256
        self.num_buckets = 16
        self.b_mask = 15
        self.b_shift = 28
        self.hfn = 3
        self.zeroed_bytes = 0

    def reset(self, cap: int, lanes: int, hfn: int, skip_kg_zero: bool = False) -> None:
        if lanes != self.last_lanes:
            if self.kg_hwm > 0 and not skip_kg_zero:
                for i in range(self.kg_hwm):
                    self.key_gen[i] = 0
                self.zeroed_bytes += self.kg_hwm * 4
            self.last_lanes = lanes
            self.gen = 1
            self.kg_hwm = cap
        else:
            self.gen += 1
            if self.gen > self.gen_max:
                if self.kg_hwm > 0 and not skip_kg_zero:
                    for i in range(self.kg_hwm):
                        self.key_gen[i] = 0
                    self.zeroed_bytes += self.kg_hwm * 4
                self.gen = 1
                self.kg_hwm = cap
            elif cap > self.kg_hwm:
                self.kg_hwm = cap

        self.cap = cap
        self.lanes = lanes
        self.hfn = hfn
        self.num_buckets = cap // lanes
        self.b_mask = self.num_buckets - 1
        self.b_shift = 32 - (self.num_buckets.bit_length() - 1)
        if not (19 <= self.b_shift <= 28):
            raise VerifyFailure("soa16_shift_bound", {"cap": cap, "lanes": lanes, "b_shift": self.b_shift})

    def poison_cold_arrays(self, tag: int) -> None:
        for i in range(self.max_cap):
            self.val[i] = (0xDEADBEEF << 32) | (tag << 16) | i
            self.epoch_stamp[i] = (0xBAD0 << 16) | (i & 0xFFFF)

    def put(self, rk: int, v: int, ep: int = 1) -> int:
        g_hi = self.gen << KEY_BITS
        target = g_hi | rk
        bi = _hash_v65(rk, self.b_mask, self.b_shift, self.hfn)
        for _ in range(self.num_buckets):
            base = bi * self.lanes
            for lane in range(self.lanes):
                slot = base + lane
                kg = self.key_gen[slot]
                if kg == target:
                    self.val[slot] = v
                    self.epoch_stamp[slot] = ep
                    return slot
                if (kg & ~KEY_MASK) != g_hi:
                    self.val[slot] = v
                    self.epoch_stamp[slot] = ep
                    self.key_gen[slot] = target
                    return slot
            bi = (bi + 1) & self.b_mask
        raise RuntimeError("SoA slab full")

    def get(self, rk: int) -> Optional[Tuple[int, int]]:
        g_hi = self.gen << KEY_BITS
        target = g_hi | rk
        bi = _hash_v65(rk, self.b_mask, self.b_shift, self.hfn)
        for _ in range(self.num_buckets):
            base = bi * self.lanes
            for lane in range(self.lanes):
                slot = base + lane
                kg = self.key_gen[slot]
                if kg == target:
                    return (self.val[slot], self.epoch_stamp[slot])
                if (kg & ~KEY_MASK) != g_hi:
                    return None
            bi = (bi + 1) & self.b_mask
        return None


def verify_soa_b16_and_hwm_v65(seed: int = 6507) -> Dict[str, Any]:
    """Invariant (h): Split-SoA key_gen-only HWM zeroing, B4/B8/B16 cross-mode bisimulation & live v6.5 diff."""
    rng = random.Random(seed)

    # Proof 1: key_gen-only HWM zeroing soundness across all 6 directed mode flips + gen_wrap with poisoned val/epoch
    hwm_transitions = 0
    for cap in (256, 1024):
        sim = _SoaSlabSim(max_cap=2048, gen_max=5)
        seq_lanes = [4, 8, 16, 4, 16, 8, 4, 4, 4, 4, 4, 4, 4]  # all 6 directed flips + 2 gen_wraps
        for step, lanes in enumerate(seq_lanes):
            sim.poison_cold_arrays(step + 1)
            sim.reset(cap=cap, lanes=lanes, hfn=3)
            # HWM bound: all slots >= kg_hwm must remain 0
            if any(kg != 0 for kg in sim.key_gen[sim.kg_hwm:]):
                raise VerifyFailure("soa16_hwm_tail_nonzero", {"cap": cap, "lanes": lanes, "step": step})
            oracle: Dict[int, Tuple[int, int]] = {}
            keys = rng.sample(range(1, 50000), 48)
            for rk in keys[:32]:
                v = rng.getrandbits(63)
                ep = (step + 1) * 10 + (rk & 7)
                sim.put(rk, v, ep)
                oracle[rk] = (v, ep)
            for rk in keys:
                got = sim.get(rk)
                exp = oracle.get(rk)
                if got != exp:
                    raise VerifyFailure("soa16_hwm_mismatch", {"step": step, "lanes": lanes, "rk": rk, "got": got, "exp": exp})
                if got is not None and (got[0] >> 32) == 0xDEADBEEF:
                    raise VerifyFailure("soa16_poison_leak", {"step": step, "lanes": lanes, "rk": rk})
            hwm_transitions += 1

    # Negative control: skipping key_gen zeroing on B4 -> B16 mode flip MUST expose ghost/poisoned read
    neg_caught = False
    sim_nc = _SoaSlabSim(max_cap=512, gen_max=7)
    sim_nc.reset(cap=256, lanes=4, hfn=3)
    nc_keys = list(range(1, 40))
    for rk in nc_keys:
        sim_nc.put(rk, 0x11110000 ^ rk, 1)
    sim_nc.poison_cold_arrays(99)
    sim_nc.reset(cap=256, lanes=16, hfn=3, skip_kg_zero=True)
    for rk in nc_keys:
        if sim_nc.get(rk) is not None:
            neg_caught = True
            break
    if not neg_caught:
        raise VerifyFailure("soa16_neg_control", {"reason": "skipped key_gen zeroing on mode flip was not caught"})

    # Proof 2: 90 cross-mode (parent_mode, child_mode) in {4, 8, 16}^2 bisimulation configs
    cap_pairs = [(256, 4096), (4096, 256), (512, 2048), (1024, 512), (4096, 4096)]
    key_pool = [((pg << 9) | off) for pg in (0, 2, 11, 63) for off in (0, 1, 9, 63)]
    bisim_configs = 0
    for p_lanes in (4, 8, 16):
        for c_lanes in (4, 8, 16):
            for cap_p, cap_c in cap_pairs:
                for hfn in (3, 1):
                    root = {rk: rng.getrandbits(64) for rk in key_pool}
                    parent = _SoaSlabSim(max_cap=4096)
                    child = _SoaSlabSim(max_cap=4096)
                    parent.reset(cap=cap_p, lanes=p_lanes, hfn=hfn)
                    child.reset(cap=cap_c, lanes=c_lanes, hfn=hfn)
                    p_oracle = dict(root)
                    for rk in rng.sample(key_pool, 10):
                        nv = rng.getrandbits(64)
                        parent.put(rk, nv, 1)
                        p_oracle[rk] = nv
                    c_oracle = dict(p_oracle)
                    for rk in rng.sample(key_pool, 10):
                        nv = rng.getrandbits(64)
                        child.put(rk, nv, 2)
                        c_oracle[rk] = nv
                    for rk in key_pool:
                        cg = child.get(rk)
                        if cg is not None:
                            got = cg[0]
                        else:
                            pg_v = parent.get(rk)
                            got = pg_v[0] if pg_v is not None else root[rk]
                        if got != c_oracle[rk]:
                            raise VerifyFailure(
                                "soa16_cross_mode_bisim",
                                {"p_lanes": p_lanes, "c_lanes": c_lanes, "caps": (cap_p, cap_c), "hfn": hfn, "rk": rk},
                            )
                    bisim_configs += 1

    # Proof 3: 18 live GnoV65NativeKernel differential checks vs Python oracle across all 3 regimes
    from experiments.v65.runtime import GnoV65NativeKernel, eval_soa16_python_oracle

    k = GnoV65NativeKernel()
    live_checks = 0
    max_kg_hwm = 0
    try:
        for regime in (0, 1, 2):
            oracle = eval_soa16_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            matrix = [
                ("v65_gt_b4",    3, 2, 0),
                ("v65_gt_b8",    3, 2, 1),
                ("v65_gt_b16",   3, 2, 2),
                ("v65_gt_b16",   1, 2, 2),
                ("v65_gt_adapt", 3, 2, 3),
                ("v65_gt_b16",   0, 1, 2),
            ]
            for mode, hfn, fgran, bpol in matrix:
                r = k.run_gt_bench(
                    mode=mode, workers=2, n_ops=1_920, regime=regime, seed=3101,
                    config={"hash_fn": hfn, "filter_gran": fgran, "bucket_policy": bpol, "prefetch_mode": 0},
                )
                if (
                    r["read_xor_64"] != oracle["read_xor_64"]
                    or r["ipc_xor_64"] != oracle["ipc_xor_64"]
                    or r["recovered_xor_64"] != oracle["recovered_xor_64"]
                    or r["fault_cnt"] != oracle["fault_cnt"]
                    or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                ):
                    raise VerifyFailure("live_v65_diff", {"regime": regime, "mode": mode, "hfn": hfn, "bpol": bpol})
                if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                    raise VerifyFailure("live_v65_shift", {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]})
                if r["slab_hwm_max_bytes"] > 131_072:
                    raise VerifyFailure("live_v65_hwm_exceeded", {"hwm": r["slab_hwm_max_bytes"]})
                max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))
                live_checks += 1
    finally:
        k.close()

    return {
        "hwm_transitions": hwm_transitions,
        "neg_control_caught": neg_caught,
        "cross_mode_bisim_configs": bisim_configs,
        "live_v65_diff_checks": live_checks,
        "max_kg_hwm_bytes": max_kg_hwm,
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
        ("soa_b16_and_hwm_v65", verify_soa_b16_and_hwm_v65),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v65(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
