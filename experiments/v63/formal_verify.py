#!/usr/bin/env python3
"""GPU-Native OS v6.3 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies six core architectural invariants without external SMT solver dependencies:
  (a) Exact 64-bit modular `mix64` bijection + 16-bit exhaustive surjectivity + SIMD-8 XOR equivalence.
  (b) Exhaustive bounded TX atomicity & rollback idempotence across sparse/dense states + 300 fuzz traces.
  (c) Exhaustive 864-state capability non-interference hyperproperty + 20,000 fuzz trials.
  (d) Exhaustive sparse-to-dense promotion bisimulation.
  (e) Union-Slab High-Water-Mark (`slab_hwm_bytes`) partial-zeroing safety + negative-control mutation check.
  (f) Top-Bit Fibonacci Hashing (`GNO_GT_HASH_FIB_HIGH`) formal proof:
      - 32-bit modular bijection via exact inverse `FIB_INV = 0x0E8B2F51` (65,536 16-bit + 100,000 32-bit);
      - 16 `(cap, mode)` shift-safety & zero-OOB bounds proof (`bucket_shift in [19, 27]`);
      - 3 structured 19-bit `(pg << 9) | off` dispersion proofs + `hfn=0` clustering negative control;
      - 24 live `GnoV63NativeKernel` differential checks across `hfn in {0, 1, 2, 3}` and all 3 regimes.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import random
import sys
import time
from typing import Any, Dict, List

from experiments.v61.formal_verify import (
    VerifyFailure,
    verify_capability_noninterference,
    verify_mix64_and_simd8,
    verify_tx_atomicity,
    KernelModel,
    _apply_op,
)
from experiments.v62.formal_verify import verify_union_slab_hwm

MASK32 = 0xFFFFFFFF
FIB_MUL = 2654435761  # 0x9E3779B1 (odd -> invertible mod 2^32)
FIB_INV = 0x0E8B2F51  # exact modular inverse: (FIB_MUL * FIB_INV) & 0xFFFFFFFF == 1
COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


def dump_counterexample_v63(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


def fib_high_bucket(rk: int, bucket_shift: int) -> int:
    return ((rk * FIB_MUL) & MASK32) >> bucket_shift


def fib_low_bucket(rk: int, shift_bits: int, b_mask: int) -> int:
    return (((rk * FIB_MUL) & MASK32) >> shift_bits) & b_mask


def verify_fib_high_hash_and_live_v63(seed: int = 6306) -> Dict[str, Any]:
    """Invariant (f): Top-bit Fibonacci bijection, shift-safety, structured dispersion & live C differential."""
    # 1. Modular bijection on Z/2^32Z via verified exact inverse
    if ((FIB_MUL * FIB_INV) & MASK32) != 1:
        raise VerifyFailure("fib_bijection", {"reason": "FIB_INV is not modular inverse of FIB_MUL"})

    for x in range(65_536):
        y = (x * FIB_MUL) & MASK32
        if ((y * FIB_INV) & MASK32) != x:
            raise VerifyFailure("fib_bijection_16", {"x": x, "y": y})

    rng = random.Random(seed)
    rand_checks = 100_000
    for _ in range(rand_checks):
        x = rng.getrandbits(32)
        y = (x * FIB_MUL) & MASK32
        if ((y * FIB_INV) & MASK32) != x:
            raise VerifyFailure("fib_bijection_32", {"x": x, "y": y})

    # 2. Shift-safety & zero-OOB bounds across all 16 (cap, mode) combinations
    caps = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
    shift_pairs = 0
    for cap in caps:
        for mode_lanes in (4, 8):
            num_buckets = cap // mode_lanes
            bucket_bits = num_buckets.bit_length() - 1
            if (1 << bucket_bits) != num_buckets:
                raise VerifyFailure("fib_shift_pow2", {"cap": cap, "lanes": mode_lanes})
            bucket_shift = 32 - bucket_bits
            if not (19 <= bucket_shift <= 27):
                raise VerifyFailure("fib_shift_range", {"cap": cap, "lanes": mode_lanes, "shift": bucket_shift})
            test_keys = [0, 1, 511, 512, (1 << 19) - 1, MASK32] + [rng.randrange(1 << 19) for _ in range(128)]
            for rk in test_keys:
                b_idx = fib_high_bucket(rk, bucket_shift)
                if not (0 <= b_idx < num_buckets):
                    raise VerifyFailure(
                        "fib_shift_oob",
                        {"cap": cap, "lanes": mode_lanes, "rk": rk, "b_idx": b_idx, "num_buckets": num_buckets},
                    )
            shift_pairs += 1

    # 3. Structured 19-bit (pg << 9) | off dispersion proof + hfn=0 clustering negative control
    # Simulate cap=8192 B4 => num_buckets=2048 (bucket_bits=11, bucket_shift=21, b_mask=2047)
    num_b = 2048
    b_shift = 21
    b_mask = num_b - 1
    structured_sets: Dict[str, List[int]] = {
        "page_stride_512": [(pg << 9) | 0 for pg in range(1024)],
        "multi_off_stride": [(pg << 9) | off for pg in range(256) for off in (0, 64, 128, 256)],
        "dense_4pages": [(pg << 9) | off for pg in range(4) for off in range(256)],
    }
    dispersion_stats: Dict[str, Any] = {}
    for name, keys in structured_sets.items():
        cnt_hi: Dict[int, int] = {}
        for rk in keys:
            bi = fib_high_bucket(rk, b_shift)
            cnt_hi[bi] = cnt_hi.get(bi, 0) + 1
        max_hi = max(cnt_hi.values())
        used_hi = len(cnt_hi)
        if max_hi > 4 or used_hi < 512:
            raise VerifyFailure(
                "fib_high_dispersion",
                {"pattern": name, "max_load": max_hi, "used_buckets": used_hi},
            )
        dispersion_stats[name] = {"fib_high_max_load": max_hi, "fib_high_used_buckets": used_hi}

    # Negative control: legacy hfn=0 on page_stride_512 MUST exhibit severe clustering
    cnt_lo: Dict[int, int] = {}
    for rk in structured_sets["page_stride_512"]:
        bi = fib_low_bucket(rk, 2, b_mask)
        cnt_lo[bi] = cnt_lo.get(bi, 0) + 1
    lo_max = max(cnt_lo.values())
    lo_used = len(cnt_lo)
    if lo_max < 64 or lo_used > 16:
        raise VerifyFailure(
            "fib_low_negative_control",
            {"reason": "legacy fib_low did not exhibit expected stride-512 clustering", "max_load": lo_max, "used": lo_used},
        )
    dispersion_stats["fib_low_page_stride_512_control"] = {"max_load": lo_max, "used_buckets": lo_used}

    # 4. Exhaustive promotion bisimulation (retained from v6.2)
    ops_alphabet = [("PUT", 0, 0, 101), ("PUT", 0, 1, 202), ("DEL", 0, 0), ("IPC", 0, 1, 0xBEEF)]
    exhaustive_pairs = 0
    for length in (1, 2, 3):
        for seq in itertools.product(ops_alphabet, repeat=length):
            ref = KernelModel(num_pages=1, page_cap=2)
            for op in seq:
                _apply_op(ref, op)
            ref_obs = ref.observe()
            for promo_t in range(length + 1):
                st = KernelModel(num_pages=1, page_cap=2)
                for step_i, op in enumerate(seq):
                    if step_i == promo_t:
                        st.promote(0)
                    _apply_op(st, op)
                if promo_t == length:
                    st.promote(0)
                if st.observe() != ref_obs:
                    raise VerifyFailure("promotion_bisimulation", {"seq": seq, "promo_t": promo_t})
                exhaustive_pairs += 1

    # 5. 24 live GnoV63NativeKernel differential checks across hfn in {0, 1, 2, 3} and all 3 regimes
    from experiments.v63.runtime import GnoV63NativeKernel, eval_hash_python_oracle

    k = GnoV63NativeKernel()
    live_checks = 0
    try:
        for regime in (0, 1, 2):
            oracle = eval_hash_python_oracle(n_ops=1_920, regime=regime, seed=3101)
            configs = [
                ("v63_gt_b4", 3, 2, 2, 8, 64, 0, 16),
                ("v63_gt_b8", 3, 2, 1, 4, 64, 1, 16),
                ("v63_gt_adapt", 3, 2, 2, 8, 64, 2, 16),
                ("v63_gt_b4", 1, 2, 0, 8, 64, 0, 16),
                ("v63_gt_adapt", 1, 2, 2, 8, 64, 2, 64),
                ("v63_gt_b4", 0, 2, 2, 8, 64, 0, 16),
                ("v63_gt_b8", 2, 2, 2, 8, 64, 1, 16),
                ("v63_gt_adapt", 3, 1, 2, 8, 64, 2, 512),  # LINE128 fallback check
            ]
            for mode, hfn, fgran, pf_mode, pf_dist, pf_gate, ab8, pt in configs:
                r = k.run_gt_bench(
                    mode=mode,
                    workers=2,
                    n_ops=1_920,
                    regime=regime,
                    seed=3101,
                    config={
                        "hash_fn": hfn,
                        "filter_gran": fgran,
                        "promote_thresh": pt,
                        "skew_mult": 8,
                        "load_factor_pct": 80,
                        "probe_step_mode": 2,
                        "prefetch_mode": pf_mode,
                        "prefetch_dist": pf_dist,
                        "pf_gate_pages": pf_gate,
                        "adaptive_b8_mode": ab8,
                    },
                )
                if (
                    r["read_xor_64"] != oracle["read_xor_64"]
                    or r["ipc_xor_64"] != oracle["ipc_xor_64"]
                    or r["recovered_xor_64"] != oracle["recovered_xor_64"]
                    or r["fault_cnt"] != oracle["fault_cnt"]
                    or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                ):
                    raise VerifyFailure(
                        "live_v63_kernel_invariance",
                        {"regime": regime, "mode": mode, "hfn": hfn, "fgran": fgran},
                    )
                if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 27):
                    raise VerifyFailure(
                        "live_v63_shift_bounds",
                        {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                    )
                if fgran == 2 and hfn in (1, 3) and r["hash_fastpath_dispatches"] == 0:
                    raise VerifyFailure("live_v63_fastpath_missing", {"mode": mode, "hfn": hfn})
                if (fgran != 2 or hfn in (0, 2)) and r["hash_fallback_dispatches"] == 0:
                    raise VerifyFailure("live_v63_fallback_missing", {"mode": mode, "hfn": hfn, "fgran": fgran})
                live_checks += 1
    finally:
        k.close()

    return {
        "fib_bijection_16bit": 65_536,
        "fib_bijection_32bit_rand": rand_checks,
        "shift_safety_configs": shift_pairs,
        "dispersion_stats": dispersion_stats,
        "exhaustive_promotion_pairs": exhaustive_pairs,
        "live_c_kernel_checks": live_checks,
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
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v63(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
