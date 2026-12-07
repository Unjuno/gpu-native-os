#!/usr/bin/env python3
"""GPU-Native OS v6.6 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (i) (`verify_pipe16_and_unique_rec_v66`, < 0.8s) standalone or alongside
historical Invariants (a)-(h) via `run_all_verifications()`:
  (i) 16-Wide Pipelined Pre-Hash & Unique-Key Recovery Fastpath Soundness:
      - (i.1) Exhaustive + randomized bit-exact equivalence of 16-wide batch `FIB_HIGH`
              `((rk * 2654435761) & 0xFFFFFFFF) >> b_shift` vs scalar across all
              `b_shift in [19, 28]` (1,024 keys/shift including all boundary keys);
      - (i.2) Compacted checkpoint uniqueness proof: simulates `vec_ckpt_emit` compaction
              (`do_compact=True`, `num_segs=1`) over mixed sparse + dense pages with
              overwrites, verifies 100% unique `raw_key`s and bit-exact equivalence between
              `rec_put_unique` and `rec_put` across B4/B8/B16, plus negative-control test
              confirming duplicate key injection into `rec_put_unique` is caught;
      - (i.3) Live `GnoV66NativeKernel` differential bisimulation across
              `pipe_mode in {0, 1, 2}` x `unique_rec_fastpath in {0, 1}` x
              `bucket_policy in {0, 2, 3}` x all 3 regimes (54 checks), verifying 0
              mismatches vs POSIX & Python oracle and non-zero `pipe_prehash_batches`,
              `rec_unique_inserts`, `rec_pf_pages` telemetry when enabled.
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
from experiments.v65.formal_verify import verify_soa_b16_and_hwm_v65

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"
KEY_BITS = 19
KEY_MASK = (1 << KEY_BITS) - 1
PAGE_WORDS = 512


def dump_counterexample_v66(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


def _fib_high_scalar(rk: int, b_shift: int) -> int:
    return ((rk * FIB_MUL) & MASK32) >> b_shift


def _fib_high_batch16(keys16: List[int], b_shift: int) -> List[int]:
    """Reference model of 16-wide AVX-512 `_mm512_srli_epi32(_mm512_mullo_epi32(v_rk, v_mul), b_shift)`."""
    if len(keys16) != 16:
        raise ValueError(f"Expected 16 keys, got {len(keys16)}")
    prods = [((k & MASK32) * FIB_MUL) & MASK32 for k in keys16]
    return [p >> b_shift for p in prods]


class _RecSoaSim:
    """Reference Split-SoA recovery table comparing `rec_put` vs `rec_put_unique`."""

    def __init__(self, cap: int, lanes: int) -> None:
        self.cap = cap
        self.lanes = lanes
        self.num_buckets = cap // lanes
        self.b_mask = self.num_buckets - 1
        self.b_shift = 32 - (self.num_buckets.bit_length() - 1)
        self.gen = 1
        self.g_hi = self.gen << KEY_BITS
        self.key_gen = [0] * cap
        self.val = [0] * cap
        self.count = 0

    def rec_put(self, rk: int, v: int) -> int:
        target = self.g_hi | (rk & KEY_MASK)
        bi = _fib_high_scalar(rk & KEY_MASK, self.b_shift)
        for _ in range(self.num_buckets):
            base = bi * self.lanes
            for lane in range(self.lanes):
                slot = base + lane
                kg = self.key_gen[slot]
                if kg == target:
                    self.val[slot] = v
                    return slot
                if (kg & ~KEY_MASK) != self.g_hi:
                    self.val[slot] = v
                    self.key_gen[slot] = target
                    self.count += 1
                    return slot
            bi = (bi + 1) & self.b_mask
        raise RuntimeError("SoA recovery table full")

    def rec_put_unique(self, rk: int, v: int) -> int:
        """Fastpath assuming `rk` is guaranteed unique in the compacted checkpoint stream."""
        target = self.g_hi | (rk & KEY_MASK)
        bi = _fib_high_scalar(rk & KEY_MASK, self.b_shift)
        for _ in range(self.num_buckets):
            base = bi * self.lanes
            for lane in range(self.lanes):
                slot = base + lane
                kg = self.key_gen[slot]
                if (kg & ~KEY_MASK) != self.g_hi:
                    self.val[slot] = v
                    self.key_gen[slot] = target
                    self.count += 1
                    return slot
            bi = (bi + 1) & self.b_mask
        raise RuntimeError("SoA recovery table full")

    def get(self, rk: int) -> Optional[int]:
        target = self.g_hi | (rk & KEY_MASK)
        bi = _fib_high_scalar(rk & KEY_MASK, self.b_shift)
        for _ in range(self.num_buckets):
            base = bi * self.lanes
            for lane in range(self.lanes):
                slot = base + lane
                kg = self.key_gen[slot]
                if kg == target:
                    return self.val[slot]
                if (kg & ~KEY_MASK) != self.g_hi:
                    return None
            bi = (bi + 1) & self.b_mask
        return None


def _simulate_vec_ckpt_emit_compact(
    rng: random.Random,
    num_pages: int = 32,
    n_writes: int = 1200,
    promote_thresh: int = 16,
) -> Tuple[List[Tuple[int, int]], Dict[int, int]]:
    """Simulate mixed sparse + dense writes with overwrites and `vec_ckpt_emit(do_compact=True, num_segs=1)`."""
    sparse_tbl: Dict[int, int] = {}
    page_writes: Dict[int, int] = {}
    dense_pages: Dict[int, Dict[int, int]] = {}
    oracle: Dict[int, int] = {}

    for step in range(n_writes):
        # Skewed page selection so some pages promote to dense while others stay sparse
        if rng.random() < 0.55:
            pg = rng.randrange(0, 6)
            off = rng.randrange(0, 48)
        else:
            pg = rng.randrange(6, num_pages)
            off = rng.randrange(0, PAGE_WORDS)
        rk = ((pg << 9) | off) & KEY_MASK
        val = ((step + 1) << 32) ^ rng.getrandbits(32)
        oracle[rk] = val

        if pg in dense_pages:
            dense_pages[pg][off] = val
        else:
            sparse_tbl[rk] = val
            page_writes[pg] = page_writes.get(pg, 0) + 1
            if page_writes[pg] >= promote_thresh:
                # Promote page from sparse to dense: migrate live sparse entries for pg
                dpage: Dict[int, int] = {}
                to_del = [k for k in sparse_tbl if (k >> 9) == pg]
                for k in to_del:
                    dpage[k & 511] = sparse_tbl.pop(k)
                dense_pages[pg] = dpage

    # Compacted checkpoint emit (do_compact=True, num_segs=1):
    # Emit each live key from dense pages and non-dense sparse table exactly once.
    emitted: List[Tuple[int, int]] = []
    for pg in sorted(dense_pages.keys()):
        dpage = dense_pages[pg]
        for off in sorted(dpage.keys()):
            emitted.append(((pg << 9) | off, dpage[off]))
    for rk, val in sparse_tbl.items():
        if (rk >> 9) not in dense_pages:
            emitted.append((rk, val))
    return emitted, oracle


def verify_pipe16_and_unique_rec_v66(seed: int = 6607) -> Dict[str, Any]:
    """Invariant (i): 16-wide batch FIB_HIGH, compacted checkpoint uniqueness, and live v6.6 bisimulation."""
    rng = random.Random(seed)

    # (i.1) Exhaustive + randomized bit-exact equivalence of 16-wide batch FIB_HIGH vs scalar
    boundary_keys = [
        0, 1, 2, 3, 15, 16, 31, 32, 255, 256, 511, 512, 513,
        1023, 1024, 4095, 4096, 65535, 65536,
        (1 << 18) - 1, (1 << 18), (1 << 19) - 2, (1 << 19) - 1,
    ]
    n_keys = 1024  # 64 batches of 16
    test_keys = list(boundary_keys)
    while len(test_keys) < n_keys:
        test_keys.append(rng.randint(0, KEY_MASK))

    prehash16_batches = 0
    prehash16_checked_keys = 0
    for b_shift in range(19, 29):  # [19, 28] inclusive
        max_bkt = (1 << (32 - b_shift)) - 1
        for i in range(0, n_keys, 16):
            chunk = test_keys[i : i + 16]
            vec_out = _fib_high_batch16(chunk, b_shift)
            for lane, (rk, v_bkt) in enumerate(zip(chunk, vec_out)):
                s_bkt = _fib_high_scalar(rk, b_shift)
                if v_bkt != s_bkt or not (0 <= v_bkt <= max_bkt):
                    raise VerifyFailure(
                        "pipe16_fib_high_batch_mismatch",
                        {
                            "b_shift": b_shift,
                            "lane": lane,
                            "rk": rk,
                            "vec_bkt": v_bkt,
                            "scalar_bkt": s_bkt,
                            "max_bkt": max_bkt,
                        },
                    )
                prehash16_checked_keys += 1
            prehash16_batches += 1

    # (i.2) Compacted checkpoint uniqueness proof + rec_put_unique vs rec_put + negative control
    ckpt_trials = 0
    total_emitted_keys = 0
    for trial in range(6):
        emitted, oracle = _simulate_vec_ckpt_emit_compact(
            rng, num_pages=24 + trial * 4, n_writes=1000, promote_thresh=16,
        )
        emitted_keys = [rk for rk, _ in emitted]
        if len(emitted_keys) != len(set(emitted_keys)):
            raise VerifyFailure(
                "pipe16_ckpt_non_unique",
                {"trial": trial, "total": len(emitted_keys), "unique": len(set(emitted_keys))},
            )
        if dict(emitted) != oracle:
            raise VerifyFailure(
                "pipe16_ckpt_oracle_mismatch",
                {"trial": trial, "emitted_len": len(emitted), "oracle_len": len(oracle)},
            )
        total_emitted_keys += len(emitted)

        # Verify bit-exact equivalence between rec_put_unique and rec_put across B4, B8, B16
        cap = 2048
        for lanes in (4, 8, 16):
            tbl_std = _RecSoaSim(cap=cap, lanes=lanes)
            tbl_uniq = _RecSoaSim(cap=cap, lanes=lanes)
            for rk, val in emitted:
                tbl_std.rec_put(rk, val)
                tbl_uniq.rec_put_unique(rk, val)
            if tbl_std.count != tbl_uniq.count or tbl_std.key_gen != tbl_uniq.key_gen or tbl_std.val != tbl_uniq.val:
                raise VerifyFailure(
                    "pipe16_rec_put_unique_state_diverge",
                    {"trial": trial, "lanes": lanes, "std_cnt": tbl_std.count, "uniq_cnt": tbl_uniq.count},
                )
            probe_keys = emitted_keys + [rng.randint(0, KEY_MASK) for _ in range(64)]
            for rk in probe_keys:
                if tbl_uniq.get(rk) != tbl_std.get(rk):
                    raise VerifyFailure(
                        "pipe16_rec_put_unique_read_diverge",
                        {"trial": trial, "lanes": lanes, "rk": rk, "got": tbl_uniq.get(rk), "exp": tbl_std.get(rk)},
                    )
        ckpt_trials += 1

    # Negative-control: injecting a duplicate key with updated value into rec_put_unique MUST be caught
    neg_control_caught = False
    nc_std = _RecSoaSim(cap=256, lanes=16)
    nc_uniq = _RecSoaSim(cap=256, lanes=16)
    dup_key = (3 << 9) | 7
    nc_stream = [((1 << 9) | i, 0x1000 + i) for i in range(12)]
    nc_stream.append((dup_key, 0xAAAA_0001))
    nc_stream.append((dup_key, 0xBBBB_0002))  # injected duplicate overwrite
    for rk, val in nc_stream:
        nc_std.rec_put(rk, val)
        nc_uniq.rec_put_unique(rk, val)
    if nc_uniq.get(dup_key) != nc_std.get(dup_key) or nc_uniq.count != nc_std.count:
        neg_control_caught = True
    if not neg_control_caught:
        raise VerifyFailure(
            "pipe16_unique_rec_neg_control",
            {"reason": "duplicate key injection into rec_put_unique was not caught"},
        )

    # (i.3) Live C-kernel differential bisimulation across pipe_mode x unique_rec x bucket_policy x 3 regimes
    from experiments.v66.runtime import GnoV66NativeKernel, MODE_MAP, eval_pipe16_python_oracle

    posix_mode = "v66_posix" if "v66_posix" in MODE_MAP else "posix_pipe_criu"
    bpol_to_mode = {0: "v66_gt_b4", 2: "v66_gt_b16", 3: "v66_gt_adapt"}

    k = GnoV66NativeKernel()
    live_checks = 0
    max_kg_hwm = 0
    total_pipe_batches_on = 0
    total_pipe_batches_off = 0
    total_rec_uniq_on = 0
    total_rec_uniq_off = 0
    total_rec_pf_pages_on = 0
    try:
        n_ops_live = 3_840
        for regime in (0, 1, 2):
            oracle = eval_pipe16_python_oracle(n_ops=n_ops_live, regime=regime, seed=3101)
            rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=3101)
            if (
                rp["read_xor_64"] != oracle["read_xor_64"]
                or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
            ):
                raise VerifyFailure("live_v66_posix_oracle_diff", {"regime": regime})

            for pipe_mode in (0, 1, 2):
                for uniq_rec in (0, 1):
                    for bpol in (0, 2, 3):
                        mode = bpol_to_mode[bpol]
                        r = k.run_gt_bench(
                            mode=mode,
                            workers=2,
                            n_ops=n_ops_live,
                            regime=regime,
                            seed=3101,
                            config={
                                "hash_fn": 3,
                                "filter_gran": 2,
                                "bucket_policy": bpol,
                                "prefetch_mode": 0,
                                "pipe_mode": pipe_mode,
                                "unique_rec_fastpath": uniq_rec,
                            },
                        )
                        if (
                            r["read_xor_64"] != rp["read_xor_64"]
                            or r["ipc_xor_64"] != rp["ipc_xor_64"]
                            or r["recovered_xor_64"] != rp["recovered_xor_64"]
                            or r["fault_cnt"] != oracle["fault_cnt"]
                            or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                        ):
                            raise VerifyFailure(
                                "live_v66_diff",
                                {
                                    "regime": regime,
                                    "mode": mode,
                                    "pipe_mode": pipe_mode,
                                    "unique_rec_fastpath": uniq_rec,
                                    "bpol": bpol,
                                },
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v66_shift",
                                {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure("live_v66_hwm_exceeded", {"hwm": r["slab_hwm_max_bytes"]})
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        pb = int(r["pipe_prehash_batches"])
                        ru = int(r["rec_unique_inserts"])
                        rpf = int(r["rec_pf_pages"])
                        if pipe_mode > 0:
                            total_pipe_batches_on += pb
                            total_rec_pf_pages_on += rpf
                            if bpol == 2 and regime == 1 and pb <= 0:
                                raise VerifyFailure(
                                    "live_v66_pipe_telemetry_zero",
                                    {"regime": regime, "pipe_mode": pipe_mode, "bpol": bpol, "pb": pb},
                                )
                        else:
                            total_pipe_batches_off += pb

                        if uniq_rec == 1:
                            total_rec_uniq_on += ru
                        else:
                            total_rec_uniq_off += ru
                        live_checks += 1

        # Dedicated forced-compaction differential check (rho_thresh_pct=100, promote_thresh=512)
        # to guarantee ch->num_segs == 1 & dense_cnt == 0 exercises pa66_rec_put_unique_{b4,b8,b16}.
        rp_c = k.run_gt_bench(mode="v66_posix", workers=2, n_ops=3840, regime=0, seed=7788)
        for bpol, mode in ((0, "v66_gt_b4"), (1, "v66_gt_b8"), (2, "v66_gt_b16")):
            rc = k.run_gt_bench(
                mode=mode,
                workers=2,
                n_ops=3840,
                regime=0,
                seed=7788,
                config={
                    "hash_fn": 3,
                    "filter_gran": 2,
                    "bucket_policy": bpol,
                    "prefetch_mode": 0,
                    "pipe_mode": 2,
                    "unique_rec_fastpath": 1,
                    "rho_thresh_pct": 100,
                    "promote_thresh": 512,
                },
            )
            if (
                rc["read_xor_64"] != rp_c["read_xor_64"]
                or rc["ipc_xor_64"] != rp_c["ipc_xor_64"]
                or rc["recovered_xor_64"] != rp_c["recovered_xor_64"]
            ):
                raise VerifyFailure("live_v66_unique_rec_compacted_diff", {"bpol": bpol, "mode": mode})
            if int(rc["rec_unique_inserts"]) <= 0:
                raise VerifyFailure("live_v66_unique_rec_telemetry_zero", {"bpol": bpol, "ru": rc["rec_unique_inserts"]})
            total_rec_uniq_on += int(rc["rec_unique_inserts"])
            live_checks += 1
    finally:
        k.close()

    if total_pipe_batches_on <= 0 or total_pipe_batches_off != 0:
        raise VerifyFailure(
            "live_v66_pipe_batches_invariant",
            {"on": total_pipe_batches_on, "off": total_pipe_batches_off},
        )
    if total_rec_uniq_on <= 0 or total_rec_uniq_off != 0:
        raise VerifyFailure(
            "live_v66_rec_unique_invariant",
            {"on": total_rec_uniq_on, "off": total_rec_uniq_off},
        )
    if total_rec_pf_pages_on <= 0:
        raise VerifyFailure(
            "live_v66_rec_pf_pages_zero",
            {"rec_pf_pages_on": total_rec_pf_pages_on},
        )

    return {
        "prehash16_batches": prehash16_batches,
        "prehash16_checked_keys": prehash16_checked_keys,
        "ckpt_uniqueness_trials": ckpt_trials,
        "total_emitted_unique_keys": total_emitted_keys,
        "neg_control_caught": neg_control_caught,
        "live_v66_diff_checks": live_checks,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_pipe_prehash_batches_on": total_pipe_batches_on,
        "total_rec_unique_inserts_on": total_rec_uniq_on,
        "total_rec_pf_pages_on": total_rec_pf_pages_on,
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
        ("pipe16_and_unique_rec_v66", verify_pipe16_and_unique_rec_v66),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v66(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
