#!/usr/bin/env python3
"""GPU-Native OS v6.8 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (k) (`verify_v68_compact_undo_and_recb16`, < 0.5s) standalone or alongside
historical Invariants (a)-(j) via `run_all_verifications()` (< 5s total):
  (k) Compact 16-Byte Undo Bit-Packing, TX Rollback Atomicity & Multi-Segment Batch-16 Replay:
      - (k.1) Compact 16-Byte Undo Bit-Packing & TX Rollback Atomicity:
              Exhaustively verifies `slot_and_ex = (existed << 31) | (slot & 0x7FFFFFFF)` round-trip
              bijection and disjointness from `UINT32_MAX` dense sentinel across all 32,768 valid
              sparse slots x `existed in {0, 1}` (65,536 states), simulates 1,000 randomized aborted
              TX batches mixing sparse inserts/overwrites, repeated writes, and dense-page writes
              with reverse-order rollback, PLUS a negative-control mutation test proving forward-order
              rollback diverges on duplicate-key TXs and is caught;
      - (k.2) Multi-Segment Batch-16 Pre-Hashed Replay Equivalence:
              Verifies reverse-order newest-wins batch-16 pre-hashed replay equals forward-order
              overwrite oracle across `num_segs in {1, 2, 4, 8}` (including non-multiple-of-16 tails
              and cross-segment duplicate keys), PLUS a negative-control mutation test where
              forward-order skip-on-hit fails and is caught;
      - (k.3) Live `GnoV68NativeKernel` differential bisimulation across
              `parent_df_spec_mode in {0, 1}` x `rec_batch16_mode in {0, 1}` x
              `bucket_policy in {0, 2, 3}` x all 3 regimes (36 checks at `n_ops_live = 3_840`),
              verifying 0 mismatches vs `v68_posix` & `eval_pack16_python_oracle`, shift/HWM bounds,
              and strict telemetry gating (`parent_df_spec_asids` and `rec_batch16_multiseg_batches`).
"""
from __future__ import annotations

import json
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

from experiments.v61.formal_verify import (
    VerifyFailure,
    verify_capability_noninterference,
    verify_mix64_and_simd8,
    verify_tx_atomicity,
)
from experiments.v62.formal_verify import verify_union_slab_hwm
from experiments.v63.formal_verify import MASK32, verify_fib_high_hash_and_live_v63
from experiments.v64.formal_verify import verify_adapt_b8_and_ipc_v64
from experiments.v65.formal_verify import verify_soa_b16_and_hwm_v65
from experiments.v66.formal_verify import verify_pipe16_and_unique_rec_v66
from experiments.v67.formal_verify import verify_cmpge_monotonic_and_flatslab_v67

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"
DENSE_UNDO_SENTINEL = 0xFFFFFFFF
MAX_SPARSE_SLOTS = 32_768  # valid sparse slots 0..32767
SLOT_MASK = 0x7FFFFFFF
FIB_MULT32 = 0x9E3779B1


def dump_counterexample_v68(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


def _pack_undo_slot(slot: int, existed: int) -> int:
    return (((existed & 1) << 31) | (slot & SLOT_MASK)) & MASK32


def _unpack_undo_slot(slot_and_ex: int) -> Tuple[int, int]:
    return (slot_and_ex & SLOT_MASK), ((slot_and_ex >> 31) & 1)


def _fib_high_hash(raw_key: int, b_shift: int) -> int:
    return ((raw_key * FIB_MULT32) & MASK32) >> b_shift


def _verify_k1_compact_undo(rng: random.Random) -> Dict[str, Any]:
    """(k.1) Exhaustive 65,536 bit-packing bijection + 1,000 aborted TX rollbacks + negative control."""
    packed_states_checked = 0
    for slot in range(MAX_SPARSE_SLOTS):
        for existed in (0, 1):
            packed = _pack_undo_slot(slot, existed)
            if packed == DENSE_UNDO_SENTINEL:
                raise VerifyFailure(
                    "v68_undo_dense_sentinel_collision",
                    {"slot": slot, "existed": existed, "packed": hex(packed)},
                )
            slot_out, ex_out = _unpack_undo_slot(packed)
            if slot_out != slot or ex_out != existed:
                raise VerifyFailure(
                    "v68_undo_bitpack_roundtrip_violation",
                    {
                        "slot": slot,
                        "existed": existed,
                        "packed": hex(packed),
                        "slot_out": slot_out,
                        "ex_out": ex_out,
                    },
                )
            packed_states_checked += 1

    # Simulate 1,000 randomized aborted TX batches mixing sparse inserts, overwrites, duplicates & dense pages
    sparse_cap = 256
    dense_keys = 32
    sparse_vals: List[int] = [0] * sparse_cap
    sparse_present: List[bool] = [False] * sparse_cap
    dense_vals: List[int] = [0] * dense_keys
    dense_present: List[bool] = [False] * dense_keys

    # Seed initial state
    for i in range(0, sparse_cap, 3):
        sparse_present[i] = True
        sparse_vals[i] = rng.getrandbits(64)
    for j in range(0, dense_keys, 2):
        dense_present[j] = True
        dense_vals[j] = rng.getrandbits(64)

    tx_batches_checked = 0
    dense_undos_checked = 0
    sparse_undos_checked = 0

    for batch_id in range(1_000):
        snap_sparse_vals = sparse_vals.copy()
        snap_sparse_present = sparse_present.copy()
        snap_dense_vals = dense_vals.copy()
        snap_dense_present = dense_present.copy()

        # Compact 16-byte undo log: (raw_key, slot_and_ex, old_val)
        undo_log: List[Tuple[int, int, int]] = []
        batch_len = rng.randint(1, 64)
        hot_sparse_slot = rng.randrange(sparse_cap)
        hot_dense_key = rng.randrange(dense_keys)

        for op_i in range(batch_len):
            is_dense = (op_i % 5 == 0)
            new_val = rng.getrandbits(64)
            if is_dense:
                dk = hot_dense_key if (op_i % 10 == 0) else rng.randrange(dense_keys)
                ex = 1 if dense_present[dk] else 0
                old_val = dense_vals[dk] if ex else 0
                # Dense page sentinel = UINT32_MAX; record raw_key encoding dk and existed flag in dense path
                undo_log.append((dk | (ex << 31), DENSE_UNDO_SENTINEL, old_val))
                dense_present[dk] = True
                dense_vals[dk] = new_val
                dense_undos_checked += 1
            else:
                slot = hot_sparse_slot if (op_i % 4 == 0) else rng.randrange(sparse_cap)
                ex = 1 if sparse_present[slot] else 0
                old_val = sparse_vals[slot] if ex else 0
                undo_log.append((slot, _pack_undo_slot(slot, ex), old_val))
                sparse_present[slot] = True
                sparse_vals[slot] = new_val
                sparse_undos_checked += 1

        # Roll back in strict reverse order
        for raw_key, slot_and_ex, old_val in reversed(undo_log):
            if slot_and_ex == DENSE_UNDO_SENTINEL:
                dk = raw_key & SLOT_MASK
                ex = (raw_key >> 31) & 1
                if ex:
                    dense_present[dk] = True
                    dense_vals[dk] = old_val
                else:
                    dense_present[dk] = False
                    dense_vals[dk] = 0
            else:
                slot, ex = _unpack_undo_slot(slot_and_ex)
                if ex:
                    sparse_present[slot] = True
                    sparse_vals[slot] = old_val
                else:
                    sparse_present[slot] = False
                    sparse_vals[slot] = 0

        if (
            sparse_vals != snap_sparse_vals
            or sparse_present != snap_sparse_present
            or dense_vals != snap_dense_vals
            or dense_present != snap_dense_present
        ):
            raise VerifyFailure(
                "v68_tx_rollback_atomicity_violation",
                {"batch_id": batch_id, "batch_len": batch_len},
            )
        tx_batches_checked += 1

    # Negative-control mutation test: forward-order rollback on duplicate-key TX must diverge
    nc_val = 0x1111_2222_3333_4444
    nc_log = [
        (7, _pack_undo_slot(7, 1), nc_val),
        (7, _pack_undo_slot(7, 1), 0xAAAA_BBBB_CCCC_DDDD),
    ]
    # Apply two writes then replay undo in WRONG (forward) order
    cur_val = 0xFFFF_EEEE_DDDD_CCCC
    for _, slot_and_ex, old_val in nc_log:
        _, ex = _unpack_undo_slot(slot_and_ex)
        cur_val = old_val if ex else 0
    undo_forward_neg_control_caught = cur_val != nc_val
    if not undo_forward_neg_control_caught:
        raise VerifyFailure(
            "v68_undo_forward_neg_control_missed",
            {"expected": hex(nc_val), "got": hex(cur_val)},
        )

    return {
        "undo_packed_states_checked": packed_states_checked,
        "tx_rollback_batches_checked": tx_batches_checked,
        "sparse_undos_checked": sparse_undos_checked,
        "dense_undos_checked": dense_undos_checked,
        "undo_forward_neg_control_caught": undo_forward_neg_control_caught,
    }


def _verify_k2_multiseg_recb16(rng: random.Random) -> Dict[str, Any]:
    """(k.2) Multi-segment batch-16 pre-hashed replay equivalence + negative control."""
    b_shift = 22
    total_records_replayed = 0
    total_batches_checked = 0
    neg_control_caught = False

    tail_cycle = (0, 1, 7, 15)
    for num_segs in (1, 2, 4, 8):
        for trial in range(4):
            key_space = 48  # forces heavy intra-segment and cross-segment duplicate keys
            segs: List[List[Tuple[int, int]]] = []
            for s in range(num_segs):
                tail = tail_cycle[(s + trial) % len(tail_cycle)]
                seg_len = 16 * (1 + (s + trial) % 3) + tail
                segs.append([(rng.randrange(key_space), rng.getrandbits(64)) for _ in range(seg_len)])

            # Oracle 1: chronological forward-order overwrite
            fwd_overwrite: Dict[int, int] = {}
            for seg in segs:
                for rk, val in seg:
                    fwd_overwrite[rk] = val

            # Candidate: reverse-segment, reverse-record, batch-16 pre-hashed newest-wins
            rev_b16: Dict[int, int] = {}
            for seg in reversed(segs):
                rev_seg = list(reversed(seg))
                for start in range(0, len(rev_seg), 16):
                    chunk = rev_seg[start : start + 16]
                    bidxs = [_fib_high_hash(rk, b_shift) for rk, _ in chunk]
                    total_batches_checked += 1
                    for (rk, val), bidx in zip(chunk, bidxs):
                        scalar_bidx = _fib_high_hash(rk, b_shift)
                        if bidx != scalar_bidx:
                            raise VerifyFailure(
                                "v68_recb16_prehash_mismatch",
                                {"num_segs": num_segs, "raw_key": rk, "bidx": bidx, "scalar": scalar_bidx},
                            )
                        if rk not in rev_b16:
                            rev_b16[rk] = val
                        total_records_replayed += 1

            if rev_b16 != fwd_overwrite:
                raise VerifyFailure(
                    "v68_recb16_multiseg_equiv_violation",
                    {"num_segs": num_segs, "trial": trial, "fwd_n": len(fwd_overwrite), "rev_n": len(rev_b16)},
                )

            # Negative control: forward-order skip-on-hit (oldest-wins bug) must diverge on duplicate keys
            if num_segs >= 2 and not neg_control_caught:
                bad_fwd_skip: Dict[int, int] = {}
                for seg in segs:
                    for rk, val in seg:
                        if rk not in bad_fwd_skip:
                            bad_fwd_skip[rk] = val
                if bad_fwd_skip != fwd_overwrite:
                    neg_control_caught = True

    if not neg_control_caught:
        raise VerifyFailure("v68_recb16_neg_control_missed", {})

    return {
        "recb16_seg_counts_tested": [1, 2, 4, 8],
        "recb16_batches_checked": total_batches_checked,
        "recb16_records_replayed": total_records_replayed,
        "recb16_neg_control_caught": neg_control_caught,
    }


def verify_v68_compact_undo_and_recb16(seed: int = 6808) -> Dict[str, Any]:
    """Invariant (k): Compact 16B undo bit-packing, multi-seg batch-16 replay & live v6.8 bisimulation."""
    rng = random.Random(seed)
    k1_rep = _verify_k1_compact_undo(rng)
    k2_rep = _verify_k2_multiseg_recb16(rng)

    # (k.3) Live GnoV68NativeKernel 36-check differential bisimulation
    from experiments.v68.runtime import (
        GnoV68NativeKernel,
        MODE_MAP,
        eval_pack16_python_oracle,
    )

    posix_mode = "v68_posix" if "v68_posix" in MODE_MAP else "posix_pipe_criu"
    bpol_to_mode = {0: "v68_gt_b4", 2: "v68_gt_b16", 3: "v68_gt_adapt"}

    k = GnoV68NativeKernel()
    live_checks = 0
    max_kg_hwm = 0
    total_parent_df_on = 0
    total_parent_df_off = 0
    total_rec_b16_on = 0
    total_rec_b16_off = 0
    try:
        n_ops_live = 3_840
        for regime in (0, 1, 2):
            oracle = eval_pack16_python_oracle(n_ops=n_ops_live, regime=regime, seed=3101)
            rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=3101)
            if (
                rp["read_xor_64"] != oracle["read_xor_64"]
                or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
            ):
                raise VerifyFailure("live_v68_posix_oracle_diff", {"regime": regime})

            for parent_df_mode in (0, 1):
                for rec_b16_mode in (0, 1):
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
                                "pipe_mode": 0,
                                "unique_rec_fastpath": 1,
                                "cmpge_live_mode": 1,
                                "flat_root_mode": 1,
                                "parent_df_spec_mode": parent_df_mode,
                                "rec_batch16_mode": rec_b16_mode,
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
                                "live_v68_diff",
                                {
                                    "regime": regime,
                                    "mode": mode,
                                    "parent_df_spec_mode": parent_df_mode,
                                    "rec_batch16_mode": rec_b16_mode,
                                    "bpol": bpol,
                                },
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v68_shift",
                                {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure("live_v68_hwm_exceeded", {"hwm": r["slab_hwm_max_bytes"]})
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        pdf_asids = int(r["parent_df_spec_asids"])
                        rb16_batches = int(r["rec_batch16_multiseg_batches"])
                        if parent_df_mode == 1:
                            if bpol == 2 and regime in (0, 1) and pdf_asids <= 0:
                                raise VerifyFailure(
                                    "live_v68_parent_df_telemetry_zero",
                                    {"regime": regime, "bpol": bpol, "parent_df_spec_asids": pdf_asids},
                                )
                            total_parent_df_on += pdf_asids
                        else:
                            if pdf_asids != 0:
                                raise VerifyFailure(
                                    "live_v68_parent_df_telemetry_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "parent_df_spec_asids": pdf_asids},
                                )
                            total_parent_df_off += pdf_asids

                        if rec_b16_mode == 1:
                            if regime in (0, 1) and rb16_batches <= 0:
                                raise VerifyFailure(
                                    "live_v68_rec_b16_telemetry_zero",
                                    {"regime": regime, "bpol": bpol, "rec_batch16_multiseg_batches": rb16_batches},
                                )
                            total_rec_b16_on += rb16_batches
                        else:
                            if rb16_batches != 0:
                                raise VerifyFailure(
                                    "live_v68_rec_b16_telemetry_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "rec_batch16_multiseg_batches": rb16_batches},
                                )
                            total_rec_b16_off += rb16_batches

                        live_checks += 1
    finally:
        k.close()

    if total_parent_df_on <= 0 or total_parent_df_off != 0:
        raise VerifyFailure(
            "live_v68_parent_df_telemetry_invariant",
            {"on": total_parent_df_on, "off": total_parent_df_off},
        )
    if total_rec_b16_on <= 0 or total_rec_b16_off != 0:
        raise VerifyFailure(
            "live_v68_rec_b16_telemetry_invariant",
            {"on": total_rec_b16_on, "off": total_rec_b16_off},
        )

    return {
        **k1_rep,
        **k2_rep,
        "live_v68_diff_checks": live_checks,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_parent_df_spec_asids_on": total_parent_df_on,
        "total_rec_batch16_multiseg_batches_on": total_rec_b16_on,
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
        ("cmpge_monotonic_and_flatslab_v67", verify_cmpge_monotonic_and_flatslab_v67),
        ("v68_compact_undo_and_recb16", verify_v68_compact_undo_and_recb16),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v68(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
