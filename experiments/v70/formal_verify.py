#!/usr/bin/env python3
"""GPU-Native OS v7.0 (`GNO-ROBUST16`) Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (m) (`verify_v70_dense_hot_recfast_and_huber_irls`) standalone or
alongside historical Invariants (a)-(l) via `run_all_verifications()` (13 invariants total):
  (m) Dense-Hot Speculative Batching, Fast Branchless/Reverse-Skip Recovery & Huber-IRLS Stability:
      - (m.1) Lockstep State-Machine Proof (5,000 sequences):
              * Branchless `touched_cnt=128` recovery reset safety (exact equivalence vs reference
                conditional reset across partial, empty, and saturated `touched_cnt=128` states);
              * Dense-hybrid multi-segment reverse-order skip-on-hit replay (`dp->dirty_bm`) vs
                forward-order overwrite across 5,000 multi-segment sequences;
              * Negative control proving corrupted forward-order skip-on-hit is caught;
      - (m.2) Live `GnoV70NativeKernel` 36-check differential verification at `n_ops=9,600`, `seed=3301`:
              `3 regimes x 3 bpols ({0, 2, 3}) x 4 (dh, rf)` vs `v70_posix` & `eval_robust16_python_oracle`,
              verifying bit-exactness, HWM/shift bounds, and strict telemetry gating for
              `dense_hot_spec_batches`, `rec_branchless_commits`, `rec_dense_rev_skips`, and
              `rec_ver_dense_free_blks`;
      - (m.3) Huber-IRLS Mathematical Stability & Outlier-Rejection Proof:
              * (m.3a) Monotone MM descent, convergence <= 25 iters, and bit-exact determinism across
                       20 seeded D-optimal Stage-1 matrices;
              * (m.3b) Bounded influence under 10x and 100x synthetic CFS spikes (`w_spike < 0.15` at 10x,
                       `< 0.08` at 100x; >= 3x lower drift than L2 ridge; plateau `< 0.05` from 10x to 100x);
              * (m.3c) 100% optimum recovery under 1 and 2 simultaneous 10x Stage-1 spikes across 10 seeds
                       + negative control proving unweighted `_promote_stage2_eb(0.15)` drops `c_star`
                       from raw top-1.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

import os as _os, sys as _sys
_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in _sys.path:
    _sys.path.insert(0, _REPO_ROOT)
from experiments.v61.formal_verify import (
    VerifyFailure,
    verify_capability_noninterference,
    verify_mix64_and_simd8,
    verify_tx_atomicity,
)
from experiments.v62.formal_verify import verify_union_slab_hwm
from experiments.v63.formal_verify import verify_fib_high_hash_and_live_v63
from experiments.v64.formal_verify import verify_adapt_b8_and_ipc_v64
from experiments.v65.formal_verify import verify_soa_b16_and_hwm_v65
from experiments.v66.formal_verify import verify_pipe16_and_unique_rec_v66
from experiments.v67.formal_verify import verify_cmpge_monotonic_and_flatslab_v67
from experiments.v68.formal_verify import verify_v68_compact_undo_and_recb16
from experiments.v69.formal_verify import verify_v69_dense_epoch_subset_and_ipc_inc_hash

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


def dump_counterexample_v70(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


def _replay_dense_forward(
    segments: List[List[Tuple[int, int]]],
    n_slots: int = 256,
) -> Tuple[List[int], List[int]]:
    """Reference chronological forward-order overwrite replay across multi-segment dense logs."""
    vals = [0] * n_slots
    dirty_bm = [0, 0, 0, 0]
    for seg in segments:
        for slot, val in seg:
            vals[slot] = val
            dirty_bm[slot >> 6] |= 1 << (slot & 63)
    return vals, dirty_bm


def _replay_dense_reverse_skip_on_hit(
    segments: List[List[Tuple[int, int]]],
    n_slots: int = 256,
) -> Tuple[List[int], List[int], int]:
    """v7.0 reverse-order skip-on-hit replay using dp->dirty_bm."""
    vals = [0] * n_slots
    dirty_bm = [0, 0, 0, 0]
    skips = 0
    for seg in reversed(segments):
        for slot, val in reversed(seg):
            w = slot >> 6
            bit = 1 << (slot & 63)
            if dirty_bm[w] & bit:
                skips += 1
                continue
            vals[slot] = val
            dirty_bm[w] |= bit
    return vals, dirty_bm, skips


def _replay_dense_forward_skip_on_hit_buggy(
    segments: List[List[Tuple[int, int]]],
    n_slots: int = 256,
) -> Tuple[List[int], List[int]]:
    """Corrupted forward-order skip-on-hit (negative control: drops later overwrites)."""
    vals = [0] * n_slots
    dirty_bm = [0, 0, 0, 0]
    for seg in segments:
        for slot, val in seg:
            w = slot >> 6
            bit = 1 << (slot & 63)
            if dirty_bm[w] & bit:
                continue
            vals[slot] = val
            dirty_bm[w] |= bit
    return vals, dirty_bm


def _verify_m1_lockstep_recfast_and_dense_rev_skip(rng: random.Random) -> Dict[str, Any]:
    """(m.1) 5,000-sequence lockstep proof of branchless touched_cnt=128 reset & dense reverse skip-on-hit."""
    n_pages = 128
    n_slots = 256
    sequences_checked = 0
    saturated_128_resets = 0
    partial_resets = 0
    model_dense_rev_skips = 0

    for seq_id in range(5_000):
        # Part A: Branchless touched_cnt=128 recovery reset safety
        mode_pick = rng.random()
        if mode_pick < 0.15:
            write_pages: List[int] = []
        elif mode_pick < 0.65:
            n_writes = rng.randint(1, 127)
            write_pages = [rng.randrange(n_pages) for _ in range(n_writes)]
        else:
            # Saturated case: touch all 128 distinct pages plus extra overwrites to hit touched_cnt == 128
            write_pages = list(range(n_pages)) + [rng.randrange(n_pages) for _ in range(rng.randint(1, 32))]
            rng.shuffle(write_pages)

        ref_dirty = [0] * n_pages
        br_dirty = [0] * n_pages
        ref_touched: List[int] = []
        # Branchless array has 129th dummy slot (index 128) so saturating store is OOB-safe
        br_touched = [0] * (n_pages + 1)
        br_cnt = 0

        for pg in write_pages:
            val = rng.getrandbits(32) | 1
            if ref_dirty[pg] == 0:
                ref_dirty[pg] = val
                ref_touched.append(pg)
            else:
                ref_dirty[pg] = val

            # Branchless touched_cnt tracking: record page into min(br_cnt, 128) and saturate br_cnt at 128
            was_clean = 1 if br_dirty[pg] == 0 else 0
            br_dirty[pg] = val
            store_idx = br_cnt if br_cnt < n_pages else n_pages
            br_touched[store_idx] = pg
            inc = was_clean & (1 if br_cnt < n_pages else 0)
            br_cnt += inc

        # Reference conditional reset
        for pg in ref_touched:
            ref_dirty[pg] = 0

        # Branchless v7.0 reset: when br_cnt == 128, clear full 128-page table; else clear br_touched[0..br_cnt-1]
        if br_cnt == n_pages:
            for pg in range(n_pages):
                br_dirty[pg] = 0
            saturated_128_resets += 1
        else:
            for i in range(br_cnt):
                br_dirty[br_touched[i]] = 0
            partial_resets += 1
        br_cnt = 0

        if br_dirty != ref_dirty or any(x != 0 for x in br_dirty):
            raise VerifyFailure(
                "v70_branchless_reset_violation",
                {"seq_id": seq_id, "n_writes": len(write_pages), "nonzero": [i for i, v in enumerate(br_dirty) if v != 0]},
            )

        # Part B: Dense-hybrid multi-segment reverse-order skip-on-hit replay vs forward-order overwrite
        n_segs = rng.randint(2, 6)
        hot_pool_sz = rng.choice([8, 16, 32, 64])
        hot_slots = [rng.randrange(n_slots) for _ in range(hot_pool_sz)]
        segments: List[List[Tuple[int, int]]] = []
        for _ in range(n_segs):
            seg_len = rng.randint(4, 24)
            seg = [(rng.choice(hot_slots), rng.getrandbits(64)) for _ in range(seg_len)]
            segments.append(seg)

        fwd_vals, fwd_bm = _replay_dense_forward(segments, n_slots=n_slots)
        rev_vals, rev_bm, skips = _replay_dense_reverse_skip_on_hit(segments, n_slots=n_slots)
        model_dense_rev_skips += skips

        if rev_vals != fwd_vals or rev_bm != fwd_bm:
            raise VerifyFailure(
                "v70_dense_rev_skip_mismatch",
                {"seq_id": seq_id, "n_segs": n_segs},
            )

        sequences_checked += 1

    # Negative control: corrupted forward-order skip-on-hit MUST diverge from reference forward overwrite
    nc_segments = [
        [(17, 0x1111_2222_3333_4444), (42, 0xAAAA_BBBB_CCCC_DDDD)],
        [(17, 0x9999_8888_7777_6666)],
    ]
    nc_ref_vals, _ = _replay_dense_forward(nc_segments)
    nc_bug_vals, _ = _replay_dense_forward_skip_on_hit_buggy(nc_segments)
    rev_skip_neg_control_caught = (nc_bug_vals != nc_ref_vals)
    if not rev_skip_neg_control_caught:
        raise VerifyFailure("v70_dense_rev_skip_neg_control_missed", {})

    return {
        "sequences_checked": sequences_checked,
        "saturated_128_resets": saturated_128_resets,
        "partial_resets": partial_resets,
        "model_dense_rev_skips": model_dense_rev_skips,
        "rev_skip_neg_control_caught": rev_skip_neg_control_caught,
    }


def _verify_m2_live_v70_differential() -> Dict[str, Any]:
    """(m.2) Live GnoV70NativeKernel 36-check differential verification at n_ops=9,600, seed=3301."""
    from experiments.v70.runtime import (
        GnoV70NativeKernel,
        MODE_MAP,
        eval_robust16_python_oracle,
    )

    posix_mode = "v70_posix" if "v70_posix" in MODE_MAP else "posix_pipe_criu"
    bpol_to_mode = {0: "v70_gt_b4", 2: "v70_gt_b16", 3: "v70_gt_adapt"}

    k = GnoV70NativeKernel()
    live_checks = 0
    max_kg_hwm = 0
    total_dh_on = 0
    total_dh_off = 0
    total_rbc_on = 0
    total_rbc_off = 0
    total_rds_on = 0
    total_rds_off = 0
    total_rdf_on = 0
    total_rdf_off = 0

    try:
        n_ops_live = 9_600
        for regime in (0, 1, 2):
            oracle = eval_robust16_python_oracle(n_ops=n_ops_live, regime=regime, seed=3301)
            rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=3301)
            if (
                rp["read_xor_64"] != oracle["read_xor_64"]
                or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
            ):
                raise VerifyFailure("live_v70_posix_oracle_diff", {"regime": regime})

            for dh in (0, 1):
                for rf in (0, 1):
                    for bpol in (0, 2, 3):
                        mode = bpol_to_mode[bpol]
                        r = k.run_gt_bench(
                            mode=mode,
                            workers=2,
                            n_ops=n_ops_live,
                            regime=regime,
                            seed=3301,
                            config={
                                "hash_fn": 3,
                                "filter_gran": 2,
                                "bucket_policy": bpol,
                                "prefetch_mode": 0,
                                "pipe_mode": 0,
                                "unique_rec_fastpath": 1,
                                "cmpge_live_mode": 1,
                                "flat_root_mode": 1,
                                "parent_df_spec_mode": 1,
                                "rec_batch16_mode": 1,
                                "dense_opt_mode": 1,
                                "ipc_rec_opt_mode": 1,
                                "dense_hot_spec_mode": dh,
                                "rec_fast_opt_mode": rf,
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
                                "live_v70_diff",
                                {"regime": regime, "mode": mode, "dh": dh, "rf": rf, "bpol": bpol},
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v70_shift",
                                {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure("live_v70_hwm_exceeded", {"hwm": r["slab_hwm_max_bytes"]})
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        dh_batches = int(r["dense_hot_spec_batches"])
                        rbc = int(r["rec_branchless_commits"])
                        rds = int(r["rec_dense_rev_skips"])
                        rdf = int(r["rec_ver_dense_free_blks"])

                        if dh == 1:
                            if regime in (0, 2) and dh_batches <= 0:
                                raise VerifyFailure(
                                    "live_v70_dense_hot_spec_zero",
                                    {"regime": regime, "bpol": bpol, "dense_hot_spec_batches": dh_batches},
                                )
                            total_dh_on += dh_batches
                        else:
                            if dh_batches != 0:
                                raise VerifyFailure(
                                    "live_v70_dense_hot_spec_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "dense_hot_spec_batches": dh_batches},
                                )
                            total_dh_off += dh_batches

                        if rf == 1:
                            if regime in (0, 1) and rbc <= 0:
                                raise VerifyFailure(
                                    "live_v70_rec_branchless_commits_zero",
                                    {"regime": regime, "bpol": bpol, "rec_branchless_commits": rbc},
                                )
                            if regime in (0, 2) and rds <= 0:
                                raise VerifyFailure(
                                    "live_v70_rec_dense_rev_skips_zero",
                                    {"regime": regime, "bpol": bpol, "rec_dense_rev_skips": rds},
                                )
                            if rds < 0:
                                raise VerifyFailure(
                                    "live_v70_rec_dense_rev_skips_negative",
                                    {"regime": regime, "bpol": bpol, "rec_dense_rev_skips": rds},
                                )
                            if regime in (0, 1) and rdf <= 0:
                                raise VerifyFailure(
                                    "live_v70_rec_ver_dense_free_blks_zero",
                                    {"regime": regime, "bpol": bpol, "rec_ver_dense_free_blks": rdf},
                                )
                            total_rbc_on += rbc
                            total_rds_on += rds
                            total_rdf_on += rdf
                        else:
                            if rbc != 0 or rds != 0 or rdf != 0:
                                raise VerifyFailure(
                                    "live_v70_rec_fast_telemetry_nonzero_when_off",
                                    {
                                        "regime": regime,
                                        "bpol": bpol,
                                        "rec_branchless_commits": rbc,
                                        "rec_dense_rev_skips": rds,
                                        "rec_ver_dense_free_blks": rdf,
                                    },
                                )
                            total_rbc_off += rbc
                            total_rds_off += rds
                            total_rdf_off += rdf

                        live_checks += 1
    finally:
        k.close()

    if total_dh_on <= 0 or total_dh_off != 0:
        raise VerifyFailure("live_v70_dh_telemetry_invariant", {"on": total_dh_on, "off": total_dh_off})
    if total_rbc_on <= 0 or total_rbc_off != 0:
        raise VerifyFailure("live_v70_rbc_telemetry_invariant", {"on": total_rbc_on, "off": total_rbc_off})
    if total_rdf_on <= 0 or total_rdf_off != 0:
        raise VerifyFailure("live_v70_rdf_telemetry_invariant", {"on": total_rdf_on, "off": total_rdf_off})
    if total_rds_off != 0:
        raise VerifyFailure("live_v70_rds_off_nonzero", {"off": total_rds_off})

    return {
        "live_v70_diff_checks": live_checks,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_dense_hot_spec_batches_on": total_dh_on,
        "total_rec_branchless_commits_on": total_rbc_on,
        "total_rec_dense_rev_skips_on": total_rds_on,
        "total_rec_ver_dense_free_blks_on": total_rdf_on,
    }


def _verify_m3_huber_irls_stability_and_outlier_rejection() -> Dict[str, Any]:
    """(m.3) Huber-IRLS MM descent, bounded influence under 10x/100x spikes, and 100% optimum recovery."""
    from experiments.v70.experiment import (
        TRAIN_REGIMES,
        _combine_stage2_huber,
        _encode_phi_phys_v70,
        _encode_psi_phys_shared_3r,
        _huber_reg_diag,
        _minimax_j_multi,
        _promote_stage2_eb,
        _sample_stratified_pool_v70,
        _select_d_optimal_np,
        _select_stage2_robust,
        fit_huber_irls,
    )

    # True physical parameter vector (d = 19):
    # [r0_int, r1_int, r2_int, z_lf, is_b8, is_b16, is_ab16, is_fh, is_pf, is_sec64,
    #  cmpge, flat, pdf, rb16, dopt, iopt, dh, rf, log1p(ovf)]
    theta_true = np.asarray(
        [
            0.05, 0.02, -0.03,
            0.06, -0.08, -0.22, -0.14, -0.25, 0.12, -0.09,
            -0.06, -0.05, -0.08, -0.07, -0.09, -0.08, -0.10, -0.09, 0.18,
        ],
        dtype=np.float64,
    )

    # (m.3a) Monotone MM descent, convergence <= 25 iters, bit-exact determinism across 20 seeded D-optimal matrices
    max_iters_seen = 0
    monotone_checks = 0
    for s_idx in range(20):
        seed_val = 7000 + s_idx
        pool = _sample_stratified_pool_v70(random.Random(seed_val * 97 + 11), n_total=512)
        Phi = np.asarray([_encode_phi_phys_v70(c) for c in pool], dtype=np.float64)
        s1_idx = _select_d_optimal_np(Phi, k=8, seed=seed_val * 53 + 7, anchor_idxs=[0, 1])
        X = np.asarray(
            [_encode_psi_phys_shared_3r(Phi[idx].tolist(), r) for idx in s1_idx for r in TRAIN_REGIMES],
            dtype=np.float64,
        )
        np_rng = np.random.default_rng(seed_val * 31 + 3)
        y = X @ theta_true + np_rng.normal(0.0, 0.015, size=len(X))
        if s_idx % 2 == 1:
            y[s_idx % len(y)] += math.log(10.0)

        theta1, w1, it1, trace1 = fit_huber_irls(X, y)
        theta2, w2, it2, trace2 = fit_huber_irls(X, y)

        if it1 > 25 or it1 != it2:
            raise VerifyFailure("v70_huber_convergence_violation", {"seed": seed_val, "it1": it1, "it2": it2})
        max_iters_seen = max(max_iters_seen, it1)

        for t in range(len(trace1) - 1):
            if trace1[t + 1] > trace1[t] + 1e-11:
                raise VerifyFailure(
                    "v70_huber_mm_non_monotone",
                    {"seed": seed_val, "step": t, "prev": trace1[t], "next": trace1[t + 1]},
                )
            monotone_checks += 1

        if not (np.array_equal(theta1, theta2) and np.array_equal(w1, w2) and trace1 == trace2):
            raise VerifyFailure("v70_huber_non_deterministic", {"seed": seed_val})

    # (m.3b) Bounded influence under 10x and 100x synthetic CFS spikes
    pool_b = _sample_stratified_pool_v70(random.Random(7101 * 97 + 11), n_total=512)
    Phi_b = np.asarray([_encode_phi_phys_v70(c) for c in pool_b], dtype=np.float64)
    s1_b = _select_d_optimal_np(Phi_b, k=8, seed=7101 * 53 + 7, anchor_idxs=[0, 1])
    X_b = np.asarray(
        [_encode_psi_phys_shared_3r(Phi_b[idx].tolist(), r) for idx in s1_b for r in TRAIN_REGIMES],
        dtype=np.float64,
    )
    np_rng_b = np.random.default_rng(7101)
    y_clean = X_b @ theta_true + np_rng_b.normal(0.0, 0.012, size=len(X_b))

    lam_diag = _huber_reg_diag(X_b.shape[1], lam_intercept=1e-4, lam_phys=1.5, lam_ovf=0.75)
    Lam = np.diag(lam_diag)

    def _fit_l2(Xm: np.ndarray, yv: np.ndarray) -> np.ndarray:
        L = np.linalg.cholesky(Xm.T @ Xm + Lam)
        return np.linalg.solve(L.T, np.linalg.solve(L, Xm.T @ yv))

    k_spike = 0
    y_10x = y_clean.copy()
    y_10x[k_spike] += math.log(10.0)
    y_100x = y_clean.copy()
    y_100x[k_spike] += math.log(100.0)

    theta_h_clean, _, _, _ = fit_huber_irls(X_b, y_clean)
    theta_h_10x, w_10x, _, _ = fit_huber_irls(X_b, y_10x)
    theta_h_100x, w_100x, _, _ = fit_huber_irls(X_b, y_100x)

    theta_l2_clean = _fit_l2(X_b, y_clean)
    theta_l2_10x = _fit_l2(X_b, y_10x)
    theta_l2_100x = _fit_l2(X_b, y_100x)

    w_spike_10x = float(w_10x[k_spike])
    w_spike_100x = float(w_100x[k_spike])
    drift_h_10x = float(np.linalg.norm(theta_h_10x - theta_h_clean))
    drift_l2_10x = float(np.linalg.norm(theta_l2_10x - theta_l2_clean))
    drift_h_100x = float(np.linalg.norm(theta_h_100x - theta_h_clean))
    drift_l2_100x = float(np.linalg.norm(theta_l2_100x - theta_l2_clean))
    plateau_10x_100x = float(np.linalg.norm(theta_h_100x - theta_h_10x))

    if not (w_spike_10x < 0.15 and w_spike_100x < 0.08):
        raise VerifyFailure(
            "v70_huber_spike_weight_too_high",
            {"w_spike_10x": w_spike_10x, "w_spike_100x": w_spike_100x},
        )
    if drift_l2_10x < 3.0 * drift_h_10x or drift_l2_100x < 3.0 * drift_h_100x:
        raise VerifyFailure(
            "v70_huber_drift_ratio_too_low",
            {
                "drift_h_10x": drift_h_10x,
                "drift_l2_10x": drift_l2_10x,
                "drift_h_100x": drift_h_100x,
                "drift_l2_100x": drift_l2_100x,
            },
        )
    if plateau_10x_100x >= 0.05:
        raise VerifyFailure(
            "v70_huber_plateau_exceeded",
            {"plateau_10x_100x": plateau_10x_100x},
        )

    # (m.3c) 100% optimum recovery under 1 and 2 simultaneous 10x Stage-1 spikes across 10 seeds
    #        + negative control proving unweighted _promote_stage2_eb(0.15) drops c_star from raw top-1
    rec_1spike = 0
    rec_2spike = 0
    eb_neg_control_drops = 0

    for s_idx in range(10):
        seed_val = 7200 + s_idx
        raw_pool = _sample_stratified_pool_v70(random.Random(seed_val * 97 + 11), n_total=512)
        # Keep pool[0] (BASE_ROBUST16_CFG) as unique physical optimum by deduplicating exact Phi_phys matches
        phi0 = tuple(_encode_phi_phys_v70(raw_pool[0]))
        pool_c = [raw_pool[0]] + [c for c in raw_pool[1:] if tuple(_encode_phi_phys_v70(c)) != phi0]
        Phi_c = np.asarray([_encode_phi_phys_v70(c) for c in pool_c], dtype=np.float64)
        s1_c = _select_d_optimal_np(Phi_c, k=8, seed=seed_val * 53 + 7, anchor_idxs=[0, 1])

        # Compute true noiseless 3-regime scores across pool_c and locate exact unique optimum c_star
        base_true = Phi_c[:, 1:] @ theta_true[3:]
        Y_true_pool = np.column_stack([theta_true[ri] + base_true for ri in range(3)])
        sc_true_pool = np.max(Y_true_pool, axis=1) + 0.25 * np.mean(Y_true_pool, axis=1)
        # Ensure c_star is in s1_c (use argmin over s1_c and verify it's also globally optimal or force anchor)
        c_star = int(np.argmin(sc_true_pool))
        if c_star not in s1_c:
            s1_c[0] = c_star
        c_star_pos = s1_c.index(c_star)

        np_rng_c = np.random.default_rng(seed_val * 41 + 9)
        Y1_clean = Y_true_pool[s1_c] + np_rng_c.normal(0.0, 0.008, size=(len(s1_c), 3))

        # 1-spike test: 10x CFS spike on (c_star, regime=0)
        Y1_1sp = Y1_clean.copy()
        Y1_1sp[c_star_pos, 0] += math.log(10.0)

        # Negative control: unweighted _promote_stage2_eb(0.15) drops c_star from raw top-1
        eb_top2 = _promote_stage2_eb(Phi_c[s1_c], s1_c, Y1_1sp, alpha_eb=0.15, reg_val=4.0, reg_last=2.0, k_out=2)
        if eb_top2[0] != c_star:
            eb_neg_control_drops += 1

        # Huber-IRLS robust Stage-2 selection + clean Stage-2 ABBA evaluation + Huber-weighted combine
        fin_1sp, wmap_1sp, _ = _select_stage2_robust(Phi_c, s1_c, Y1_1sp, alpha_eb_base=0.15)
        s2_obs_1sp = {
            idx: Y_true_pool[idx] + np_rng_c.normal(0.0, 0.008, size=3) for idx in fin_1sp
        }
        s1_pos_map = {idx: pos for pos, idx in enumerate(s1_c)}
        winner_1sp = min(
            fin_1sp,
            key=lambda idx: _minimax_j_multi([
                _combine_stage2_huber(
                    float(Y1_1sp[s1_pos_map[idx], ri]) if idx in s1_pos_map else None,
                    float(s2_obs_1sp[idx][ri]),
                    wmap_1sp[idx][r] if idx in wmap_1sp else 1.0,
                )
                for ri, r in enumerate(TRAIN_REGIMES)
            ]),
        )
        if abs(float(sc_true_pool[winner_1sp]) - float(sc_true_pool[c_star])) <= 1e-6:
            rec_1spike += 1

        # 2-spike test: simultaneous 10x spikes on (c_star, regime=0) AND (other_pos, regime=1)
        Y1_2sp = Y1_1sp.copy()
        other_pos = (c_star_pos + 1) % len(s1_c)
        Y1_2sp[other_pos, 1] += math.log(10.0)

        fin_2sp, wmap_2sp, _ = _select_stage2_robust(Phi_c, s1_c, Y1_2sp, alpha_eb_base=0.15)
        s2_obs_2sp = {
            idx: Y_true_pool[idx] + np_rng_c.normal(0.0, 0.008, size=3) for idx in fin_2sp
        }
        winner_2sp = min(
            fin_2sp,
            key=lambda idx: _minimax_j_multi([
                _combine_stage2_huber(
                    float(Y1_2sp[s1_pos_map[idx], ri]) if idx in s1_pos_map else None,
                    float(s2_obs_2sp[idx][ri]),
                    wmap_2sp[idx][r] if idx in wmap_2sp else 1.0,
                )
                for ri, r in enumerate(TRAIN_REGIMES)
            ]),
        )
        if abs(float(sc_true_pool[winner_2sp]) - float(sc_true_pool[c_star])) <= 1e-6:
            rec_2spike += 1

    if rec_1spike != 10 or rec_2spike != 10:
        raise VerifyFailure(
            "v70_huber_optimum_recovery_failed",
            {"rec_1spike": rec_1spike, "rec_2spike": rec_2spike},
        )
    if eb_neg_control_drops != 10:
        raise VerifyFailure(
            "v70_unweighted_eb_neg_control_failed",
            {"eb_neg_control_drops": eb_neg_control_drops},
        )

    return {
        "huber_mm_matrices_checked": 20,
        "huber_mm_monotone_steps": monotone_checks,
        "huber_max_iters": max_iters_seen,
        "huber_w_spike_10x": round(w_spike_10x, 5),
        "huber_w_spike_100x": round(w_spike_100x, 5),
        "huber_drift_ratio_10x": round(drift_l2_10x / max(drift_h_10x, 1e-12), 2),
        "huber_drift_ratio_100x": round(drift_l2_100x / max(drift_h_100x, 1e-12), 2),
        "huber_plateau_10x_100x": round(plateau_10x_100x, 6),
        "huber_recovery_1spike_10": rec_1spike,
        "huber_recovery_2spike_10": rec_2spike,
        "eb_unweighted_neg_control_drops_10": eb_neg_control_drops,
    }


def verify_v70_dense_hot_recfast_and_huber_irls(seed: int = 7007) -> Dict[str, Any]:
    """Invariant (m): Dense-hot speculative batching, branchless/rev-skip recovery & Huber-IRLS stability."""
    rng = random.Random(seed)
    m1_rep = _verify_m1_lockstep_recfast_and_dense_rev_skip(rng)
    m2_rep = _verify_m2_live_v70_differential()
    m3_rep = _verify_m3_huber_irls_stability_and_outlier_rejection()
    return {**m1_rep, **m2_rep, **m3_rep}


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
        ("v69_dense_epoch_subset_and_ipc_inc_hash", verify_v69_dense_epoch_subset_and_ipc_inc_hash),
        ("v70_dense_hot_recfast_and_huber_irls", verify_v70_dense_hot_recfast_and_huber_irls),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v70(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["all_passed"] = True
    report["invariants_passed"] = 13
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
