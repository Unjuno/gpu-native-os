#!/usr/bin/env python3
"""GPU-Native OS v7.3 (`GNO-SIMT16`) Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (p) (`verify_simt_pred_dense_and_rec_pf_all_v73`) standalone or
alongside historical Invariants (a)-(o) via `run_all_verifications()` (16 invariants total):
  (p) SIMT-Predicated Dense Execution, All-Version Recovery Prefetch & Adaptive Ridge-Leverage Paired-Delta Search:
      - (p.1) 5,000-sequence differential SIMT-predicated dense execution model:
              * Randomly simulates 64-op TX batches with 60/40 READ/WRITE, permission faults,
                sparse fallback, IPC rx buffering, and 10% TX aborts against an independent
                reference dict oracle;
              * Verifies exact `vals[]`, `epoch_bm[]`, `undo` bounds (`<= 64`, buffer size `65`),
                `rx_k/rx_v` bounds (`<= 8`, buffer size `9`), and `dummy_val` isolation (reads
                never mutate `dp->vals[]` or `dp->epoch_bm[]`);
              * 3 negative-control fault injections (mutating `dp->vals` on read, setting
                `epoch_bm` bit unconditionally on read, omitting write-permission check) are all
                caught (`neg_controls_caught == 3`).
      - (p.2) Live v7.3 kernel 4-way differential equivalence (`(pred_dense_exec_mode=0/1) x
              (rec_pf_val_all_mode=0/1)` across 3 regimes x 2 seeds = 24 checks at `n_ops=9,600`
              + 2 checks at `n_ops=48,000` = `26` checks):
              * Verifies `0` mismatches in `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`,
                and `written_bytes`;
              * Verifies `hash_fallback_dispatches == 0`, `pred_dense_ops > 0` on dense regimes
                when `pred_dense_exec_mode=1` (and `0` when `0`), and `rec_pf_older_val_lines > 0`
                on sparse/mixed regimes when `rec_pf_val_all_mode=1` (and `0` when `0`).
      - (p.3) 20-seed Adaptive Ridge-Leverage Paired-Delta Search invariant:
              * Verifies `EQUAL_OP_BUDGET == 460_800` exact (`6*3*15360 + 4*3*7680 + 2*3*15360`),
                `_select_pdelta_knobs_v73` returns 4 distinct knobs from `PDELTA_FRONTIER_V73`,
                monotonicity (`20/20`), and `20/20` clean & 1-spike recovery.
"""
from __future__ import annotations

import json
import math
import os as _os
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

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
from experiments.v70.formal_verify import verify_v70_dense_hot_recfast_and_huber_irls
from experiments.v71.formal_verify import verify_v71_dense_ptr_recpf_and_loc_search
from experiments.v72.formal_verify import verify_lazy_dense_bm_and_epoch_bm_v72

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


def dump_counterexample_v73(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


class _DensePage73:
    """Bounded dense page holding 512 uint32 values and 8 x 64-bit `epoch_bm` words."""

    __slots__ = ("vals", "epoch_bm")

    def __init__(self) -> None:
        self.vals: List[int] = [0] * 512
        self.epoch_bm: List[int] = [0] * 8


class _SimtPredDenseModel:
    """Bounded state-machine model of v7.3 SIMT-predicated branchless dense execution."""

    N_PAGES = 16
    N_DENSE_PAGES = 10
    BATCH_OPS = 64
    UNDO_BUF_SIZE = 65   # max 64 live undo entries + 1 dummy sink slot at index 64
    RX_BUF_SIZE = 9      # max 8 live IPC rx entries + 1 dummy sink slot at index 8

    def __init__(self) -> None:
        self.dense_pages: List[Optional[_DensePage73]] = [
            _DensePage73() if pg < self.N_DENSE_PAGES else None for pg in range(self.N_PAGES)
        ]
        self.sparse_pages: List[Dict[int, int]] = [{} for _ in range(self.N_PAGES)]
        self.sparse_epoch: List[set] = [set() for _ in range(self.N_PAGES)]
        self.writable: List[bool] = [True] * self.N_PAGES
        self.dummy_val: int = 0
        self.max_undo_cnt: int = 0
        self.max_rx_cnt: int = 0
        self.pred_dense_ops: int = 0
        self.sparse_fallback_ops: int = 0
        self.perm_faults: int = 0
        self.tx_aborts: int = 0

    def execute_tx_batch(
        self,
        ops: List[Tuple[int, int, int, int, bool]],
        abort_tx: bool,
        *,
        bug_mutate_vals_on_read: bool = False,
        bug_set_epoch_bm_on_read: bool = False,
        bug_omit_write_perm: bool = False,
    ) -> Tuple[int, int, int, int]:
        """Execute a 64-op TX batch using predicated dense ops, undo[65], and rx[9].

        Each op is `(is_write, pg, off, val, has_rx)`.
        Returns `(read_xor, fault_cnt, undo_cnt, rx_cnt)`.
        """
        undo_buf: List[Tuple[bool, int, int, int, bool]] = [(False, 0, 0, 0, False)] * self.UNDO_BUF_SIZE
        rx_k: List[int] = [0] * self.RX_BUF_SIZE
        rx_v: List[int] = [0] * self.RX_BUF_SIZE
        undo_cnt = 0
        rx_cnt = 0
        read_xor = 0
        fault_cnt = 0

        for is_write, pg, off, val, has_rx in ops:
            dp = self.dense_pages[pg]
            has_perm = True if (not is_write or self.writable[pg] or bug_omit_write_perm) else False
            if is_write and not has_perm:
                fault_cnt += 1
                self.perm_faults += 1

            if dp is not None:
                self.pred_dense_ops += 1
                w = off >> 6
                bit = 1 << (off & 63)
                old_val = dp.vals[off]
                old_ep_bit = bool(dp.epoch_bm[w] & bit)

                if not is_write:
                    read_xor ^= ((old_val ^ (pg << 9) ^ off) & 0xFFFFFFFF)

                do_write = bool(is_write and has_perm)

                # Branchless predicated undo recording into bounded undo_buf[65]
                if undo_cnt >= self.UNDO_BUF_SIZE:
                    raise VerifyFailure("v73_undo_buf_overflow", {"undo_cnt": undo_cnt})
                undo_buf[undo_cnt] = (True, pg, off, old_val, old_ep_bit)
                undo_cnt += 1 if do_write else 0

                # Predicated value store: writes go to dp->vals[off], reads route to dummy_val
                if do_write:
                    dp.vals[off] = val
                else:
                    if bug_mutate_vals_on_read:
                        dp.vals[off] = val
                    else:
                        self.dummy_val = val

                # Predicated epoch bitmap update: reads must never mutate dp->epoch_bm[w]
                if bug_set_epoch_bm_on_read and not is_write:
                    dp.epoch_bm[w] |= bit
                else:
                    dp.epoch_bm[w] |= (bit if do_write else 0)
            else:
                self.sparse_fallback_ops += 1
                if not is_write:
                    old_val = self.sparse_pages[pg].get(off, 0)
                    read_xor ^= ((old_val ^ (pg << 9) ^ off) & 0xFFFFFFFF)
                elif has_perm:
                    old_val = self.sparse_pages[pg].get(off, 0)
                    old_in_ep = off in self.sparse_epoch[pg]
                    if undo_cnt >= self.UNDO_BUF_SIZE:
                        raise VerifyFailure("v73_undo_buf_overflow", {"undo_cnt": undo_cnt})
                    undo_buf[undo_cnt] = (False, pg, off, old_val, old_in_ep)
                    undo_cnt += 1
                    self.sparse_pages[pg][off] = val
                    self.sparse_epoch[pg].add(off)

            # Predicated IPC rx capture into bounded rx_k[9]/rx_v[9]
            if rx_cnt >= self.RX_BUF_SIZE:
                raise VerifyFailure("v73_rx_buf_overflow", {"rx_cnt": rx_cnt})
            rx_k[rx_cnt] = (pg << 9) | off
            rx_v[rx_cnt] = val
            rx_cnt += 1 if (has_rx and rx_cnt < self.RX_BUF_SIZE - 1) else 0

        if undo_cnt > self.BATCH_OPS:
            raise VerifyFailure("v73_undo_bound_exceeded", {"undo_cnt": undo_cnt, "max": self.BATCH_OPS})
        if rx_cnt > (self.RX_BUF_SIZE - 1):
            raise VerifyFailure("v73_rx_bound_exceeded", {"rx_cnt": rx_cnt, "max": self.RX_BUF_SIZE - 1})

        if undo_cnt > self.max_undo_cnt:
            self.max_undo_cnt = undo_cnt
        if rx_cnt > self.max_rx_cnt:
            self.max_rx_cnt = rx_cnt

        if abort_tx:
            self.tx_aborts += 1
            for idx in range(undo_cnt - 1, -1, -1):
                is_dense, pg, off, old_val, old_ep = undo_buf[idx]
                if is_dense:
                    dp = self.dense_pages[pg]
                    assert dp is not None
                    dp.vals[off] = old_val
                    w = off >> 6
                    bit = 1 << (off & 63)
                    if not old_ep:
                        dp.epoch_bm[w] &= ~bit
                else:
                    if old_val == 0:
                        self.sparse_pages[pg].pop(off, None)
                    else:
                        self.sparse_pages[pg][off] = old_val
                    if not old_ep:
                        self.sparse_epoch[pg].discard(off)

        return read_xor, fault_cnt, undo_cnt, rx_cnt


def _run_ref_oracle_batch(
    ref_mem: Dict[Tuple[int, int], int],
    ref_epoch: set,
    writable: List[bool],
    ops: List[Tuple[int, int, int, int, bool]],
    abort_tx: bool,
) -> Tuple[int, int]:
    """Independent reference dict oracle for a 64-op TX batch."""
    snap_mem = dict(ref_mem)
    snap_epoch = set(ref_epoch)
    read_xor = 0
    fault_cnt = 0

    for is_write, pg, off, val, _ in ops:
        if not is_write:
            old_val = ref_mem.get((pg, off), 0)
            read_xor ^= ((old_val ^ (pg << 9) ^ off) & 0xFFFFFFFF)
        else:
            if not writable[pg]:
                fault_cnt += 1
            else:
                ref_mem[(pg, off)] = val
                ref_epoch.add((pg, off))

    if abort_tx:
        ref_mem.clear()
        ref_mem.update(snap_mem)
        ref_epoch.clear()
        ref_epoch.update(snap_epoch)

    return read_xor, fault_cnt


def _compare_simt_vs_oracle(
    model: _SimtPredDenseModel,
    ref_mem: Dict[Tuple[int, int], int],
    ref_epoch: set,
    context: str,
) -> None:
    for pg in range(model.N_DENSE_PAGES):
        dp = model.dense_pages[pg]
        assert dp is not None
        expected_bm = [0] * 8
        for off in range(512):
            got_v = dp.vals[off]
            exp_v = ref_mem.get((pg, off), 0)
            if got_v != exp_v:
                raise VerifyFailure(
                    "v73_simt_dense_vals_mismatch",
                    {"context": context, "pg": pg, "off": off, "got": got_v, "expected": exp_v},
                )
            if (pg, off) in ref_epoch:
                expected_bm[off >> 6] |= 1 << (off & 63)
        if dp.epoch_bm != expected_bm:
            raise VerifyFailure(
                "v73_simt_dense_epoch_bm_mismatch",
                {"context": context, "pg": pg, "got": dp.epoch_bm, "expected": expected_bm},
            )

    for pg in range(model.N_DENSE_PAGES, model.N_PAGES):
        for off, got_v in model.sparse_pages[pg].items():
            exp_v = ref_mem.get((pg, off), 0)
            if got_v != exp_v:
                raise VerifyFailure(
                    "v73_simt_sparse_vals_mismatch",
                    {"context": context, "pg": pg, "off": off, "got": got_v, "expected": exp_v},
                )
        for (rpg, roff), exp_v in ref_mem.items():
            if rpg == pg and exp_v != 0:
                if model.sparse_pages[pg].get(roff, 0) != exp_v:
                    raise VerifyFailure(
                        "v73_simt_sparse_missing_val",
                        {"context": context, "pg": pg, "off": roff, "expected": exp_v},
                    )


def _verify_p1_simt_pred_dense_model(rng: random.Random) -> Dict[str, Any]:
    """(p.1) 5,000-sequence differential SIMT-predicated dense execution model + 3/3 negative controls."""
    model = _SimtPredDenseModel()
    ref_mem: Dict[Tuple[int, int], int] = {}
    ref_epoch: set = set()
    sequences_checked = 0

    for seq_id in range(5_000):
        # Periodically reset epoch & toggle read-only permission on 1-2 pages
        if seq_id % 25 == 0:
            model = _SimtPredDenseModel()
            ref_mem.clear()
            ref_epoch.clear()
            ro_dense = rng.randrange(model.N_DENSE_PAGES)
            ro_sparse = rng.randrange(model.N_DENSE_PAGES, model.N_PAGES)
            model.writable[ro_dense] = False
            model.writable[ro_sparse] = False

        # Generate a 64-op TX batch: 60% READ / 40% WRITE, sparse fallback, permission faults, <=8 IPC rx
        n_rx = rng.randint(0, 8)
        rx_positions = set(rng.sample(range(64), n_rx))
        ops: List[Tuple[int, int, int, int, bool]] = []
        for op_i in range(64):
            is_write = 1 if rng.random() < 0.40 else 0
            if rng.random() < 0.78:
                pg = rng.randrange(model.N_DENSE_PAGES)
            else:
                pg = rng.randrange(model.N_DENSE_PAGES, model.N_PAGES)
            off = rng.randrange(512)
            val = rng.getrandbits(32) or 1
            ops.append((is_write, pg, off, val, op_i in rx_positions))

        abort_tx = rng.random() < 0.10

        got_rxor, got_fcnt, undo_cnt, rx_cnt = model.execute_tx_batch(ops, abort_tx=abort_tx)
        exp_rxor, exp_fcnt = _run_ref_oracle_batch(ref_mem, ref_epoch, model.writable, ops, abort_tx=abort_tx)

        if got_rxor != exp_rxor or got_fcnt != exp_fcnt:
            raise VerifyFailure(
                "v73_simt_batch_output_mismatch",
                {
                    "seq_id": seq_id,
                    "got_rxor": got_rxor,
                    "exp_rxor": exp_rxor,
                    "got_fcnt": got_fcnt,
                    "exp_fcnt": exp_fcnt,
                },
            )
        if undo_cnt > 64 or rx_cnt > 8:
            raise VerifyFailure(
                "v73_simt_buffer_bounds_violation",
                {"seq_id": seq_id, "undo_cnt": undo_cnt, "rx_cnt": rx_cnt},
            )

        _compare_simt_vs_oracle(model, ref_mem, ref_epoch, f"seq_{seq_id}")
        sequences_checked += 1

    # Explicit dummy_val isolation check: pure-read batch must never mutate dp->vals or dp->epoch_bm
    iso_model = _SimtPredDenseModel()
    iso_ref_mem: Dict[Tuple[int, int], int] = {}
    iso_ref_ep: set = set()
    read_only_ops = [(0, i % iso_model.N_DENSE_PAGES, (i * 7) % 512, 0xCAFE0000 + i, False) for i in range(64)]
    iso_model.execute_tx_batch(read_only_ops, abort_tx=False)
    _run_ref_oracle_batch(iso_ref_mem, iso_ref_ep, iso_model.writable, read_only_ops, abort_tx=False)
    _compare_simt_vs_oracle(iso_model, iso_ref_mem, iso_ref_ep, "dummy_val_isolation")

    # 3/3 Negative-control fault injections
    neg_controls_caught = 0

    # NC1: Mutating dp->vals on read (broken dummy_val isolation)
    nc1_m = _SimtPredDenseModel()
    nc1_rm: Dict[Tuple[int, int], int] = {}
    nc1_re: set = set()
    nc1_ops = [(0, 0, 13, 0xDEADBEEF, False)]
    nc1_m.execute_tx_batch(nc1_ops, abort_tx=False, bug_mutate_vals_on_read=True)
    _run_ref_oracle_batch(nc1_rm, nc1_re, nc1_m.writable, nc1_ops, abort_tx=False)
    try:
        _compare_simt_vs_oracle(nc1_m, nc1_rm, nc1_re, "nc1_mutate_vals_on_read")
    except VerifyFailure:
        neg_controls_caught += 1

    # NC2: Setting epoch_bm bit unconditionally on read
    nc2_m = _SimtPredDenseModel()
    nc2_rm: Dict[Tuple[int, int], int] = {}
    nc2_re: set = set()
    nc2_ops = [(0, 1, 29, 0x12345678, False)]
    nc2_m.execute_tx_batch(nc2_ops, abort_tx=False, bug_set_epoch_bm_on_read=True)
    _run_ref_oracle_batch(nc2_rm, nc2_re, nc2_m.writable, nc2_ops, abort_tx=False)
    try:
        _compare_simt_vs_oracle(nc2_m, nc2_rm, nc2_re, "nc2_epoch_bm_on_read")
    except VerifyFailure:
        neg_controls_caught += 1

    # NC3: Omitting write-permission check on a read-only dense page
    nc3_m = _SimtPredDenseModel()
    nc3_m.writable[2] = False
    nc3_rm: Dict[Tuple[int, int], int] = {}
    nc3_re: set = set()
    nc3_ops = [(1, 2, 7, 0xCAFEBABE, False)]
    nc3_m.execute_tx_batch(nc3_ops, abort_tx=False, bug_omit_write_perm=True)
    _run_ref_oracle_batch(nc3_rm, nc3_re, nc3_m.writable, nc3_ops, abort_tx=False)
    try:
        _compare_simt_vs_oracle(nc3_m, nc3_rm, nc3_re, "nc3_omit_write_perm")
    except VerifyFailure:
        neg_controls_caught += 1

    if neg_controls_caught != 3:
        raise VerifyFailure("v73_neg_controls_missed", {"neg_controls_caught": neg_controls_caught})

    return {
        "sequences_checked": sequences_checked,
        "pred_dense_model_ops": model.pred_dense_ops,
        "sparse_fallback_model_ops": model.sparse_fallback_ops,
        "perm_faults_checked": model.perm_faults,
        "tx_aborts_checked": model.tx_aborts,
        "max_undo_cnt": model.max_undo_cnt,
        "undo_buf_size": _SimtPredDenseModel.UNDO_BUF_SIZE,
        "max_rx_cnt": model.max_rx_cnt,
        "rx_buf_size": _SimtPredDenseModel.RX_BUF_SIZE,
        "neg_controls_caught": neg_controls_caught,
    }


def _verify_p2_live_v73_differential() -> Dict[str, Any]:
    """(p.2) Live v7.3 kernel 4-way differential equivalence:
    24 checks at n_ops=9,600 ((pred_dense_exec_mode, rec_pf_val_all_mode) in {0,1}^2 x 3 regimes x 2 seeds)
    + 2 checks at n_ops=48,000 on massive_sparse (regime=1) = 26 checks.
    """
    from experiments.v73.experiment import BASE_SIMT16_CFG
    from experiments.v73.runtime import (
        GnoV73NativeKernel,
        MODE_MAP,
        eval_simt16_python_oracle,
    )

    posix_mode = "v73_posix" if "v73_posix" in MODE_MAP else "posix_pipe_criu"
    k = GnoV73NativeKernel()
    checks_9600 = 0
    checks_48k = 0
    max_kg_hwm = 0
    total_pred_dense_ops_on = 0
    total_rec_pf_older_val_lines_on = 0

    try:
        n_ops_live = 9_600
        for regime in (0, 1, 2):
            for seed in (3601, 3602):
                oracle = eval_simt16_python_oracle(n_ops=n_ops_live, regime=regime, seed=seed)
                rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=seed)
                if (
                    rp["read_xor_64"] != oracle["read_xor_64"]
                    or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                    or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
                ):
                    raise VerifyFailure("live_v73_posix_oracle_diff", {"regime": regime, "seed": seed})

                ref_written_bytes: Optional[int] = None
                for pd_mode in (0, 1):
                    for rv_mode in (0, 1):
                        cfg = dict(
                            BASE_SIMT16_CFG,
                            pred_dense_exec_mode=pd_mode,
                            rec_pf_val_all_mode=rv_mode,
                        )
                        r = k.run_gt_bench(
                            mode="v73_gt_b16",
                            workers=2,
                            n_ops=n_ops_live,
                            regime=regime,
                            seed=seed,
                            config=cfg,
                        )
                        tag = {"regime": regime, "seed": seed, "pd": pd_mode, "rv": rv_mode}
                        if (
                            r["read_xor_64"] != rp["read_xor_64"]
                            or r["ipc_xor_64"] != rp["ipc_xor_64"]
                            or r["recovered_xor_64"] != rp["recovered_xor_64"]
                            or r["fault_cnt"] != oracle["fault_cnt"]
                            or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                        ):
                            raise VerifyFailure("live_v73_xor_or_fault_diff", tag)

                        if ref_written_bytes is None:
                            ref_written_bytes = int(r["written_bytes"])
                        elif int(r["written_bytes"]) != ref_written_bytes:
                            raise VerifyFailure(
                                "live_v73_written_bytes_diff",
                                {**tag, "got": r["written_bytes"], "expected": ref_written_bytes},
                            )

                        if int(r["hash_fallback_dispatches"]) != 0:
                            raise VerifyFailure(
                                "live_v73_hash_fallback_nonzero",
                                {**tag, "hash_fallback_dispatches": r["hash_fallback_dispatches"]},
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v73_shift_bounds",
                                {**tag, "min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure(
                                "live_v73_hwm_exceeded",
                                {**tag, "hwm": r["slab_hwm_max_bytes"]},
                            )
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        pdo = int(r["pred_dense_ops"])
                        rvl = int(r["rec_pf_older_val_lines"])

                        if pd_mode == 1:
                            if regime in (0, 2) and pdo <= 0:
                                raise VerifyFailure(
                                    "live_v73_pred_dense_ops_zero_on_dense_regime",
                                    {**tag, "pred_dense_ops": pdo},
                                )
                            total_pred_dense_ops_on += pdo
                        else:
                            if pdo != 0:
                                raise VerifyFailure(
                                    "live_v73_pred_dense_ops_nonzero_when_off",
                                    {**tag, "pred_dense_ops": pdo},
                                )

                        if rv_mode == 1:
                            total_rec_pf_older_val_lines_on += rvl
                        else:
                            if rvl != 0:
                                raise VerifyFailure(
                                    "live_v73_rec_pf_older_val_lines_nonzero_when_off",
                                    {**tag, "rec_pf_older_val_lines": rvl},
                                )

                        checks_9600 += 1

        # High-scale n_ops=48,000 checks on massive_sparse (regime=1)
        cfg_off_48k = dict(BASE_SIMT16_CFG, pred_dense_exec_mode=0, rec_pf_val_all_mode=0)
        cfg_on_48k = dict(BASE_SIMT16_CFG, pred_dense_exec_mode=1, rec_pf_val_all_mode=1)
        r0_48k = k.run_gt_bench(mode="v73_gt_b16", workers=2, n_ops=48_000, regime=1, seed=3601, config=cfg_off_48k)
        r1_48k = k.run_gt_bench(mode="v73_gt_b16", workers=2, n_ops=48_000, regime=1, seed=3601, config=cfg_on_48k)
        if (
            r1_48k["read_xor_64"] != r0_48k["read_xor_64"]
            or r1_48k["ipc_xor_64"] != r0_48k["ipc_xor_64"]
            or r1_48k["recovered_xor_64"] != r0_48k["recovered_xor_64"]
            or int(r1_48k["written_bytes"]) != int(r0_48k["written_bytes"])
        ):
            raise VerifyFailure("live_v73_48k_massive_sparse_diff", {"regime": 1})
        if int(r1_48k["hash_fallback_dispatches"]) != 0 or int(r0_48k["hash_fallback_dispatches"]) != 0:
            raise VerifyFailure("live_v73_48k_hash_fallback_nonzero", {"regime": 1})
        if int(r0_48k["pred_dense_ops"]) != 0 or int(r0_48k["rec_pf_older_val_lines"]) != 0:
            raise VerifyFailure(
                "live_v73_48k_off_counters_nonzero",
                {"pdo": r0_48k["pred_dense_ops"], "rvl": r0_48k["rec_pf_older_val_lines"]},
            )
        if int(r1_48k["rec_pf_older_val_lines"]) <= 0:
            raise VerifyFailure("live_v73_48k_rec_pf_older_val_lines_zero", {"regime": 1})
        max_kg_hwm = max(max_kg_hwm, int(r0_48k["slab_hwm_max_bytes"]), int(r1_48k["slab_hwm_max_bytes"]))
        total_pred_dense_ops_on += int(r1_48k["pred_dense_ops"])
        total_rec_pf_older_val_lines_on += int(r1_48k["rec_pf_older_val_lines"])
        checks_48k += 2
    finally:
        k.close()

    if checks_9600 != 24 or (checks_9600 + checks_48k) != 26:
        raise VerifyFailure(
            "live_v73_check_count_mismatch",
            {"checks_9600": checks_9600, "checks_48k": checks_48k},
        )
    if total_pred_dense_ops_on <= 0 or total_rec_pf_older_val_lines_on <= 0:
        raise VerifyFailure(
            "live_v73_telemetry_totals_zero",
            {
                "total_pred_dense_ops_on": total_pred_dense_ops_on,
                "total_rec_pf_older_val_lines_on": total_rec_pf_older_val_lines_on,
            },
        )

    return {
        "live_v73_9600_checks": checks_9600,
        "live_v73_48k_checks": checks_48k,
        "live_v73_diff_checks": checks_9600 + checks_48k,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_pred_dense_ops_on": total_pred_dense_ops_on,
        "total_rec_pf_older_val_lines_on": total_rec_pf_older_val_lines_on,
    }


def _nonadditive_surface_v73_3r(cfg: Dict[str, int]) -> np.ndarray:
    """Deterministic 3-regime non-additive interaction surface for Invariant (p.3).

    Additive main effects favor `BASE_SIMT16_CFG` (with strong leverage on
    `pred_dense_exec_mode`, `rec_pf_val_all_mode`, `lazy_dense_bm_mode`, and
    `rec_pf_decoupled_mode`) and penalize `rec_pf_decoupled_mode=2` (+0.12) globally,
    while a localized synergy (-0.42) makes the 1-flip Paired-Delta neighbor
    `c_star = dict(BASE_SIMT16_CFG, rec_pf_decoupled_mode=2)` the unique global optimum.
    """
    base = 0.0
    if cfg["hash_fn"] == 3:
        base -= 0.22
    if cfg["bucket_policy"] == 2:
        base -= 0.18
    elif cfg["bucket_policy"] == 3:
        base -= 0.12
    elif cfg["bucket_policy"] == 1:
        base -= 0.06
    if cfg["pred_dense_exec_mode"] == 1:
        base -= 0.12
    if cfg["rec_pf_val_all_mode"] == 1:
        base -= 0.11
    if cfg["lazy_dense_bm_mode"] == 1:
        base -= 0.10
    if cfg["epoch_slot_bm_mode"] == 1:
        base -= 0.03
    if cfg["dense_ptr_mode"] == 1:
        base -= 0.03
    if cfg["dense_hot_spec_mode"] == 1:
        base -= 0.07
    if cfg["rec_fast_opt_mode"] == 1:
        base -= 0.07
    if cfg["filter_gran"] == 2:
        base -= 0.06
    if cfg["prefetch_mode"] != 0:
        base += 0.10
    if cfg["rec_pf_decoupled_mode"] == 1:
        base -= 0.14
    elif cfg["rec_pf_decoupled_mode"] == 2:
        base += 0.12
    base += 0.04 * abs(cfg["load_factor_pct"] - 70) / 10.0
    if cfg["promote_thresh"] != 16:
        base += 0.025

    # Localized non-additive interaction optimum at 1-flip neighbor c_star (rpf=2)
    if (
        cfg["hash_fn"] == 3
        and cfg["bucket_policy"] == 2
        and cfg["pred_dense_exec_mode"] == 1
        and cfg["rec_pf_val_all_mode"] == 1
        and cfg["lazy_dense_bm_mode"] == 1
        and cfg["epoch_slot_bm_mode"] == 1
        and cfg["dense_ptr_mode"] == 1
        and cfg["dense_hot_spec_mode"] == 1
        and cfg["rec_fast_opt_mode"] == 1
        and cfg["rec_pf_decoupled_mode"] == 2
        and cfg["prefetch_mode"] == 0
        and cfg["filter_gran"] == 2
        and cfg["load_factor_pct"] == 70
        and cfg["promote_thresh"] == 16
    ):
        base -= 0.42

    return np.asarray([base + 0.04, base + 0.01, base - 0.02], dtype=np.float64)


def _verify_p3_adaptive_pdelta_search() -> Dict[str, Any]:
    """(p.3) 20-seed Adaptive Ridge-Leverage Paired-Delta Search invariant:
    exact 460,800 ops/seed budget, `_select_pdelta_knobs_v73` returns 4 distinct knobs from
    `PDELTA_FRONTIER_V73`, monotonicity (20/20), and 20/20 clean & 1-spike recovery.
    """
    from experiments.v73.experiment import (
        BASE_SIMT16_CFG,
        EQUAL_OP_BUDGET,
        PDELTA_FRONTIER_V73,
        PHI_PHYS_NAMES_V73,
        TAU_SPIKE_DEFAULT,
        TRAIN_HALF_N_OPS,
        TRAIN_N_OPS,
        TRAIN_REGIMES,
        _agg_same_arm_robust,
        _cfg_key,
        _encode_phi_phys_v73,
        _generate_pdelta_neighbors_v73,
        _minimax_j_multi,
        _robust_arm_score_3r,
        _sample_stratified_pool_v73,
        _select_d_optimal_np,
        _select_pdelta_knobs_v73,
        _winsorize_y_matrix_3r,
    )

    budget_ops = 6 * 3 * TRAIN_N_OPS + 4 * 3 * TRAIN_HALF_N_OPS + 2 * 3 * TRAIN_N_OPS
    if budget_ops != EQUAL_OP_BUDGET or EQUAL_OP_BUDGET != 460_800:
        raise VerifyFailure(
            "v73_pdelta_budget_mismatch",
            {"budget_ops": budget_ops, "expected": 460_800},
        )

    expected_frontier = (
        "pred_dense_exec_mode",
        "rec_pf_val_all_mode",
        "lazy_dense_bm_mode",
        "epoch_slot_bm_mode",
        "dense_ptr_mode",
        "rec_pf_decoupled_mode",
    )
    if tuple(PDELTA_FRONTIER_V73) != expected_frontier:
        raise VerifyFailure(
            "v73_pdelta_frontier_mismatch",
            {"got": tuple(PDELTA_FRONTIER_V73), "expected": expected_frontier},
        )

    # Verify tie-breaking favors frontier order when Y1 is constant zero
    X_zero = np.asarray([_encode_phi_phys_v73(BASE_SIMT16_CFG)], dtype=np.float64)
    Y_zero = np.zeros((1, 3), dtype=np.float64)
    tie_knobs = _select_pdelta_knobs_v73(X_zero, Y_zero, PHI_PHYS_NAMES_V73, frontier=PDELTA_FRONTIER_V73, k_knobs=4)
    if tie_knobs != expected_frontier[:4]:
        raise VerifyFailure(
            "v73_pdelta_tie_break_failed",
            {"got": tie_knobs, "expected": expected_frontier[:4]},
        )

    c_star = dict(BASE_SIMT16_CFG, rec_pf_decoupled_mode=2)
    c_star_key = _cfg_key(c_star)
    c_star_true_score = _minimax_j_multi(_nonadditive_surface_v73_3r(c_star).tolist())

    pdelta_monotone = 0
    pdelta_clean_recovery = 0
    pdelta_1spike_recovery = 0
    pdelta_knobs_valid = 0

    for s_idx in range(20):
        seed_val = 7300 + s_idx
        raw_pool = _sample_stratified_pool_v73(random.Random(seed_val * 97 + 11), n_total=512)
        pool_no_star = [c for c in raw_pool if _cfg_key(c) != c_star_key]
        Phi_no_star = np.asarray([_encode_phi_phys_v73(c) for c in pool_no_star], dtype=np.float64)
        s1_idx = _select_d_optimal_np(Phi_no_star, k=6, seed=seed_val * 53 + 7, anchor_idxs=[0, 1])

        np_rng = np.random.default_rng(seed_val * 43 + 7)
        s1_cfgs = [dict(pool_no_star[idx]) for idx in s1_idx]
        X1_s1 = np.asarray([_encode_phi_phys_v73(c) for c in s1_cfgs], dtype=np.float64)
        Y1_clean = np.asarray(
            [_nonadditive_surface_v73_3r(c) + np_rng.normal(0.0, 0.005, size=3) for c in s1_cfgs],
            dtype=np.float64,
        )

        # --- Clean trial: Adaptive Ridge-Leverage Paired-Delta ---
        sel_knobs_clean = _select_pdelta_knobs_v73(
            X1_s1,
            _winsorize_y_matrix_3r(Y1_clean, tau_spike=TAU_SPIKE_DEFAULT),
            PHI_PHYS_NAMES_V73,
            frontier=PDELTA_FRONTIER_V73,
            k_knobs=4,
            reg=4.0,
        )
        if len(sel_knobs_clean) == 4 and len(set(sel_knobs_clean)) == 4 and set(sel_knobs_clean).issubset(set(PDELTA_FRONTIER_V73)):
            pdelta_knobs_valid += 1
        else:
            raise VerifyFailure("v73_pdelta_invalid_selected_knobs", {"seed": seed_val, "knobs": sel_knobs_clean})

        s1_scores_clean = [_robust_arm_score_3r(Y1_clean[j].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for j in range(len(s1_cfgs))]
        s1_order_clean = sorted(range(len(s1_cfgs)), key=lambda j: s1_scores_clean[j])
        inc_clean = s1_cfgs[s1_order_clean[0]]
        seen_clean = {_cfg_key(c) for c in s1_cfgs}
        s2_cfgs_clean = _generate_pdelta_neighbors_v73(
            inc_clean,
            seen_keys=seen_clean,
            knobs=sel_knobs_clean,
            k_target=4,
            backup_centers=[s1_cfgs[j] for j in s1_order_clean[1:3]],
            backfill_pool=pool_no_star,
        )
        Y2_clean = np.asarray(
            [_nonadditive_surface_v73_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s2_cfgs_clean],
            dtype=np.float64,
        )
        all_cfgs_clean = s1_cfgs + s2_cfgs_clean
        Y_all_clean = np.vstack([Y1_clean, Y2_clean])
        all_scores_clean = [_robust_arm_score_3r(Y_all_clean[i].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for i in range(len(all_cfgs_clean))]

        if min(all_scores_clean) <= min(s1_scores_clean) + 1e-12:
            pdelta_monotone += 1

        fin_clean = sorted(range(len(all_cfgs_clean)), key=lambda i: all_scores_clean[i])[:2]
        Y3_clean = {
            i: _nonadditive_surface_v73_3r(all_cfgs_clean[i]) + np_rng.normal(0.0, 0.004, size=3)
            for i in fin_clean
        }
        win_clean_i = min(
            fin_clean,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(float(Y_all_clean[i, ri]), float(Y3_clean[i][ri]), tau_spike=TAU_SPIKE_DEFAULT)
                for ri in range(len(TRAIN_REGIMES))
            ]),
        )
        win_clean_true = _minimax_j_multi(_nonadditive_surface_v73_3r(all_cfgs_clean[win_clean_i]).tolist())
        if abs(win_clean_true - c_star_true_score) <= 1e-6:
            pdelta_clean_recovery += 1

        # --- 1-spike CFS trial: alternate Stage-1 incumbent spike and Stage-2 c_star spike ---
        Y1_sp = Y1_clean.copy()
        if s_idx % 2 == 0:
            Y1_sp[0, 0] += math.log(10.0)

        sel_knobs_sp = _select_pdelta_knobs_v73(
            X1_s1,
            _winsorize_y_matrix_3r(Y1_sp, tau_spike=TAU_SPIKE_DEFAULT),
            PHI_PHYS_NAMES_V73,
            frontier=PDELTA_FRONTIER_V73,
            k_knobs=4,
            reg=4.0,
        )
        s1_scores_sp = [_robust_arm_score_3r(Y1_sp[j].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for j in range(len(s1_cfgs))]
        s1_order_sp = sorted(range(len(s1_cfgs)), key=lambda j: s1_scores_sp[j])
        inc_sp = s1_cfgs[s1_order_sp[0]]
        s2_cfgs_sp = _generate_pdelta_neighbors_v73(
            inc_sp,
            seen_keys=seen_clean,
            knobs=sel_knobs_sp,
            k_target=4,
            backup_centers=[s1_cfgs[j] for j in s1_order_sp[1:3]],
            backfill_pool=pool_no_star,
        )
        Y2_sp = np.asarray(
            [_nonadditive_surface_v73_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s2_cfgs_sp],
            dtype=np.float64,
        )
        if s_idx % 2 == 1:
            for j2, cfg2 in enumerate(s2_cfgs_sp):
                if _cfg_key(cfg2) == c_star_key:
                    Y2_sp[j2, 1] += math.log(10.0)
                    break

        all_cfgs_sp = s1_cfgs + s2_cfgs_sp
        Y_all_sp = np.vstack([Y1_sp, Y2_sp])
        all_scores_sp = [_robust_arm_score_3r(Y_all_sp[i].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for i in range(len(all_cfgs_sp))]
        fin_sp = sorted(range(len(all_cfgs_sp)), key=lambda i: all_scores_sp[i])[:2]
        Y3_sp = {
            i: _nonadditive_surface_v73_3r(all_cfgs_sp[i]) + np_rng.normal(0.0, 0.004, size=3)
            for i in fin_sp
        }
        win_sp_i = min(
            fin_sp,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(float(Y_all_sp[i, ri]), float(Y3_sp[i][ri]), tau_spike=TAU_SPIKE_DEFAULT)
                for ri in range(len(TRAIN_REGIMES))
            ]),
        )
        win_sp_true = _minimax_j_multi(_nonadditive_surface_v73_3r(all_cfgs_sp[win_sp_i]).tolist())
        if abs(win_sp_true - c_star_true_score) <= 1e-6:
            pdelta_1spike_recovery += 1

    if pdelta_monotone != 20:
        raise VerifyFailure("v73_pdelta_monotonicity_failed", {"pdelta_monotone": pdelta_monotone})
    if pdelta_clean_recovery != 20 or pdelta_1spike_recovery != 20:
        raise VerifyFailure(
            "v73_pdelta_optimum_recovery_failed",
            {"clean": pdelta_clean_recovery, "one_spike": pdelta_1spike_recovery},
        )

    return {
        "pdelta_seeds_checked": 20,
        "pdelta_budget_ops": budget_ops,
        "pdelta_knobs_valid_20": pdelta_knobs_valid,
        "pdelta_tie_break_ok": True,
        "pdelta_monotone_20": pdelta_monotone,
        "pdelta_clean_recovery_20": pdelta_clean_recovery,
        "pdelta_1spike_recovery_20": pdelta_1spike_recovery,
    }


def verify_simt_pred_dense_and_rec_pf_all_v73(seed: int = 7307) -> Dict[str, Any]:
    """Invariant (p): SIMT-predicated dense execution, all-version recovery prefetch & Adaptive Ridge-Leverage Paired-Delta search."""
    rng = random.Random(seed)
    p1_rep = _verify_p1_simt_pred_dense_model(rng)
    p2_rep = _verify_p2_live_v73_differential()
    p3_rep = _verify_p3_adaptive_pdelta_search()
    return {**p1_rep, **p2_rep, **p3_rep}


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
        ("v71_dense_ptr_recpf_and_loc_search", verify_v71_dense_ptr_recpf_and_loc_search),
        ("v72_lazy_dense_bm_and_epoch_bm", verify_lazy_dense_bm_and_epoch_bm_v72),
        ("v73_simt_pred_dense_and_rec_pf_all", verify_simt_pred_dense_and_rec_pf_all_v73),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v73(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["all_passed"] = True
    report["invariants_passed"] = 16
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
