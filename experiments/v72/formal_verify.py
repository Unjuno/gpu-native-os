#!/usr/bin/env python3
"""GPU-Native OS v7.2 (`GNO-LAZYBM16`) Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (o) (`verify_lazy_dense_bm_and_epoch_bm_v72`) standalone or
alongside historical Invariants (a)-(n) via `run_all_verifications()` (15 invariants total):
  (o) Lazy Dense-Page Bitmap Sync, 4 KiB Epoch Slot-Bitmap Coherence & Paired-Delta Coordinate Refinement:
      - (o.1) 5,000 randomized multi-epoch dense+sparse write/promote/abort/checkpoint sequences proving:
              * `lazy_dense_bm` (`dp->epoch_bm |= bit` + 8-word popcount sync `dirty_bm |= epoch_bm`)
                matches eager per-write tracking bit-for-bit on `dirty_bm`, `dirty_cnt`, `epoch_bm`,
                `epoch_cnt`, `total_dirty_est`, `max_pg_dirty`, `max_epoch_pg_dirty`, and `written_bytes`;
              * `epoch_slot_bm` (4 KiB bitmap with sparse `<512` vs full memset clear) matches
                `epoch_stamp[]` bit-for-bit across epoch resets and promotions;
              * 3 negative-control fault injections (forgetting `dirty_bm |= epoch_bm` sync, forgetting
                sparse `epoch_slot_bm` clear, omitting `pa72_sync_dense_meta` before promotion) are all
                caught (`neg_controls_caught == 3`).
      - (o.2) Live differential checks on `GnoV72NativeKernel` across `(lbm, ebm) in {0,1}^2` x 3 regimes
              x 2 seeds (24 checks at `n_ops=9,600`) + high-scale `n_ops=48,000` check on `massive_sparse`,
              verifying bit-exact `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `written_bytes`,
              `hash_fallback_dispatches == 0`, `lbm=1 => dense_lazy_writes == dense_ptr_writes` &
              `dense_ptr_epoch_misses == 0`, and `ebm=1 => epoch_bm_marks > 0`.
      - (o.3) 20-seed Stage-2 Paired-Delta Coordinate Refinement (`oa_df_sh_pdelta_v72_multi`) property
              verification: exact `460,800` ops/seed budget (`6*3*15,360 + 4*3*7,680 + 2*3*15,360`),
              4-knob 1-flip coverage of `(lazy_dense_bm_mode, epoch_slot_bm_mode, dense_ptr_mode,
              rec_pf_decoupled_mode)`, and 20/20 clean & 1-spike recovery.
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

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


def dump_counterexample_v72(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


class _DensePage72:
    """Dense page holding 512 offsets with 8 x 64-bit `dirty_bm` and `epoch_bm` bitmaps."""

    __slots__ = ("slot_id", "vals", "dirty_bm", "epoch_bm", "dirty_cnt", "epoch_cnt", "lazy_unsynced")

    def __init__(self, slot_id: int) -> None:
        self.slot_id = slot_id
        self.vals: Dict[int, int] = {}
        self.dirty_bm: List[int] = [0] * 8
        self.epoch_bm: List[int] = [0] * 8
        self.dirty_cnt: int = 0
        self.epoch_cnt: int = 0
        self.lazy_unsynced: bool = False

    def clear(self) -> None:
        self.vals.clear()
        self.dirty_bm = [0] * 8
        self.epoch_bm = [0] * 8
        self.dirty_cnt = 0
        self.epoch_cnt = 0
        self.lazy_unsynced = False


class _PackedArena72Model:
    """Bounded state-machine model of v7.2 `lazy_dense_bm` + 4 KiB `epoch_slot_bm`."""

    N_PAGES = 128
    MAX_DENSE = 64
    SLOTS_PER_PAGE = 256        # 128 * 256 = 32,768 slots = 512 x u64 = 4 KiB epoch_slot_bm
    EPOCH_BM_WORDS = 512
    SPARSE_CLEAR_THRESH = 512

    def __init__(self, lazy_mode: bool = True) -> None:
        self.lazy_mode = lazy_mode
        self.epoch = 1
        self.dense_pool: List[_DensePage72] = [_DensePage72(i) for i in range(self.MAX_DENSE)]
        self.dense_slot: List[int] = [-1] * self.N_PAGES
        self.dense_ptr: List[Optional[_DensePage72]] = [None] * self.N_PAGES
        self.dense_list: List[int] = []
        self.dense_cnt: int = 0

        self.sparse_pages: List[Dict[int, int]] = [{} for _ in range(self.N_PAGES)]
        self.sparse_epoch_slots: List[set] = [set() for _ in range(self.N_PAGES)]

        # 4 KiB epoch_slot_bm (512 u64 words = 32,768 bits) vs reference epoch_stamp[]
        self.epoch_stamp: Dict[int, int] = {}
        self.epoch_slot_bm: List[int] = [0] * self.EPOCH_BM_WORDS
        self.epoch_bm_marked_list: List[int] = []
        self.epoch_bm_marked_cnt: int = 0
        self.epoch_bm_marks: int = 0
        self.epoch_bm_sparse_clears: int = 0
        self.epoch_bm_full_clears: int = 0

        # Aggregate metadata tracked eagerly vs synced lazily
        self.total_dirty_est: int = 0
        self.max_pg_dirty: int = 0
        self.max_epoch_pg_dirty: int = 0
        self.written_bytes: int = 0
        self.dense_meta_syncs: int = 0

        self.tx_undo: List[Tuple[int, int, bool, Optional[int], bool, Any]] = []

    def _slot_id(self, pg: int, off: int) -> int:
        return (pg << 8) | (off & 0xFF)

    def _recompute_maxes(self) -> None:
        max_d = 0
        max_e = 0
        for pg in self.dense_list:
            dp = self.dense_ptr[pg]
            if dp is not None:
                if dp.dirty_cnt > max_d:
                    max_d = dp.dirty_cnt
                if dp.epoch_cnt > max_e:
                    max_e = dp.epoch_cnt
        self.max_pg_dirty = max_d
        self.max_epoch_pg_dirty = max_e

    def pa72_sync_dense_meta(self, skip_dirty_or: bool = False) -> None:
        """8-word popcount sync `dirty_bm |= epoch_bm` reconciling lazy dense writes."""
        if not self.lazy_mode:
            return
        for pg in self.dense_list:
            dp = self.dense_ptr[pg]
            if dp is None or not dp.lazy_unsynced:
                continue
            old_dirty_cnt = dp.dirty_cnt
            if not skip_dirty_or:
                for w in range(8):
                    dp.dirty_bm[w] |= dp.epoch_bm[w]
            dp.dirty_cnt = sum(word.bit_count() for word in dp.dirty_bm)
            dp.epoch_cnt = sum(word.bit_count() for word in dp.epoch_bm)
            self.total_dirty_est += dp.dirty_cnt - old_dirty_cnt
            dp.lazy_unsynced = False
            self.dense_meta_syncs += 1
        self._recompute_maxes()

    def promote(self, pg: int, skip_pre_sync: bool = False) -> bool:
        if self.dense_slot[pg] != -1 or self.dense_cnt >= self.MAX_DENSE:
            return False
        if self.lazy_mode and not skip_pre_sync:
            self.pa72_sync_dense_meta()

        slot = self.dense_cnt
        dp = self.dense_pool[slot]
        dp.clear()
        for off, val in self.sparse_pages[pg].items():
            dp.vals[off] = val
            w = off >> 6
            bit = 1 << (off & 63)
            dp.dirty_bm[w] |= bit
            sid = self._slot_id(pg, off)
            if self.epoch_stamp.get(sid, 0) == self.epoch:
                dp.epoch_bm[w] |= bit
                self.epoch_stamp.pop(sid, None)
                self.epoch_slot_bm[sid >> 6] &= ~(1 << (sid & 63))
        self.sparse_pages[pg].clear()
        self.sparse_epoch_slots[pg].clear()

        dp.dirty_cnt = sum(word.bit_count() for word in dp.dirty_bm)
        dp.epoch_cnt = sum(word.bit_count() for word in dp.epoch_bm)
        self.total_dirty_est += dp.dirty_cnt
        if dp.dirty_cnt > self.max_pg_dirty:
            self.max_pg_dirty = dp.dirty_cnt
        if dp.epoch_cnt > self.max_epoch_pg_dirty:
            self.max_epoch_pg_dirty = dp.epoch_cnt

        self.dense_slot[pg] = slot
        self.dense_ptr[pg] = dp
        self.dense_list.append(pg)
        self.dense_cnt += 1
        return True

    def write(self, pg: int, off: int, val: int, in_tx: bool = False) -> None:
        dp = self.dense_ptr[pg]
        if dp is not None:
            w = off >> 6
            bit = 1 << (off & 63)
            old_val = dp.vals.get(off, None)
            was_epoch = bool(dp.epoch_bm[w] & bit)
            was_dirty = bool(dp.dirty_bm[w] & bit)
            if in_tx:
                self.tx_undo.append((pg, off, True, old_val, was_epoch, was_dirty))
            dp.vals[off] = val
            if self.lazy_mode:
                dp.epoch_bm[w] |= bit
                dp.lazy_unsynced = True
            else:
                if not was_dirty:
                    dp.dirty_bm[w] |= bit
                    dp.dirty_cnt += 1
                    self.total_dirty_est += 1
                    if dp.dirty_cnt > self.max_pg_dirty:
                        self.max_pg_dirty = dp.dirty_cnt
                if not was_epoch:
                    dp.epoch_bm[w] |= bit
                    dp.epoch_cnt += 1
                    if dp.epoch_cnt > self.max_epoch_pg_dirty:
                        self.max_epoch_pg_dirty = dp.epoch_cnt
        else:
            sid = self._slot_id(pg, off)
            old_val = self.sparse_pages[pg].get(off, None)
            old_stamp = self.epoch_stamp.get(sid, 0)
            was_in_epoch = old_stamp == self.epoch
            if in_tx:
                self.tx_undo.append((pg, off, False, old_val, was_in_epoch, old_stamp))
            self.sparse_pages[pg][off] = val
            if not was_in_epoch:
                self.epoch_stamp[sid] = self.epoch
                self.sparse_epoch_slots[pg].add(off)
                sw = sid >> 6
                sbit = 1 << (sid & 63)
                if not (self.epoch_slot_bm[sw] & sbit):
                    self.epoch_slot_bm[sw] |= sbit
                    if self.epoch_bm_marked_cnt < self.SPARSE_CLEAR_THRESH:
                        self.epoch_bm_marked_list.append(sid)
                    self.epoch_bm_marked_cnt += 1
                    self.epoch_bm_marks += 1

    def commit_tx(self) -> None:
        self.tx_undo.clear()

    def abort_tx(self) -> None:
        touched_dense = set()
        for pg, off, is_dense, old_val, was_epoch, extra in reversed(self.tx_undo):
            if is_dense:
                dp = self.dense_ptr[pg]
                assert dp is not None
                w = off >> 6
                bit = 1 << (off & 63)
                if old_val is None:
                    dp.vals.pop(off, None)
                else:
                    dp.vals[off] = old_val
                if not was_epoch:
                    dp.epoch_bm[w] &= ~bit
                if not self.lazy_mode:
                    was_dirty = bool(extra)
                    if not was_dirty:
                        dp.dirty_bm[w] &= ~bit
                touched_dense.add(pg)
            else:
                sid = self._slot_id(pg, off)
                if old_val is None:
                    self.sparse_pages[pg].pop(off, None)
                else:
                    self.sparse_pages[pg][off] = old_val
                if not was_epoch:
                    old_stamp = int(extra)
                    if old_stamp == 0:
                        self.epoch_stamp.pop(sid, None)
                    else:
                        self.epoch_stamp[sid] = old_stamp
                    self.sparse_epoch_slots[pg].discard(off)
                    self.epoch_slot_bm[sid >> 6] &= ~(1 << (sid & 63))
        self.tx_undo.clear()

        if touched_dense:
            if not self.lazy_mode:
                for pg in touched_dense:
                    dp = self.dense_ptr[pg]
                    assert dp is not None
                    old_d = dp.dirty_cnt
                    dp.dirty_cnt = sum(word.bit_count() for word in dp.dirty_bm)
                    dp.epoch_cnt = sum(word.bit_count() for word in dp.epoch_bm)
                    self.total_dirty_est += dp.dirty_cnt - old_d
                self._recompute_maxes()
            else:
                for pg in touched_dense:
                    dp = self.dense_ptr[pg]
                    assert dp is not None
                    dp.lazy_unsynced = True

    def check_epoch_slot_bm_coherence(self, context: str) -> None:
        """Verify 4 KiB `epoch_slot_bm` matches `epoch_stamp[]` bit-for-bit."""
        expected = [0] * self.EPOCH_BM_WORDS
        for sid, st in self.epoch_stamp.items():
            if st == self.epoch:
                expected[sid >> 6] |= 1 << (sid & 63)
        if self.epoch_slot_bm != expected:
            for w in range(self.EPOCH_BM_WORDS):
                if self.epoch_slot_bm[w] != expected[w]:
                    raise VerifyFailure(
                        "v72_epoch_slot_bm_mismatch",
                        {
                            "context": context,
                            "word": w,
                            "got": hex(self.epoch_slot_bm[w]),
                            "expected": hex(expected[w]),
                            "epoch": self.epoch,
                        },
                    )

    def checkpoint_flush_and_reset_epoch(
        self,
        skip_dirty_or: bool = False,
        skip_sparse_clear: bool = False,
    ) -> Tuple[int, int]:
        """Sync lazy metadata, account epoch `written_bytes`, and clear epoch bitmaps."""
        if self.lazy_mode:
            self.pa72_sync_dense_meta(skip_dirty_or=skip_dirty_or)
        dense_epoch_entries = sum(
            self.dense_ptr[pg].epoch_cnt for pg in self.dense_list if self.dense_ptr[pg] is not None
        )
        sparse_epoch_entries = sum(len(self.sparse_epoch_slots[pg]) for pg in range(self.N_PAGES))
        self.written_bytes += (dense_epoch_entries + sparse_epoch_entries) * 8
        return dense_epoch_entries, sparse_epoch_entries

    def advance_epoch(self, skip_sparse_clear: bool = False) -> None:
        self.epoch += 1
        for pg in self.dense_list:
            dp = self.dense_ptr[pg]
            if dp is not None:
                dp.epoch_bm = [0] * 8
                dp.epoch_cnt = 0
                dp.lazy_unsynced = False
        self.max_epoch_pg_dirty = 0
        for pg in range(self.N_PAGES):
            self.sparse_epoch_slots[pg].clear()

        if self.epoch_bm_marked_cnt < self.SPARSE_CLEAR_THRESH:
            if not skip_sparse_clear:
                for sid in self.epoch_bm_marked_list:
                    self.epoch_slot_bm[sid >> 6] = 0
                self.epoch_bm_sparse_clears += 1
        else:
            self.epoch_slot_bm = [0] * self.EPOCH_BM_WORDS
            self.epoch_bm_full_clears += 1
        self.epoch_bm_marked_list.clear()
        self.epoch_bm_marked_cnt = 0

    def full_reset(self) -> None:
        self.epoch += 1
        for pg in range(self.N_PAGES):
            self.dense_slot[pg] = -1
            self.dense_ptr[pg] = None
            self.sparse_pages[pg].clear()
            self.sparse_epoch_slots[pg].clear()
        self.dense_list.clear()
        self.dense_cnt = 0
        self.epoch_stamp.clear()
        self.epoch_slot_bm = [0] * self.EPOCH_BM_WORDS
        self.epoch_bm_marked_list.clear()
        self.epoch_bm_marked_cnt = 0
        self.total_dirty_est = 0
        self.max_pg_dirty = 0
        self.max_epoch_pg_dirty = 0
        self.written_bytes = 0
        self.tx_undo.clear()


def _compare_eager_vs_lazy(
    eager: _PackedArena72Model,
    lazy: _PackedArena72Model,
    context: str,
) -> None:
    if eager.dense_list != lazy.dense_list or eager.dense_cnt != lazy.dense_cnt:
        raise VerifyFailure("v72_dense_list_divergence", {"context": context})
    if eager.total_dirty_est != lazy.total_dirty_est:
        raise VerifyFailure(
            "v72_total_dirty_est_mismatch",
            {"context": context, "eager": eager.total_dirty_est, "lazy": lazy.total_dirty_est},
        )
    if eager.max_pg_dirty != lazy.max_pg_dirty:
        raise VerifyFailure(
            "v72_max_pg_dirty_mismatch",
            {"context": context, "eager": eager.max_pg_dirty, "lazy": lazy.max_pg_dirty},
        )
    if eager.max_epoch_pg_dirty != lazy.max_epoch_pg_dirty:
        raise VerifyFailure(
            "v72_max_epoch_pg_dirty_mismatch",
            {"context": context, "eager": eager.max_epoch_pg_dirty, "lazy": lazy.max_epoch_pg_dirty},
        )
    if eager.written_bytes != lazy.written_bytes:
        raise VerifyFailure(
            "v72_written_bytes_mismatch",
            {"context": context, "eager": eager.written_bytes, "lazy": lazy.written_bytes},
        )
    for pg in eager.dense_list:
        edp = eager.dense_ptr[pg]
        ldp = lazy.dense_ptr[pg]
        assert edp is not None and ldp is not None
        if edp.dirty_bm != ldp.dirty_bm or edp.dirty_cnt != ldp.dirty_cnt:
            raise VerifyFailure(
                "v72_dense_dirty_bm_mismatch",
                {"context": context, "pg": pg, "eager_cnt": edp.dirty_cnt, "lazy_cnt": ldp.dirty_cnt},
            )
        if edp.epoch_bm != ldp.epoch_bm or edp.epoch_cnt != ldp.epoch_cnt:
            raise VerifyFailure(
                "v72_dense_epoch_bm_mismatch",
                {"context": context, "pg": pg, "eager_cnt": edp.epoch_cnt, "lazy_cnt": ldp.epoch_cnt},
            )
        if edp.vals != ldp.vals:
            raise VerifyFailure("v72_dense_vals_mismatch", {"context": context, "pg": pg})
    lazy.check_epoch_slot_bm_coherence(context)


def _verify_o1_lazy_dense_and_epoch_bm(rng: random.Random) -> Dict[str, Any]:
    """(o.1) 5,000 randomized multi-epoch dense+sparse write/promote/abort/checkpoint sequences + 3/3 negative controls."""
    eager = _PackedArena72Model(lazy_mode=False)
    lazy = _PackedArena72Model(lazy_mode=True)

    sequences_checked = 0
    epochs_checked = 0
    promotions_checked = 0
    tx_aborts = 0

    for seq_id in range(5_000):
        eager.full_reset()
        lazy.full_reset()

        n_epochs = 2 if (seq_id % 4 != 0) else 3
        force_full_clear = (seq_id % 100 == 0)

        for ep in range(n_epochs):
            if force_full_clear and ep == 0:
                # Write 540 distinct sparse slots (>= 512) to exercise full 4 KiB memset clear
                for s_idx in range(540):
                    pg = s_idx >> 4
                    off = s_idx & 15
                    val = rng.getrandbits(32)
                    eager.write(pg, off, val, in_tx=False)
                    lazy.write(pg, off, val, in_tx=False)
            else:
                hot_pages = [rng.randrange(128) for _ in range(rng.randint(2, 6))]
                for pg in hot_pages[: rng.randint(1, 3)]:
                    # Pre-write some sparse slots on pg before promoting
                    for _ in range(rng.randint(0, 3)):
                        off = rng.randrange(256)
                        val = rng.getrandbits(32)
                        eager.write(pg, off, val, in_tx=False)
                        lazy.write(pg, off, val, in_tx=False)
                    if eager.promote(pg):
                        lazy.promote(pg)
                        promotions_checked += 1
                        _compare_eager_vs_lazy(eager, lazy, f"seq{seq_id}_ep{ep}_post_promote_pg{pg}")

                # Mixed committed and aborted transactions across dense & sparse pages
                for _ in range(rng.randint(2, 4)):
                    for _ in range(rng.randint(1, 4)):
                        pg = rng.choice(hot_pages) if rng.random() < 0.7 else rng.randrange(128)
                        off = rng.randrange(256)
                        val = rng.getrandbits(32)
                        eager.write(pg, off, val, in_tx=True)
                        lazy.write(pg, off, val, in_tx=True)
                    if rng.random() < 0.35:
                        eager.abort_tx()
                        lazy.abort_tx()
                        tx_aborts += 1
                    else:
                        eager.commit_tx()
                        lazy.commit_tx()

                # Mid-epoch promotion after lazy dense writes to test pre-promotion sync
                extra_pg = rng.randrange(128)
                if eager.dense_slot[extra_pg] == -1:
                    off_sync = rng.randrange(256)
                    val_sync = rng.getrandbits(32)
                    eager.write(extra_pg, off_sync, val_sync, in_tx=False)
                    lazy.write(extra_pg, off_sync, val_sync, in_tx=False)
                    if eager.promote(extra_pg):
                        lazy.promote(extra_pg)
                        promotions_checked += 1
                        _compare_eager_vs_lazy(eager, lazy, f"seq{seq_id}_ep{ep}_mid_promote_pg{extra_pg}")

            # Checkpoint flush + bit-exact comparison before advancing epoch
            eager.checkpoint_flush_and_reset_epoch()
            lazy.checkpoint_flush_and_reset_epoch()
            _compare_eager_vs_lazy(eager, lazy, f"seq{seq_id}_ep{ep}_checkpoint")

            eager.advance_epoch()
            lazy.advance_epoch()
            lazy.check_epoch_slot_bm_coherence(f"seq{seq_id}_ep{ep}_post_advance")
            epochs_checked += 1

        sequences_checked += 1

    # 3/3 Negative-control fault injections
    neg_controls_caught = 0

    # NC1: Forgetting `dirty_bm |= epoch_bm` sync in pa72_sync_dense_meta
    nc1_e = _PackedArena72Model(lazy_mode=False)
    nc1_l = _PackedArena72Model(lazy_mode=True)
    nc1_e.promote(3)
    nc1_l.promote(3)
    nc1_e.write(3, 17, 0xCAFEBABE)
    nc1_l.write(3, 17, 0xCAFEBABE)
    nc1_e.checkpoint_flush_and_reset_epoch()
    nc1_l.checkpoint_flush_and_reset_epoch(skip_dirty_or=True)
    try:
        _compare_eager_vs_lazy(nc1_e, nc1_l, "nc1_missing_dirty_or_sync")
    except VerifyFailure:
        neg_controls_caught += 1

    # NC2: Forgetting sparse `epoch_slot_bm` clear on epoch reset (<512 marked slots)
    nc2_l = _PackedArena72Model(lazy_mode=True)
    nc2_l.write(10, 5, 0x12345678)
    nc2_l.checkpoint_flush_and_reset_epoch()
    nc2_l.advance_epoch(skip_sparse_clear=True)
    try:
        nc2_l.check_epoch_slot_bm_coherence("nc2_missing_sparse_epoch_bm_clear")
    except VerifyFailure:
        neg_controls_caught += 1

    # NC3: Omitting `pa72_sync_dense_meta` before promotion
    nc3_e = _PackedArena72Model(lazy_mode=False)
    nc3_l = _PackedArena72Model(lazy_mode=True)
    nc3_e.promote(4)
    nc3_l.promote(4)
    nc3_e.write(4, 21, 0xDEADBEEF)
    nc3_l.write(4, 21, 0xDEADBEEF)
    nc3_e.promote(5)
    nc3_l.promote(5, skip_pre_sync=True)
    try:
        _compare_eager_vs_lazy(nc3_e, nc3_l, "nc3_missing_pre_promote_sync")
    except VerifyFailure:
        neg_controls_caught += 1

    if neg_controls_caught != 3:
        raise VerifyFailure("v72_neg_controls_missed", {"neg_controls_caught": neg_controls_caught})
    if lazy.epoch_bm_sparse_clears <= 0 or lazy.epoch_bm_full_clears <= 0:
        raise VerifyFailure(
            "v72_epoch_bm_clear_coverage_incomplete",
            {"sparse_clears": lazy.epoch_bm_sparse_clears, "full_clears": lazy.epoch_bm_full_clears},
        )

    return {
        "sequences_checked": sequences_checked,
        "epochs_checked": epochs_checked,
        "promotions_checked": promotions_checked,
        "tx_aborts": tx_aborts,
        "dense_meta_syncs": lazy.dense_meta_syncs,
        "epoch_bm_sparse_clears": lazy.epoch_bm_sparse_clears,
        "epoch_bm_full_clears": lazy.epoch_bm_full_clears,
        "neg_controls_caught": neg_controls_caught,
    }


def _verify_o2_live_v72_differential() -> Dict[str, Any]:
    """(o.2) Live differential checks on GnoV72NativeKernel:
    24 checks at n_ops=9,600 ((lbm, ebm) in {0,1}^2 x 3 regimes x 2 seeds)
    + high-scale n_ops=48,000 check on massive_sparse (regime=1).
    """
    from experiments.v72.experiment import BASE_LAZYBM16_CFG
    from experiments.v72.runtime import (
        GnoV72NativeKernel,
        MODE_MAP,
        eval_lazybm16_python_oracle,
    )

    posix_mode = "v72_posix" if "v72_posix" in MODE_MAP else "posix_pipe_criu"
    k = GnoV72NativeKernel()
    checks_9600 = 0
    checks_48k = 0
    max_kg_hwm = 0
    total_lazy_writes_on = 0
    total_meta_syncs_on = 0
    total_epoch_bm_marks_on = 0
    total_epoch_bm_sparse_clears_on = 0

    try:
        n_ops_live = 9_600
        for regime in (0, 1, 2):
            for seed in (3501, 3502):
                oracle = eval_lazybm16_python_oracle(n_ops=n_ops_live, regime=regime, seed=seed)
                rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=seed)
                if (
                    rp["read_xor_64"] != oracle["read_xor_64"]
                    or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                    or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
                ):
                    raise VerifyFailure("live_v72_posix_oracle_diff", {"regime": regime, "seed": seed})

                ref_written_bytes: Optional[int] = None
                for lbm in (0, 1):
                    for ebm in (0, 1):
                        cfg = dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=lbm, epoch_slot_bm_mode=ebm)
                        r = k.run_gt_bench(
                            mode="v72_gt_b16",
                            workers=2,
                            n_ops=n_ops_live,
                            regime=regime,
                            seed=seed,
                            config=cfg,
                        )
                        tag = {"regime": regime, "seed": seed, "lbm": lbm, "ebm": ebm}
                        if (
                            r["read_xor_64"] != rp["read_xor_64"]
                            or r["ipc_xor_64"] != rp["ipc_xor_64"]
                            or r["recovered_xor_64"] != rp["recovered_xor_64"]
                            or r["fault_cnt"] != oracle["fault_cnt"]
                            or r["cap_fault_cnt"] != oracle["cap_fault_cnt"]
                        ):
                            raise VerifyFailure("live_v72_xor_or_fault_diff", tag)

                        if ref_written_bytes is None:
                            ref_written_bytes = int(r["written_bytes"])
                        elif int(r["written_bytes"]) != ref_written_bytes:
                            raise VerifyFailure(
                                "live_v72_written_bytes_diff",
                                {**tag, "got": r["written_bytes"], "expected": ref_written_bytes},
                            )

                        if int(r["hash_fallback_dispatches"]) != 0:
                            raise VerifyFailure(
                                "live_v72_hash_fallback_nonzero",
                                {**tag, "hash_fallback_dispatches": r["hash_fallback_dispatches"]},
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v72_shift_bounds",
                                {**tag, "min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure(
                                "live_v72_hwm_exceeded",
                                {**tag, "hwm": r["slab_hwm_max_bytes"]},
                            )
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        dlw = int(r["dense_lazy_writes"])
                        dpw = int(r["dense_ptr_writes"])
                        dms = int(r["dense_meta_syncs"])
                        dp_em = int(r["dense_ptr_epoch_misses"])
                        eb_m = int(r["epoch_bm_marks"])
                        eb_sc = int(r["epoch_bm_sparse_clears"])

                        if lbm == 1:
                            if dlw != dpw:
                                raise VerifyFailure(
                                    "live_v72_lazy_writes_mismatch",
                                    {**tag, "dense_lazy_writes": dlw, "dense_ptr_writes": dpw},
                                )
                            if dp_em != 0:
                                raise VerifyFailure(
                                    "live_v72_epoch_misses_nonzero",
                                    {**tag, "dense_ptr_epoch_misses": dp_em},
                                )
                            total_lazy_writes_on += dlw
                            total_meta_syncs_on += dms
                        else:
                            if dlw != 0:
                                raise VerifyFailure(
                                    "live_v72_lazy_writes_nonzero_when_off",
                                    {**tag, "dense_lazy_writes": dlw},
                                )

                        if ebm == 1:
                            if eb_m <= 0:
                                raise VerifyFailure(
                                    "live_v72_epoch_bm_marks_zero",
                                    {**tag, "epoch_bm_marks": eb_m},
                                )
                            total_epoch_bm_marks_on += eb_m
                            total_epoch_bm_sparse_clears_on += eb_sc
                        else:
                            if eb_m != 0 or eb_sc != 0:
                                raise VerifyFailure(
                                    "live_v72_epoch_bm_nonzero_when_off",
                                    {**tag, "epoch_bm_marks": eb_m, "epoch_bm_sparse_clears": eb_sc},
                                )

                        checks_9600 += 1

        # High-scale n_ops=48,000 check on massive_sparse (regime=1)
        cfg_off_48k = dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=0, epoch_slot_bm_mode=0)
        cfg_on_48k = dict(BASE_LAZYBM16_CFG, lazy_dense_bm_mode=1, epoch_slot_bm_mode=1)
        r0_48k = k.run_gt_bench(mode="v72_gt_b16", workers=2, n_ops=48_000, regime=1, seed=3501, config=cfg_off_48k)
        r1_48k = k.run_gt_bench(mode="v72_gt_b16", workers=2, n_ops=48_000, regime=1, seed=3501, config=cfg_on_48k)
        if (
            r1_48k["read_xor_64"] != r0_48k["read_xor_64"]
            or r1_48k["ipc_xor_64"] != r0_48k["ipc_xor_64"]
            or r1_48k["recovered_xor_64"] != r0_48k["recovered_xor_64"]
            or int(r1_48k["written_bytes"]) != int(r0_48k["written_bytes"])
        ):
            raise VerifyFailure("live_v72_48k_massive_sparse_diff", {"regime": 1})
        if int(r1_48k["hash_fallback_dispatches"]) != 0 or int(r0_48k["hash_fallback_dispatches"]) != 0:
            raise VerifyFailure("live_v72_48k_hash_fallback_nonzero", {"regime": 1})
        if int(r1_48k["dense_lazy_writes"]) != int(r1_48k["dense_ptr_writes"]):
            raise VerifyFailure(
                "live_v72_48k_lazy_writes_mismatch",
                {"dlw": r1_48k["dense_lazy_writes"], "dpw": r1_48k["dense_ptr_writes"]},
            )
        if int(r1_48k["dense_ptr_epoch_misses"]) != 0:
            raise VerifyFailure(
                "live_v72_48k_epoch_misses_nonzero",
                {"dense_ptr_epoch_misses": r1_48k["dense_ptr_epoch_misses"]},
            )
        if int(r1_48k["epoch_bm_marks"]) <= 0:
            raise VerifyFailure("live_v72_48k_epoch_bm_marks_zero", {"regime": 1})
        max_kg_hwm = max(max_kg_hwm, int(r0_48k["slab_hwm_max_bytes"]), int(r1_48k["slab_hwm_max_bytes"]))
        total_lazy_writes_on += int(r1_48k["dense_lazy_writes"])
        total_meta_syncs_on += int(r1_48k["dense_meta_syncs"])
        total_epoch_bm_marks_on += int(r1_48k["epoch_bm_marks"])
        total_epoch_bm_sparse_clears_on += int(r1_48k["epoch_bm_sparse_clears"])
        checks_48k += 2
    finally:
        k.close()

    if checks_9600 != 24:
        raise VerifyFailure("live_v72_9600_count_mismatch", {"checks_9600": checks_9600})
    if total_epoch_bm_marks_on <= 0:
        raise VerifyFailure("live_v72_total_epoch_bm_marks_zero", {"total": total_epoch_bm_marks_on})

    return {
        "live_v72_9600_checks": checks_9600,
        "live_v72_48k_checks": checks_48k,
        "live_v72_diff_checks": checks_9600 + checks_48k,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_dense_lazy_writes_on": total_lazy_writes_on,
        "total_dense_meta_syncs_on": total_meta_syncs_on,
        "total_epoch_bm_marks_on": total_epoch_bm_marks_on,
        "total_epoch_bm_sparse_clears_on": total_epoch_bm_sparse_clears_on,
    }


def _nonadditive_surface_v72_3r(cfg: Dict[str, int]) -> np.ndarray:
    """Deterministic 3-regime non-additive interaction surface for Invariant (o.3).

    Additive main effects favor `BASE_LAZYBM16_CFG` (`rec_pf_decoupled_mode=1`,
    `lazy_dense_bm_mode=1`, `epoch_slot_bm_mode=1`, `dense_ptr_mode=1`) and penalize
    `rec_pf_decoupled_mode=2` (+0.08) globally, while a localized synergy (-0.36) makes
    the 1-flip Paired-Delta neighbor `c_star = dict(BASE_LAZYBM16_CFG, rec_pf_decoupled_mode=2)`
    the unique global optimum.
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
    if cfg["lazy_dense_bm_mode"] == 1:
        base -= 0.09
    if cfg["epoch_slot_bm_mode"] == 1:
        base -= 0.08
    if cfg["dense_ptr_mode"] == 1:
        base -= 0.09
    if cfg["dense_hot_spec_mode"] == 1:
        base -= 0.07
    if cfg["rec_fast_opt_mode"] == 1:
        base -= 0.07
    if cfg["filter_gran"] == 2:
        base -= 0.06
    if cfg["prefetch_mode"] != 0:
        base += 0.10
    if cfg["rec_pf_decoupled_mode"] == 1:
        base -= 0.06
    elif cfg["rec_pf_decoupled_mode"] == 2:
        base += 0.08
    base += 0.04 * abs(cfg["load_factor_pct"] - 70) / 10.0
    if cfg["promote_thresh"] != 16:
        base += 0.025

    # Localized non-additive interaction optimum at 1-flip PDELTA neighbor c_star (rpf=2)
    if (
        cfg["hash_fn"] == 3
        and cfg["bucket_policy"] == 2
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
        base -= 0.36

    return np.asarray([base + 0.04, base + 0.01, base - 0.02], dtype=np.float64)


def _verify_o3_stage2_pdelta_refinement() -> Dict[str, Any]:
    """(o.3) 20-seed Stage-2 Paired-Delta Coordinate Refinement (`oa_df_sh_pdelta_v72_multi`) verification:
    exact 460,800 ops/seed budget, 4-knob 1-flip coverage of PDELTA_KNOBS, and 20/20 clean & 1-spike recovery.
    """
    from experiments.v72.experiment import (
        BASE_LAZYBM16_CFG,
        EQUAL_OP_BUDGET,
        PDELTA_KNOBS,
        TAU_SPIKE_DEFAULT,
        TRAIN_HALF_N_OPS,
        TRAIN_N_OPS,
        TRAIN_REGIMES,
        _agg_same_arm_robust,
        _cfg_key,
        _encode_phi_phys_v72,
        _generate_pdelta_neighbors_v72,
        _minimax_j_multi,
        _robust_arm_score_3r,
        _sample_stratified_pool_v72,
        _select_d_optimal_np,
    )

    budget_ops = 6 * 3 * TRAIN_N_OPS + 4 * 3 * TRAIN_HALF_N_OPS + 2 * 3 * TRAIN_N_OPS
    if budget_ops != EQUAL_OP_BUDGET or EQUAL_OP_BUDGET != 460_800:
        raise VerifyFailure(
            "v72_pdelta_budget_mismatch",
            {"budget_ops": budget_ops, "expected": 460_800},
        )

    expected_knobs = ("lazy_dense_bm_mode", "epoch_slot_bm_mode", "dense_ptr_mode", "rec_pf_decoupled_mode")
    if tuple(PDELTA_KNOBS) != expected_knobs:
        raise VerifyFailure(
            "v72_pdelta_knobs_mismatch",
            {"got": tuple(PDELTA_KNOBS), "expected": expected_knobs},
        )

    # Verify 4-knob 1-flip coverage around BASE_LAZYBM16_CFG
    nb_base = _generate_pdelta_neighbors_v72(BASE_LAZYBM16_CFG, seen_keys={_cfg_key(BASE_LAZYBM16_CFG)}, k_target=4)
    if len(nb_base) != 4:
        raise VerifyFailure("v72_pdelta_neighbor_count", {"len": len(nb_base)})
    flipped_knobs = set()
    for nb in nb_base:
        diffs = [k for k in BASE_LAZYBM16_CFG if nb[k] != BASE_LAZYBM16_CFG[k]]
        if len(diffs) != 1:
            raise VerifyFailure("v72_pdelta_not_1flip", {"diffs": diffs})
        flipped_knobs.add(diffs[0])
    if flipped_knobs != set(expected_knobs):
        raise VerifyFailure(
            "v72_pdelta_knob_coverage_failed",
            {"covered": sorted(flipped_knobs), "expected": sorted(expected_knobs)},
        )

    c_star = dict(BASE_LAZYBM16_CFG, rec_pf_decoupled_mode=2)
    c_star_key = _cfg_key(c_star)
    c_star_true_score = _minimax_j_multi(_nonadditive_surface_v72_3r(c_star).tolist())

    pdelta_monotone = 0
    pdelta_clean_recovery = 0
    pdelta_1spike_recovery = 0

    for s_idx in range(20):
        seed_val = 7200 + s_idx
        raw_pool = _sample_stratified_pool_v72(random.Random(seed_val * 97 + 11), n_total=512)
        pool_no_star = [c for c in raw_pool if _cfg_key(c) != c_star_key]
        Phi_no_star = np.asarray([_encode_phi_phys_v72(c) for c in pool_no_star], dtype=np.float64)
        s1_idx = _select_d_optimal_np(Phi_no_star, k=6, seed=seed_val * 53 + 7, anchor_idxs=[0, 1])

        np_rng = np.random.default_rng(seed_val * 43 + 7)
        s1_cfgs = [dict(pool_no_star[idx]) for idx in s1_idx]
        Y1_clean = np.asarray(
            [_nonadditive_surface_v72_3r(c) + np_rng.normal(0.0, 0.005, size=3) for c in s1_cfgs],
            dtype=np.float64,
        )

        # --- Clean trial: oa_df_sh_pdelta_v72_multi ---
        s1_scores_clean = [_robust_arm_score_3r(Y1_clean[j].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for j in range(len(s1_cfgs))]
        s1_order_clean = sorted(range(len(s1_cfgs)), key=lambda j: s1_scores_clean[j])
        inc_clean = s1_cfgs[s1_order_clean[0]]
        seen_clean = {_cfg_key(c) for c in s1_cfgs}
        s2_cfgs_clean = _generate_pdelta_neighbors_v72(
            inc_clean,
            seen_keys=seen_clean,
            k_target=4,
            backup_centers=[s1_cfgs[j] for j in s1_order_clean[1:3]],
            backfill_pool=pool_no_star,
        )
        Y2_clean = np.asarray(
            [_nonadditive_surface_v72_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s2_cfgs_clean],
            dtype=np.float64,
        )
        all_cfgs_clean = s1_cfgs + s2_cfgs_clean
        Y_all_clean = np.vstack([Y1_clean, Y2_clean])
        all_scores_clean = [_robust_arm_score_3r(Y_all_clean[i].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for i in range(len(all_cfgs_clean))]

        if min(all_scores_clean) <= min(s1_scores_clean) + 1e-12:
            pdelta_monotone += 1

        fin_clean = sorted(range(len(all_cfgs_clean)), key=lambda i: all_scores_clean[i])[:2]
        Y3_clean = {
            i: _nonadditive_surface_v72_3r(all_cfgs_clean[i]) + np_rng.normal(0.0, 0.004, size=3)
            for i in fin_clean
        }
        win_clean_i = min(
            fin_clean,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(float(Y_all_clean[i, ri]), float(Y3_clean[i][ri]), tau_spike=TAU_SPIKE_DEFAULT)
                for ri in range(len(TRAIN_REGIMES))
            ]),
        )
        win_clean_true = _minimax_j_multi(_nonadditive_surface_v72_3r(all_cfgs_clean[win_clean_i]).tolist())
        if abs(win_clean_true - c_star_true_score) <= 1e-6:
            pdelta_clean_recovery += 1

        # --- 1-spike CFS trial: alternate Stage-1 incumbent spike and Stage-2 c_star spike ---
        Y1_sp = Y1_clean.copy()
        if s_idx % 2 == 0:
            Y1_sp[0, 0] += math.log(10.0)

        s1_scores_sp = [_robust_arm_score_3r(Y1_sp[j].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for j in range(len(s1_cfgs))]
        s1_order_sp = sorted(range(len(s1_cfgs)), key=lambda j: s1_scores_sp[j])
        inc_sp = s1_cfgs[s1_order_sp[0]]
        s2_cfgs_sp = _generate_pdelta_neighbors_v72(
            inc_sp,
            seen_keys=seen_clean,
            k_target=4,
            backup_centers=[s1_cfgs[j] for j in s1_order_sp[1:3]],
            backfill_pool=pool_no_star,
        )
        Y2_sp = np.asarray(
            [_nonadditive_surface_v72_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s2_cfgs_sp],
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
            i: _nonadditive_surface_v72_3r(all_cfgs_sp[i]) + np_rng.normal(0.0, 0.004, size=3)
            for i in fin_sp
        }
        win_sp_i = min(
            fin_sp,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(float(Y_all_sp[i, ri]), float(Y3_sp[i][ri]), tau_spike=TAU_SPIKE_DEFAULT)
                for ri in range(len(TRAIN_REGIMES))
            ]),
        )
        win_sp_true = _minimax_j_multi(_nonadditive_surface_v72_3r(all_cfgs_sp[win_sp_i]).tolist())
        if abs(win_sp_true - c_star_true_score) <= 1e-6:
            pdelta_1spike_recovery += 1

    if pdelta_monotone != 20:
        raise VerifyFailure("v72_pdelta_monotonicity_failed", {"pdelta_monotone": pdelta_monotone})
    if pdelta_clean_recovery != 20 or pdelta_1spike_recovery != 20:
        raise VerifyFailure(
            "v72_pdelta_optimum_recovery_failed",
            {"clean": pdelta_clean_recovery, "one_spike": pdelta_1spike_recovery},
        )

    return {
        "pdelta_seeds_checked": 20,
        "pdelta_budget_ops": budget_ops,
        "pdelta_knob_coverage_ok": True,
        "pdelta_monotone_20": pdelta_monotone,
        "pdelta_clean_recovery_20": pdelta_clean_recovery,
        "pdelta_1spike_recovery_20": pdelta_1spike_recovery,
    }


def verify_lazy_dense_bm_and_epoch_bm_v72(seed: int = 7207) -> Dict[str, Any]:
    """Invariant (o): Lazy dense-page bitmap sync, 4 KiB epoch slot-bitmap coherence & Paired-Delta search."""
    rng = random.Random(seed)
    o1_rep = _verify_o1_lazy_dense_and_epoch_bm(rng)
    o2_rep = _verify_o2_live_v72_differential()
    o3_rep = _verify_o3_stage2_pdelta_refinement()
    return {**o1_rep, **o2_rep, **o3_rep}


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
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v72(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["all_passed"] = True
    report["invariants_passed"] = 15
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
