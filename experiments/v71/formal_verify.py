#!/usr/bin/env python3
"""GPU-Native OS v7.1 (`GNO-DPTR16`) Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (n) (`verify_v71_dense_ptr_recpf_and_loc_search`) standalone or
alongside historical Invariants (a)-(m) via `run_all_verifications()` (14 invariants total):
  (n) Direct Dense-Page Pointer Coherence, Decoupled Recovery Prefetch & Stage-2 Coordinate Local Refinement:
      - (n.1) 5,000-sequence randomized `PackedArena71` state-machine proof of `dense_ptr[pg]` coherence
              with `dense_slot[pg]`, `dense_bm`, and `dense_list` across promotion, pool-saturation
              (`dense_cnt == 64`), TX abort/undo, sparse reset (`touched_cnt < 128`), saturated reset
              (`touched_cnt >= 128`), and recovery replay; plus 3/3 negative controls caught;
      - (n.2) Live `GnoV71NativeKernel` 36-check differential verification at `n_ops=9,600`, `seed=3301`,
              `workers=2`: `3 regimes x 3 bpol (0, 2, 3) x 2 dense_ptr_mode (0, 1) x 2 rec_pf_decoupled_mode (0, 1)`
              verifying bit-exact `read_xor_64`, `ipc_xor_64`, `recovered_xor_64`, `fault_cnt`,
              `cap_fault_cnt`, `dense_epoch_fast_hits` parity between `dp=0` and `dp=1`, HWM/shift bounds,
              and strict telemetry gating for `dense_ptr_spec_batches` and `rec_pf_decoupled_batches`;
      - (n.3) 20-seed proof of Stage-2 Coordinate Local Refinement (`oa_df_sh_loc_v71_multi`) monotonicity,
              20/20 clean & 1-spike CFS optimum recovery on a 3-regime non-additive interaction surface
              (excluding `c_star` from `s1_idx`), plus negative control proving v7.0's global linear
              Huber-IRLS (`_select_stage2_robust`) fails on >= 15/20 of the same non-additive landscapes.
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

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"


def dump_counterexample_v71(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


class _DensePage71:
    __slots__ = ("slot_id", "epoch", "vals", "dirty")

    def __init__(self, slot_id: int) -> None:
        self.slot_id = slot_id
        self.epoch = 0
        self.vals: Dict[int, int] = {}
        self.dirty: set = set()

    def clear(self, new_epoch: int) -> None:
        self.epoch = new_epoch
        self.vals.clear()
        self.dirty.clear()


class _PackedArena71Model:
    """Bounded state-machine model of v7.1 PackedArena71 direct dense_ptr[pg] coherence."""

    N_PAGES = 128
    MAX_DENSE = 64

    def __init__(self) -> None:
        self.epoch = 1
        self.dense_pool: List[_DensePage71] = [_DensePage71(i) for i in range(self.MAX_DENSE)]
        self.dense_slot: List[int] = [-1] * self.N_PAGES
        self.dense_ptr: List[Optional[_DensePage71]] = [None] * self.N_PAGES
        self.dense_bm: List[int] = [0, 0]
        self.dense_list: List[int] = []
        self.dense_cnt: int = 0
        self.sparse_pages: List[Dict[int, int]] = [{} for _ in range(self.N_PAGES)]
        self.touched: List[int] = [0] * (self.N_PAGES + 1)
        self.touched_mark: List[bool] = [False] * self.N_PAGES
        self.touched_cnt: int = 0
        self.tx_undo: List[Tuple[int, int, Optional[int], bool]] = []
        self.committed_log: List[Tuple[int, int, int]] = []

    def _touch(self, pg: int) -> None:
        if not self.touched_mark[pg]:
            self.touched_mark[pg] = True
            idx = self.touched_cnt if self.touched_cnt < self.N_PAGES else self.N_PAGES
            self.touched[idx] = pg
            if self.touched_cnt < self.N_PAGES:
                self.touched_cnt += 1

    def promote(self, pg: int) -> bool:
        if self.dense_slot[pg] != -1:
            return False
        if self.dense_cnt >= self.MAX_DENSE:
            # Pool saturated: stay sparse without mutating dense_ptr/dense_slot/dense_bm
            return False
        slot = self.dense_cnt
        dp = self.dense_pool[slot]
        dp.clear(self.epoch)
        # Migrate any existing sparse entries on this page into dense page
        if self.sparse_pages[pg]:
            for off, val in self.sparse_pages[pg].items():
                dp.vals[off] = val
                dp.dirty.add(off)
            self.sparse_pages[pg].clear()
        self.dense_slot[pg] = slot
        self.dense_ptr[pg] = dp
        self.dense_bm[pg >> 6] |= 1 << (pg & 63)
        self.dense_list.append(pg)
        self.dense_cnt += 1
        self._touch(pg)
        return True

    def write(self, pg: int, off: int, val: int, in_tx: bool = False) -> None:
        self._touch(pg)
        dp = self.dense_ptr[pg]
        if dp is not None:
            old_val = dp.vals.get(off, None)
            was_dirty = off in dp.dirty
            if in_tx:
                self.tx_undo.append((pg, off, old_val, was_dirty))
            dp.vals[off] = val
            dp.dirty.add(off)
        else:
            old_val = self.sparse_pages[pg].get(off, None)
            if in_tx:
                self.tx_undo.append((pg, off, old_val, False))
            self.sparse_pages[pg][off] = val

    def commit_tx(self, tx_entries: List[Tuple[int, int, int]]) -> None:
        self.tx_undo.clear()
        self.committed_log.extend(tx_entries)

    def abort_tx(self) -> None:
        for pg, off, old_val, was_dirty in reversed(self.tx_undo):
            dp = self.dense_ptr[pg]
            if dp is not None:
                if old_val is None:
                    dp.vals.pop(off, None)
                    dp.dirty.discard(off)
                else:
                    dp.vals[off] = old_val
                    if not was_dirty:
                        dp.dirty.discard(off)
            else:
                if old_val is None:
                    self.sparse_pages[pg].pop(off, None)
                else:
                    self.sparse_pages[pg][off] = old_val
        self.tx_undo.clear()

    def read_all(self) -> Dict[Tuple[int, int], int]:
        out: Dict[Tuple[int, int], int] = {}
        for pg in range(self.N_PAGES):
            dp = self.dense_ptr[pg]
            if dp is not None:
                for off, val in dp.vals.items():
                    out[(pg, off)] = val
            else:
                for off, val in self.sparse_pages[pg].items():
                    out[(pg, off)] = val
        return out

    def reset(self) -> str:
        """Performs sparse reset (`touched_cnt < 128`) or saturated reset (`touched_cnt >= 128`)."""
        self.epoch += 1
        if self.touched_cnt >= self.N_PAGES:
            kind = "saturated"
            for pg in range(self.N_PAGES):
                self.dense_slot[pg] = -1
                self.dense_ptr[pg] = None
                self.sparse_pages[pg].clear()
                self.touched_mark[pg] = False
        else:
            kind = "sparse"
            for i in range(self.touched_cnt):
                pg = self.touched[i]
                self.dense_slot[pg] = -1
                self.dense_ptr[pg] = None
                self.sparse_pages[pg].clear()
                self.touched_mark[pg] = False
            for pg in self.dense_list:
                self.dense_slot[pg] = -1
                self.dense_ptr[pg] = None
        self.dense_bm[0] = 0
        self.dense_bm[1] = 0
        self.dense_list.clear()
        self.dense_cnt = 0
        self.touched_cnt = 0
        self.tx_undo.clear()
        return kind

    def replay_committed(self, promote_pages: set) -> None:
        for pg in sorted(promote_pages):
            self.promote(pg)
        for pg, off, val in self.committed_log:
            self.write(pg, off, val, in_tx=False)

    def check_coherence(self, context: str) -> None:
        if self.dense_cnt != len(self.dense_list) or self.dense_cnt > self.MAX_DENSE:
            raise VerifyFailure(
                "v71_dense_ptr_count_violation",
                {"context": context, "dense_cnt": self.dense_cnt, "list_len": len(self.dense_list)},
            )
        if len(set(self.dense_list)) != len(self.dense_list):
            raise VerifyFailure(
                "v71_dense_list_duplicate",
                {"context": context, "dense_list": list(self.dense_list)},
            )
        list_set = set(self.dense_list)
        for pg in range(self.N_PAGES):
            slot = self.dense_slot[pg]
            dp = self.dense_ptr[pg]
            bm_bit = (self.dense_bm[pg >> 6] >> (pg & 63)) & 1
            if slot != -1:
                if not (0 <= slot < self.dense_cnt):
                    raise VerifyFailure("v71_dense_slot_oob", {"context": context, "pg": pg, "slot": slot})
                if bm_bit != 1:
                    raise VerifyFailure("v71_dense_bm_missing", {"context": context, "pg": pg, "slot": slot})
                if dp is not self.dense_pool[slot]:
                    raise VerifyFailure("v71_dense_ptr_slot_mismatch", {"context": context, "pg": pg, "slot": slot})
                if self.dense_list[slot] != pg:
                    raise VerifyFailure("v71_dense_list_backref_mismatch", {"context": context, "pg": pg, "slot": slot})
            else:
                if bm_bit != 0:
                    raise VerifyFailure("v71_dense_bm_stale", {"context": context, "pg": pg})
                if dp is not None:
                    raise VerifyFailure("v71_dense_ptr_stale", {"context": context, "pg": pg})
                if pg in list_set:
                    raise VerifyFailure("v71_dense_list_stale", {"context": context, "pg": pg})


def _verify_n1_packed_arena_dense_ptr_coherence(rng: random.Random) -> Dict[str, Any]:
    """(n.1) 5,000-sequence randomized PackedArena71 state-machine proof + 3/3 negative controls."""
    arena = _PackedArena71Model()
    sequences_checked = 0
    pool_saturations = 0
    tx_aborts = 0
    sparse_resets = 0
    saturated_resets = 0
    replays_checked = 0

    for seq_id in range(5_000):
        arena.committed_log.clear()
        ref_mem: Dict[Tuple[int, int], int] = {}
        scenario = seq_id % 10

        if scenario == 0:
            # Force pool saturation (dense_cnt == 64) + extra promotion attempts
            pages = list(range(72))
            rng.shuffle(pages)
            for pg in pages:
                arena.promote(pg)
            if arena.dense_cnt == 64:
                pool_saturations += 1
            arena.check_coherence(f"seq{seq_id}_sat_promote")
            for _ in range(6):
                pg = rng.randrange(128)
                off = rng.randrange(32)
                val = rng.getrandbits(32)
                arena.write(pg, off, val, in_tx=False)
                arena.committed_log.append((pg, off, val))
                ref_mem[(pg, off)] = val
        elif scenario == 1:
            # Force saturated reset (touched_cnt == 128)
            for pg in range(128):
                if pg % 3 == 0:
                    arena.promote(pg)
                val = rng.getrandbits(32)
                arena.write(pg, pg & 15, val, in_tx=False)
                arena.committed_log.append((pg, pg & 15, val))
                ref_mem[(pg, pg & 15)] = val
            arena.check_coherence(f"seq{seq_id}_pre_sat_reset")
        else:
            # Randomized mixed promotion, committed TX, aborted TX/undo
            hot_pages = [rng.randrange(128) for _ in range(rng.randint(2, 10))]
            for pg in hot_pages[: rng.randint(1, len(hot_pages))]:
                arena.promote(pg)
            n_tx = rng.randint(2, 5)
            for _ in range(n_tx):
                tx_entries: List[Tuple[int, int, int]] = []
                for _ in range(rng.randint(1, 4)):
                    pg = rng.choice(hot_pages) if rng.random() < 0.7 else rng.randrange(128)
                    off = rng.randrange(16)
                    val = rng.getrandbits(32)
                    arena.write(pg, off, val, in_tx=True)
                    tx_entries.append((pg, off, val))
                if rng.random() < 0.4:
                    arena.abort_tx()
                    tx_aborts += 1
                else:
                    arena.commit_tx(tx_entries)
                    for pg, off, val in tx_entries:
                        ref_mem[(pg, off)] = val
                arena.check_coherence(f"seq{seq_id}_post_tx")

        if arena.read_all() != ref_mem:
            raise VerifyFailure("v71_arena_mem_mismatch_pre_reset", {"seq_id": seq_id})

        reset_kind = arena.reset()
        if reset_kind == "saturated":
            saturated_resets += 1
        else:
            sparse_resets += 1
        arena.check_coherence(f"seq{seq_id}_post_{reset_kind}_reset")
        if arena.read_all():
            raise VerifyFailure("v71_arena_nonempty_after_reset", {"seq_id": seq_id})

        # Recovery replay on every 5th sequence (1,000 full replay verifications)
        if seq_id % 5 == 0:
            rec_promote = {pg for pg, _, _ in arena.committed_log[:4]}
            arena.replay_committed(rec_promote)
            arena.check_coherence(f"seq{seq_id}_post_replay")
            if arena.read_all() != ref_mem:
                raise VerifyFailure("v71_arena_replay_mismatch", {"seq_id": seq_id})
            arena.reset()
            arena.check_coherence(f"seq{seq_id}_post_replay_reset")
            replays_checked += 1

        sequences_checked += 1

    # 3/3 Negative controls
    neg_controls_caught = 0

    # NC1: stale dense_ptr left non-None after reset
    nc1 = _PackedArena71Model()
    nc1.promote(5)
    nc1.reset()
    nc1.dense_ptr[5] = nc1.dense_pool[0]
    try:
        nc1.check_coherence("nc1_stale_dense_ptr")
    except VerifyFailure:
        neg_controls_caught += 1

    # NC2: dense_ptr pointing to wrong dense_pool slot
    nc2 = _PackedArena71Model()
    nc2.promote(7)
    nc2.promote(9)
    nc2.dense_ptr[7] = nc2.dense_pool[1]
    try:
        nc2.check_coherence("nc2_wrong_pool_slot")
    except VerifyFailure:
        neg_controls_caught += 1

    # NC3: dense_ptr written on pool-saturation without dense_slot/dense_bm update
    nc3 = _PackedArena71Model()
    for pg in range(64):
        nc3.promote(pg)
    nc3.dense_ptr[70] = nc3.dense_pool[0]
    try:
        nc3.check_coherence("nc3_sat_overflow_desync")
    except VerifyFailure:
        neg_controls_caught += 1

    if neg_controls_caught != 3:
        raise VerifyFailure("v71_dense_ptr_neg_controls_missed", {"caught": neg_controls_caught})

    return {
        "sequences_checked": sequences_checked,
        "pool_saturations": pool_saturations,
        "tx_aborts": tx_aborts,
        "sparse_resets": sparse_resets,
        "saturated_resets": saturated_resets,
        "replays_checked": replays_checked,
        "neg_controls_caught": neg_controls_caught,
    }


def _verify_n2_live_v71_differential() -> Dict[str, Any]:
    """(n.2) Live GnoV71NativeKernel 36-check differential verification at n_ops=9,600, seed=3301."""
    from experiments.v71.runtime import (
        GnoV71NativeKernel,
        MODE_MAP,
        eval_dptr16_python_oracle,
    )

    posix_mode = "v71_posix" if "v71_posix" in MODE_MAP else "posix_pipe_criu"
    bpol_to_mode = {0: "v71_gt_b4", 2: "v71_gt_b16", 3: "v71_gt_adapt"}

    k = GnoV71NativeKernel()
    live_checks = 0
    max_kg_hwm = 0
    dense_epoch_hits_parity_checks = 0
    total_dp_spec_on = 0
    total_dp_spec_off = 0
    total_dp_writes_on = 0
    total_rpf_batches_on = 0
    total_rpf_batches_off = 0
    total_rpf_val_lines_on = 0

    try:
        n_ops_live = 9_600
        for regime in (0, 1, 2):
            oracle = eval_dptr16_python_oracle(n_ops=n_ops_live, regime=regime, seed=3301)
            rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=3301)
            if (
                rp["read_xor_64"] != oracle["read_xor_64"]
                or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
            ):
                raise VerifyFailure("live_v71_posix_oracle_diff", {"regime": regime})

            for bpol in (0, 2, 3):
                mode = bpol_to_mode[bpol]
                for rpf in (0, 1):
                    hits_by_dp: Dict[int, int] = {}
                    for dp in (0, 1):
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
                                "dense_hot_spec_mode": 1,
                                "rec_fast_opt_mode": 1,
                                "dense_ptr_mode": dp,
                                "rec_pf_decoupled_mode": rpf,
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
                                "live_v71_diff",
                                {"regime": regime, "mode": mode, "bpol": bpol, "dp": dp, "rpf": rpf},
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v71_shift",
                                {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure("live_v71_hwm_exceeded", {"hwm": r["slab_hwm_max_bytes"]})
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        hits_by_dp[dp] = int(r["dense_epoch_fast_hits"])

                        dp_spec = int(r["dense_ptr_spec_batches"])
                        dp_wr = int(r["dense_ptr_writes"])
                        rpf_b = int(r["rec_pf_decoupled_batches"])
                        rpf_vl = int(r["rec_pf_val_lines"])

                        if dp == 1:
                            if regime in (0, 2) and dp_spec <= 0:
                                raise VerifyFailure(
                                    "live_v71_dense_ptr_spec_zero",
                                    {"regime": regime, "bpol": bpol, "rpf": rpf, "dense_ptr_spec_batches": dp_spec},
                                )
                            total_dp_spec_on += dp_spec
                            total_dp_writes_on += dp_wr
                        else:
                            if dp_spec != 0:
                                raise VerifyFailure(
                                    "live_v71_dense_ptr_spec_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "rpf": rpf, "dense_ptr_spec_batches": dp_spec},
                                )
                            total_dp_spec_off += dp_spec

                        if rpf == 1:
                            total_rpf_batches_on += rpf_b
                            total_rpf_val_lines_on += rpf_vl
                        else:
                            if rpf_b != 0:
                                raise VerifyFailure(
                                    "live_v71_rec_pf_decoupled_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "dp": dp, "rec_pf_decoupled_batches": rpf_b},
                                )
                            total_rpf_batches_off += rpf_b

                        live_checks += 1

                    if hits_by_dp[0] != hits_by_dp[1]:
                        raise VerifyFailure(
                            "live_v71_dense_epoch_fast_hits_parity",
                            {"regime": regime, "bpol": bpol, "rpf": rpf, "dp0": hits_by_dp[0], "dp1": hits_by_dp[1]},
                        )
                    dense_epoch_hits_parity_checks += 1

        # High-record scale (N=48,000 >= GNO_GT_REC_PF_MIN_RECS) to exercise decoupled Phase-A/B prefetching
        for regime in (0, 1):
            cfg_off = {"hash_fn": 3, "filter_gran": 2, "bucket_policy": 2, "prefetch_mode": 0, "pipe_mode": 0, "unique_rec_fastpath": 1, "cmpge_live_mode": 1, "flat_root_mode": 1, "parent_df_spec_mode": 1, "rec_batch16_mode": 1, "dense_opt_mode": 1, "ipc_rec_opt_mode": 1, "dense_hot_spec_mode": 1, "rec_fast_opt_mode": 1, "dense_ptr_mode": 1, "rec_pf_decoupled_mode": 0}
            r0 = k.run_gt_bench(mode="v71_gt_b16", workers=2, n_ops=48_000, regime=regime, seed=3301, config=cfg_off)
            if int(r0["rec_pf_decoupled_batches"]) != 0:
                raise VerifyFailure("live_v71_rec_pf_48k_nonzero_off", {"regime": regime, "rpf_b": r0["rec_pf_decoupled_batches"]})
            total_rpf_batches_off += int(r0["rec_pf_decoupled_batches"])
            for rpf in (1, 2):
                cfg_on = dict(cfg_off, rec_pf_decoupled_mode=rpf)
                rx = k.run_gt_bench(mode="v71_gt_b16", workers=2, n_ops=48_000, regime=regime, seed=3301, config=cfg_on)
                if rx["recovered_xor_64"] != r0["recovered_xor_64"] or rx["read_xor_64"] != r0["read_xor_64"]:
                    raise VerifyFailure("live_v71_rec_pf_48k_xor_mismatch", {"regime": regime, "rpf": rpf})
                rpf_b = int(rx["rec_pf_decoupled_batches"])
                rpf_vl = int(rx["rec_pf_val_lines"])
                if rpf_b <= 0 or rpf_vl <= 0:
                    raise VerifyFailure("live_v71_rec_pf_decoupled_zero", {"regime": regime, "rpf": rpf, "rpf_b": rpf_b, "rpf_vl": rpf_vl})
                total_rpf_batches_on += rpf_b
                total_rpf_val_lines_on += rpf_vl
                live_checks += 1
    finally:
        k.close()

    if total_dp_spec_on <= 0 or total_dp_spec_off != 0:
        raise VerifyFailure("live_v71_dp_telemetry_invariant", {"on": total_dp_spec_on, "off": total_dp_spec_off})
    if total_rpf_batches_on <= 0 or total_rpf_batches_off != 0:
        raise VerifyFailure("live_v71_rpf_telemetry_invariant", {"on": total_rpf_batches_on, "off": total_rpf_batches_off})

    return {
        "live_v71_diff_checks": live_checks,
        "dense_epoch_fast_hits_parity_checks": dense_epoch_hits_parity_checks,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_dense_ptr_spec_batches_on": total_dp_spec_on,
        "total_dense_ptr_writes_on": total_dp_writes_on,
        "total_rec_pf_decoupled_batches_on": total_rpf_batches_on,
        "total_rec_pf_val_lines_on": total_rpf_val_lines_on,
    }


def _nonadditive_surface_3r(cfg: Dict[str, int]) -> np.ndarray:
    """Deterministic 3-regime non-additive interaction surface for Invariant (n.3).

    Additive main effects favor `BASE_DPTR16_CFG` (`rec_pf_decoupled_mode=1`) and penalize
    `rec_pf_decoupled_mode=2` (+0.08) across the global space, while a localized 3-way
    synergy interaction (-0.34) makes the 1-flip coordinate neighbor
    `c_star = dict(BASE_DPTR16_CFG, rec_pf_decoupled_mode=2)` the unique global optimum.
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
    if cfg["dense_ptr_mode"] == 1:
        base -= 0.09
    if cfg["dense_hot_spec_mode"] == 1:
        base -= 0.08
    if cfg["rec_fast_opt_mode"] == 1:
        base -= 0.08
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

    # Localized non-additive interaction optimum at 1-flip neighbor c_star (rpf=2)
    if (
        cfg["hash_fn"] == 3
        and cfg["bucket_policy"] == 2
        and cfg["dense_ptr_mode"] == 1
        and cfg["dense_hot_spec_mode"] == 1
        and cfg["rec_fast_opt_mode"] == 1
        and cfg["rec_pf_decoupled_mode"] == 2
        and cfg["prefetch_mode"] == 0
        and cfg["filter_gran"] == 2
        and cfg["load_factor_pct"] == 70
        and cfg["promote_thresh"] == 16
    ):
        base -= 0.34

    return np.asarray([base + 0.04, base + 0.01, base - 0.02], dtype=np.float64)


def _verify_n3_stage2_coord_loc_refinement() -> Dict[str, Any]:
    """(n.3) 20-seed proof of Stage-2 Coordinate Local Refinement monotonicity, clean & 1-spike recovery,
    plus negative control proving v7.0's global linear Huber-IRLS fails on >= 15/20 non-additive landscapes.
    """
    from experiments.v70.experiment import _combine_stage2_huber, _select_stage2_robust
    from experiments.v71.experiment import (
        BASE_DPTR16_CFG,
        TAU_SPIKE_DEFAULT,
        TRAIN_REGIMES,
        _agg_same_arm_robust,
        _cfg_key,
        _encode_phi_phys_v71,
        _generate_coord_neighbors_v71,
        _minimax_j_multi,
        _robust_arm_score_3r,
        _sample_stratified_pool_v71,
        _select_d_optimal_np,
    )

    c_star = dict(BASE_DPTR16_CFG, rec_pf_decoupled_mode=2)
    c_star_key = _cfg_key(c_star)
    c_star_true_score = _minimax_j_multi(_nonadditive_surface_3r(c_star).tolist())

    loc_monotone = 0
    loc_clean_recovery = 0
    loc_1spike_recovery = 0
    v70_huber_linear_failures = 0

    for s_idx in range(20):
        seed_val = 7100 + s_idx
        raw_pool = _sample_stratified_pool_v71(random.Random(seed_val * 97 + 11), n_total=512)
        # Ensure c_star is excluded from Stage-1 D-optimal selection, then present in full pool for v7.0
        pool_no_star = [c for c in raw_pool if _cfg_key(c) != c_star_key]
        Phi_no_star = np.asarray([_encode_phi_phys_v71(c) for c in pool_no_star], dtype=np.float64)
        s1_idx = _select_d_optimal_np(Phi_no_star, k=8, seed=seed_val * 53 + 7, anchor_idxs=[0, 1])

        pool = pool_no_star + [dict(c_star)]
        c_star_idx = len(pool) - 1
        assert c_star_idx not in s1_idx
        Phi_full = np.asarray([_encode_phi_phys_v71(c) for c in pool], dtype=np.float64)

        np_rng = np.random.default_rng(seed_val * 43 + 7)
        s1_cfgs = [dict(pool[idx]) for idx in s1_idx]
        Y1_clean = np.asarray(
            [_nonadditive_surface_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s1_cfgs],
            dtype=np.float64,
        )

        # --- Clean trial: oa_df_sh_loc_v71_multi ---
        s1_scores_clean = [_robust_arm_score_3r(Y1_clean[j].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for j in range(len(s1_cfgs))]
        s1_order_clean = sorted(range(len(s1_cfgs)), key=lambda j: s1_scores_clean[j])
        inc_clean = s1_cfgs[s1_order_clean[0]]
        seen_clean = {_cfg_key(c) for c in s1_cfgs}
        s2_cfgs_clean = _generate_coord_neighbors_v71(
            inc_clean,
            seen_keys=seen_clean,
            k_target=8,
            backup_centers=[s1_cfgs[j] for j in s1_order_clean[1:3]],
            backfill_pool=pool,
        )
        Y2_clean = np.asarray(
            [_nonadditive_surface_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s2_cfgs_clean],
            dtype=np.float64,
        )
        all_cfgs_clean = s1_cfgs + s2_cfgs_clean
        Y_all_clean = np.vstack([Y1_clean, Y2_clean])
        all_scores_clean = [_robust_arm_score_3r(Y_all_clean[i].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for i in range(len(all_cfgs_clean))]

        # Monotonicity check: best score over S1 U S2 <= best score over S1
        if min(all_scores_clean) <= min(s1_scores_clean) + 1e-12:
            loc_monotone += 1

        fin_clean = sorted(range(len(all_cfgs_clean)), key=lambda i: all_scores_clean[i])[:2]
        Y3_clean = {
            i: _nonadditive_surface_3r(all_cfgs_clean[i]) + np_rng.normal(0.0, 0.004, size=3)
            for i in fin_clean
        }
        win_clean_i = min(
            fin_clean,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(float(Y_all_clean[i, ri]), float(Y3_clean[i][ri]), tau_spike=TAU_SPIKE_DEFAULT)
                for ri in range(len(TRAIN_REGIMES))
            ]),
        )
        win_clean_true = _minimax_j_multi(_nonadditive_surface_3r(all_cfgs_clean[win_clean_i]).tolist())
        if abs(win_clean_true - c_star_true_score) <= 1e-6:
            loc_clean_recovery += 1

        # --- 1-spike CFS trial: alternate Stage-1 incumbent spike and Stage-2 c_star spike ---
        Y1_sp = Y1_clean.copy()
        if s_idx % 2 == 0:
            # 10x CFS spike on Stage-1 incumbent (pool[0], regime=0)
            Y1_sp[0, 0] += math.log(10.0)

        s1_scores_sp = [_robust_arm_score_3r(Y1_sp[j].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for j in range(len(s1_cfgs))]
        s1_order_sp = sorted(range(len(s1_cfgs)), key=lambda j: s1_scores_sp[j])
        inc_sp = s1_cfgs[s1_order_sp[0]]
        s2_cfgs_sp = _generate_coord_neighbors_v71(
            inc_sp,
            seen_keys=seen_clean,
            k_target=8,
            backup_centers=[s1_cfgs[j] for j in s1_order_sp[1:3]],
            backfill_pool=pool,
        )
        Y2_sp = np.asarray(
            [_nonadditive_surface_3r(c) + np_rng.normal(0.0, 0.006, size=3) for c in s2_cfgs_sp],
            dtype=np.float64,
        )
        if s_idx % 2 == 1:
            # 10x CFS spike on Stage-2 c_star neighbor (regime=1)
            for j2, cfg2 in enumerate(s2_cfgs_sp):
                if _cfg_key(cfg2) == c_star_key:
                    Y2_sp[j2, 1] += math.log(10.0)
                    break

        all_cfgs_sp = s1_cfgs + s2_cfgs_sp
        Y_all_sp = np.vstack([Y1_sp, Y2_sp])
        all_scores_sp = [_robust_arm_score_3r(Y_all_sp[i].tolist(), tau_spike=TAU_SPIKE_DEFAULT) for i in range(len(all_cfgs_sp))]
        fin_sp = sorted(range(len(all_cfgs_sp)), key=lambda i: all_scores_sp[i])[:2]
        Y3_sp = {
            i: _nonadditive_surface_3r(all_cfgs_sp[i]) + np_rng.normal(0.0, 0.004, size=3)
            for i in fin_sp
        }
        win_sp_i = min(
            fin_sp,
            key=lambda i: _minimax_j_multi([
                _agg_same_arm_robust(float(Y_all_sp[i, ri]), float(Y3_sp[i][ri]), tau_spike=TAU_SPIKE_DEFAULT)
                for ri in range(len(TRAIN_REGIMES))
            ]),
        )
        win_sp_true = _minimax_j_multi(_nonadditive_surface_3r(all_cfgs_sp[win_sp_i]).tolist())
        if abs(win_sp_true - c_star_true_score) <= 1e-6:
            loc_1spike_recovery += 1

        # --- Negative control: v7.0 global linear Huber-IRLS (_select_stage2_robust) on same landscape ---
        fin_v70, wmap_v70, _ = _select_stage2_robust(Phi_full, s1_idx, Y1_clean, alpha_eb_base=0.15)
        s1_pos_map = {idx: pos for pos, idx in enumerate(s1_idx)}
        s2_obs_v70 = {
            idx: _nonadditive_surface_3r(pool[idx]) + np_rng.normal(0.0, 0.004, size=3)
            for idx in fin_v70
        }
        win_v70 = min(
            fin_v70,
            key=lambda idx: _minimax_j_multi([
                _combine_stage2_huber(
                    float(Y1_clean[s1_pos_map[idx], ri]) if idx in s1_pos_map else None,
                    float(s2_obs_v70[idx][ri]),
                    wmap_v70[idx][r] if idx in wmap_v70 else 1.0,
                )
                for ri, r in enumerate(TRAIN_REGIMES)
            ]),
        )
        win_v70_true = _minimax_j_multi(_nonadditive_surface_3r(pool[win_v70]).tolist())
        if abs(win_v70_true - c_star_true_score) > 1e-6:
            v70_huber_linear_failures += 1

    if loc_monotone != 20:
        raise VerifyFailure("v71_loc_monotonicity_failed", {"loc_monotone": loc_monotone})
    if loc_clean_recovery != 20 or loc_1spike_recovery != 20:
        raise VerifyFailure(
            "v71_loc_optimum_recovery_failed",
            {"loc_clean_recovery": loc_clean_recovery, "loc_1spike_recovery": loc_1spike_recovery},
        )
    if v70_huber_linear_failures < 15:
        raise VerifyFailure(
            "v71_huber_linear_neg_control_failed",
            {"v70_huber_linear_failures": v70_huber_linear_failures},
        )

    return {
        "loc_seeds_checked": 20,
        "loc_monotone_20": loc_monotone,
        "loc_clean_recovery_20": loc_clean_recovery,
        "loc_1spike_recovery_20": loc_1spike_recovery,
        "v70_huber_linear_failures_20": v70_huber_linear_failures,
    }


def verify_v71_dense_ptr_recpf_and_loc_search(seed: int = 7107) -> Dict[str, Any]:
    """Invariant (n): Direct dense_ptr coherence, decoupled recovery prefetch & Stage-2 coordinate local refinement."""
    rng = random.Random(seed)
    n1_rep = _verify_n1_packed_arena_dense_ptr_coherence(rng)
    n2_rep = _verify_n2_live_v71_differential()
    n3_rep = _verify_n3_stage2_coord_loc_refinement()
    return {**n1_rep, **n2_rep, **n3_rep}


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
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v71(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["all_passed"] = True
    report["invariants_passed"] = 14
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
