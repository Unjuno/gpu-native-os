#!/usr/bin/env python3
"""GPU-Native OS v6.7 Pure-Python Formal Invariant & Bounded State-Space Verifier.

Verifies Invariant (j) (`verify_cmpge_monotonic_and_flatslab_v67`, < 0.5s) standalone or alongside
historical Invariants (a)-(i) via `run_all_verifications()`:
  (j) Monotonic-Generation Unsigned-Compare & Flat-Slab Aliasing Soundness:
      - (j.1) Monotonic-Generation Unsigned-Compare Equivalence Theorem:
              Simulates the `pa67_reset` generation lifecycle (`gen` from 1 through
              `GNO_GT_GEN_MAX = 8191`, wrap-around back to 1 with HWM zeroing, and all
              `B4 <-> B8 <-> B16` mode flips) across 50,000+ slot states, proving
              `(kg & ~KEY_MASK) == g_hi` iff `kg >= g_hi` (unsigned 32-bit) holds with
              0 counterexamples, PLUS a negative-control mutation test proving that
              injecting a stale slot with `old_gen > cur_gen` without HWM zeroing causes
              `kg >= g_hi` to diverge and is immediately caught;
      - (j.2) Flat-Slab Aliasing Equivalence:
              Exhaustively verifies `((pg << 9) | off) == pg * 512 + off` bijection across
              all `1024 * 512 = 524,288` flat-slab indices;
      - (j.3) Live `GnoV67NativeKernel` differential bisimulation across
              `cmpge_live_mode in {0, 1}` x `flat_root_mode in {0, 1}` x
              `bucket_policy in {0, 2, 3}` x all 3 regimes (36 checks), verifying 0
              mismatches vs POSIX & Python oracle, non-zero `cmpge_fastpath_asids` when
              `cmpge_live_mode == 1` (and 0 when 0), and non-zero `flat_root_reads` when
              `flat_root_mode == 1` (and 0 when 0).
"""
from __future__ import annotations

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
)
from experiments.v62.formal_verify import verify_union_slab_hwm
from experiments.v63.formal_verify import MASK32, verify_fib_high_hash_and_live_v63
from experiments.v64.formal_verify import verify_adapt_b8_and_ipc_v64
from experiments.v65.formal_verify import verify_soa_b16_and_hwm_v65
from experiments.v66.formal_verify import verify_pipe16_and_unique_rec_v66

COUNTEREXAMPLE_DIR = pathlib.Path(__file__).resolve().parent / "counterexamples"
KEY_BITS = 19
KEY_MASK = (1 << KEY_BITS) - 1
GEN_MASK = (~KEY_MASK) & MASK32
GNO_GT_GEN_MAX = 8191  # (1 << 13) - 1, since 13 + 19 = 32 bits
NUM_PAGES = 1024
PAGE_WORDS = 512


def dump_counterexample_v67(invariant: str, payload: Dict[str, Any]) -> pathlib.Path:
    COUNTEREXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    out = COUNTEREXAMPLE_DIR / f"{invariant}_counterexample.json"
    record = {
        "invariant": invariant,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **payload,
    }
    out.write_text(json.dumps(record, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return out


class _Pa67ResetGenSim:
    """Reference model of `pa67_reset` generation lifecycle with HWM zeroing on wrap-around."""

    def __init__(self, max_slots: int = 256) -> None:
        self.max_slots = max_slots
        self.key_gen: List[int] = [0] * max_slots
        self.hwm: int = 0
        self.gen: int = 0
        self.lanes: int = 16
        self.wraparounds: int = 0
        self.mode_flips: int = 0

    def reset(self, new_lanes: int, active_slots: int) -> None:
        if new_lanes != self.lanes:
            self.lanes = new_lanes
            self.mode_flips += 1
        if self.gen >= GNO_GT_GEN_MAX:
            # Wrap-around: zero up to HWM so no slot retains old_gen > 1
            for i in range(self.hwm):
                self.key_gen[i] = 0
            self.hwm = 0
            self.gen = 1
            self.wraparounds += 1
        else:
            self.gen += 1
        if active_slots > self.hwm:
            self.hwm = active_slots

    def write_slot(self, slot: int, raw_key: int) -> None:
        kg = ((self.gen << KEY_BITS) | (raw_key & KEY_MASK)) & MASK32
        self.key_gen[slot] = kg
        if slot + 1 > self.hwm:
            self.hwm = slot + 1

    @property
    def g_hi(self) -> int:
        return (self.gen << KEY_BITS) & MASK32


def verify_cmpge_monotonic_and_flatslab_v67(seed: int = 6707) -> Dict[str, Any]:
    """Invariant (j): Monotonic-gen unsigned-compare equivalence, flat-slab bijection & live v6.7 bisimulation."""
    rng = random.Random(seed)

    # (j.1) Monotonic-Generation Unsigned-Compare Equivalence Theorem
    # Simulate pa67_reset from gen=1 through GNO_GT_GEN_MAX=8191, wrap-around, and all B4 <-> B8 <-> B16 flips.
    sim = _Pa67ResetGenSim(max_slots=64)
    lane_cycle = (4, 8, 16, 8, 4, 16)
    boundary_keys = (0, 1, 511, 512, KEY_MASK - 1, KEY_MASK)
    slot_states_checked = 0

    # 8,200 resets cover gen=1..8191 (8,191 steps) + wrap-around back to 1 + 8 post-wrap steps,
    # checking 8 slots per reset -> 65,600 slot states (> 50,000) across all B4/B8/B16 transitions.
    total_resets = GNO_GT_GEN_MAX + 9
    for step in range(total_resets):
        new_lanes = lane_cycle[step % len(lane_cycle)]
        active_slots = 16 + (step % 48)
        sim.reset(new_lanes=new_lanes, active_slots=active_slots)
        g_hi = sim.g_hi

        # Write 2 fresh live entries (including boundary keys) so both live and stale slots coexist
        s_live0 = step % active_slots
        s_live1 = (step * 7 + 3) % active_slots
        sim.write_slot(s_live0, boundary_keys[step % len(boundary_keys)])
        sim.write_slot(s_live1, rng.getrandbits(KEY_BITS))

        # Check 8 slots per reset: the 2 live slots + 6 mixed stale/zero/prior-gen slots
        probe_slots = (
            s_live0,
            s_live1,
            (step + 1) % 64,
            (step + 13) % 64,
            (step + 29) % 64,
            (step + 47) % 64,
            0,
            63,
        )
        for slot in probe_slots:
            kg = sim.key_gen[slot]
            lhs = (kg & GEN_MASK) == g_hi
            rhs = kg >= g_hi
            if lhs != rhs:
                raise VerifyFailure(
                    "cmpge16_monotonic_equiv_violation",
                    {
                        "step": step,
                        "cur_gen": sim.gen,
                        "lanes": sim.lanes,
                        "slot": slot,
                        "kg": hex(kg),
                        "g_hi": hex(g_hi),
                        "lhs_eq_mask": lhs,
                        "rhs_unsigned_ge": rhs,
                    },
                )
            slot_states_checked += 1

    if slot_states_checked < 50_000:
        raise VerifyFailure(
            "cmpge16_insufficient_slot_states",
            {"checked": slot_states_checked, "required": 50_000},
        )
    if sim.wraparounds < 1 or sim.mode_flips < 6:
        raise VerifyFailure(
            "cmpge16_lifecycle_coverage_incomplete",
            {"wraparounds": sim.wraparounds, "mode_flips": sim.mode_flips},
        )

    # Negative-control mutation test: inject a stale slot with old_gen > cur_gen without HWM zeroing.
    # Proves `(kg & ~KEY_MASK) == g_hi` is False while `kg >= g_hi` is True -> divergence immediately caught.
    neg_control_caught = False
    cur_gen_nc = 1
    old_gen_nc = GNO_GT_GEN_MAX  # stale slot left over after wrap-around without HWM zeroing
    g_hi_nc = (cur_gen_nc << KEY_BITS) & MASK32
    stale_kg = ((old_gen_nc << KEY_BITS) | 42) & MASK32
    lhs_nc = (stale_kg & GEN_MASK) == g_hi_nc
    rhs_nc = stale_kg >= g_hi_nc
    if (lhs_nc is False) and (rhs_nc is True) and (lhs_nc != rhs_nc):
        neg_control_caught = True
    if not neg_control_caught:
        raise VerifyFailure(
            "cmpge16_neg_control_missed",
            {
                "cur_gen": cur_gen_nc,
                "old_gen": old_gen_nc,
                "stale_kg": hex(stale_kg),
                "g_hi": hex(g_hi_nc),
                "lhs": lhs_nc,
                "rhs": rhs_nc,
            },
        )

    # (j.2) Flat-Slab Aliasing Equivalence: ((pg << 9) | off) == pg * 512 + off across all 1024 * 512 = 524,288 indices
    flat_slab_indices_checked = 0
    expected_idx = 0
    for pg in range(NUM_PAGES):
        base_shift = pg << 9
        base_mul = pg * PAGE_WORDS
        for off in range(PAGE_WORDS):
            idx_bit = base_shift | off
            idx_mul = base_mul + off
            if (
                idx_bit != idx_mul
                or idx_bit != expected_idx
                or (idx_bit >> 9) != pg
                or (idx_bit & 511) != off
            ):
                raise VerifyFailure(
                    "cmpge16_flat_slab_bijection_violation",
                    {
                        "pg": pg,
                        "off": off,
                        "idx_bit": idx_bit,
                        "idx_mul": idx_mul,
                        "expected_idx": expected_idx,
                    },
                )
            expected_idx += 1
            flat_slab_indices_checked += 1

    if flat_slab_indices_checked != NUM_PAGES * PAGE_WORDS:
        raise VerifyFailure(
            "cmpge16_flat_slab_count_mismatch",
            {"checked": flat_slab_indices_checked, "expected": NUM_PAGES * PAGE_WORDS},
        )

    # (j.3) Live C-Kernel Differential Bisimulation: 36 checks
    # cmpge_live_mode in {0, 1} x flat_root_mode in {0, 1} x bucket_policy in {0, 2, 3} x regimes {0, 1, 2}
    from experiments.v67.runtime import (
        GnoV67NativeKernel,
        MODE_MAP,
        eval_cmpge16_python_oracle,
    )

    posix_mode = "v67_posix" if "v67_posix" in MODE_MAP else "posix_pipe_criu"
    bpol_to_mode = {0: "v67_gt_b4", 2: "v67_gt_b16", 3: "v67_gt_adapt"}

    k = GnoV67NativeKernel()
    live_checks = 0
    max_kg_hwm = 0
    total_cmpge_asids_on = 0
    total_cmpge_asids_off = 0
    total_flat_reads_on = 0
    total_flat_reads_off = 0
    try:
        n_ops_live = 3_840
        for regime in (0, 1, 2):
            oracle = eval_cmpge16_python_oracle(n_ops=n_ops_live, regime=regime, seed=3101)
            rp = k.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops_live, regime=regime, seed=3101)
            if (
                rp["read_xor_64"] != oracle["read_xor_64"]
                or rp["ipc_xor_64"] != oracle["ipc_xor_64"]
                or rp["recovered_xor_64"] != oracle["recovered_xor_64"]
            ):
                raise VerifyFailure("live_v67_posix_oracle_diff", {"regime": regime})

            for cmpge_mode in (0, 1):
                for flat_mode in (0, 1):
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
                                "cmpge_live_mode": cmpge_mode,
                                "flat_root_mode": flat_mode,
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
                                "live_v67_diff",
                                {
                                    "regime": regime,
                                    "mode": mode,
                                    "cmpge_live_mode": cmpge_mode,
                                    "flat_root_mode": flat_mode,
                                    "bpol": bpol,
                                },
                            )
                        if not (19 <= r["bucket_shift_min"] <= r["bucket_shift_max"] <= 28):
                            raise VerifyFailure(
                                "live_v67_shift",
                                {"min": r["bucket_shift_min"], "max": r["bucket_shift_max"]},
                            )
                        if r["slab_hwm_max_bytes"] > 131_072:
                            raise VerifyFailure("live_v67_hwm_exceeded", {"hwm": r["slab_hwm_max_bytes"]})
                        max_kg_hwm = max(max_kg_hwm, int(r["slab_hwm_max_bytes"]))

                        cg = int(r["cmpge_fastpath_asids"])
                        fr = int(r["flat_root_reads"])
                        if cmpge_mode == 1:
                            if cg <= 0:
                                raise VerifyFailure(
                                    "live_v67_cmpge_telemetry_zero",
                                    {"regime": regime, "bpol": bpol, "cmpge_fastpath_asids": cg},
                                )
                            total_cmpge_asids_on += cg
                        else:
                            if cg != 0:
                                raise VerifyFailure(
                                    "live_v67_cmpge_telemetry_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "cmpge_fastpath_asids": cg},
                                )
                            total_cmpge_asids_off += cg

                        if flat_mode == 1:
                            if fr <= 0:
                                raise VerifyFailure(
                                    "live_v67_flat_root_telemetry_zero",
                                    {"regime": regime, "bpol": bpol, "flat_root_reads": fr},
                                )
                            total_flat_reads_on += fr
                        else:
                            if fr != 0:
                                raise VerifyFailure(
                                    "live_v67_flat_root_telemetry_nonzero_when_off",
                                    {"regime": regime, "bpol": bpol, "flat_root_reads": fr},
                                )
                            total_flat_reads_off += fr

                        live_checks += 1
    finally:
        k.close()

    if total_cmpge_asids_on <= 0 or total_cmpge_asids_off != 0:
        raise VerifyFailure(
            "live_v67_cmpge_telemetry_invariant",
            {"on": total_cmpge_asids_on, "off": total_cmpge_asids_off},
        )
    if total_flat_reads_on <= 0 or total_flat_reads_off != 0:
        raise VerifyFailure(
            "live_v67_flat_root_telemetry_invariant",
            {"on": total_flat_reads_on, "off": total_flat_reads_off},
        )

    return {
        "monotonic_gen_max": GNO_GT_GEN_MAX,
        "monotonic_slot_states_checked": slot_states_checked,
        "monotonic_wraparounds_checked": sim.wraparounds,
        "monotonic_mode_flips_checked": sim.mode_flips,
        "neg_control_caught": neg_control_caught,
        "flat_slab_indices_checked": flat_slab_indices_checked,
        "live_v67_diff_checks": live_checks,
        "max_kg_hwm_bytes": max_kg_hwm,
        "total_cmpge_fastpath_asids_on": total_cmpge_asids_on,
        "total_flat_root_reads_on": total_flat_reads_on,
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
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v67(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
