"""Formal & Differential Verification Suite for GPU-Native OS v7.5 (GNO-HDPR16) — 18/18 Invariants (a)-(r)."""
import json
import os
import sys
import time
from typing import Any, Dict

from experiments.v61.formal_verify import VerifyFailure
from experiments.v73.formal_verify import (
    verify_adapt_b8_and_ipc_v64,
    verify_capability_noninterference,
    verify_cmpge_monotonic_and_flatslab_v67,
    verify_fib_high_hash_and_live_v63,
    verify_lazy_dense_bm_and_epoch_bm_v72,
    verify_mix64_and_simd8,
    verify_pipe16_and_unique_rec_v66,
    verify_simt_pred_dense_and_rec_pf_all_v73,
    verify_soa_b16_and_hwm_v65,
    verify_tx_atomicity,
    verify_union_slab_hwm,
    verify_v68_compact_undo_and_recb16,
    verify_v69_dense_epoch_subset_and_ipc_inc_hash,
    verify_v70_dense_hot_recfast_and_huber_irls,
    verify_v71_dense_ptr_recpf_and_loc_search,
)
from experiments.v74.formal_verify import verify_perm_elide_and_phb_simd_v74
from experiments.v75.runtime import GnoV75NativeKernel, eval_hdpr16_python_oracle


def dump_counterexample_v75(invariant: str, payload: Dict[str, Any]) -> str:
    ce_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "counterexamples")
    os.makedirs(ce_dir, exist_ok=True)
    path = os.path.join(ce_dir, f"{invariant}_counterexample.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"invariant": invariant, "payload": payload}, f, indent=2)
    return path


def verify_hdpr16_hoist_defer_compact_v75() -> Dict[str, Any]:
    """Invariant (r): GNO-HDPR16 2x2x2 factorial bit-exactness (hoisted IPC/Exec SIMD, combined asbm|psbm fast-path, deferred recovery pre-promotion, and compact uint16_t slot arena)."""
    k = GnoV75NativeKernel()
    checked = 0
    ipc_hoisted_seen = 0
    exec_hoisted_seen = 0
    comb_sbm_skips_seen = 0
    rec_deferred_seen = 0
    arena_slab_bytes_seen = 0
    try:
        for reg in (0, 1, 2):
            ora = eval_hdpr16_python_oracle(n_ops=9_600, regime=reg, seed=3101)
            ref000 = k.run_gt_bench(
                mode="v75_gt_b16", workers=2, n_ops=9_600, regime=reg, seed=3101,
                config={"ipc_hoist_pf_mode": 0, "exec_hoist_sbm_mode": 0, "rec_defer_promo_mode": 0},
            )
            arena_slab_bytes_seen = int(ref000["arena_slab_bytes"])
            # SoaSlab75 stays 397,312 bytes (388 KiB) while dirty_slots/epoch_slots shrink 256 KiB -> 128 KiB/ASID
            if arena_slab_bytes_seen != 397_312:
                raise VerifyFailure("v75_r_slab_size_unexpected", {"arena_slab_bytes": arena_slab_bytes_seen})
            for ih in (0, 1):
                for eh in (0, 1):
                    for rd in (0, 1):
                        r = k.run_gt_bench(
                            mode="v75_gt_b16", workers=2, n_ops=9_600, regime=reg, seed=3101,
                            config={"ipc_hoist_pf_mode": ih, "exec_hoist_sbm_mode": eh, "rec_defer_promo_mode": rd},
                        )
                        if (
                            r["read_xor_64"] != ora["read_xor_64"]
                            or r["ipc_xor_64"] != ora["ipc_xor_64"]
                            or r["recovered_xor_64"] != ora["recovered_xor_64"]
                        ):
                            raise VerifyFailure("v75_r_oracle_xor_mismatch", {"regime": reg, "ih": ih, "eh": eh, "rd": rd})
                        if (
                            r["fault_cnt"] != ref000["fault_cnt"]
                            or r["committed_writes"] != ref000["committed_writes"]
                            or r["aborted_writes"] != ref000["aborted_writes"]
                            or r["epoch_bm_marks"] != ref000["epoch_bm_marks"]
                        ):
                            raise VerifyFailure("v75_r_fault_or_tx_mismatch", {"regime": reg, "ih": ih, "eh": eh, "rd": rd})
                        if r["hash_fallback_dispatches"] != 0:
                            raise VerifyFailure("v75_r_hash_fallback_nonzero", {"regime": reg, "ih": ih, "eh": eh, "rd": rd})
                        if ih == 0 and r["ipc_hoisted_vecs"] != 0:
                            raise VerifyFailure("v75_r_ih0_counter_nonzero", {"regime": reg})
                        if ih == 1:
                            if r["ipc_hoisted_vecs"] <= 0:
                                raise VerifyFailure("v75_r_ih1_counter_zero", {"regime": reg})
                            ipc_hoisted_seen = max(ipc_hoisted_seen, int(r["ipc_hoisted_vecs"]))
                        if eh == 0 and (r["exec_hoisted_vecs"] != 0 or r["exec_comb_sbm_skips"] != 0):
                            raise VerifyFailure("v75_r_eh0_counter_nonzero", {"regime": reg})
                        if eh == 1:
                            if r["exec_hoisted_vecs"] <= 0:
                                raise VerifyFailure("v75_r_eh1_hoisted_zero", {"regime": reg})
                            exec_hoisted_seen = max(exec_hoisted_seen, int(r["exec_hoisted_vecs"]))
                            comb_sbm_skips_seen = max(comb_sbm_skips_seen, int(r["exec_comb_sbm_skips"]))
                        if rd == 0 and r["rec_deferred_promos"] != 0:
                            raise VerifyFailure("v75_r_rd0_counter_nonzero", {"regime": reg})
                        if rd == 1:
                            rec_deferred_seen = max(rec_deferred_seen, int(r["rec_deferred_promos"]))
                        checked += 1
    finally:
        k.close()
    if comb_sbm_skips_seen <= 0:
        raise VerifyFailure("v75_r_comb_sbm_never_triggered", {})
    if rec_deferred_seen <= 0:
        raise VerifyFailure("v75_r_rec_deferred_never_triggered", {})
    return {
        "factorial_2x2x2_checks": checked,
        "arena_slab_bytes": arena_slab_bytes_seen,
        "ipc_hoisted_vecs_max": ipc_hoisted_seen,
        "exec_hoisted_vecs_max": exec_hoisted_seen,
        "exec_comb_sbm_skips_max": comb_sbm_skips_seen,
        "rec_deferred_promos_max": rec_deferred_seen,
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
        ("v69_dense_epoch_subset_and_ipc_inc_hash", verify_v69_dense_epoch_subset_and_ipc_inc_hash),
        ("v70_dense_hot_recfast_and_huber_irls", verify_v70_dense_hot_recfast_and_huber_irls),
        ("v71_dense_ptr_recpf_and_loc_search", verify_v71_dense_ptr_recpf_and_loc_search),
        ("v72_lazy_dense_bm_and_epoch_bm", verify_lazy_dense_bm_and_epoch_bm_v72),
        ("v73_simt_pred_dense_and_rec_pf_all", verify_simt_pred_dense_and_rec_pf_all_v73),
        ("v74_perm_elide_and_phb_simd", verify_perm_elide_and_phb_simd_v74),
        ("v75_hdpr16_hoist_defer_compact", verify_hdpr16_hoist_defer_compact_v75),
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v75(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["all_passed"] = True
    report["invariants_passed"] = 18
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
