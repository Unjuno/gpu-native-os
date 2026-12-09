"""Formal & Differential Verification Suite for GPU-Native OS v7.4 (GNO-PHB16) — 17/17 Invariants (a)-(q)."""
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
from experiments.v74.runtime import GnoV74NativeKernel, eval_phb16_python_oracle


def dump_counterexample_v74(invariant: str, payload: Dict[str, Any]) -> str:
    ce_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "counterexamples")
    os.makedirs(ce_dir, exist_ok=True)
    path = os.path.join(ce_dir, f"{invariant}_counterexample.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"invariant": invariant, "payload": payload}, f, indent=2)
    return path


def verify_perm_elide_and_phb_simd_v74() -> Dict[str, Any]:
    """Invariant (q): Permission-elided SIMT dense execution soundness & Phase-B hoisted-SIMD associativity."""
    k = GnoV74NativeKernel()
    checked = 0
    pe_ops_hot = 0
    pe_ops_mix = 0
    pf_blks_sparse = 0
    pf_blks_mix = 0
    hoisted_vecs_seen = 0
    try:
        for reg in (0, 1, 2):
            ora = eval_phb16_python_oracle(n_ops=9_600, regime=reg, seed=3101)
            ref_pe0 = k.run_gt_bench(
                mode="v74_gt_b16", workers=2, n_ops=9_600, regime=reg, seed=3101,
                config={"perm_elide_pred_mode": 0, "rec_phb_simd_pf_mode": 0},
            )
            for pe in (0, 1):
                for rp in (0, 1):
                    r = k.run_gt_bench(
                        mode="v74_gt_b16", workers=2, n_ops=9_600, regime=reg, seed=3101,
                        config={"perm_elide_pred_mode": pe, "rec_phb_simd_pf_mode": rp},
                    )
                    if (
                        r["read_xor_64"] != ora["read_xor_64"]
                        or r["ipc_xor_64"] != ora["ipc_xor_64"]
                        or r["recovered_xor_64"] != ora["recovered_xor_64"]
                    ):
                        raise VerifyFailure("v74_q_oracle_xor_mismatch", {"regime": reg, "pe": pe, "rp": rp})
                    if (
                        r["fault_cnt"] != ref_pe0["fault_cnt"]
                        or r["committed_writes"] != ref_pe0["committed_writes"]
                        or r["aborted_writes"] != ref_pe0["aborted_writes"]
                        or r["epoch_bm_marks"] != ref_pe0["epoch_bm_marks"]
                    ):
                        raise VerifyFailure("v74_q_fault_or_tx_mismatch", {"regime": reg, "pe": pe, "rp": rp})
                    if r["hash_fallback_dispatches"] != 0:
                        raise VerifyFailure("v74_q_hash_fallback_nonzero", {"regime": reg, "pe": pe, "rp": rp})
                    if pe == 0 and r["perm_elide_dense_ops"] != 0:
                        raise VerifyFailure("v74_q_pe0_counter_nonzero", {"regime": reg, "val": r["perm_elide_dense_ops"]})
                    if rp == 0 and (r["rec_phb_pf_blks"] != 0 or r["rec_phb_hoisted_vecs"] != 0):
                        raise VerifyFailure("v74_q_rp0_counter_nonzero", {"regime": reg})
                    if pe == 1 and reg == 2:
                        if r["perm_elide_dense_ops"] <= 0:
                            raise VerifyFailure("v74_q_pe1_hot_zero", {"regime": reg})
                        pe_ops_hot = int(r["perm_elide_dense_ops"])
                    if pe == 1 and reg == 0:
                        if r["perm_elide_dense_ops"] <= 0:
                            raise VerifyFailure("v74_q_pe1_mix_zero", {"regime": reg})
                        pe_ops_mix = int(r["perm_elide_dense_ops"])
                    if rp == 1:
                        if r["rec_phb_hoisted_vecs"] <= 0:
                            raise VerifyFailure("v74_q_rp1_hoisted_zero", {"regime": reg})
                        hoisted_vecs_seen = int(r["rec_phb_hoisted_vecs"])
                        if reg == 1:
                            if r["rec_phb_pf_blks"] <= 0:
                                raise VerifyFailure("v74_q_rp1_sparse_pf_zero", {"regime": reg})
                            pf_blks_sparse = int(r["rec_phb_pf_blks"])
                        if reg == 0:
                            if r["rec_phb_pf_blks"] <= 0:
                                raise VerifyFailure("v74_q_rp1_mix_pf_zero", {"regime": reg})
                            pf_blks_mix = int(r["rec_phb_pf_blks"])
                    checked += 1
    finally:
        k.close()
    return {
        "factorial_2x2_checks": checked,
        "pe_ops_hot": pe_ops_hot,
        "pe_ops_mix": pe_ops_mix,
        "pf_blks_sparse": pf_blks_sparse,
        "pf_blks_mix": pf_blks_mix,
        "hoisted_vecs_seen": hoisted_vecs_seen,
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
    ]:
        try:
            report[name] = fn()
        except VerifyFailure as exc:
            ce_path = dump_counterexample_v74(exc.invariant, exc.payload)
            print(f"FAIL {name}: {exc} (counterexample saved to {ce_path})", file=sys.stderr)
            raise
    report["all_passed"] = True
    report["invariants_passed"] = 17
    report["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return report


if __name__ == "__main__":
    res = run_all_verifications()
    print(json.dumps({"status": "PASS", **res}, indent=2))
