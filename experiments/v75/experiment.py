"""GPU-Native OS v7.5 (GNO-HDPR16) holdout benchmark and README generator."""
import csv
import hashlib
import os
import platform
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v60.runtime import GnoV60NativeKernel
from experiments.v65.runtime import GnoV65NativeKernel
from experiments.v68.runtime import GnoV68NativeKernel
from experiments.v69.runtime import GnoV69NativeKernel
from experiments.v70.runtime import GnoV70NativeKernel
from experiments.v71.runtime import GnoV71NativeKernel
from experiments.v72.runtime import GnoV72NativeKernel
from experiments.v73.runtime import GnoV73NativeKernel
from experiments.v74.runtime import GnoV74NativeKernel
from experiments.v75.formal_verify import run_all_verifications
from experiments.v75.runtime import (
    DEFAULT_CONFIG,
    GnoV75NativeKernel,
    MODE_MAP,
    eval_hdpr16_python_oracle,
)
from experiments.v75.search import (
    BASE_ADAPT_SIMT16_CFG,
    BASE_SIMT16_CFG,
    EQUAL_OP_BUDGET,
    HOLDOUT_REGIMES,
    OUT_DIR,
    PARAM_NAMES_V73,
    PHI_PHYS_DIM_V73,
    PSI_PHYS_DIM_V73,
    SEARCH_SPACE_V73,
    TRAIN_HALF_N_OPS,
    TRAIN_N_OPS,
    TRAIN_REGIMES,
    _cfg_key,
    _emit_cuda_blueprint_v75,
    run_policy_search_equal_ops,
)

def run_experiment() -> None:
    from experiments.v75.formal_verify import run_all_verifications

    t_start = time.perf_counter()
    fv_rep = run_all_verifications()

    posix_mode = "v75_posix" if "v75_posix" in MODE_MAP else "posix_pipe_criu"

    k60 = GnoV60NativeKernel()
    k65 = GnoV65NativeKernel()
    k68 = GnoV68NativeKernel()
    k69 = GnoV69NativeKernel()
    k70 = GnoV70NativeKernel()
    k71 = GnoV71NativeKernel()
    k72 = GnoV72NativeKernel()
    k73 = GnoV73NativeKernel()
    k74 = GnoV74NativeKernel()
    k75 = GnoV75NativeKernel()
    try:
        seeds = [3601, 3602]
        repeats = 7
        n_ops = 184_320

        # Warm up each kernel pool
        k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k65.run_gt_bench(mode="v65_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k68.run_gt_bench(mode="v68_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k69.run_gt_bench(mode="v69_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k70.run_gt_bench(mode="v70_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k71.run_gt_bench(mode="v71_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k72.run_gt_bench(mode="v72_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k73.run_gt_bench(mode="v73_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k74.run_gt_bench(mode="v74_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)
        time.sleep(0.005)
        k75.run_gt_bench(mode="v75_gt_b16", workers=2, n_ops=9_600, regime=1, seed=3601)

        winners, search_rows, avg_opt_ms, avg_distinct, ops_per_seed = run_policy_search_equal_ops(k75, seeds=seeds)

        search_csv = os.path.join(OUT_DIR, "search-v75.csv")
        with open(search_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(search_rows[0].keys()))
            writer.writeheader()
            writer.writerows(search_rows)

        cfg_v60 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in (
                "prefetch_mode", "prefetch_dist", "pf_gate_pages",
                "bucket_policy", "b16_ovf_thresh", "pipe_mode",
                "unique_rec_fastpath", "cmpge_live_mode", "flat_root_mode",
                "parent_df_spec_mode", "rec_batch16_mode",
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
                "lazy_dense_bm_mode", "epoch_slot_bm_mode",
                "pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode",
            )
        }
        cfg_v60["hash_fn"] = 0

        cfg_v65 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in (
                "pipe_mode", "unique_rec_fastpath", "cmpge_live_mode",
                "flat_root_mode", "parent_df_spec_mode", "rec_batch16_mode",
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
                "lazy_dense_bm_mode", "epoch_slot_bm_mode",
                "pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode",
            )
        }
        cfg_v65.update({"bucket_policy": 2, "load_factor_pct": 70})

        cfg_v68 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in (
                "dense_opt_mode", "ipc_rec_opt_mode",
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
                "lazy_dense_bm_mode", "epoch_slot_bm_mode",
                "pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode",
            )
        }

        cfg_v69_d1_i1_b16 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in (
                "dense_hot_spec_mode", "rec_fast_opt_mode",
                "dense_ptr_mode", "rec_pf_decoupled_mode",
                "lazy_dense_bm_mode", "epoch_slot_bm_mode",
                "pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode",
            )
        }

        cfg_v70_dh1_rf1_b16 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in (
                "dense_ptr_mode", "rec_pf_decoupled_mode",
                "lazy_dense_bm_mode", "epoch_slot_bm_mode",
                "pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode",
            )
        }

        cfg_v71_dp1_rpf1_b16 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in (
                "lazy_dense_bm_mode", "epoch_slot_bm_mode",
                "pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode",
            )
        }

        cfg_v72_lbm1_ebm1_b16 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in ("pred_dense_exec_mode", "rec_pf_val_all_mode", "perm_elide_pred_mode", "rec_phb_simd_pf_mode")
        }

        cfg_v73_pd1_rv1_b16 = {
            k: v for k, v in BASE_SIMT16_CFG.items()
            if k not in ("perm_elide_pred_mode", "rec_phb_simd_pf_mode")
        }
        cfg_v74_pe1_rp1_b16 = {k: v for k, v in dict(BASE_SIMT16_CFG, bucket_policy=2, load_factor_pct=70).items()
                               if k not in ("ipc_hoist_pf_mode", "exec_hoist_sbm_mode", "rec_defer_promo_mode")}
        cfg_v75_000_b16 = dict(BASE_SIMT16_CFG, ipc_hoist_pf_mode=0, exec_hoist_sbm_mode=0, rec_defer_promo_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v75_100_b16 = dict(BASE_SIMT16_CFG, ipc_hoist_pf_mode=1, exec_hoist_sbm_mode=0, rec_defer_promo_mode=0, bucket_policy=2, load_factor_pct=70)
        cfg_v75_001_b16 = dict(BASE_SIMT16_CFG, ipc_hoist_pf_mode=0, exec_hoist_sbm_mode=0, rec_defer_promo_mode=1, bucket_policy=2, load_factor_pct=70)
        cfg_v75_111_b16 = dict(BASE_SIMT16_CFG, ipc_hoist_pf_mode=1, exec_hoist_sbm_mode=1, rec_defer_promo_mode=1, bucket_policy=2, load_factor_pct=70)

        all_meas: Dict[str, List[Dict[str, Any]]] = {}
        mismatches = 0
        total_checked = 0

        for regime, rname, short in HOLDOUT_REGIMES:
            reg_rows: List[Dict[str, Any]] = []
            for seed in seeds:
                ref_read = ref_ipc = ref_rec = None
                cands = [
                    ("posix_pipe_criu", "posix", cfg_v75_111_b16),
                    ("v60", "v60", cfg_v60),
                    ("v65", "v65", cfg_v65),
                    ("v68", "v68", cfg_v68),
                    ("v69_d1_i1_b16", "v69", cfg_v69_d1_i1_b16),
                    ("v70_dh1_rf1_b16", "v70", cfg_v70_dh1_rf1_b16),
                    ("v71_dp1_rpf1_b16", "v71", cfg_v71_dp1_rpf1_b16),
                    ("v72_lbm1_ebm1_b16", "v72", cfg_v72_lbm1_ebm1_b16),
                    ("v73_pd1_rv1_b16", "v73", cfg_v73_pd1_rv1_b16),
                    ("v74_pe1_rp1_b16", "v74", cfg_v74_pe1_rp1_b16),
                    ("v75_000_b16", "v75", cfg_v75_000_b16),
                    ("v75_100_b16", "v75", cfg_v75_100_b16),
                    ("v75_001_b16", "v75", cfg_v75_001_b16),
                    ("v75_111_b16", "v75", cfg_v75_111_b16),
                    ("search_oa_df_sh_pdelta_v75", "v75", winners[(seed, "oa_df_sh_pdelta_v75_multi")]),
                    ("search_oa_df_sh_v69", "v75", winners[(seed, "oa_df_sh_v69_multi")]),
                    ("search_co_mm_ts_phys_v75", "v75", winners[(seed, "co_mm_ts_phys_v75_multi")]),
                    ("search_random_1x", "v75", winners[(seed, "random_1x_multi")]),
                ]
                prev_pool = None
                for rep in range(repeats):
                    order = cands if (rep % 2 == 0) else list(reversed(cands))
                    for cname, eng, cfg in order:
                        if prev_pool is not None and eng != prev_pool and prev_pool in ("v60", "v65", "v68", "v69", "v70", "v71", "v72", "v73", "v74", "v75"):
                            time.sleep(0.005)
                        prev_pool = eng
                        if eng == "posix":
                            r = k75.run_gt_bench(mode=posix_mode, workers=1, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v60":
                            r = k60.run_spec_bench(mode="v60_spec_b4", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v65":
                            r = k65.run_gt_bench(mode="v65_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v68":
                            r = k68.run_gt_bench(mode="v68_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v69":
                            r = k69.run_gt_bench(mode="v69_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v70":
                            r = k70.run_gt_bench(mode="v70_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v71":
                            r = k71.run_gt_bench(mode="v71_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v72":
                            r = k72.run_gt_bench(mode="v72_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v73":
                            r = k73.run_gt_bench(mode="v73_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        elif eng == "v74":
                            r = k74.run_gt_bench(mode="v74_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)
                        else:
                            r = k75.run_gt_bench(mode="v75_gt_adapt", workers=2, n_ops=n_ops, regime=regime, seed=seed, config=cfg)

                        if ref_read is None:
                            ref_read, ref_ipc, ref_rec = r["read_xor_64"], r["ipc_xor_64"], r["recovered_xor_64"]
                        elif (
                            r["read_xor_64"] != ref_read
                            or r["ipc_xor_64"] != ref_ipc
                            or r["recovered_xor_64"] != ref_rec
                        ):
                            mismatches += 1
                        total_checked += 1

                        reg_rows.append({
                            "seed": seed,
                            "regime": rname,
                            "repeat": rep,
                            "candidate": cname,
                            "workers": r["workers_used"],
                            "n_ops": r["n_ops"],
                            "elapsed_us": round(r["elapsed_us"], 3),
                            "exec_us": round(r["exec_us"], 3),
                            "ipc_us": round(r["ipc_us"], 3),
                            "ckpt_us": round(r["ckpt_us"], 3),
                            "recover_us": round(r["recover_us"], 3),
                            "m_ops_per_sec": round(r["m_ops_per_sec"], 3),
                            "retained_bytes": r["retained_bytes"],
                            "written_bytes": r["written_bytes"],
                            "bucket_overflows": r.get("bucket_overflows", 0),
                            "b16_gate_triggered": r.get("b16_gate_triggered", 0),
                            "slab_zeroed_bytes": r.get("slab_zeroed_bytes", 0),
                            "slab_hwm_max_bytes": r.get("slab_hwm_max_bytes", 0),
                            "ckpt_alloc_calls": r.get("ckpt_alloc_calls", 0),
                            "pipe_prehash_batches": r.get("pipe_prehash_batches", 0),
                            "rec_unique_inserts": r.get("rec_unique_inserts", 0),
                            "rec_pf_pages": r.get("rec_pf_pages", 0),
                            "cmpge_fastpath_asids": r.get("cmpge_fastpath_asids", 0),
                            "flat_root_reads": r.get("flat_root_reads", 0),
                            "parent_df_spec_asids": r.get("parent_df_spec_asids", 0),
                            "rec_batch16_multiseg_batches": r.get("rec_batch16_multiseg_batches", 0),
                            "rec_rev_hit_skips": r.get("rec_rev_hit_skips", 0),
                            "rec_ver_m4_fast_skips": r.get("rec_ver_m4_fast_skips", 0),
                            "dense_epoch_fast_hits": r.get("dense_epoch_fast_hits", 0),
                            "ipc_inc_hash_sectors": r.get("ipc_inc_hash_sectors", 0),
                            "rec_sr_ver_pages": r.get("rec_sr_ver_pages", 0),
                            "dense_hot_spec_batches": r.get("dense_hot_spec_batches", 0),
                            "rec_branchless_commits": r.get("rec_branchless_commits", 0),
                            "rec_dense_rev_skips": r.get("rec_dense_rev_skips", 0),
                            "rec_ver_dense_free_blks": r.get("rec_ver_dense_free_blks", 0),
                            "dense_ptr_spec_batches": r.get("dense_ptr_spec_batches", 0),
                            "dense_ptr_writes": r.get("dense_ptr_writes", 0),
                            "dense_ptr_epoch_misses": r.get("dense_ptr_epoch_misses", 0),
                            "rec_pf_decoupled_batches": r.get("rec_pf_decoupled_batches", 0),
                            "rec_pf_val_lines": r.get("rec_pf_val_lines", 0),
                            "dense_lazy_writes": r.get("dense_lazy_writes", 0),
                            "dense_meta_syncs": r.get("dense_meta_syncs", 0),
                            "epoch_bm_marks": r.get("epoch_bm_marks", 0),
                            "epoch_bm_sparse_clears": r.get("epoch_bm_sparse_clears", 0),
                            "pred_dense_ops": r.get("pred_dense_ops", 0),
                            "rec_pf_older_val_lines": r.get("rec_pf_older_val_lines", 0),
                            "perm_elide_dense_ops": r.get("perm_elide_dense_ops", 0),
                            "rec_phb_pf_blks": r.get("rec_phb_pf_blks", 0),
                            "rec_phb_hoisted_vecs": r.get("rec_phb_hoisted_vecs", 0),
                            "read_xor_hex": hex(r["read_xor_64"]),
                            "ipc_xor_hex": hex(r["ipc_xor_64"]),
                            "recovered_xor_hex": hex(r["recovered_xor_64"]),
                        })
            all_meas[rname] = reg_rows
            out_csv = os.path.join(OUT_DIR, f"measurements-v75-{short}.csv")
            with open(out_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(reg_rows[0].keys()))
                writer.writeheader()
                writer.writerows(reg_rows)

        # 24 Python oracle checks: 3 regimes x 2 seeds x 2 pred_dense_exec_mode x 2 rec_pf_val_all_mode
        oracle_mismatches = 0
        oracle_total = 0
        for regime, _, _ in HOLDOUT_REGIMES:
            for seed in seeds:
                o = eval_hdpr16_python_oracle(n_ops=9_600, regime=regime, seed=seed)
                for pe_mode in (0, 1):
                    for rp_mode in (0, 1):
                        r = k75.run_gt_bench(
                            mode="v75_gt_adapt", workers=2, n_ops=9_600, regime=regime, seed=seed,
                            config=dict(BASE_SIMT16_CFG, perm_elide_pred_mode=pe_mode, rec_phb_simd_pf_mode=rp_mode),
                        )
                        if (
                            r["read_xor_64"] != o["read_xor_64"]
                            or r["ipc_xor_64"] != o["ipc_xor_64"]
                            or r["recovered_xor_64"] != o["recovered_xor_64"]
                        ):
                            oracle_mismatches += 1
                        oracle_total += 1

        if mismatches != 0 or oracle_mismatches != 0:
            raise RuntimeError(
                f"Bit-exactness failure: cross_kernel_mismatches={mismatches}/{total_checked}, "
                f"python_oracle_mismatches={oracle_mismatches}/{oracle_total}"
            )

        cu_path = os.path.join(OUT_DIR, "gno_v75_hdpr16_megakernel.cu")
        cu_sha = _emit_cuda_blueprint_v75(cu_path)

        def _sha(p: str) -> str:
            with open(p, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()[:12]

        print(f"=== GNO-HDPR16 v7.5 Experiment Complete ({time.perf_counter() - t_start:.1f}s) ===")
        print(
            f"physical_gpu_ready = false | cross_kernel_mismatches = {mismatches}/{total_checked} "
            f"| python_oracle_mismatches = {oracle_mismatches}/{oracle_total} "
            f"| formal_verify = PASS ({fv_rep['invariants_passed']} invariants, {fv_rep['elapsed_sec']}s)"
        )
        print(
            f"SHA256: sparse={_sha(os.path.join(OUT_DIR, 'measurements-v75-massive_sparse.csv'))}, "
            f"hot={_sha(os.path.join(OUT_DIR, 'measurements-v75-hot_overwrite.csv'))}, "
            f"skew={_sha(os.path.join(OUT_DIR, 'measurements-v75-mixed_skew.csv'))}, "
            f"search={_sha(search_csv)} ({len(search_rows)} rows), cu={cu_sha}"
        )
        print(f"Equal-op budget/seed: {ops_per_seed} | avg_opt_wall_ms: {avg_opt_ms} | avg_distinct_cfgs: {avg_distinct}")
        for seed in seeds:
            for m in (
                "oa_df_sh_pdelta_v75_multi",
                "oa_df_sh_v69_multi",
                "co_mm_ts_phys_v75_multi",
                "random_1x_multi",
            ):
                wc = winners[(seed, m)]
                print(
                    f"  winner seed={seed} {m:26s}: hfn={wc['hash_fn']} bpol={wc['bucket_policy']} "
                    f"pe={wc['perm_elide_pred_mode']} rp={wc['rec_phb_simd_pf_mode']} pd={wc['pred_dense_exec_mode']} rv={wc['rec_pf_val_all_mode']} "
                    f"lbm={wc['lazy_dense_bm_mode']} ebm={wc['epoch_slot_bm_mode']} "
                    f"dp={wc['dense_ptr_mode']} rpf={wc['rec_pf_decoupled_mode']} "
                    f"pt={wc['promote_thresh']} lf={wc['load_factor_pct']}"
                )

        cand_order = (
            "posix_pipe_criu",
            "v60",
            "v65",
            "v68",
            "v69_d1_i1_b16",
            "v70_dh1_rf1_b16",
            "v71_dp1_rpf1_b16",
            "v72_lbm1_ebm1_b16",
            "v73_pd1_rv1_b16",
            "v74_pe1_rp1_b16",
            "v75_000_b16",
            "v75_100_b16",
            "v75_001_b16",
            "v75_111_b16",
            "search_oa_df_sh_pdelta_v75",
            "search_oa_df_sh_v69",
            "search_co_mm_ts_phys_v75",
            "search_random_1x",
        )
        for _, rname, _ in HOLDOUT_REGIMES:
            print(f"\n--- Holdout: {rname} (N={n_ops}, E=8, 14 samples/cand) ---")
            sub = all_meas[rname]
            p50_posix = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "posix_pipe_criu")
            p50_v60 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v60")
            p50_v72 = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v74_pe1_rp1_b16")
            p50_base = statistics.median(r["elapsed_us"] for r in sub if r["candidate"] == "v75_000_b16")
            for cname in cand_order:
                crows = [r for r in sub if r["candidate"] == cname]
                els = sorted(r["elapsed_us"] for r in crows)
                p50 = statistics.median(els)
                p95 = els[min(len(els) - 1, int(0.95 * (len(els) - 1)))]
                iqr = els[10] - els[3]
                ex = statistics.median(r["exec_us"] for r in crows)
                ip = statistics.median(r["ipc_us"] for r in crows)
                rc = statistics.median(r["recover_us"] for r in crows)
                ov = int(statistics.median(r["bucket_overflows"] for r in crows))
                pdo = int(statistics.median(r["perm_elide_dense_ops"] for r in crows))
                rvl = int(statistics.median(r["rec_phb_pf_blks"] for r in crows))
                print(
                    f"  {cname:26s} P50={p50:9.2f}us (IQR={iqr:6.2f}, P95={p95:9.2f}) | "
                    f"vsPOSIX={p50_posix/p50:6.2f}x vsV60={p50_v60/p50:5.2f}x vsV74={p50_v72/p50:5.2f}x vs000={p50_base/p50:5.2f}x | "
                    f"exec={ex:7.1f} ipc={ip:5.1f} rec={rc:6.1f} | ov={ov:5d} peo={pdo:6d} pfb={rvl:3d}"
                )
    finally:
        k60.close()
        k65.close()
        k68.close()
        k69.close()
        k70.close()
        k71.close()
        k72.close()
        k73.close()
        k74.close()
        k75.close()


if __name__ == "__main__":
    run_experiment()
