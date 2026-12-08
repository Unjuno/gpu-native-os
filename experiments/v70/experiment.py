"""GPU-Native OS v7.0 (`GNO-STREAM16`) Paired Interleaved Ablation Experiment."""
import argparse
import csv
import math
import os
import random
import statistics
from typing import Dict, List, Tuple

from experiments.v70.runtime import GnoV70NativeKernel, eval_stream16_python_oracle

REGIMES = [
    (0, "mixed_skew_ipc_8ckpt"),
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
]

CANDIDATES: List[Tuple[str, Dict[str, int]]] = [
    ("v69_equiv",     {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0}),
    ("v70_h1_full",   {"stream_rw_mode": 1, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0}),
    ("v70_h1_p1only", {"stream_rw_mode": 2, "dense_lazy_meta_mode": 0, "rec_stream_mode": 0}),
    ("v70_h2_lazy",   {"stream_rw_mode": 0, "dense_lazy_meta_mode": 1, "rec_stream_mode": 0}),
    ("v70_h2_vecrh",  {"stream_rw_mode": 0, "dense_lazy_meta_mode": 2, "rec_stream_mode": 0}),
    ("v70_h3_full",   {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 1}),
    ("v70_h3_replay", {"stream_rw_mode": 0, "dense_lazy_meta_mode": 0, "rec_stream_mode": 2}),
    ("v70_all",       {"stream_rw_mode": 1, "dense_lazy_meta_mode": 1, "rec_stream_mode": 1}),
]


def exact_wilcoxon_p(diffs: List[float]) -> float:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    ranked = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
    w_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ranked[j + 1][0] - ranked[i][0]) < 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            if ranked[k][1] > 0:
                w_pos += avg_r
        i = j + 1
    total_r = n * (n + 1) / 2.0
    w_obs = min(w_pos, total_r - w_pos)
    if n <= 20:
        max_s = int(round(total_r))
        dp = [0] * (max_s + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_s, r - 1, -1):
                dp[s] += dp[s - r]
        tail = sum(dp[s] for s in range(0, int(math.floor(w_obs + 1e-9)) + 1))
        return min(1.0, 2.0 * tail / (1 << n))
    mu = total_r / 2.0
    sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_obs - mu) / sd
    return min(1.0, math.erfc(abs(z) / math.sqrt(2.0)))


def paired_bootstrap_pct_ci(cand: List[float], base: List[float], n_boot: int = 4000, seed: int = 7001) -> Tuple[float, float, float]:
    n = len(cand)
    ratios = [(c - b) / b * 100.0 for c, b in zip(cand, base)]
    med = statistics.median(ratios)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = [ratios[rng.randrange(n)] for _ in range(n)]
        boots.append(statistics.median(s))
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return med, lo, hi


def run_oracle_gate(k: GnoV70NativeKernel) -> None:
    checks = 0
    for reg, _ in REGIMES:
        orc = eval_stream16_python_oracle(n_ops=4096, regime=reg, seed=4501)
        for bw in (8, 16):
            for cname, cfg in CANDIDATES:
                c = dict(cfg)
                c["bucket_way"] = bw
                r = k.run_stream16_bench("v70_stream16_avx512", 2, 4096, reg, 4501, c)
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "cap_fault_cnt"):
                    if r[fld] != orc[fld]:
                        raise AssertionError(f"Oracle mismatch reg={reg} bw={bw} {cname} {fld}: {r[fld]} != {orc[fld]}")
                checks += 1
    print(f"[ORACLE GATE] {checks}/{checks} PASS (0 mismatches)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--n-ops", type=int, default=184320)
    ap.add_argument("--blocks", type=int, default=16)
    ap.add_argument("--out-csv", type=str, default="experiments/v70/measurements-v70-w1.csv")
    args = ap.parse_args()

    k = GnoV70NativeKernel()
    try:
        run_oracle_gate(k)
        # Warmup persistent pool & slabs
        for reg, _ in REGIMES:
            k.run_stream16_bench("v70_stream16_avx512", args.workers, args.n_ops, reg, 4500, CANDIDATES[0][1])

        rows = []
        rng = random.Random(7000 + args.workers)
        for reg, rname in REGIMES:
            posix_times = []
            for s_i in range(3):
                rp = k.run_stream16_bench("posix_pipe_criu", args.workers, args.n_ops, reg, 4501 + s_i, {})
                posix_times.append(rp["elapsed_us"])
                rows.append({
                    "regime": reg, "regime_name": rname, "candidate": "posix_pipe_criu",
                    "sample": s_i, "seed": 4501 + s_i,
                    "elapsed_us": rp["elapsed_us"], "exec_us": rp["exec_us"],
                    "ipc_us": rp["ipc_us"], "ckpt_us": rp["ckpt_us"], "recover_us": rp["recover_us"],
                    "p0_rw_split_asids": 0, "stream_read_miss_keys": 0,
                    "dense_meta_syncs": 0, "rec_replay_hash_batches": 0, "rec_ver_probe_flushes": 0,
                })
            posix_med = statistics.median(posix_times)

            per_cand: Dict[str, List[Dict[str, float]]] = {c[0]: [] for c in CANDIDATES}
            for blk in range(args.blocks):
                seed = 4501 + blk
                order = list(CANDIDATES)
                rng.shuffle(order)
                for cname, cfg in order:
                    r = k.run_stream16_bench("v70_stream16_avx512", args.workers, args.n_ops, reg, seed, cfg)
                    per_cand[cname].append(r)
                    rows.append({
                        "regime": reg, "regime_name": rname, "candidate": cname,
                        "sample": blk, "seed": seed,
                        "elapsed_us": r["elapsed_us"], "exec_us": r["exec_us"],
                        "ipc_us": r["ipc_us"], "ckpt_us": r["ckpt_us"], "recover_us": r["recover_us"],
                        "p0_rw_split_asids": r["p0_rw_split_asids"],
                        "stream_read_miss_keys": r["stream_read_miss_keys"],
                        "dense_meta_syncs": r["dense_meta_syncs"],
                        "rec_replay_hash_batches": r["rec_replay_hash_batches"],
                        "rec_ver_probe_flushes": r["rec_ver_probe_flushes"],
                    })

            base_tot = [x["elapsed_us"] for x in per_cand["v69_equiv"]]
            base_ex  = [x["exec_us"] for x in per_cand["v69_equiv"]]
            base_rec = [x["recover_us"] for x in per_cand["v69_equiv"]]
            print(f"\n=== Regime {reg}: {rname} (workers={args.workers}, POSIX med={posix_med:.1f} us) ===")
            for cname, _ in CANDIDATES:
                ct = [x["elapsed_us"] for x in per_cand[cname]]
                ce = [x["exec_us"] for x in per_cand[cname]]
                cr = [x["recover_us"] for x in per_cand[cname]]
                med_t = statistics.median(ct)
                med_e = statistics.median(ce)
                med_r = statistics.median(cr)
                if cname == "v69_equiv":
                    print(f"  {cname:15s}: tot={med_t:7.1f} (base)  exec={med_e:7.1f}  rec={med_r:6.1f}  vsPOSIX={posix_med/med_t:5.2f}x")
                else:
                    pct, lo, hi = paired_bootstrap_pct_ci(ct, base_tot)
                    wins = sum(1 for c, b in zip(ct, base_tot) if c < b)
                    pv = exact_wilcoxon_p([c - b for c, b in zip(ct, base_tot)])
                    epct, _, _ = paired_bootstrap_pct_ci(ce, base_ex)
                    rpct, _, _ = paired_bootstrap_pct_ci(cr, base_rec)
                    rpv = exact_wilcoxon_p([c - b for c, b in zip(cr, base_rec)])
                    print(f"  {cname:15s}: tot={med_t:7.1f} ({pct:+5.2f}% [{lo:+5.2f}%, {hi:+5.2f}%]) w={wins:2d}/{args.blocks} p={pv:.5f} | "
                          f"exec={med_e:7.1f} ({epct:+5.2f}%) rec={med_r:6.1f} ({rpct:+5.2f}% p={rpv:.4f}) vsPOSIX={posix_med/med_t:5.2f}x")

        os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows)
        print(f"\nSaved {len(rows)} rows to {args.out_csv}")
    finally:
        k.close()


if __name__ == "__main__":
    main()
