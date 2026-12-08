"""GPU-Native OS v7.3 (GNO-COMMUTE16) Paired Interleaved Experiment Harness."""
import csv
import math
import os
import random
import statistics
from typing import Dict, List, Tuple

from experiments.v73.runtime import GnoV73NativeKernel, eval_commute16_python_oracle

REGIMES: List[Tuple[int, str]] = [
    (0, "mixed_skew_ipc_8ckpt"),
    (1, "massive_sparse_ipc_8ckpt"),
    (2, "hot_overwrite_ipc_8ckpt"),
]

CANDIDATES: List[Tuple[str, Dict[str, int]]] = [
    ("v72_equiv",      {"mask_rw_mode": 0, "rec_commute_mode": 0, "dense_hot_loop_mode": 0}),
    ("v73_h1_mask",    {"mask_rw_mode": 1, "rec_commute_mode": 0, "dense_hot_loop_mode": 0}),
    ("v73_h2_rec_cm",  {"mask_rw_mode": 0, "rec_commute_mode": 1, "dense_hot_loop_mode": 0}),
    ("v73_h3_mini16",  {"mask_rw_mode": 0, "rec_commute_mode": 0, "dense_hot_loop_mode": 1}),
    ("v73_h13_adopt",  {"mask_rw_mode": 1, "rec_commute_mode": 0, "dense_hot_loop_mode": 1}),
    ("v73_h123_all",   {"mask_rw_mode": 1, "rec_commute_mode": 1, "dense_hot_loop_mode": 1}),
]


def _wilcoxon_p(deltas: List[float]) -> float:
    nz = [d for d in deltas if d != 0.0]
    n = len(nz)
    if n < 5:
        return 1.0
    ranks = sorted(range(n), key=lambda i: abs(nz[i]))
    w_pos = sum(r + 1 for r, idx in enumerate(ranks) if nz[idx] > 0)
    w_neg = sum(r + 1 for r, idx in enumerate(ranks) if nz[idx] < 0)
    w = min(w_pos, w_neg)
    mean = n * (n + 1) / 4.0
    std = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (abs(w - mean) - 0.5) / std if std > 0 else 0.0
    return math.erfc(z / math.sqrt(2.0))


def _boot_ci(deltas: List[float], n_boot: int = 2000, seed: int = 99) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(deltas)
    meds = sorted(statistics.median(deltas[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return meds[int(0.025 * n_boot)], meds[int(0.975 * n_boot)]


def run_oracle_checks(k: GnoV73NativeKernel) -> int:
    passed = 0
    for r_id, _ in REGIMES:
        for seed in (4801, 4802):
            oracle = eval_commute16_python_oracle(n_ops=9216, regime=r_id, seed=seed)
            for cname, cfg in CANDIDATES:
                res = k.run_commute16_bench(mode=1, workers=1, n_ops=9216, regime=r_id, seed=seed, config=cfg)
                for fld in (
                    "read_xor_64", "ipc_xor_64", "recovered_xor_64",
                    "fault_cnt", "cap_fault_cnt", "committed_writes",
                    "aborted_writes", "ipc_msgs_committed", "ipc_msgs_aborted",
                ):
                    if res[fld] != oracle[fld]:
                        raise AssertionError(f"Oracle mismatch {cname} r={r_id} s={seed} {fld}: {res[fld]} != {oracle[fld]}")
                passed += 1
    return passed


def run_suite(k: GnoV73NativeKernel, workers: int, out_csv: str, n_ops: int = 184320, n_samples: int = 16) -> None:
    for _ in range(3):
        k.run_commute16_bench(mode=1, workers=workers, n_ops=n_ops, regime=0, seed=4801)

    rows = []
    posix_med: Dict[int, float] = {}
    for r_id, r_name in REGIMES:
        p_tots = []
        for si in range(3):
            seed = 4801 + si
            res = k.run_commute16_bench(mode=0, workers=workers, n_ops=n_ops, regime=r_id, seed=seed)
            p_tots.append(res["elapsed_us"])
            rows.append([
                r_id, r_name, "posix_pipe_criu", si, seed,
                res["elapsed_us"], res["exec_us"], res["ipc_us"], res["ckpt_us"], res["recover_us"],
                0, 0, 0, 0,
            ])
        posix_med[r_id] = statistics.median(p_tots)

    rng = random.Random(4800 + workers)
    for r_id, r_name in REGIMES:
        data: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in CANDIDATES}
        for si in range(n_samples):
            seed = 4801 + si
            order = list(CANDIDATES)
            rng.shuffle(order)
            for cname, cfg in order:
                res = k.run_commute16_bench(mode=1, workers=workers, n_ops=n_ops, regime=r_id, seed=seed, config=cfg)
                data[cname].append(res)
                rows.append([
                    r_id, r_name, cname, si, seed,
                    res["elapsed_us"], res["exec_us"], res["ipc_us"], res["ckpt_us"], res["recover_us"],
                    res["mask_rw_tails"], res["rec_commute_a_flushes"],
                    res["rec_commute_p_flushes"], res["dense_hot_fast_ops"],
                ])

        print(f"\n=== w={workers} {r_name} (POSIX med={posix_med[r_id]:.1f} us) ===")
        for cname, _ in CANDIDATES:
            tots = [x["elapsed_us"] for x in data[cname]]
            exes = [x["exec_us"] for x in data[cname]]
            ipcs = [x["ipc_us"] for x in data[cname]]
            recs = [x["recover_us"] for x in data[cname]]
            med = statistics.median(tots)
            vs_posix = posix_med[r_id] / med if med > 0 else 0.0
            if cname == "v72_equiv":
                print(
                    f"  {cname:14s}: tot={med:7.1f} us | exec={statistics.median(exes):7.1f} "
                    f"ipc={statistics.median(ipcs):5.1f} rec={statistics.median(recs):6.1f} | {vs_posix:5.2f}x POSIX (baseline)"
                )
            else:
                deltas = [
                    (data[cname][i]["elapsed_us"] - data["v72_equiv"][i]["elapsed_us"])
                    / data["v72_equiv"][i]["elapsed_us"] * 100.0
                    for i in range(n_samples)
                ]
                lo, hi = _boot_ci(deltas)
                wins = sum(1 for d in deltas if d < 0.0)
                p = _wilcoxon_p(deltas)
                print(
                    f"  {cname:14s}: tot={med:7.1f} us ({statistics.median(deltas):+6.2f}% [{lo:+6.2f}%, {hi:+6.2f}%], "
                    f"{wins:2d}/{n_samples}, p={p:.5f}) | exec={statistics.median(exes):7.1f} "
                    f"ipc={statistics.median(ipcs):5.1f} rec={statistics.median(recs):6.1f} | {vs_posix:5.2f}x POSIX"
                )

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "regime", "regime_name", "candidate", "sample", "seed",
            "elapsed_us", "exec_us", "ipc_us", "ckpt_us", "recover_us",
            "mask_rw_tails", "rec_commute_a_flushes", "rec_commute_p_flushes", "dense_hot_fast_ops",
        ])
        w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out_csv}")


def main() -> None:
    k = GnoV73NativeKernel()
    try:
        n_ok = run_oracle_checks(k)
        print(f"Oracle checks: {n_ok}/{n_ok} PASS (0 mismatches)")
        base_dir = os.path.dirname(os.path.abspath(__file__))
        run_suite(k, workers=1, out_csv=os.path.join(base_dir, "measurements-v73-w1.csv"))
        run_suite(k, workers=2, out_csv=os.path.join(base_dir, "measurements-v73.csv"))
    finally:
        k.close()


if __name__ == "__main__":
    main()
