"""Formal hazard-free R/W stream separation verifier (Inv-7) & differential fuzzer for GPU-Native OS v7.1 (`GNO-SPLIT`)."""
import json
import os
import random
from typing import Any, Dict, List

DIR = os.path.dirname(os.path.abspath(__file__))


def verify_inv7_rw_split_soundness(batches: int = 2000, seed: int = 7101) -> Dict[str, Any]:
    """Property-based proof of Inv-7: 256-bit bloom + exact w_keys confirm has 0% FN on RAW hazards,
    preserves WAR and WAW exact semantics, and matches sequential execution bit-for-bit under adversarial collisions.
    """
    rng = random.Random(seed)
    checked_ops = 0
    raw_hazards_caught = 0
    counterexamples: List[Dict[str, Any]] = []

    for b in range(batches):
        base_keys = [rng.randint(0, 15) + 256 * rng.randint(0, 3) for _ in range(16)]
        ops = []
        for _ in range(64):
            is_w = rng.random() < 0.5
            rk = rng.choice(base_keys)
            val = rng.getrandbits(64)
            ops.append((is_w, rk, val))

        root = {k: (k * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF for k in set(base_keys)}
        mem_ref = dict(root)
        rx_ref = 0
        for is_w, rk, val in ops:
            if is_w:
                mem_ref[rk] = val
            else:
                rx_ref ^= ((rk * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF) ^ mem_ref[rk]

        w_bloom = [0, 0, 0, 0]
        w_keys: List[int] = []
        cr_rk: List[int] = []
        rem: List[tuple] = []
        for is_w, rk, val in ops:
            checked_ops += 1
            if is_w:
                w_bloom[(rk >> 6) & 3] |= 1 << (rk & 63)
                w_keys.append(rk)
                rem.append((is_w, rk, val))
            else:
                raw_haz = False
                if w_keys and (w_bloom[(rk >> 6) & 3] & (1 << (rk & 63))):
                    if rk in w_keys:
                        raw_haz = True
                        raw_hazards_caught += 1
                if not raw_haz:
                    cr_rk.append(rk)
                else:
                    rem.append((is_w, rk, val))

        mem_opt = dict(root)
        rx_opt = 0
        for rk in cr_rk:
            rx_opt ^= ((rk * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF) ^ root[rk]
        for is_w, rk, val in rem:
            if is_w:
                mem_opt[rk] = val
            else:
                rx_opt ^= ((rk * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF) ^ mem_opt[rk]

        if rx_opt != rx_ref or mem_opt != mem_ref:
            counterexamples.append({"batch": b, "rx_ref": rx_ref, "rx_opt": rx_opt})
            break

    return {
        "invariant": "Inv-7_rw_stream_split_soundness",
        "batches_checked": batches,
        "ops_checked": checked_ops,
        "raw_hazards_caught": raw_hazards_caught,
        "counterexamples": counterexamples,
        "passed": len(counterexamples) == 0,
    }


def run_differential_v71_fuzzer(trials: int = 9, seed: int = 7171) -> Dict[str, Any]:
    from .runtime import GnoV71NativeKernel, eval_split_python_oracle

    rng = random.Random(seed)
    k71 = GnoV71NativeKernel()
    counterexamples: List[Dict[str, Any]] = []
    grid = [(0, 0), (1, 0), (2, 0), (0, 1)]
    checked = 0
    try:
        for t in range(trials):
            regime = t % 3
            n_ops = rng.choice([4_800, 9_600, 18_432])
            workers = rng.choice([1, 2])
            run_seed = rng.randint(1000, 99999)
            oracle = eval_split_python_oracle(n_ops=n_ops, regime=regime, seed=run_seed)
            for pf_mode, split in grid:
                res = k71.run_split_bench(
                    mode="v71_split", workers=workers, n_ops=n_ops, regime=regime, seed=run_seed,
                    config={"ro_sparse_pf": pf_mode, "rw_batch_split": split},
                )
                checked += 1
                mismatches = {}
                for fld in ("read_xor_64", "ipc_xor_64", "recovered_xor_64", "fault_cnt", "committed_writes", "aborted_writes"):
                    if int(res[fld]) != int(oracle[fld]):
                        mismatches[fld] = {"got": int(res[fld]), "expected": int(oracle[fld])}
                if mismatches:
                    counterexamples.append({
                        "trial": t, "regime": regime, "n_ops": n_ops, "workers": workers,
                        "seed": run_seed, "ro_sparse_pf": pf_mode, "rw_batch_split": split,
                        "mismatches": mismatches,
                    })
    finally:
        k71.close()

    if counterexamples:
        with open(os.path.join(DIR, "counterexamples-v71.json"), "w", encoding="utf-8") as f:
            json.dump(counterexamples, f, indent=2)

    return {
        "invariant": "Inv-7_differential_oracle_fuzz",
        "trials": trials,
        "configs_checked": checked,
        "counterexamples": counterexamples,
        "passed": len(counterexamples) == 0,
    }


if __name__ == "__main__":
    inv7 = verify_inv7_rw_split_soundness()
    fuzz = run_differential_v71_fuzzer()
    print(json.dumps({"inv7": inv7, "fuzz": fuzz, "all_passed": inv7["passed"] and fuzz["passed"]}, indent=2))
    assert inv7["passed"] and fuzz["passed"]
