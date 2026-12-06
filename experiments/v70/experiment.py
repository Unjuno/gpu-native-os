"""GPU-Native OS v7.0 (`GNO-FORMAL-VERIFY`) Formal Verification Runner & Artifact Emitter."""
import csv
import hashlib
import os
from typing import Any, Dict, List

from experiments.v70.formal_verifier import (
    emit_smtlib2_obligations,
    verify_spsc_ring_and_cap_noninterference_bmc,
    verify_superinstruction_fusion_rules,
    verify_wavefront_serializability_exhaustive_bmc,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def run_experiment() -> Dict[str, Any]:
    r_fusion_ok = verify_superinstruction_fusion_rules(mutate_drop_guard=False)
    r_fusion_mut = verify_superinstruction_fusion_rules(mutate_drop_guard=True)
    r_wave_ok = verify_wavefront_serializability_exhaustive_bmc(mutate_buggy_touched=False)
    r_wave_mut = verify_wavefront_serializability_exhaustive_bmc(mutate_buggy_touched=True)
    r_spsc_ok = verify_spsc_ring_and_cap_noninterference_bmc(ring_size=4, max_steps=10)

    smt_path = os.path.join(OUT_DIR, "gno_v70_obligations.smt2")
    with open(smt_path, "w", encoding="utf-8") as f:
        f.write(emit_smtlib2_obligations())

    rows: List[Dict[str, Any]] = [
        {
            "theorem": r_fusion_ok["theorem"], "kind": "soundness_proof",
            "states_or_cases": r_fusion_ok["cases_proved"],
            "counterexamples": len(r_fusion_ok["counterexamples"]),
            "status": r_fusion_ok["status"], "elapsed_ms": r_fusion_ok["elapsed_ms"],
        },
        {
            "theorem": r_fusion_mut["theorem"] + "_MUTANT", "kind": "non_vacuity_mutation",
            "states_or_cases": r_fusion_mut["cases_proved"],
            "counterexamples": len(r_fusion_mut["counterexamples"]),
            "status": "CAUGHT_BUG" if r_fusion_mut["counterexamples"] else "MISSED_BUG",
            "elapsed_ms": r_fusion_mut["elapsed_ms"],
        },
        {
            "theorem": r_wave_ok["theorem"], "kind": "exhaustive_bmc",
            "states_or_cases": r_wave_ok["graphs_exhaustively_checked"],
            "counterexamples": len(r_wave_ok["counterexamples"]),
            "status": r_wave_ok["status"], "elapsed_ms": r_wave_ok["elapsed_ms"],
        },
        {
            "theorem": r_wave_mut["theorem"] + "_MUTANT", "kind": "non_vacuity_mutation",
            "states_or_cases": r_wave_mut["graphs_exhaustively_checked"],
            "counterexamples": len(r_wave_mut["counterexamples"]),
            "status": "CAUGHT_BUG" if r_wave_mut["counterexamples"] else "MISSED_BUG",
            "elapsed_ms": r_wave_mut["elapsed_ms"],
        },
        {
            "theorem": r_spsc_ok["theorem"], "kind": "exhaustive_state_bfs",
            "states_or_cases": r_spsc_ok["reachable_states_checked"],
            "counterexamples": len(r_spsc_ok["violations"]),
            "status": r_spsc_ok["status"], "elapsed_ms": r_spsc_ok["elapsed_ms"],
        },
    ]

    csv_path = os.path.join(OUT_DIR, "verification-v70.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def _sha12(p: str) -> str:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]

    print(
        f"GNO-FORMAL-VERIFY v7.0 Summary | physical_gpu_ready=false | "
        f"verification-v70.csv={_sha12(csv_path)} | gno_v70_obligations.smt2={_sha12(smt_path)}"
    )
    for row in rows:
        print(
            f"  {row['theorem']:58s} [{row['kind']:20s}] "
            f"cases={row['states_or_cases']:6d} cex={row['counterexamples']:3d} "
            f"status={row['status']:10s} ({row['elapsed_ms']:.2f}ms)"
        )
    if r_wave_mut["counterexamples"]:
        print(f"  Sample caught mutant counterexample (Wavefront BMC): {r_wave_mut['counterexamples'][0]}")
    return {"rows": rows}


if __name__ == "__main__":
    run_experiment()
