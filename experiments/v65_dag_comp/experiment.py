"""GPU-Native OS v6.5 (`GNO-DAG-COMP`) Experiment Suite."""
import csv
import hashlib
import os
import random
import statistics
from typing import Any, Dict, List

from experiments.v65_dag_comp.runtime import (
    DEFAULT_V65_CFG,
    SCHED_DAG_WAVE,
    SCHED_OPT_SPEC,
    SCHED_SEQ_REF,
    STATE_WORDS,
    GnoV65NativeKernel,
    emit_v65_cuda_megakernel,
    eval_dag_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def gen_dag_workload(seed: int, style: str, num_tasks: int = 1024) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    tasks: List[Dict[str, Any]] = []
    for tid in range(num_tasks):
        deps: List[int] = []
        if style == "wide_parallel_os":
            wave = tid // 128
            if wave > 0:
                prev_start = (wave - 1) * 128
                deps = sorted(set(rng.randint(prev_start, prev_start + 127) for _ in range(2)))
            work = 512
            target_word = tid
        elif style == "deep_chain_contention":
            wave = tid // 16
            if wave > 0:
                prev_start = (wave - 1) * 16
                deps = sorted(set(rng.randint(prev_start, prev_start + 15) for _ in range(3)))
            work = 512
            target_word = (tid * 3) % STATE_WORDS
        else:
            wave = tid // 64
            if wave > 0:
                prev_start = (wave - 1) * 64
                deps = [prev_start + (tid % 64)]
            work = 512
            target_word = tid % 256
            if wave > 0:
                prev_writer = tid - 256
                if prev_writer >= 0 and prev_writer not in deps:
                    deps.append(prev_writer)
                deps = sorted(set(deps))[:4]
        tasks.append({
            "task_id": tid,
            "deps": deps,
            "target_word": target_word,
            "work_iters": work,
            "coeff": rng.getrandbits(64),
        })
    return tasks


def run_experiment() -> Dict[str, Any]:
    k = GnoV65NativeKernel()
    try:
        cu_sha = emit_v65_cuda_megakernel()
        oracle_mismatches = 0
        for style in ("wide_parallel_os", "deep_chain_contention", "sparse_ckpt_burst"):
            small_dag = gen_dag_workload(seed=3100, style=style, num_tasks=256)
            ref = eval_dag_python_oracle(small_dag, seed=2901)
            for sm in (SCHED_SEQ_REF, SCHED_OPT_SPEC, SCHED_DAG_WAVE):
                got = k.run_dag(small_dag, seed=2901, config=dict(DEFAULT_V65_CFG, sched_mode=sm, workers=2, enable_compress=1))
                if got["state_xor_64"] != ref["state_xor_64"] or got["task_out_xor_64"] != ref["task_out_xor_64"] or got["roundtrip_ok"] != 1:
                    oracle_mismatches += 1
        print(f"GNO-DAG-COMP v6.5 verified: oracle_mismatches={oracle_mismatches}, cu={cu_sha}")
        return {"oracle_mismatches": oracle_mismatches}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
