"""GPU-Native OS v6.4 (`GNO-PERSIST-MAT`) Experiment Suite."""
import csv
import hashlib
import math
import os
import random
import statistics
import time
from typing import Any, Dict, List, Tuple

from experiments.v64_persist_mat.runtime import (
    DEFAULT_V64_CFG,
    EXEC_AUTO,
    EXEC_DENSE,
    EXEC_SCALAR,
    EXEC_SPARSE,
    FAULT_DROP_ABORT,
    FAULT_NONE,
    FAULT_SKIP_NNZ,
    FAULT_TRUNC32,
    OP_ADD32,
    OP_ADD64,
    OP_ADDI64,
    OP_COPY,
    OP_HALT,
    OP_LD64,
    OP_MACI64,
    OP_MOVI,
    OP_MULI64,
    OP_SHR64,
    OP_ST64,
    OP_SUB64,
    OP_TX_ABORT,
    OP_TX_BEGIN,
    OP_TX_COMMIT,
    OP_XOR64,
    GnoV64NativeKernel,
    emit_v64_cuda_megakernel,
    eval_persist_mat_python_oracle,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

SEARCH_SPACE: Dict[str, List[int]] = {
    "exec_mode": [EXEC_DENSE, EXEC_SPARSE, EXEC_AUTO],
    "fusion_window": [4, 8, 16, 32],
    "sparsity_pct": [20, 35, 50, 100],
    "batch_size": [16, 32, 64],
    "simd_width": [4, 8],
    "workers": [1, 2],
    "use_persist_pool": [0, 1],
}
PARAM_NAMES = list(SEARCH_SPACE.keys())


def gen_prog(seed: int, style: str, length: int = 128) -> List[Tuple[int, int, int, int, int]]:
    rng = random.Random(seed)
    prog: List[Tuple[int, int, int, int, int]] = []
    affine = [OP_ADD64, OP_SUB64, OP_ADDI64, OP_MULI64, OP_MACI64, OP_COPY, OP_MOVI]
    nonlin = [OP_ADD32, OP_XOR64, OP_SHR64]
    for i in range(length):
        if style == "deep_fused":
            if i > 0 and i % 32 == 0:
                prog.append((rng.choice(nonlin), rng.randrange(16), rng.randrange(16), rng.randrange(16), rng.randint(1, 31)))
            else:
                prog.append((rng.choice(affine), rng.randrange(8), rng.randrange(8), rng.randrange(8), rng.choice([-7, 1, 3, 17, 65537])))
        elif style == "mixed_tx":
            m = i % 12
            if m == 0: prog.append((OP_TX_BEGIN, 0, 0, 0, 0))
            elif m == 1: prog.append((OP_LD64, rng.randrange(8), rng.randrange(8), 0, rng.randint(0, 63)))
            elif m == 9: prog.append((OP_ST64, 0, rng.randrange(8), rng.randrange(8), rng.randint(0, 63)))
            elif m == 10: prog.append((OP_TX_ABORT if (i % 24 == 10) else OP_TX_COMMIT, 0, 0, 0, 0))
            elif m == 11: prog.append((rng.choice(nonlin), rng.randrange(8), rng.randrange(8), rng.randrange(8), rng.randint(1, 15)))
            else: prog.append((rng.choice(affine), rng.randrange(8), rng.randrange(8), rng.randrange(8), rng.randint(-15, 31)))
        else:
            if i % 16 == 14:
                prog.append((OP_TX_BEGIN, 0, 0, 0, 0))
                prog.append((OP_ST64, 0, rng.randrange(4), rng.randrange(8), rng.randint(0, 31)))
                prog.append((OP_TX_ABORT if (i % 32 == 14) else OP_TX_COMMIT, 0, 0, 0, 0))
            elif i % 16 == 15:
                prog.append((rng.choice(nonlin), rng.randrange(16), rng.randrange(16), rng.randrange(16), rng.randint(1, 31)))
            else:
                prog.append((rng.choice(affine), rng.randrange(6), rng.randrange(6), rng.randrange(6), rng.choice([-3, 1, 5, 13, 65537])))
    prog.append((OP_HALT, 0, 0, 0, 0))
    return prog


def run_mutation_suite(k: GnoV64NativeKernel) -> Dict[str, Any]:
    prog = [
        (OP_MOVI, 1, 0, 0, 0x7FFFFFF0),
        (OP_MOVI, 2, 0, 0, 0x7FFFFFF0),
        (OP_ADD64, 3, 1, 2, 0),
        (OP_ADD64, 3, 3, 1, 0),
        (OP_MACI64, 4, 3, 0, 17),
        (OP_TX_BEGIN, 0, 0, 0, 0),
        (OP_ST64, 0, 1, 4, 5),
        (OP_TX_ABORT, 0, 0, 0, 0),
        (OP_HALT, 0, 0, 0, 0),
    ]
    ref = eval_persist_mat_python_oracle(prog, num_procs=16, seed=2901)
    clean_cfg = dict(DEFAULT_V64_CFG, exec_mode=EXEC_SPARSE, fault_inject=FAULT_NONE)
    clean_got = k.run_batch(prog, num_procs=16, seed=2901, config=clean_cfg)
    clean_ok = (clean_got["reg_xor_64"] == ref["reg_xor_64"] and clean_got["mem_xor_64"] == ref["mem_xor_64"])

    detected = {}
    for fname, fcode in (("SKIP_NNZ", FAULT_SKIP_NNZ), ("TRUNC32", FAULT_TRUNC32), ("DROP_ABORT", FAULT_DROP_ABORT)):
        fcfg = dict(DEFAULT_V64_CFG, exec_mode=EXEC_SPARSE, fault_inject=fcode)
        fgot = k.run_batch(prog, num_procs=16, seed=2901, config=fcfg)
        detected[fname] = (fgot["reg_xor_64"] != ref["reg_xor_64"] or fgot["mem_xor_64"] != ref["mem_xor_64"])
    return {"clean_ok": clean_ok, "detected": detected, "all_detected": all(detected.values())}


def run_experiment() -> Dict[str, Any]:
    k = GnoV64NativeKernel(max_workers=2)
    try:
        cu_sha = emit_v64_cuda_megakernel()
        mut_res = run_mutation_suite(k)
        print(f"GNO-PERSIST-MAT v6.4 verified: clean_ok={mut_res['clean_ok']}, detected={mut_res['detected']}, cu={cu_sha}")
        return {"mut_res": mut_res}
    finally:
        k.close()


if __name__ == "__main__":
    run_experiment()
