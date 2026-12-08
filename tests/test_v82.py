"""Unit tests for GPU-Native OS v8.2 (`GNO-MAT-COMPOSE-SPLIT`)."""
import unittest

import numpy as np

from experiments.v82.mat_compose_experiment import (
    CsrMatrix,
    MASK64,
    ensure_lib,
    eval_chain_c,
    make_chain,
    pack_chain,
    python_chain_oracle,
    sympy_verify_ring_associativity,
)


class TestGnoV82MatComposeSplit(unittest.TestCase):
    def test_v82_sympy_ring_associativity_proof(self) -> None:
        ok, count = sympy_verify_ring_associativity()
        self.assertTrue(ok)
        self.assertGreaterEqual(count, 6)

    def test_v82_zero_divisor_cancellation_and_tail_simd_equivalence(self) -> None:
        lib = ensure_lib()
        z32 = 1 << 32
        N = 4
        m0 = CsrMatrix(N, [0, 1, 2, 3, 4], [0, 1, 2, 3], [z32, z32, z32, z32])
        m1 = CsrMatrix(N, [0, 1, 2, 3, 4], [0, 1, 2, 3], [z32, z32, z32, z32])
        packed = pack_chain([m0, m1])

        X_pad = np.zeros((N, 16), dtype=np.uint64)
        X_pad[:, :9] = np.arange(1, N * 9 + 1, dtype=np.uint64).reshape(N, 9)
        r_eager = eval_chain_c(lib, N, 2, packed, X_pad, 9, mode=3, repeats=1, trials=1)
        r_step = eval_chain_c(lib, N, 2, packed, X_pad, 9, mode=0, repeats=1, trials=1)
        oracle_h = python_chain_oracle([m0, m1], X_pad[:, :9], 9)

        self.assertEqual(r_eager["composed_nnz"], 0)
        self.assertEqual(r_eager["digest"], oracle_h)
        self.assertEqual(r_step["digest"], oracle_h)

    def test_v82_adversarial_edge_values_and_all_4_modes_bit_exact(self) -> None:
        lib = ensure_lib()
        edge_pool = [0, 1, 1 << 32, (1 << 63) - 1, 1 << 63, MASK64, 0x8000000000000001]
        rng = np.random.default_rng(8299)
        for topo, param in [("banded", 2), ("block_diag", 4), ("erdos_renyi", 3), ("os_reg_pipeline", 1)]:
            N, L = 16, 6
            chain = make_chain(N, L, topo, param, seed=8210 + L)
            packed = pack_chain(chain)
            for K in (1, 7, 9):
                K_pad = ((K + 7) // 8) * 8
                X_pad = np.zeros((N, K_pad), dtype=np.uint64)
                for i in range(N):
                    for k in range(K):
                        X_pad[i, k] = edge_pool[int(rng.integers(0, len(edge_pool)))]
                oracle_h = python_chain_oracle(chain, X_pad[:, :K], K)
                for mode in range(4):
                    r = eval_chain_c(lib, N, L, packed, X_pad, K, mode=mode, repeats=1, trials=1)
                    self.assertEqual(r["digest"], oracle_h, f"mismatch topo={topo} K={K} mode={mode}")


if __name__ == "__main__":
    unittest.main()
