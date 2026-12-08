"""GPU-Native OS v8.2 (`GNO-MAT-COMPOSE-SPLIT`)
Exact mod-2^64 Algebraic Matrix Operator Composition (Gustavson SpGEMM + Zero-Divisor Pruning),
Block-Tiled Splitting (d=2, d=4), SymPy Ring-Associativity Proof, and O(1) Calibrated
Reuse-Crossover Auto-Selector (Train -> Strictly Disjoint Unseen Holdout).
"""
import csv
import ctypes
import hashlib
import math
import os
import random
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(DIR, "gno_v82_compose.c")
SO_PATH = os.path.join(DIR, "libgno_v82.so")
MASK64 = 0xFFFFFFFFFFFFFFFF

MODE_NAMES = ["stepwise_spmv", "block_split_d2", "block_split_d4", "eager_full_compose"]


class CMatComposeResult(ctypes.Structure):
    _fields_ = [
        ("compose_us", ctypes.c_double),
        ("apply_us", ctypes.c_double),
        ("total_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("composed_nnz", ctypes.c_uint64),
        ("spgemm_macs", ctypes.c_uint64),
        ("spmv_macs", ctypes.c_uint64),
        ("passes", ctypes.c_uint32),
    ]


def ensure_lib() -> ctypes.CDLL:
    if (not os.path.exists(SO_PATH)) or (os.path.getmtime(C_SRC) > os.path.getmtime(SO_PATH)):
        cmd = ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_SRC, "-o", SO_PATH]
        subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v82_run_chain.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CMatComposeResult),
    ]
    lib.gno_v82_run_chain.restype = ctypes.c_int
    return lib


@dataclass
class CsrMatrix:
    n: int
    row_ptr: List[int]
    col_idx: List[int]
    val: List[int]

    @property
    def nnz(self) -> int:
        return len(self.val)


def make_chain(n: int, L: int, topo: str, param: float, seed: int) -> List[CsrMatrix]:
    """Generate a chain of L exact uint64 sparse CSR matrices of dimension N x N."""
    rng = random.Random(seed)
    chain: List[CsrMatrix] = []

    for l in range(L):
        row_ptr = [0]
        col_idx: List[int] = []
        val: List[int] = []

        if topo == "banded":
            bw = max(1, int(param))
            for i in range(n):
                j0 = max(0, i - bw)
                j1 = min(n - 1, i + bw)
                for j in range(j0, j1 + 1):
                    v = (rng.getrandbits(64) | 1) & MASK64
                    col_idx.append(j)
                    val.append(v)
                row_ptr.append(len(val))
        elif topo == "block_diag":
            bsz = max(2, int(param))
            for i in range(n):
                b0 = (i // bsz) * bsz
                b1 = min(n, b0 + bsz)
                for j in range(b0, b1):
                    if rng.random() < 0.65 or j == i:
                        v = (rng.getrandbits(64) | 1) & MASK64
                        col_idx.append(j)
                        val.append(v)
                row_ptr.append(len(val))
        elif topo == "erdos_renyi":
            deg = max(1, int(round(param)))
            for i in range(n):
                cols = sorted(rng.sample(range(n), min(n, deg)))
                for j in cols:
                    v = (rng.getrandbits(64) | 1) & MASK64
                    col_idx.append(j)
                    val.append(v)
                row_ptr.append(len(val))
        elif topo == "os_reg_pipeline":
            # Permutation + 1-2 local register taps + constant column (n-1)
            perm = list(range(n))
            rng.shuffle(perm)
            for i in range(n):
                cset = {perm[i], (perm[i] + 1) % n}
                if i < n - 1 and rng.random() < 0.35:
                    cset.add(n - 1)
                for j in sorted(cset):
                    v = (rng.getrandbits(64) | 1) & MASK64
                    col_idx.append(j)
                    val.append(v)
                row_ptr.append(len(val))
        elif topo == "stencil_2d_torus":
            side = max(2, int(round(math.sqrt(n))))
            for i in range(n):
                r, c = divmod(i, side)
                neigh = {i}
                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nr = (r + dr) % side
                    nc = (c + dc) % side
                    idx = nr * side + nc
                    if idx < n:
                        neigh.add(idx)
                for j in sorted(neigh):
                    v = (rng.getrandbits(64) | 1) & MASK64
                    col_idx.append(j)
                    val.append(v)
                row_ptr.append(len(val))
        else:
            raise ValueError(f"Unknown topo={topo}")

        chain.append(CsrMatrix(n=n, row_ptr=row_ptr, col_idx=col_idx, val=val))
    return chain


def pack_chain(chain: List[CsrMatrix]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    L = len(chain)
    N = chain[0].n
    all_rp = np.zeros((L, N + 1), dtype=np.uint32)
    mat_off = np.zeros(L + 1, dtype=np.uint32)
    cols_list = []
    vals_list = []
    off = 0
    for l, m in enumerate(chain):
        all_rp[l] = np.array(m.row_ptr, dtype=np.uint32)
        mat_off[l] = off
        cols_list.append(np.array(m.col_idx, dtype=np.uint32))
        vals_list.append(np.array(m.val, dtype=np.uint64))
        off += m.nnz
    mat_off[L] = off
    all_ci = np.concatenate(cols_list) if off > 0 else np.zeros(1, dtype=np.uint32)
    all_val = np.concatenate(vals_list) if off > 0 else np.zeros(1, dtype=np.uint64)
    return all_rp.ravel(), all_ci, all_val, mat_off


def python_chain_oracle(chain: List[CsrMatrix], X: np.ndarray, K: int) -> int:
    """Independent pure-Python exact mod-2^64 stepwise oracle."""
    N = chain[0].n
    cur = [[int(X[i, k]) for k in range(K)] for i in range(N)]
    for m in chain:
        nxt = [[0] * K for _ in range(N)]
        for i in range(N):
            for p in range(m.row_ptr[i], m.row_ptr[i + 1]):
                j = m.col_idx[p]
                a = m.val[p]
                xj = cur[j]
                ni = nxt[i]
                for k in range(K):
                    ni[k] = (ni[k] + a * xj[k]) & MASK64
        cur = nxt

    h = 0xCBF29CE484222325
    for i in range(N):
        for k in range(K):
            h ^= cur[i][k]
            h = (h * 0x100000001B3) & MASK64
    return h


class _PolyZ:
    """Zero-dependency exact multivariate polynomial over Z (CI fallback when SymPy is absent)."""
    __slots__ = ("terms",)

    def __init__(self, terms=None):
        # dict[tuple[str, ...], int] mapping sorted variable monomial -> nonzero integer coeff
        self.terms = {k: v for k, v in (terms or {}).items() if v != 0}

    @classmethod
    def sym(cls, name: str) -> "_PolyZ":
        return cls({(name,): 1})

    @classmethod
    def zero(cls) -> "_PolyZ":
        return cls({})

    def __add__(self, other: "_PolyZ") -> "_PolyZ":
        out = dict(self.terms)
        for k, v in other.terms.items():
            nv = out.get(k, 0) + v
            if nv:
                out[k] = nv
            elif k in out:
                del out[k]
        return _PolyZ(out)

    def __sub__(self, other: "_PolyZ") -> "_PolyZ":
        out = dict(self.terms)
        for k, v in other.terms.items():
            nv = out.get(k, 0) - v
            if nv:
                out[k] = nv
            elif k in out:
                del out[k]
        return _PolyZ(out)

    def __mul__(self, other: "_PolyZ") -> "_PolyZ":
        out = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in other.terms.items():
                k = tuple(sorted(k1 + k2))
                nv = out.get(k, 0) + v1 * v2
                if nv:
                    out[k] = nv
                elif k in out:
                    del out[k]
        return _PolyZ(out)

    def is_zero(self) -> bool:
        return len(self.terms) == 0


def _poly_matmul(A, B):
    r, k_dim = len(A), len(A[0])
    c = len(B[0])
    out = [[_PolyZ.zero() for _ in range(c)] for _ in range(r)]
    for i in range(r):
        for k in range(k_dim):
            aik = A[i][k]
            if aik.is_zero():
                continue
            for j in range(c):
                bkj = B[k][j]
                if not bkj.is_zero():
                    out[i][j] = out[i][j] + (aik * bkj)
    return out


def sympy_verify_ring_associativity() -> Tuple[bool, int]:
    """Symbolic polynomial identity proof over Z (hence exact mod 2^64).
    Uses SymPy when installed, with a zero-dependency exact Z[X] polynomial ring fallback for CI.
    """
    try:
        import sympy as sp
    except ImportError:
        sp = None

    checked = 0
    if sp is not None:
        for N, L in [(2, 3), (2, 4), (3, 3), (3, 4)]:
            T = [
                sp.Matrix(N, N, lambda i, j, l=l: sp.Symbol(f"t{l}_{i}_{j}") if ((i + j + l) % 2 == 0 or i == j) else 0)
                for l in range(L)
            ]
            x = sp.Matrix(N, 1, lambda i, _: sp.Symbol(f"x_{i}"))

            step = x
            for m in T:
                step = m * step

            M_full = T[0]
            for m in T[1:]:
                M_full = m * M_full
            eager = M_full * x

            if sp.expand(eager - step) != sp.zeros(N, 1):
                return False, checked
            checked += 1

            if L == 4:
                B0 = T[1] * T[0]
                B1 = T[3] * T[2]
                split2 = B1 * (B0 * x)
                if sp.expand(split2 - step) != sp.zeros(N, 1):
                    return False, checked
                checked += 1
        return True, checked

    # Pure-Python exact Z[X] polynomial ring fallback (identical symbolic proof)
    for N, L in [(2, 3), (2, 4), (3, 3), (3, 4)]:
        T = [
            [
                [_PolyZ.sym(f"t{l}_{i}_{j}") if ((i + j + l) % 2 == 0 or i == j) else _PolyZ.zero() for j in range(N)]
                for i in range(N)
            ]
            for l in range(L)
        ]
        x = [[_PolyZ.sym(f"x_{i}")] for i in range(N)]

        step = x
        for m in T:
            step = _poly_matmul(m, step)

        M_full = T[0]
        for m in T[1:]:
            M_full = _poly_matmul(m, M_full)
        eager = _poly_matmul(M_full, x)

        if any(not (eager[i][0] - step[i][0]).is_zero() for i in range(N)):
            return False, checked
        checked += 1

        if L == 4:
            B0 = _poly_matmul(T[1], T[0])
            B1 = _poly_matmul(T[3], T[2])
            split2 = _poly_matmul(B1, _poly_matmul(B0, x))
            if any(not (split2[i][0] - step[i][0]).is_zero() for i in range(N)):
                return False, checked
            checked += 1

    return True, checked


def eval_chain_c(
    lib: ctypes.CDLL,
    N: int,
    L: int,
    packed,
    X_pad: np.ndarray,
    K: int,
    mode: int,
    repeats: int = 3,
    trials: int = 5,
) -> Dict:
    all_rp, all_ci, all_val, mat_off = packed
    K_pad = X_pad.shape[1]
    res = CMatComposeResult()
    rc = lib.gno_v82_run_chain(
        N, L,
        all_rp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        all_ci.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        all_val.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        mat_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
        X_pad.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        K, K_pad, mode, 1, ctypes.byref(res),
    )
    if rc != 0:
        raise RuntimeError(f"gno_v82_run_chain failed rc={rc}")

    totals = []
    for _ in range(trials):
        rc = lib.gno_v82_run_chain(
            N, L,
            all_rp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            all_ci.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            all_val.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            mat_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            X_pad.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            K, K_pad, mode, repeats, ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v82_run_chain failed rc={rc}")
        totals.append(res.total_us)
    totals.sort()
    p50 = totals[len(totals) // 2]
    p95 = totals[min(len(totals) - 1, int(math.ceil(0.95 * len(totals))) - 1)]
    return {
        "p50_us": p50,
        "p95_us": p95,
        "compose_us": res.compose_us,
        "apply_us": res.apply_us,
        "digest": int(res.output_digest),
        "composed_nnz": int(res.composed_nnz),
        "spgemm_macs": int(res.spgemm_macs),
        "spmv_macs": int(res.spmv_macs),
        "passes": int(res.passes),
    }


def extract_chain_features(chain: List[CsrMatrix]) -> Tuple[float, float]:
    """O(1)-style load-time structural metadata: mean density rho and locality lambda in [0, 1]."""
    N = chain[0].n
    L = len(chain)
    total_nnz = sum(m.nnz for m in chain)
    rho = total_nnz / float(L * N * N)
    z = rho * N
    half_bw = max(4, int(math.ceil(2.0 * z)))
    # Measure locality on first matrix (representative of chain structure)
    m0 = chain[0]
    local_cnt = 0
    for i in range(N):
        for p in range(m0.row_ptr[i], m0.row_ptr[i + 1]):
            if abs(int(m0.col_idx[p]) - i) <= half_bw:
                local_cnt += 1
    lam = local_cnt / float(max(1, m0.nnz))
    return rho, lam


def predict_density(rho: float, lam: float, N: int, depth: int) -> float:
    """Analytical fill-in recurrence blending banded (linear) and random (exponential) growth."""
    if depth <= 1:
        return rho
    r = rho
    # Step-by-step recurrence up to depth
    for _ in range(depth - 1):
        r_rand = 1.0 - math.pow(max(0.0, 1.0 - r * rho), N)
        r_band = min(1.0, r + rho - 1.0 / N)
        r = lam * r_band + (1.0 - lam) * r_rand
    return min(1.0, max(rho, r))


def mode_feature_vector(N: int, L: int, K: int, rho: float, lam: float, mode: int) -> np.ndarray:
    """Linear hardware feature vector [spmv_macs, row_passes, spgemm_macs, mat_nnz]."""
    K_eff = float(((K + 7) // 8) * 8)
    if mode == 0:
        d = 1
    elif mode == 1:
        d = min(2, L)
    elif mode == 2:
        d = min(4, L)
    else:
        d = L

    num_blocks = (L + d - 1) // d
    rem = L % d
    full_blocks = L // d

    # Estimate compose MACs and materialized nnz for balanced binary tree of depth d
    def tree_cost(depth: int) -> Tuple[float, float]:
        if depth <= 1:
            return 0.0, 0.0
        left = depth // 2
        right = depth - left
        m_l, n_l = tree_cost(left)
        m_r, n_r = tree_cost(right)
        rl = predict_density(rho, lam, N, left)
        rr = predict_density(rho, lam, N, right)
        rc = predict_density(rho, lam, N, depth)
        return m_l + m_r + rl * rr * (N ** 3), n_l + n_r + rc * (N ** 2)

    cm_d, cn_d = tree_cost(d)
    cm_r, cn_r = tree_cost(rem) if rem > 0 else (0.0, 0.0)
    spgemm_macs = full_blocks * cm_d + cm_r
    mat_nnz = full_blocks * cn_d + cn_r

    rho_d = predict_density(rho, lam, N, d)
    rho_r = predict_density(rho, lam, N, rem) if rem > 0 else 0.0
    spmv_macs = K_eff * (full_blocks * rho_d + (rho_r if rem > 0 else 0.0)) * (N ** 2)
    row_passes = K_eff * float(num_blocks * N)
    return np.array([spmv_macs, row_passes, spgemm_macs, mat_nnz], dtype=np.float64)


def fit_cost_params_nnls(X_feat: np.ndarray, y_us: np.ndarray) -> np.ndarray:
    """Simple non-negative least squares via projected gradient descent (zero scipy dependency)."""
    # Normalize columns for numerical stability
    scales = np.maximum(np.max(X_feat, axis=0), 1e-12)
    Xn = X_feat / scales
    # Log/relative weighting so small and large workloads contribute equally
    w_row = 1.0 / np.maximum(y_us, 1.0)
    Xw = Xn * w_row[:, None]
    yw = y_us * w_row

    theta = np.ones(X_feat.shape[1], dtype=np.float64) * 0.1
    lr = 0.25 / (float(np.linalg.norm(Xw.T @ Xw, ord=2)) + 1e-9)
    for _ in range(4000):
        grad = Xw.T @ (Xw @ theta - yw)
        theta = np.maximum(1e-9, theta - lr * grad)
    return theta / scales


def select_mode_auto(N: int, L: int, K: int, rho: float, lam: float, params: np.ndarray) -> Tuple[int, List[float]]:
    ests = [float(mode_feature_vector(N, L, K, rho, lam, m) @ params) for m in range(4)]
    best_m = int(np.argmin(ests))
    return best_m, ests


def sha256_12(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def run_experiment() -> Tuple[List[Dict], Dict]:
    lib = ensure_lib()
    sym_ok, sym_cnt = sympy_verify_ring_associativity()
    assert sym_ok, "SymPy symbolic ring associativity check failed!"

    # Compact Calibration (Train) Grid
    train_specs = [
        ("train_band_n64_l8_k8", 64, 8, "banded", 1, 8, 8201),
        ("train_band_n64_l8_k256", 64, 8, "banded", 1, 256, 8202),
        ("train_bdiag_n128_l16_k1", 128, 16, "block_diag", 8, 1, 8203),
        ("train_bdiag_n128_l16_k256", 128, 16, "block_diag", 8, 256, 8204),
        ("train_er_n128_l8_k64", 128, 8, "erdos_renyi", 6, 64, 8205),
        ("train_band_n128_l16_k32", 128, 16, "banded", 2, 32, 8206),
    ]

    # Strictly Disjoint Unseen Holdout Suite (including Adversarial Negative Regimes Neg-A/B/C/Mid-D)
    holdout_specs = [
        ("holdout_negA_cold_shots", 192, 12, "banded", 3, 2, 8251),
        ("holdout_negB_fillin_trap", 192, 8, "erdos_renyi", 8, 128, 8252),
        ("holdout_negC_high_reuse_bdiag", 160, 24, "block_diag", 8, 512, 8253),
        ("holdout_midD_split_sweetspot", 192, 16, "banded", 2, 48, 8254),
        ("holdout_os_reg_pipeline", 192, 12, "os_reg_pipeline", 1, 256, 8255),
        ("holdout_stencil_2d_torus", 196, 12, "stencil_2d_torus", 1, 64, 8256),
    ]

    rng_np = np.random.default_rng(8200)

    # 1. Fit hardware cost parameters strictly on Train Grid
    X_rows = []
    y_rows = []
    for name, N, L, topo, param, K, seed in train_specs:
        chain = make_chain(N, L, topo, param, seed)
        packed = pack_chain(chain)
        K_pad = ((K + 7) // 8) * 8
        X_pad = np.zeros((N, K_pad), dtype=np.uint64)
        X_pad[:, :K] = rng_np.integers(0, MASK64, size=(N, K), dtype=np.uint64)
        rho, lam = extract_chain_features(chain)
        for m in range(4):
            r = eval_chain_c(lib, N, L, packed, X_pad, K, m, repeats=2, trials=5)
            X_rows.append(mode_feature_vector(N, L, K, rho, lam, m))
            y_rows.append(r["p50_us"])

    cost_params = fit_cost_params_nnls(np.stack(X_rows, axis=0), np.array(y_rows, dtype=np.float64))

    # 2. Evaluate strictly on Unseen Holdout Suite (verifying bit-exactness across all 4 modes + oracle on small K slice)
    rows = []
    regrets = []
    auto_times = []
    static_times = {m: [] for m in range(4)}

    for name, N, L, topo, param, K, seed in holdout_specs:
        chain = make_chain(N, L, topo, param, seed)
        packed = pack_chain(chain)
        K_pad = ((K + 7) // 8) * 8
        X_pad = np.zeros((N, K_pad), dtype=np.uint64)
        X_pad[:, :K] = rng_np.integers(0, MASK64, size=(N, K), dtype=np.uint64)
        rho, lam = extract_chain_features(chain)

        mode_res = []
        for m in range(4):
            r = eval_chain_c(lib, N, L, packed, X_pad, K, m, repeats=2, trials=5)
            mode_res.append(r)
            static_times[m].append(r["p50_us"])

        # Bit-exactness: all 4 modes must produce identical output digest!
        digests = {r["digest"] for r in mode_res}
        assert len(digests) == 1, f"Bit-exact mismatch across modes on {name}: {digests}"

        # Also cross-check against pure-Python oracle on K_check = min(K, 4)
        K_chk = min(K, 4)
        oracle_h = python_chain_oracle(chain, X_pad[:, :K_chk], K_chk)
        r_chk = eval_chain_c(lib, N, L, packed, X_pad, K_chk, 3, repeats=1, trials=1)
        assert r_chk["digest"] == oracle_h, f"Oracle mismatch on {name}"

        best_m = int(np.argmin([r["p50_us"] for r in mode_res]))
        best_us = mode_res[best_m]["p50_us"]
        auto_m, _ = select_mode_auto(N, L, K, rho, lam, cost_params)
        auto_us = mode_res[auto_m]["p50_us"]
        regret_pct = 100.0 * (auto_us - best_us) / max(1e-9, best_us)
        regrets.append(regret_pct)
        auto_times.append(auto_us)

        for m in range(4):
            r = mode_res[m]
            rows.append({
                "workload": name,
                "N": N,
                "L": L,
                "K": K,
                "rho": round(rho, 4),
                "lambda": round(lam, 3),
                "mode": MODE_NAMES[m],
                "p50_us": round(r["p50_us"], 2),
                "p95_us": round(r["p95_us"], 2),
                "compose_us": round(r["compose_us"], 2),
                "apply_us": round(r["apply_us"], 2),
                "composed_nnz": r["composed_nnz"],
                "passes": r["passes"],
                "is_oracle_best": int(m == best_m),
                "is_auto_pick": int(m == auto_m),
                "auto_regret_pct": round(regret_pct, 2) if m == auto_m else "",
                "bit_exact": 1,
            })

    csv_path = os.path.join(DIR, "mat-compose-v82.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def geomean(vals: List[float]) -> float:
        return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))

    gm_auto = geomean(auto_times)
    gm_static = {MODE_NAMES[m]: geomean(static_times[m]) for m in range(4)}
    med_regret = sorted(regrets)[len(regrets) // 2]
    max_regret = max(regrets)

    summary = {
        "sympy_proofs_passed": sym_cnt,
        "csv_sha256_12": sha256_12(csv_path),
        "geomean_auto_us": round(gm_auto, 2),
        "geomean_static_us": {k: round(v, 2) for k, v in gm_static.items()},
        "median_regret_pct": round(med_regret, 2),
        "max_regret_pct": round(max_regret, 2),
        "cost_params": [float(x) for x in cost_params],
    }

    print(
        f"GNO-MAT-COMPOSE-SPLIT v8.2 Complete | SymPy={sym_cnt} PROVED | "
        f"mat-compose-v82.csv={summary['csv_sha256_12']} | "
        f"Holdout GeoMean auto={gm_auto:.1f}us (med_regret={med_regret:.1f}%, max_regret={max_regret:.1f}%)"
    )
    print("  Static GeoMeans (us):", summary["geomean_static_us"])
    for name, N, L, topo, param, K, _ in holdout_specs:
        sub = [r for r in rows if r["workload"] == name]
        best_r = [r for r in sub if r["is_oracle_best"] == 1][0]
        auto_r = [r for r in sub if r["is_auto_pick"] == 1][0]
        step_r = sub[0]
        eager_r = sub[3]
        print(
            f"  {name:30s} step={step_r['p50_us']:7.1f}us d2={sub[1]['p50_us']:7.1f}us "
            f"d4={sub[2]['p50_us']:7.1f}us eager={eager_r['p50_us']:8.1f}us | "
            f"best={best_r['mode']:18s} auto={auto_r['mode']:18s} regret={auto_r['auto_regret_pct']}%"
        )
    return rows, summary


if __name__ == "__main__":
    run_experiment()
