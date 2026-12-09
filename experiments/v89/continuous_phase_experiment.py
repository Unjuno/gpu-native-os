"""GPU-Native OS v8.9 (`GNO-CONTINUOUS-PHASE-OS`)
1. First-Principles Physics-Informed Continuous Cost-Model + Residual GP Compiler
   over permutation-invariant 1..4-hop reachability & OS invariants (eliminating v8.8's
   discrete 3-regime quantization floor under equal/smaller Train-only budgets B=24, B=36).
2. Stateful Multi-Phase Non-Stationary OS Runtime (`gno_v89_hotswap.c`) with Zero-Downtime
   Atomic Architecture Hot-Swap across phase boundaries, verified bit-exact mod-2^64
   against an independent scalar Python multi-phase oracle.
"""
import ctypes
import csv
import hashlib
import math
import os
import random
import subprocess
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from experiments.v87.arch_coopt_experiment import (
    ALL_CONFIGS,
    ArchWorkload,
    build_workload,
    ensure_lib as ensure_lib_v87,
    eval_cfg_c,
    python_arch_oracle,
    run_optimizer,
)
from experiments.v88.hybrid_compiler_experiment import (
    SPECS as V88_SPECS,
    HybridSpec,
    classify_regime,
    extract_permutation_invariant_features,
    permute_workload,
)

DIR = os.path.dirname(os.path.abspath(__file__))
MASK64 = 0xFFFFFFFFFFFFFFFF
SO_PATH = os.path.join(DIR, "libgno_v89.so")
C_PATH = os.path.join(DIR, "gno_v89_hotswap.c")


class MultiPhaseResult(ctypes.Structure):
    _fields_ = [
        ("elapsed_us", ctypes.c_double),
        ("hotswap_us", ctypes.c_double),
        ("output_digest", ctypes.c_uint64),
        ("ckpt_bytes", ctypes.c_uint64),
        ("gmem_bytes", ctypes.c_uint64),
        ("hotswap_bytes", ctypes.c_uint64),
        ("composed_nnz", ctypes.c_uint64),
        ("layout_swaps", ctypes.c_int32),
    ]


def ensure_lib_v89() -> ctypes.CDLL:
    if not os.path.exists(SO_PATH) or os.path.getmtime(SO_PATH) < os.path.getmtime(C_PATH):
        subprocess.run(
            ["gcc", "-O3", "-march=native", "-shared", "-fPIC", C_PATH, "-o", SO_PATH],
            check=True,
        )
    lib = ctypes.CDLL(SO_PATH)
    lib.gno_v89_eval_multiphase.argtypes = [
        ctypes.c_int32,  # N
        ctypes.c_int32,  # K_total
        ctypes.POINTER(ctypes.c_uint64),  # X_full
        ctypes.POINTER(ctypes.c_uint8),   # live_mask
        ctypes.c_int32,  # num_phases
        ctypes.POINTER(ctypes.c_int32),   # phase_mat_start
        ctypes.POINTER(ctypes.c_int32),   # all_rp
        ctypes.POINTER(ctypes.c_int32),   # all_ci
        ctypes.POINTER(ctypes.c_uint64),  # all_val
        ctypes.POINTER(ctypes.c_int32),   # mat_off
        ctypes.POINTER(ctypes.c_int32),   # phase_ep_start
        ctypes.c_int32,  # dirty_per_epoch
        ctypes.POINTER(ctypes.c_int32),   # dirty_actors
        ctypes.POINTER(ctypes.c_uint8),   # epoch_abort
        ctypes.POINTER(ctypes.c_int32),   # phase_d
        ctypes.POINTER(ctypes.c_int32),   # phase_t
        ctypes.POINTER(ctypes.c_int32),   # phase_c
        ctypes.POINTER(ctypes.c_int32),   # phase_u
        ctypes.POINTER(MultiPhaseResult),
    ]
    lib.gno_v89_eval_multiphase.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------------------
# 1. Permutation-Invariant 1..4-Hop Continuous Feature Extractor
# ---------------------------------------------------------------------------
def extract_continuous_features(wb: Dict) -> Dict[str, float]:
    """Exact permutation-invariant (P * M * P^T) 1..4-hop reachability + OS workload features."""
    w = wb["w"]
    N, L = w.N, w.L
    rp0 = wb["all_rp"][: N + 1]
    ci0 = wb["all_ci"][int(wb["mat_off"][0]) : int(wb["mat_off"][1])]
    adj = [set(int(ci0[p]) for p in range(int(rp0[i]), int(rp0[i + 1]))) for i in range(N)]

    u1_s = u2_s = u3_s = u4_s = 0
    for i in range(N):
        s1 = adj[i]
        s2 = set()
        for k in s1:
            s2.update(adj[k])
        s3 = set()
        for k in s2:
            s3.update(adj[k])
        s4 = set()
        for k in s3:
            s4.update(adj[k])
        u1_s += len(s1)
        u2_s += len(s2)
        u3_s += len(s3)
        u4_s += len(s4)

    u1 = u1_s / float(N)
    u2 = u2_s / float(N)
    u3 = u3_s / float(N)
    u4 = u4_s / float(N)
    growth_23 = u3 / max(1.0, u2)
    growth_34 = u4 / max(1.0, u3)
    # Smooth analytical 8-hop reachability estimate capped at N
    u8_est = min(float(N), u4 * (growth_34 ** 2.0))

    live_cnt = int(np.sum(wb["live_mask"]))
    hole_frac = 1.0 - (live_cnt / float(w.K_total))
    abort_rate = float(np.mean(wb["epoch_abort"])) if len(wb["epoch_abort"]) > 0 else 0.0
    dirty_frac = float(w.dirty_per_epoch) / float(max(1, live_cnt))

    return {
        "N": float(N),
        "L": float(L),
        "K_total": float(w.K_total),
        "live_cnt": float(live_cnt),
        "epochs": float(w.epochs),
        "dirty_per_epoch": float(w.dirty_per_epoch),
        "u1": u1,
        "u2": u2,
        "u3": u3,
        "u4": u4,
        "u8_est": u8_est,
        "growth_23": growth_23,
        "growth_34": growth_34,
        "exp_fill_ratio": u3 / float(N),
        "hole_frac": hole_frac,
        "abort_rate": abort_rate,
        "dirty_frac": dirty_frac,
        "reuse_index": float(w.epochs * live_cnt),
    }


def _nnz_est_for_depth(f: Dict[str, float], d: int) -> float:
    if d <= 1:
        return f["u1"]
    if d == 2:
        return f["u2"]
    if d == 4:
        return f["u4"]
    return f["u8_est"]


def physics_basis(f: Dict[str, float], cfg: Tuple[int, int, int, int]) -> np.ndarray:
    """First-principles operation/byte-count analytical cost basis for (workload, arch)."""
    d, t, c, u = cfg
    N = f["N"]
    L = f["L"]
    epochs = f["epochs"]
    K_eff = f["live_cnt"] if c == 1 else f["K_total"]
    K_pad = float(((int(K_eff) + 7) // 8) * 8)
    num_blocks = float((int(L) + d - 1) // d)
    nnz_d = _nnz_est_for_depth(f, d)

    # 1. Algebraic SpGEMM composition cost (0 when d==1)
    if d == 1:
        compose_ops = 0.0
    elif d == 2:
        compose_ops = num_blocks * N * f["u1"] * f["u1"]
    elif d == 4:
        compose_ops = num_blocks * N * f["u1"] * (f["u1"] + f["u2"] + f["u3"])
    else:
        compose_ops = num_blocks * N * f["u1"] * (f["u1"] + f["u2"] + f["u3"] + 4.0 * f["u4"])

    # 2. Tiled SpMM compute + bandwidth work
    spmm_ops = epochs * num_blocks * N * nnz_d * K_pad
    # 3. Tile dispatch / small-tile loop overhead
    tile_overhead = epochs * num_blocks * N * (K_pad / float(t))
    # 4. Large-tile L1/L2 cache pressure
    tile_spill = spmm_ops * (1.0 if t >= 64 else 0.0)
    # 5. Initial state pack / compaction copy cost
    pack_cost = N * f["K_total"] * (1.25 if c == 1 else 0.85)
    # 6. Checkpoint / undo-log traffic (scaled by abort rollback traffic)
    ckpt_traffic = epochs * (1.0 + f["abort_rate"]) * (
        f["dirty_per_epoch"] * N if u == 1 else N * K_pad
    )
    # 7. Exact log-depth & tile interaction
    is_composed = 1.0 if d > 1 else 0.0
    is_compact = float(c)
    is_undo = float(u)

    raw = np.array([
        compose_ops,
        spmm_ops,
        tile_overhead,
        tile_spill,
        pack_cost,
        ckpt_traffic,
    ], dtype=np.float64)
    return np.concatenate([
        np.log1p(raw),
        np.array([
            math.log2(float(d)),
            math.log2(float(t)),
            is_composed,
            is_compact,
            is_undo,
            f["hole_frac"] * (1.0 - is_compact),
            f["exp_fill_ratio"] * math.log2(float(d)),
            1.0,
        ], dtype=np.float64),
    ])


def pure_ml_vector(f: Dict[str, float], cfg: Tuple[int, int, int, int]) -> np.ndarray:
    """Normalized generic feature vector for Pure-ML GP baseline (no physics basis)."""
    d, t, c, u = cfg
    return np.array([
        f["u1"] / 16.0,
        f["u2"] / 32.0,
        f["u3"] / 64.0,
        f["u4"] / 64.0,
        f["exp_fill_ratio"],
        f["growth_23"] / 2.0,
        f["hole_frac"],
        math.log1p(f["reuse_index"]) / 10.0,
        f["abort_rate"],
        f["dirty_frac"] * 10.0,
        math.log2(float(d)) / 3.0,
        (math.log2(float(t)) - 3.0) / 3.0,
        float(c),
        float(u),
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Continuous Surrogate Compilers (Physics-Residual GP vs Pure-ML GP)
# ---------------------------------------------------------------------------
class PhysicsResidualCompiler:
    """First-principles log-physics Ridge mean + RBF-GP residual surrogate compiler."""

    def __init__(self, ridge_alpha: float = 1e-1, gp_ls: float = 1.6, gp_noise: float = 0.04):
        self.ridge_alpha = ridge_alpha
        self.gp_ls = gp_ls
        self.gp_noise = gp_noise
        self.w_ridge = None
        self.X_gp = None
        self.alpha_gp = None
        self.x_mean = None
        self.x_std = None

    def fit(self, samples: List[Tuple[Dict[str, float], Tuple[int, int, int, int], float]]):
        Phi = np.vstack([physics_basis(f, cfg) for f, cfg, _ in samples])
        y = np.array([math.log(max(1e-6, us)) for _, _, us in samples], dtype=np.float64)

        reg = np.eye(Phi.shape[1]) * self.ridge_alpha
        reg[-1, -1] = 1e-6
        self.w_ridge = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)
        res = y - Phi @ self.w_ridge

        Z = np.vstack([pure_ml_vector(f, cfg) for f, cfg, _ in samples])
        self.x_mean = Z.mean(axis=0)
        self.x_std = np.where(Z.std(axis=0) > 1e-8, Z.std(axis=0), 1.0)
        Zn = (Z - self.x_mean) / self.x_std
        self.X_gp = Zn

        sq = np.sum((Zn[:, None, :] - Zn[None, :, :]) ** 2, axis=-1)
        K = np.exp(-0.5 * sq / (self.gp_ls ** 2)) + self.gp_noise * np.eye(len(samples))
        self.alpha_gp = np.linalg.solve(K, res)

    def predict_log_us(self, f: Dict[str, float], cfg: Tuple[int, int, int, int]) -> float:
        phi = physics_basis(f, cfg)
        mean_pred = float(phi @ self.w_ridge)
        z = (pure_ml_vector(f, cfg) - self.x_mean) / self.x_std
        sq = np.sum((self.X_gp - z[None, :]) ** 2, axis=-1)
        k_star = np.exp(-0.5 * sq / (self.gp_ls ** 2))
        return mean_pred + float(k_star @ self.alpha_gp)

    def select_config(self, f: Dict[str, float]) -> Tuple[int, int, int, int]:
        return min(ALL_CONFIGS, key=lambda c: self.predict_log_us(f, c))


class PureMLGPCompiler:
    """Generic RBF-GP over normalized (workload_features, arch_config) with no physics basis."""

    def __init__(self, gp_ls: float = 1.8, gp_noise: float = 0.04):
        self.gp_ls = gp_ls
        self.gp_noise = gp_noise
        self.X_gp = None
        self.alpha_gp = None
        self.y_mean = 0.0
        self.x_mean = None
        self.x_std = None

    def fit(self, samples: List[Tuple[Dict[str, float], Tuple[int, int, int, int], float]]):
        Z = np.vstack([pure_ml_vector(f, cfg) for f, cfg, _ in samples])
        y = np.array([math.log(max(1e-6, us)) for _, _, us in samples], dtype=np.float64)
        self.y_mean = float(y.mean())
        self.x_mean = Z.mean(axis=0)
        self.x_std = np.where(Z.std(axis=0) > 1e-8, Z.std(axis=0), 1.0)
        Zn = (Z - self.x_mean) / self.x_std
        self.X_gp = Zn
        sq = np.sum((Zn[:, None, :] - Zn[None, :, :]) ** 2, axis=-1)
        K = np.exp(-0.5 * sq / (self.gp_ls ** 2)) + self.gp_noise * np.eye(len(samples))
        self.alpha_gp = np.linalg.solve(K, y - self.y_mean)

    def predict_log_us(self, f: Dict[str, float], cfg: Tuple[int, int, int, int]) -> float:
        z = (pure_ml_vector(f, cfg) - self.x_mean) / self.x_std
        sq = np.sum((self.X_gp - z[None, :]) ** 2, axis=-1)
        k_star = np.exp(-0.5 * sq / (self.gp_ls ** 2))
        return self.y_mean + float(k_star @ self.alpha_gp)

    def select_config(self, f: Dict[str, float]) -> Tuple[int, int, int, int]:
        return min(ALL_CONFIGS, key=lambda c: self.predict_log_us(f, c))


def sample_train_budget(
    train_items: List[Dict],
    table: Dict[str, Dict[Tuple[int, int, int, int], float]],
    budget: int,
    seed: int = 890,
) -> List[Tuple[Dict[str, float], Tuple[int, int, int, int], float]]:
    """Deterministic stratified space-filling sample of (train_workload, config) under exact budget B."""
    rng = random.Random(seed)
    n_tr = len(train_items)
    anchors = [
        (1, 64, 1, 1),
        (8, 32, 1, 1),
        (4, 64, 1, 1),
        (1, 32, 0, 1),
        (2, 64, 1, 0),
        (8, 64, 1, 1),
    ]
    samples = []
    used = set()
    per_wl = budget // n_tr
    rem = budget % n_tr
    for idx, item in enumerate(train_items):
        nm = item["wb"]["w"].name
        f = item["cfeats"]
        k_take = per_wl + (1 if idx < rem else 0)
        pool = list(anchors)
        rest = [c for c in ALL_CONFIGS if c not in anchors]
        rng.shuffle(rest)
        pool.extend(rest)
        taken = 0
        for cfg in pool:
            if (nm, cfg) not in used:
                used.add((nm, cfg))
                samples.append((f, cfg, table[nm][cfg]))
                taken += 1
                if taken >= k_take:
                    break
    return samples


# ---------------------------------------------------------------------------
# 3. Extended Single-Phase Suite (v8.8 12 workloads + 2 harder Holdout cases)
# ---------------------------------------------------------------------------
V89_SPECS: List[HybridSpec] = list(V88_SPECS) + [
    HybridSpec(ArchWorkload("holdout_interp_band_bw5", "holdout", 64, 8, "banded", 5, 384, 0.35, 5, 8, 0.50, 8907)),
    HybridSpec(ArchWorkload("holdout_extrap_low_hole_cold", "holdout", 64, 8, "block_diag", 8, 256, 0.92, 1, 4, 0.0, 8908)),
]


# ---------------------------------------------------------------------------
# 4. Multi-Phase Stateful Stream Builder + Independent Scalar Python Oracle
# ---------------------------------------------------------------------------
@dataclass
class PhaseDef:
    topo: str
    param: int
    L: int
    epochs: int
    dirty_per_epoch: int
    abort_rate: float
    seed: int
    apply_perm: bool = False
    perm_seed: int = 0


@dataclass
class StreamSpec:
    name: str
    N: int
    K_total: int
    live_frac: float
    seed: int
    phases: List[PhaseDef]


MULTIPHASE_STREAMS: List[StreamSpec] = [
    StreamSpec(
        name="stream_3phase_regime_shift",
        N=64, K_total=512, live_frac=0.25, seed=9101,
        phases=[
            PhaseDef("block_diag", 8, 8, 6, 8, 0.50, 9111),
            PhaseDef("erdos_renyi", 6, 8, 3, 6, 0.50, 9112),
            PhaseDef("banded", 2, 8, 6, 8, 0.75, 9113),
        ],
    ),
    StreamSpec(
        name="stream_4phase_pmpt_mixed",
        N=64, K_total=512, live_frac=0.22, seed=9201,
        phases=[
            PhaseDef("block_diag", 8, 8, 6, 8, 0.50, 9211, apply_perm=True, perm_seed=401),
            PhaseDef("erdos_renyi", 7, 8, 4, 8, 0.60, 9212),
            PhaseDef("banded", 4, 8, 5, 6, 0.50, 9213),
            PhaseDef("block_diag", 8, 8, 6, 8, 0.50, 9214, apply_perm=True, perm_seed=402),
        ],
    ),
    StreamSpec(
        name="stream_neg_micro_phase_churn",
        N=64, K_total=256, live_frac=0.90, seed=9301,
        phases=[
            PhaseDef("block_diag", 8, 8, 1, 4, 0.0, 9311),
            PhaseDef("erdos_renyi", 5, 8, 1, 4, 0.50, 9312),
            PhaseDef("banded", 2, 8, 1, 4, 0.0, 9313),
            PhaseDef("erdos_renyi", 5, 8, 1, 4, 0.50, 9314),
            PhaseDef("block_diag", 8, 8, 1, 4, 0.0, 9315),
            PhaseDef("banded", 3, 8, 1, 4, 0.50, 9316),
        ],
    ),
]


def build_multiphase_stream(sp: StreamSpec) -> Dict:
    """Build a contiguous multi-phase workload bundle with per-phase feature vectors."""
    rng = random.Random(sp.seed)
    N, K_total = sp.N, sp.K_total
    live_cnt = max(8, int(round(K_total * sp.live_frac)))
    live_idx = sorted(rng.sample(range(K_total), live_cnt))
    live_mask = np.zeros(K_total, dtype=np.uint8)
    live_mask[live_idx] = 1

    X_full = np.zeros((N, K_total), dtype=np.uint64)
    for i in range(N):
        for k in live_idx:
            X_full[i, k] = rng.getrandbits(64)

    dirty_max = max(p.dirty_per_epoch for p in sp.phases)
    phase_mat_start = [0]
    phase_ep_start = [0]
    all_rp_list, all_ci_list, all_val_list = [], [], []
    mat_off_list = [0]
    dirty_rows, abort_list = [], []
    phase_wbs = []
    phase_cfeats = []
    phase_regimes = []
    cur_nnz_off = 0

    for idx, ph in enumerate(sp.phases):
        wl = ArchWorkload(
            f"{sp.name}_ph{idx}", "holdout", N, ph.L, ph.topo, ph.param,
            K_total, sp.live_frac, ph.epochs, ph.dirty_per_epoch, ph.abort_rate, ph.seed
        )
        wb = build_workload(wl)
        wb["live_mask"] = live_mask.copy()
        if ph.apply_perm:
            wb = permute_workload(wb, ph.perm_seed)
        phase_wbs.append(wb)
        phase_cfeats.append(extract_continuous_features(wb))
        phase_regimes.append(classify_regime(extract_permutation_invariant_features(wb)))

        rp = wb["all_rp"].reshape(ph.L, N + 1)
        ci = wb["all_ci"]
        val = wb["all_val"]
        mo = wb["mat_off"]
        for l in range(ph.L):
            all_rp_list.append(rp[l])
            s0, s1 = int(mo[l]), int(mo[l + 1])
            all_ci_list.append(ci[s0:s1])
            all_val_list.append(val[s0:s1])
            cur_nnz_off += (s1 - s0)
            mat_off_list.append(cur_nnz_off)
        phase_mat_start.append(phase_mat_start[-1] + ph.L)

        prng = random.Random(ph.seed + 55)
        for ep in range(ph.epochs):
            d_act = prng.sample(live_idx, min(ph.dirty_per_epoch, len(live_idx)))
            row = d_act + [-1] * (dirty_max - len(d_act))
            dirty_rows.append(row)
            abort_list.append(1 if prng.random() < ph.abort_rate else 0)
        phase_ep_start.append(phase_ep_start[-1] + ph.epochs)

    return {
        "spec": sp,
        "N": N,
        "K_total": K_total,
        "X_full": np.ascontiguousarray(X_full, dtype=np.uint64),
        "live_mask": np.ascontiguousarray(live_mask, dtype=np.uint8),
        "num_phases": len(sp.phases),
        "phase_mat_start": np.array(phase_mat_start, dtype=np.int32),
        "all_rp": np.ascontiguousarray(np.concatenate(all_rp_list), dtype=np.int32),
        "all_ci": np.ascontiguousarray(np.concatenate(all_ci_list), dtype=np.int32),
        "all_val": np.ascontiguousarray(np.concatenate(all_val_list), dtype=np.uint64),
        "mat_off": np.array(mat_off_list, dtype=np.int32),
        "phase_ep_start": np.array(phase_ep_start, dtype=np.int32),
        "dirty_per_epoch": dirty_max,
        "dirty_actors": np.ascontiguousarray(np.array(dirty_rows, dtype=np.int32).ravel()),
        "epoch_abort": np.ascontiguousarray(np.array(abort_list, dtype=np.uint8)),
        "phase_wbs": phase_wbs,
        "phase_cfeats": phase_cfeats,
        "phase_regimes": phase_regimes,
    }


def python_multiphase_oracle(sb: Dict) -> int:
    """Independent exact mod-2^64 scalar Python oracle for a full multi-phase stream."""
    N = sb["N"]
    K_total = sb["K_total"]
    live_idx = [k for k in range(K_total) if sb["live_mask"][k]]
    X = {k: [int(sb["X_full"][i, k]) for i in range(N)] for k in live_idx}
    all_rp = sb["all_rp"].reshape(-1, N + 1)
    all_ci = sb["all_ci"]
    all_val = sb["all_val"]
    mat_off = sb["mat_off"]
    dirty_per = sb["dirty_per_epoch"]
    dirty_actors = sb["dirty_actors"].reshape(-1, dirty_per)
    epoch_abort = sb["epoch_abort"]

    for ph in range(sb["num_phases"]):
        m0 = int(sb["phase_mat_start"][ph])
        m1 = int(sb["phase_mat_start"][ph + 1])
        ep0 = int(sb["phase_ep_start"][ph])
        ep1 = int(sb["phase_ep_start"][ph + 1])
        for ep in range(ep0, ep1):
            if not epoch_abort[ep]:
                for act in dirty_actors[ep]:
                    act = int(act)
                    if act in X:
                        col = X[act]
                        for i in range(N):
                            col[i] = (col[i] ^ ((0x9E3779B97F4A7C15 + ep * 17 + i) & MASK64)) & MASK64
            for l in range(m0, m1):
                rp = all_rp[l]
                off = int(mat_off[l])
                rows = [
                    [(int(all_ci[off + p]), int(all_val[off + p])) for p in range(int(rp[i]), int(rp[i + 1]))]
                    for i in range(N)
                ]
                for k in live_idx:
                    old_col = X[k]
                    new_col = [0] * N
                    for i in range(N):
                        acc = 0
                        for j, a in rows[i]:
                            acc = (acc + a * old_col[j]) & MASK64
                        new_col[i] = acc
                    X[k] = new_col

    h = 0xCBF29CE484222325
    for i in range(N):
        for k in live_idx:
            h = ((h ^ X[k][i]) * 0x100000001B3) & MASK64
    return h


def eval_multiphase_c(
    lib: ctypes.CDLL,
    sb: Dict,
    phase_cfgs: List[Tuple[int, int, int, int]],
    trials: int = 5,
) -> Dict:
    p_d = np.array([c[0] for c in phase_cfgs], dtype=np.int32)
    p_t = np.array([c[1] for c in phase_cfgs], dtype=np.int32)
    p_c = np.array([c[2] for c in phase_cfgs], dtype=np.int32)
    p_u = np.array([c[3] for c in phase_cfgs], dtype=np.int32)

    times = []
    hs_times = []
    res = MultiPhaseResult()
    for _ in range(trials):
        rc = lib.gno_v89_eval_multiphase(
            sb["N"],
            sb["K_total"],
            sb["X_full"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            sb["live_mask"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            sb["num_phases"],
            sb["phase_mat_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sb["all_rp"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sb["all_ci"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sb["all_val"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            sb["mat_off"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sb["phase_ep_start"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sb["dirty_per_epoch"],
            sb["dirty_actors"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sb["epoch_abort"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            p_d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_t.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            p_u.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.byref(res),
        )
        if rc != 0:
            raise RuntimeError(f"gno_v89_eval_multiphase failed rc={rc}")
        times.append(res.elapsed_us)
        hs_times.append(res.hotswap_us)

    return {
        "p50_us": float(np.median(times)),
        "p95_us": float(np.percentile(times, 95)),
        "hotswap_p50_us": float(np.median(hs_times)),
        "digest": int(res.output_digest),
        "ckpt_bytes": int(res.ckpt_bytes),
        "gmem_bytes": int(res.gmem_bytes),
        "hotswap_bytes": int(res.hotswap_bytes),
        "layout_swaps": int(res.layout_swaps),
    }


def apply_hysteresis_guard(
    cfgs: List[Tuple[int, int, int, int]],
    phase_cfeats: List[Dict[str, float]],
) -> List[Tuple[int, int, int, int]]:
    """Avoid layout-compaction churn (c: 0<->1) across short micro-phases (< 2 epochs)."""
    out = [cfgs[0]]
    for i in range(1, len(cfgs)):
        d, t, c, u = cfgs[i]
        prev_c = out[-1][2]
        if c != prev_c and phase_cfeats[i]["epochs"] < 2.0:
            c = prev_c
        out.append((d, t, c, u))
    return out


# ---------------------------------------------------------------------------
# 5. Full Experiment Driver
# ---------------------------------------------------------------------------
def run_experiment(
    csv_single: str = os.path.join(DIR, "continuous-compiler-v89.csv"),
    csv_stream: str = os.path.join(DIR, "multiphase-hotswap-v89.csv"),
) -> Dict:
    lib87 = ensure_lib_v87()
    lib89 = ensure_lib_v89()

    built = []
    for sp in V89_SPECS:
        wb = build_workload(sp.wl)
        if sp.apply_perm:
            wb = permute_workload(wb, sp.perm_seed)
        cfeats = extract_continuous_features(wb)
        reg = classify_regime(extract_permutation_invariant_features(wb))
        built.append({"spec": sp, "wb": wb, "cfeats": cfeats, "regime": reg})

    oracle_mismatches = 0
    table: Dict[str, Dict[Tuple[int, int, int, int], float]] = {}
    for item in built:
        wb = item["wb"]
        nm = wb["w"].name
        table[nm] = {}
        digests = set()
        for cfg in ALL_CONFIGS:
            r = eval_cfg_c(lib87, wb, cfg, trials=3)
            table[nm][cfg] = r["p50_us"]
            digests.add(r["digest"])
        if len(digests) != 1:
            oracle_mismatches += 1
        if nm in ("holdout_r1_neg_cold_fillin_trap", "holdout_extrap_low_hole_cold"):
            if python_arch_oracle(wb) != next(iter(digests)):
                oracle_mismatches += 1

    def gm(vals: List[float]) -> float:
        return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))

    train_items = [x for x in built if x["wb"]["w"].split == "train"]
    ho_items = [x for x in built if x["wb"]["w"].split == "holdout"]

    train_all_score = {c: gm([table[x["wb"]["w"].name][c] for x in train_items]) for c in ALL_CONFIGS}
    v87_cfg, _ = run_optimizer("surrogate_gp_ei", lambda c: train_all_score[c], budget=16, seed=880)

    v88_specs_map: Dict[str, Tuple[int, int, int, int]] = {}
    for rname in ("R0_compose_friendly", "R1_fillin_or_cold", "R2_mid_band_hybrid"):
        r_items = [x for x in train_items if x["regime"] == rname]
        r_score = {c: gm([table[x["wb"]["w"].name][c] for x in r_items]) for c in ALL_CONFIGS}
        best_c, _ = run_optimizer("surrogate_gp_ei", lambda c: r_score[c], budget=12, seed=881)
        v88_specs_map[rname] = best_c

    samples_b24 = sample_train_budget(train_items, table, budget=24, seed=890)
    samples_b36 = sample_train_budget(train_items, table, budget=36, seed=890)

    pure_gp = PureMLGPCompiler()
    pure_gp.fit(samples_b36)

    phys_gp_24 = PhysicsResidualCompiler()
    phys_gp_24.fit(samples_b24)

    phys_gp_36 = PhysicsResidualCompiler()
    phys_gp_36.fit(samples_b36)

    naive_cfg = (1, 8, 0, 0)
    rows_single = []
    pol_times = {k: [] for k in ("naive", "v87", "v88", "pure_gp", "phys24", "phys36", "oracle")}
    pol_regs = {k: [] for k in ("v87", "v88", "pure_gp", "phys24", "phys36")}

    for item in ho_items:
        nm = item["wb"]["w"].name
        cf = item["cfeats"]
        reg = item["regime"]
        ora_cfg = min(ALL_CONFIGS, key=lambda c: table[nm][c])
        c_v88 = v88_specs_map[reg]
        c_pure = pure_gp.select_config(cf)
        c_p24 = phys_gp_24.select_config(cf)
        c_p36 = phys_gp_36.select_config(cf)

        us = {
            "naive": table[nm][naive_cfg],
            "v87": table[nm][v87_cfg],
            "v88": table[nm][c_v88],
            "pure_gp": table[nm][c_pure],
            "phys24": table[nm][c_p24],
            "phys36": table[nm][c_p36],
            "oracle": table[nm][ora_cfg],
        }
        for k, v in us.items():
            pol_times[k].append(v)
        for k in pol_regs:
            pol_regs[k].append(100.0 * (us[k] - us["oracle"]) / us["oracle"])

        def fmt_c(c):
            return f"d{c[0]}_t{c[1]}_c{c[2]}_u{c[3]}"

        rows_single.append({
            "workload": nm,
            "u4_ratio": f"{cf['u4']/cf['N']:.3f}",
            "hole_frac": f"{cf['hole_frac']:.2f}",
            "naive_us": f"{us['naive']:.2f}",
            "v87_us": f"{us['v87']:.2f}",
            "v88_us": f"{us['v88']:.2f}",
            "v88_reg_pct": f"{100.0*(us['v88']-us['oracle'])/us['oracle']:.2f}",
            "pure_gp_us": f"{us['pure_gp']:.2f}",
            "pure_gp_reg_pct": f"{100.0*(us['pure_gp']-us['oracle'])/us['oracle']:.2f}",
            "phys24_us": f"{us['phys24']:.2f}",
            "phys24_reg_pct": f"{100.0*(us['phys24']-us['oracle'])/us['oracle']:.2f}",
            "phys36_cfg": fmt_c(c_p36),
            "phys36_us": f"{us['phys36']:.2f}",
            "phys36_reg_pct": f"{100.0*(us['phys36']-us['oracle'])/us['oracle']:.2f}",
            "oracle_cfg": fmt_c(ora_cfg),
            "oracle_us": f"{us['oracle']:.2f}",
        })

    with open(csv_single, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_single[0].keys()))
        wr.writeheader()
        wr.writerows(rows_single)

    rows_stream = []
    stream_mismatches = 0
    for ssp in MULTIPHASE_STREAMS:
        sb = build_multiphase_stream(ssp)
        ora_digest = python_multiphase_oracle(sb)

        P = sb["num_phases"]
        cfgs_naive = [naive_cfg] * P
        cfgs_v87 = [v87_cfg] * P
        cfgs_v88 = [v88_specs_map[r] for r in sb["phase_regimes"]]
        cfgs_v89_raw = [phys_gp_36.select_config(cf) for cf in sb["phase_cfeats"]]
        cfgs_v89 = apply_hysteresis_guard(cfgs_v89_raw, sb["phase_cfeats"])

        cfgs_ora = []
        for pwb in sb["phase_wbs"]:
            best_c = min(ALL_CONFIGS, key=lambda c: eval_cfg_c(lib87, pwb, c, trials=2)["p50_us"])
            cfgs_ora.append(best_c)

        r_naive = eval_multiphase_c(lib89, sb, cfgs_naive, trials=5)
        r_v87 = eval_multiphase_c(lib89, sb, cfgs_v87, trials=5)
        r_v88 = eval_multiphase_c(lib89, sb, cfgs_v88, trials=5)
        r_v89 = eval_multiphase_c(lib89, sb, cfgs_v89, trials=5)
        r_ora = eval_multiphase_c(lib89, sb, cfgs_ora, trials=5)

        for r in (r_naive, r_v87, r_v88, r_v89, r_ora):
            if r["digest"] != ora_digest:
                stream_mismatches += 1

        rows_stream.append({
            "stream": ssp.name,
            "phases": P,
            "naive_us": f"{r_naive['p50_us']:.2f}",
            "v87_static_us": f"{r_v87['p50_us']:.2f}",
            "v88_hotswap_us": f"{r_v88['p50_us']:.2f}",
            "v89_hotswap_us": f"{r_v89['p50_us']:.2f}",
            "v89_p95_us": f"{r_v89['p95_us']:.2f}",
            "oracle_us": f"{r_ora['p50_us']:.2f}",
            "v89_vs_v87": f"{r_v87['p50_us']/r_v89['p50_us']:.2f}",
            "v89_vs_naive": f"{r_naive['p50_us']/r_v89['p50_us']:.2f}",
            "v89_regret_pct": f"{100.0*(r_v89['p50_us']-r_ora['p50_us'])/r_ora['p50_us']:.2f}",
            "layout_swaps": r_v89["layout_swaps"],
            "hotswap_us": f"{r_v89['hotswap_p50_us']:.2f}",
            "v89_ckpt_bytes": r_v89["ckpt_bytes"],
            "oracle_match": int(r_v89["digest"] == ora_digest),
        })

    with open(csv_stream, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_stream[0].keys()))
        wr.writeheader()
        wr.writerows(rows_stream)

    sha_single = hashlib.sha256(open(csv_single, "rb").read()).hexdigest()[:12]
    sha_stream = hashlib.sha256(open(csv_stream, "rb").read()).hexdigest()[:12]

    return {
        "oracle_mismatches": oracle_mismatches,
        "stream_mismatches": stream_mismatches,
        "geomeans": {k: gm(v) for k, v in pol_times.items()},
        "med_regrets": {k: float(np.median(v)) for k, v in pol_regs.items()},
        "max_regrets": {k: float(np.max(v)) for k, v in pol_regs.items()},
        "csv_single_sha12": sha_single,
        "csv_stream_sha12": sha_stream,
        "rows_single": rows_single,
        "rows_stream": rows_stream,
    }


if __name__ == "__main__":
    s = run_experiment()
    g = s["geomeans"]
    mr = s["med_regrets"]
    xr = s["max_regrets"]
    print(
        f"v8.9 GNO-CONTINUOUS-PHASE-OS | single_mismatches={s['oracle_mismatches']} | "
        f"stream_mismatches={s['stream_mismatches']} | csv_single={s['csv_single_sha12']} | csv_stream={s['csv_stream_sha12']}"
    )
    print("PART A: 8 Unseen Holdout Workloads (GeoMean us | Median Regret | Max Regret)")
    for k in ("naive", "v87", "v88", "pure_gp", "phys24", "phys36", "oracle"):
        if k in mr:
            print(f"  {k:8s}: {g[k]:8.2f} us | med_reg={mr[k]:5.2f}% | max_reg={xr[k]:6.2f}% | vs_naive={g['naive']/g[k]:5.2f}x")
        else:
            print(f"  {k:8s}: {g[k]:8.2f} us | vs_naive={g['naive']/g[k]:5.2f}x")
    print("-" * 124)
    for r in s["rows_single"]:
        print(
            f"{r['workload']:33s} | v88={r['v88_us']:>6s}({r['v88_reg_pct']:>5s}%) | "
            f"pureGP={r['pure_gp_us']:>6s}({r['pure_gp_reg_pct']:>6s}%) | "
            f"phys24={r['phys24_us']:>6s}({r['phys24_reg_pct']:>5s}%) | "
            f"phys36={r['phys36_us']:>6s}({r['phys36_reg_pct']:>5s}%) [{r['phys36_cfg']}] | "
            f"ora={r['oracle_us']:>6s} [{r['oracle_cfg']}]"
        )
    print("-" * 124)
    print("PART B: Multi-Phase Non-Stationary OS Streams with Atomic Hot-Swap")
    for r in s["rows_stream"]:
        print(
            f"{r['stream']:30s} | ph={r['phases']} | naive={r['naive_us']:>8s} | v87={r['v87_static_us']:>7s} | "
            f"v88={r['v88_hotswap_us']:>7s} | v89={r['v89_hotswap_us']:>7s} (p95={r['v89_p95_us']:>7s}) | "
            f"ora={r['oracle_us']:>7s} | v89/v87={r['v89_vs_v87']}x | v89/naive={r['v89_vs_naive']}x | "
            f"reg={r['v89_regret_pct']}% | swaps={r['layout_swaps']}"
        )
