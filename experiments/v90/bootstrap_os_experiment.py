"""GPU-Native OS v9.0 (`GNO-SELF-BOOTSTRAPPING-OS`)
Autonomous Closed-Loop Self-Bootstrapping GPU-Native OS:
  1. Part A — Cold-Boot Lifecycle (B_offline = 0):
     Boots with ZERO offline training data into a safe initial execution mode,
     measures its own real execution telemetry, and updates a Physics-Prior +
     Online LCB Residual GP compiler across a 12-phase streaming OS lifecycle.
     Compares: Naive, v8.7 static, Cold-Boot Pure-ML GP (ablation), Cold-Boot
     Physics-LCB OS, Warm-Online Physics-LCB OS, and per-phase 64-config Oracle.
  2. Part B — Unseen Scale-Shift Extrapolation (N=128, L=16; never seen in v8.9 Train):
     Evaluates Frozen Offline v8.9 vs. Online Self-Adapting v9.0 (zero-shot +
     online closed-loop adaptation) with 0 oracle mismatches against independent
     scalar Python oracles.
"""
import csv
import hashlib
import math
import os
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
    permute_workload,
)
from experiments.v89.continuous_phase_experiment import (
    PhysicsResidualCompiler,
    extract_continuous_features,
    physics_basis,
    pure_ml_vector,
    sample_train_budget,
)

DIR = os.path.dirname(os.path.abspath(__file__))


def analytical_cold_prior_log_cost(f: Dict[str, float], cfg: Tuple[int, int, int, int]) -> float:
    """Dimensionless first-principles cycle estimate usable at B_offline = 0 (zero data!)."""
    phi = physics_basis(f, cfg)
    compose_ops = math.expm1(phi[0])
    spmm_ops = math.expm1(phi[1])
    tile_oh = math.expm1(phi[2])
    pack_cost = math.expm1(phi[4])
    ckpt_tr = math.expm1(phi[5])
    est_cycles = (
        8.0 * compose_ops
        + 1.0 * spmm_ops
        + 12.0 * tile_oh
        + 2.5 * pack_cost
        + 2.0 * ckpt_tr
        + 1e4
    )
    return math.log(est_cycles)


class OnlinePhysicsBootstrapOS:
    """Self-bootstrapping OS compiler anchored on analytical first-principles prior + online LCB GP."""

    def __init__(
        self,
        initial_samples: List[Tuple[Dict[str, float], Tuple[int, int, int, int], float]] = None,
        beta_lcb: float = 0.25,
        min_fit: int = 3,
        ridge_alpha: float = 0.15,
        gp_ls: float = 1.6,
        gp_noise: float = 0.05,
    ):
        self.samples: List[Tuple[Dict[str, float], Tuple[int, int, int, int], float]] = (
            list(initial_samples) if initial_samples else []
        )
        self.beta_lcb = beta_lcb
        self.min_fit = min_fit
        self.ridge_alpha = ridge_alpha
        self.gp_ls = gp_ls
        self.gp_noise = gp_noise
        self._fitted = False
        self._w_ridge = None
        self._X_gp = None
        self._K_inv = None
        self._alpha_gp = None
        self._x_mean = None
        self._x_std = None
        if len(self.samples) >= self.min_fit:
            self._refit()

    def _refit(self):
        Phi = np.vstack([physics_basis(f, cfg) for f, cfg, _ in self.samples])
        y = np.array([math.log(max(1e-6, us)) for _, _, us in self.samples], dtype=np.float64)
        y_prior = np.array([analytical_cold_prior_log_cost(f, cfg) for f, cfg, _ in self.samples], dtype=np.float64)
        y_adj = y - y_prior
        reg = np.eye(Phi.shape[1]) * self.ridge_alpha
        reg[-1, -1] = 1e-6
        self._w_ridge = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y_adj)
        res = y_adj - Phi @ self._w_ridge

        Z = np.vstack([pure_ml_vector(f, cfg) for f, cfg, _ in self.samples])
        self._x_mean = Z.mean(axis=0)
        self._x_std = np.where(Z.std(axis=0) > 1e-8, Z.std(axis=0), 1.0)
        Zn = (Z - self._x_mean) / self._x_std
        self._X_gp = Zn

        sq = np.sum((Zn[:, None, :] - Zn[None, :, :]) ** 2, axis=-1)
        K = np.exp(-0.5 * sq / (self.gp_ls ** 2)) + self.gp_noise * np.eye(len(self.samples))
        self._K_inv = np.linalg.inv(K)
        self._alpha_gp = self._K_inv @ res
        self._fitted = True

    def observe(self, f: Dict[str, float], cfg: Tuple[int, int, int, int], measured_us: float):
        self.samples.append((f, cfg, measured_us))
        if len(self.samples) >= self.min_fit:
            self._refit()

    def select_config(self, f: Dict[str, float], explore: bool = True) -> Tuple[int, int, int, int]:
        if not self._fitted:
            return min(ALL_CONFIGS, key=lambda c: analytical_cold_prior_log_cost(f, c))

        beta = self.beta_lcb / math.sqrt(1.0 + 0.25 * len(self.samples)) if explore else 0.0
        best_cfg = None
        best_score = float("inf")
        for cfg in ALL_CONFIGS:
            prior = analytical_cold_prior_log_cost(f, cfg)
            phi = physics_basis(f, cfg)
            mu = prior + float(phi @ self._w_ridge)
            z = (pure_ml_vector(f, cfg) - self._x_mean) / self._x_std
            sq = np.sum((self._X_gp - z[None, :]) ** 2, axis=-1)
            k_star = np.exp(-0.5 * sq / (self.gp_ls ** 2))
            mu += float(k_star @ self._alpha_gp)
            var = max(0.0, 1.0 - float(k_star @ (self._K_inv @ k_star)))
            score = mu - beta * math.sqrt(var)
            if score < best_score:
                best_score = score
                best_cfg = cfg
        return best_cfg


class OnlinePureMLBootstrapOS:
    """Ablation: Cold-boot Pure-ML GP online learner with NO physics prior."""

    def __init__(self, beta_lcb: float = 0.5, gp_ls: float = 1.8, gp_noise: float = 0.05):
        self.samples: List[Tuple[Dict[str, float], Tuple[int, int, int, int], float]] = []
        self.beta_lcb = beta_lcb
        self.gp_ls = gp_ls
        self.gp_noise = gp_noise
        self._fitted = False
        self._y_mean = 0.0
        self._X_gp = None
        self._K_inv = None
        self._alpha_gp = None
        self._x_mean = None
        self._x_std = None

    def _refit(self):
        Z = np.vstack([pure_ml_vector(f, cfg) for f, cfg, _ in self.samples])
        y = np.array([math.log(max(1e-6, us)) for _, _, us in self.samples], dtype=np.float64)
        self._y_mean = float(y.mean())
        self._x_mean = Z.mean(axis=0)
        self._x_std = np.where(Z.std(axis=0) > 1e-8, Z.std(axis=0), 1.0)
        Zn = (Z - self._x_mean) / self._x_std
        self._X_gp = Zn
        sq = np.sum((Zn[:, None, :] - Zn[None, :, :]) ** 2, axis=-1)
        K = np.exp(-0.5 * sq / (self.gp_ls ** 2)) + self.gp_noise * np.eye(len(self.samples))
        self._K_inv = np.linalg.inv(K)
        self._alpha_gp = self._K_inv @ (y - self._y_mean)
        self._fitted = True

    def observe(self, f: Dict[str, float], cfg: Tuple[int, int, int, int], measured_us: float):
        self.samples.append((f, cfg, measured_us))
        if len(self.samples) >= 3:
            self._refit()

    def select_config(self, f: Dict[str, float], explore: bool = True) -> Tuple[int, int, int, int]:
        cold_probes = [(1, 64, 1, 1), (8, 32, 1, 1), (4, 64, 1, 1)]
        if len(self.samples) < len(cold_probes):
            return cold_probes[len(self.samples)]
        beta = self.beta_lcb / math.sqrt(1.0 + 0.25 * len(self.samples)) if explore else 0.0
        best_cfg = None
        best_score = float("inf")
        for cfg in ALL_CONFIGS:
            z = (pure_ml_vector(f, cfg) - self._x_mean) / self._x_std
            sq = np.sum((self._X_gp - z[None, :]) ** 2, axis=-1)
            k_star = np.exp(-0.5 * sq / (self.gp_ls ** 2))
            mu = self._y_mean + float(k_star @ self._alpha_gp)
            var = max(0.0, 1.0 - float(k_star @ (self._K_inv @ k_star)))
            score = mu - beta * math.sqrt(var)
            if score < best_score:
                best_score = score
                best_cfg = cfg
        return best_cfg


LIFECYCLE_PHASES: List[Tuple[ArchWorkload, bool, int]] = [
    (ArchWorkload("boot_p01_bdiag_pmpt", "stream", 64, 8, "block_diag", 8, 512, 0.25, 6, 8, 0.50, 9501), True, 101),
    (ArchWorkload("boot_p02_er_fillin_trap", "stream", 64, 8, "erdos_renyi", 6, 128, 0.85, 3, 6, 0.50, 9502), False, 0),
    (ArchWorkload("boot_p03_band_abort", "stream", 64, 8, "banded", 2, 512, 0.25, 7, 8, 0.75, 9503), False, 0),
    (ArchWorkload("boot_p04_bdiag_cold", "stream", 64, 8, "block_diag", 8, 256, 0.90, 1, 4, 0.00, 9504), False, 0),
    (ArchWorkload("boot_p05_band_bw4", "stream", 64, 8, "banded", 4, 256, 0.50, 4, 6, 0.50, 9505), False, 0),
    (ArchWorkload("boot_p06_er_high_reuse", "stream", 64, 8, "erdos_renyi", 7, 256, 0.50, 5, 8, 0.60, 9506), False, 0),
    (ArchWorkload("boot_p07_bdiag_swiss", "stream", 80, 8, "block_diag", 8, 512, 0.22, 6, 8, 0.55, 9507), False, 0),
    (ArchWorkload("boot_p08_band_bw5", "stream", 64, 8, "banded", 5, 384, 0.35, 5, 8, 0.50, 9508), False, 0),
    (ArchWorkload("boot_p09_bdiag_pmpt2", "stream", 80, 8, "block_diag", 8, 640, 0.20, 6, 8, 0.50, 9509), True, 202),
    (ArchWorkload("boot_p10_er_cold_neg", "stream", 64, 8, "erdos_renyi", 6, 64, 0.90, 2, 4, 0.50, 9510), False, 0),
    (ArchWorkload("boot_p11_band_bw3", "stream", 64, 8, "banded", 3, 512, 0.30, 6, 8, 0.65, 9511), False, 0),
    (ArchWorkload("boot_p12_bdiag_large", "stream", 80, 8, "block_diag", 8, 512, 0.25, 7, 8, 0.50, 9512), True, 303),
]

SCALE_SHIFT_SPECS: List[Tuple[ArchWorkload, bool, int]] = [
    (ArchWorkload("scale_n128_l16_bdiag_pmpt", "scale", 128, 16, "block_diag", 8, 512, 0.25, 5, 8, 0.50, 9601), True, 501),
    (ArchWorkload("scale_n128_l16_er_trap", "scale", 128, 16, "erdos_renyi", 6, 128, 0.80, 2, 6, 0.50, 9602), False, 0),
    (ArchWorkload("scale_n128_l16_band_bw3", "scale", 128, 16, "banded", 3, 384, 0.30, 5, 8, 0.60, 9603), False, 0),
    (ArchWorkload("scale_n128_l16_neg_cold_bw5", "scale", 128, 16, "banded", 5, 192, 0.85, 2, 4, 0.25, 9604), False, 0),
]


def run_experiment(
    csv_lifecycle: str = os.path.join(DIR, "cold-bootstrap-lifecycle-v90.csv"),
    csv_scale: str = os.path.join(DIR, "scale-shift-extrap-v90.csv"),
) -> Dict:
    lib87 = ensure_lib_v87()
    oracle_mismatches = 0

    def gm(vals: List[float]) -> float:
        return math.exp(sum(math.log(max(1e-9, v)) for v in vals) / len(vals))

    train_items = []
    train_table: Dict[str, Dict[Tuple[int, int, int, int], float]] = {}
    for sp in V88_SPECS:
        if sp.wl.split != "train":
            continue
        wb = build_workload(sp.wl)
        cf = extract_continuous_features(wb)
        train_items.append({"wb": wb, "cfeats": cf})
        nm = wb["w"].name
        train_table[nm] = {}
        for cfg in ALL_CONFIGS:
            train_table[nm][cfg] = eval_cfg_c(lib87, wb, cfg, trials=2)["p50_us"]

    train_all_score = {c: gm([train_table[x["wb"]["w"].name][c] for x in train_items]) for c in ALL_CONFIGS}
    v87_cfg, _ = run_optimizer("surrogate_gp_ei", lambda c: train_all_score[c], budget=16, seed=880)

    samples_b36 = sample_train_budget(train_items, train_table, budget=36, seed=890)
    v89_frozen = PhysicsResidualCompiler()
    v89_frozen.fit(samples_b36)

    cold_pure_ml = OnlinePureMLBootstrapOS()
    cold_phys_os = OnlinePhysicsBootstrapOS(initial_samples=None)
    warm_phys_os = OnlinePhysicsBootstrapOS(initial_samples=samples_b36)
    naive_cfg = (1, 8, 0, 0)

    rows_lc = []
    cum = {k: 0.0 for k in ("naive", "v87", "v89_frozen", "cold_ml", "cold_phys", "warm_phys", "oracle")}
    regs_lc = {k: [] for k in ("v87", "v89_frozen", "cold_ml", "cold_phys", "warm_phys")}

    for idx, (wl, do_perm, pseed) in enumerate(LIFECYCLE_PHASES, start=1):
        wb = build_workload(wl)
        if do_perm:
            wb = permute_workload(wb, pseed)
        cf = extract_continuous_features(wb)

        ph_tbl = {}
        digests = set()
        for cfg in ALL_CONFIGS:
            r = eval_cfg_c(lib87, wb, cfg, trials=2)
            ph_tbl[cfg] = r["p50_us"]
            digests.add(r["digest"])
        if len(digests) != 1:
            oracle_mismatches += 1
        if idx in (1, 2):
            if python_arch_oracle(wb) != next(iter(digests)):
                oracle_mismatches += 1

        ora_cfg = min(ALL_CONFIGS, key=lambda c: ph_tbl[c])
        c_v89 = v89_frozen.select_config(cf)
        c_cml = cold_pure_ml.select_config(cf, explore=True)
        c_cph = cold_phys_os.select_config(cf, explore=True)
        c_wph = warm_phys_os.select_config(cf, explore=True)

        cold_pure_ml.observe(cf, c_cml, ph_tbl[c_cml])
        cold_phys_os.observe(cf, c_cph, ph_tbl[c_cph])
        warm_phys_os.observe(cf, c_wph, ph_tbl[c_wph])

        us = {
            "naive": ph_tbl[naive_cfg],
            "v87": ph_tbl[v87_cfg],
            "v89_frozen": ph_tbl[c_v89],
            "cold_ml": ph_tbl[c_cml],
            "cold_phys": ph_tbl[c_cph],
            "warm_phys": ph_tbl[c_wph],
            "oracle": ph_tbl[ora_cfg],
        }
        for k, v in us.items():
            cum[k] += v
        for k in regs_lc:
            regs_lc[k].append(100.0 * (us[k] - us["oracle"]) / us["oracle"])

        rows_lc.append({
            "phase_idx": idx,
            "workload": wl.name,
            "naive_us": f"{us['naive']:.2f}",
            "v87_us": f"{us['v87']:.2f}",
            "v89_frozen_us": f"{us['v89_frozen']:.2f}",
            "cold_ml_us": f"{us['cold_ml']:.2f}",
            "cold_ml_reg_pct": f"{regs_lc['cold_ml'][-1]:.2f}",
            "cold_phys_cfg": f"d{c_cph[0]}_t{c_cph[1]}_c{c_cph[2]}_u{c_cph[3]}",
            "cold_phys_us": f"{us['cold_phys']:.2f}",
            "cold_phys_reg_pct": f"{regs_lc['cold_phys'][-1]:.2f}",
            "warm_phys_us": f"{us['warm_phys']:.2f}",
            "warm_phys_reg_pct": f"{regs_lc['warm_phys'][-1]:.2f}",
            "oracle_us": f"{us['oracle']:.2f}",
        })

    with open(csv_lifecycle, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_lc[0].keys()))
        wr.writeheader()
        wr.writerows(rows_lc)

    rows_sc = []
    sc_times = {k: [] for k in ("naive", "v87", "v89_frozen", "cold_phys", "warm_phys", "oracle")}
    sc_regs = {k: [] for k in ("v87", "v89_frozen", "cold_phys", "warm_phys")}

    for idx, (wl, do_perm, pseed) in enumerate(SCALE_SHIFT_SPECS, start=1):
        wb = build_workload(wl)
        if do_perm:
            wb = permute_workload(wb, pseed)
        cf = extract_continuous_features(wb)

        ph_tbl = {}
        digests = set()
        for cfg in ALL_CONFIGS:
            r = eval_cfg_c(lib87, wb, cfg, trials=2)
            ph_tbl[cfg] = r["p50_us"]
            digests.add(r["digest"])
        if len(digests) != 1:
            oracle_mismatches += 1
        if idx == 2:
            if python_arch_oracle(wb) != next(iter(digests)):
                oracle_mismatches += 1

        ora_cfg = min(ALL_CONFIGS, key=lambda c: ph_tbl[c])
        c_v89 = v89_frozen.select_config(cf)
        c_cph = cold_phys_os.select_config(cf, explore=False)
        c_wph = warm_phys_os.select_config(cf, explore=True)
        cold_phys_os.observe(cf, c_cph, ph_tbl[c_cph])
        warm_phys_os.observe(cf, c_wph, ph_tbl[c_wph])

        us = {
            "naive": ph_tbl[naive_cfg],
            "v87": ph_tbl[v87_cfg],
            "v89_frozen": ph_tbl[c_v89],
            "cold_phys": ph_tbl[c_cph],
            "warm_phys": ph_tbl[c_wph],
            "oracle": ph_tbl[ora_cfg],
        }
        for k, v in us.items():
            sc_times[k].append(v)
        for k in sc_regs:
            sc_regs[k].append(100.0 * (us[k] - us["oracle"]) / us["oracle"])

        rows_sc.append({
            "workload": wl.name,
            "naive_us": f"{us['naive']:.2f}",
            "v87_us": f"{us['v87']:.2f}",
            "v89_frozen_us": f"{us['v89_frozen']:.2f}",
            "v89_frozen_reg_pct": f"{sc_regs['v89_frozen'][-1]:.2f}",
            "cold_phys_us": f"{us['cold_phys']:.2f}",
            "cold_phys_reg_pct": f"{sc_regs['cold_phys'][-1]:.2f}",
            "warm_phys_cfg": f"d{c_wph[0]}_t{c_wph[1]}_c{c_wph[2]}_u{c_wph[3]}",
            "warm_phys_us": f"{us['warm_phys']:.2f}",
            "warm_phys_reg_pct": f"{sc_regs['warm_phys'][-1]:.2f}",
            "oracle_cfg": f"d{ora_cfg[0]}_t{ora_cfg[1]}_c{ora_cfg[2]}_u{ora_cfg[3]}",
            "oracle_us": f"{us['oracle']:.2f}",
        })

    with open(csv_scale, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_sc[0].keys()))
        wr.writeheader()
        wr.writerows(rows_sc)

    sha_lc = hashlib.sha256(open(csv_lifecycle, "rb").read()).hexdigest()[:12]
    sha_sc = hashlib.sha256(open(csv_scale, "rb").read()).hexdigest()[:12]
    sha_cu = hashlib.sha256(open(os.path.join(DIR, "gno_v90_persistent_os.cu"), "rb").read()).hexdigest()[:12]

    return {
        "oracle_mismatches": oracle_mismatches,
        "lifecycle_cum_us": cum,
        "lifecycle_cum_regret_pct": {k: 100.0 * (cum[k] - cum["oracle"]) / cum["oracle"] for k in regs_lc},
        "lifecycle_max_regret_pct": {k: float(np.max(regs_lc[k])) for k in regs_lc},
        "scale_geomean_us": {k: gm(v) for k, v in sc_times.items()},
        "scale_max_regret_pct": {k: float(np.max(sc_regs[k])) for k in sc_regs},
        "csv_lc_sha12": sha_lc,
        "csv_sc_sha12": sha_sc,
        "cuda_sha12": sha_cu,
        "rows_lc": rows_lc,
        "rows_sc": rows_sc,
    }


if __name__ == "__main__":
    s = run_experiment()
    print(
        f"v9.0 GNO-SELF-BOOTSTRAPPING-OS | oracle_mismatches={s['oracle_mismatches']} | "
        f"lc_csv={s['csv_lc_sha12']} | sc_csv={s['csv_sc_sha12']} | cuda={s['cuda_sha12']}"
    )
    print("PART A: 12-Phase Cold-Boot Lifecycle (Cumulative us | Cum Regret vs Oracle | Max Phase Regret)")
    cum = s["lifecycle_cum_us"]
    creg = s["lifecycle_cum_regret_pct"]
    mreg = s["lifecycle_max_regret_pct"]
    for k in ("naive", "v87", "v89_frozen", "cold_ml", "cold_phys", "warm_phys", "oracle"):
        if k in creg:
            print(
                f"  {k:11s}: {cum[k]:9.2f} us | cum_reg={creg[k]:6.2f}% | "
                f"max_ph_reg={mreg[k]:6.2f}% | vs_naive={cum['naive']/cum[k]:5.2f}x"
            )
        else:
            print(f"  {k:11s}: {cum[k]:9.2f} us | vs_naive={cum['naive']/cum[k]:5.2f}x")
    print("-" * 120)
    print("PART B: Unseen Scale-Shift Extrapolation (N=128, L=16; GeoMean us | Max Regret)")
    sg = s["scale_geomean_us"]
    sx = s["scale_max_regret_pct"]
    for k in ("naive", "v87", "v89_frozen", "cold_phys", "warm_phys", "oracle"):
        if k in sx:
            print(f"  {k:11s}: {sg[k]:9.2f} us | max_reg={sx[k]:6.2f}% | vs_naive={sg['naive']/sg[k]:5.2f}x")
        else:
            print(f"  {k:11s}: {sg[k]:9.2f} us | vs_naive={sg['naive']/sg[k]:5.2f}x")
    for r in s["rows_sc"]:
        print(
            f"  {r['workload']:28s} | v89_frz={r['v89_frozen_us']:>8s}({r['v89_frozen_reg_pct']:>6s}%) | "
            f"cold_phys={r['cold_phys_us']:>8s}({r['cold_phys_reg_pct']:>5s}%) | "
            f"warm_phys={r['warm_phys_us']:>8s}({r['warm_phys_reg_pct']:>5s}%) [{r['warm_phys_cfg']}] | "
            f"ora={r['oracle_us']:>8s} [{r['oracle_cfg']}]"
        )
