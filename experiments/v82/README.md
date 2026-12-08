# GPU-Native OS v8.2 (`GNO-MAT-COMPOSE-SPLIT`)

## Overview
`v8.2` investigates **exact $\mathbb{Z}/2^{64}\mathbb{Z}$ algebraic matrix operator composition and splitting** ($T_L \cdots T_1 x$ applied across $K$ state vectors/actors). It implements:
1. **Exact Gustavson SpGEMM with Zero-Divisor Pruning** (`experiments/v82/gno_v82_compose.c`): enforces the $\mathbb{Z}/2^{64}\mathbb{Z}$ zero-cancellation invariant (e.g., $2^{32} \cdot 2^{32} \equiv 0 \pmod{2^{64}} \implies$ pruned from CSR `nnz`).
2. **AVX-512DQ 8-Vector Batched SpMV** (`gno_v82_spmv_batch8`): contiguous `vpmullq` (`_mm512_mullo_epi64`) over row-major `[N][K_pad]` state batches with exact scalar tail lanes.
3. **4 Equivalent Granularities**: `stepwise_spmv`, `block_split_d2`, `block_split_d4`, and `eager_full_compose`.
4. **SymPy Symbolic Ring-Associativity Proof**: verifies $(T_L \cdots T_1)x - T_L(\cdots(T_1 x)) \equiv 0$ over $\mathbb{Z}$ (hence exact mod $2^{64}$).
5. **`auto_reuse_crossover` ($O(1)$ Calibrated Selector)**: blends banded (linear) and random (exponential) fill-in recurrences with 4 NNLS-fitted hardware cost parameters on a compact **Train** grid, then freezes and evaluates on a **strictly disjoint Unseen Holdout Suite**.

---

## Mandatory Research Record (H / T / D / C / U)

- **H (Hypotheses)**
  - **H1 (Bit-Exact Algebraic Equivalence & Zero-Divisor Soundness)**: All 4 granularities (`stepwise_spmv`, `block_split_d2`, `block_split_d4`, `eager_full_compose`) produce bit-identical mod-$2^{64}$ digests across adversarial edge values ($\{0, 1, 2^{32}, 2^{63}-1, 2^{63}, 2^{64}-1\}$) and non-multiple-of-8 tail batches (`K ∈ {1, 7, 9}`), and zero-divisor products ($2^{32}\cdot 2^{32}$) prune to `composed_nnz == 0`.
  - **H2 (Honest Negative Regimes for Both Extremes)**: `eager_full_compose` catastrophically loses on cold single/few-shot (`Neg-A`) and unstructured fill-in traps (`Neg-B`), whereas `stepwise_spmv` loses on high-reuse block-diagonal chains (`Neg-C`).
  - **H3 (Unseen Holdout Dominance)**: Freezing NNLS parameters calibrated only on Train (`N ∈ {64, 128}`) and evaluating on strictly disjoint Unseen Holdout (`N ∈ {160, 192, 196}`, unseen topologies `os_reg_pipeline`, `stencil_2d_torus`) achieves median regret `<= 5%`, `0` catastrophic mispredictions, and strictly beats every static policy in geometric mean latency.

- **T (Methodology & Test Environment)**
  - **Host CPU**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`)
  - **Compiler / Runtime**: `gcc -O3 -march=native -shared -fPIC`, `Python 3.11.2`, `numpy 2.1.3`, `sympy`, `physical_gpu_ready = false`
  - **Train Grid (Calibration Only)**: 6 workloads (`N ∈ {64, 128}`, `L ∈ {8, 16}`, `K ∈ {1, 8, 32, 64, 256}`, `banded`, `block_diag`, `erdos_renyi`, seeds `8201`–`8206`).
  - **Unseen Holdout Suite (Frozen Model)**: 6 disjoint workloads (`N ∈ {160, 192, 196}`, `L ∈ {8, 12, 16, 24}`, `K ∈ {2, 48, 64, 128, 256, 512}`, seeds `8251`–`8256`), `5` trials × `2` inner repeats per cell.

- **D (Verified Results & Raw CSV Checksum)**
  - **Artifacts**: `experiments/v82/mat-compose-v82.csv` (SHA-256: `b9ea99d7058f`)
  - **Formal & Functional Verification**: SymPy symbolic ring-associativity `6 / 6` identities `PROVED`; `0` bit-exact mismatches across all unit tests, zero-divisor cancellation tests, and holdout workloads.
  - **Unseen Holdout Geometric Mean Latency**:
    - **`auto_reuse_crossover`**: **`160.70 µs`** (Median Regret: **`0.0%`**, Max Regret: **`15.3%`**, `0` catastrophic mispredictions)
    - `stepwise_spmv`: `194.56 µs` (`1.21×` slower than `auto`)
    - `block_split_d2`: `325.60 µs` (`2.03×` slower than `auto`)
    - `block_split_d4`: `689.40 µs` (`4.29×` slower than `auto`)
    - `eager_full_compose`: `1,404.73 µs` (`8.74×` slower than `auto`)
  - **Unseen Holdout Per-Workload Breakdown (P50 µs)**:
    | Unseen Holdout Workload | `(N, L, K)` | `stepwise` | `split_d2` | `split_d4` | `eager` | Oracle Best | `auto` Pick | Regret |
    | --- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
    | `holdout_negA_cold_shots` | `(192,12,2)` | **`38.6`** | `92.0` | `166.1` | `438.1` (`11.35×` worse) | `stepwise` | `stepwise` | `0.0%` |
    | `holdout_negB_fillin_trap` | `(192,8,128)` | **`238.1`** | `949.1` | `3,152.7` | `6,885.1` (`28.92×` worse) | `stepwise` | `stepwise` | `0.0%` |
    | `holdout_negC_high_reuse_bdiag` | `(160,24,512)` | `1,982.1` (`3.63×` worse) | `1,630.0` | `1,111.9` | **`546.0`** | `eager` | `eager` | `0.0%` |
    | `holdout_midD_split_sweetspot` | `(192,16,48)` | **`115.0`** | `171.7` | `234.3` | `465.0` | `stepwise` | `stepwise` | `0.0%` |
    | `holdout_os_reg_pipeline` | `(192,12,256)` | **`226.9`** | `261.6` | `569.3` | `2,659.6` | `stepwise` | `split_d2` | `15.3%` |
    | `holdout_stencil_2d_torus` | `(196,12,64)` | **`114.0`** | `186.3` | `1,382.5` | `3,772.2` | `stepwise` | `stepwise` | `0.0%` |

- **C (Conclusions & Honest Findings)**
  - **H1, H2, H3 Confirmed**: `auto_reuse_crossover` achieves **`0.0%` median regret** (`5/6` exact hits on unseen holdout), completely avoids both the `28.92×` Erdős–Rényi fill-in trap (`Neg-B`) and the `11.35×` cold-shot penalty (`Neg-A`), and captures the full `3.63×` speedup of `eager_full_compose` on high-reuse block-diagonal chains (`Neg-C`), beating all 4 static policies in geometric mean (`160.7 µs` vs `194.6`–`1,404.7 µs`).
  - **Honest Observation**: On `holdout_os_reg_pipeline`, `auto` picked `block_split_d2` (`15.3%` regret) because permutation+tap operators have low diagonal locality $\lambda$ yet bounded degree-2 fill-in; adding a row-degree variance feature in future work could close that remaining 15% gap.

- **U (Uncertainties & Limitations)**
  - Timings reflect CPU/AVX-512DQ execution (`physical_gpu_ready = false`). On physical GPUs, higher kernel launch overhead shifts the crossover $K^*$ downward (making `block_split_d2/d4` and `eager_full_compose` win at smaller $K$), which requires re-fitting the 4 NNLS cost constants on target GPU hardware.
