# GPU-Native OS v8.0 (`GNO-V8-RELEASE-HARNESS`)

## Overview
`v8.0` consolidates the entire 19-milestone `v6.1` → `v7.9` GPU-Native OS research stack into a single reproducible **Release Verification & Physical GPU Readiness Harness** (`experiments/v80/gpu_harness.py`). It performs strict hardware honesty probing (`physical_gpu_ready`), audits all 19 version directories, unit tests, C/CUDA/WGSL/SMT-LIB2 artifacts, and raw CSV logs, generates SHA-256 integrity manifests (`manifest-v80.json`, `scorecard-v80.csv`), and automatically compiles CUDA `.cu` kernels to PTX via `nvcc -ptx` whenever a physical NVIDIA GPU + CUDA toolkit is present.

---

## Mandatory Research Record (H / T / D / C / U)

- **H (Hypotheses)**
  - **H1 (Cross-Version Integrity)**: Every milestone from `v6.1` through `v7.9` (19 versions) has an intact experiment directory, `README.md`, raw CSV benchmark/verification log(s), and passing unit test module, with all 6 GPU/formal artifacts (CUDA `.cu`, WebGPU `.wgsl`, SMT-LIB2 `.smt2`) verified by deterministic SHA-256 checksums.
  - **H2 (Strict Hardware Honesty)**: In a CPU-only container without `nvcc` and `nvidia-smi`, `probe_hardware()` must deterministically report `physical_gpu_ready = false` and `nvcc_ptx_verified = 0` for all CUDA artifacts—never fabricating GPU execution or PTX compilation.
  - **H3 (Zero-Regression Full Stack)**: Running the entire unit test suite `tests/test_v61.py` .. `tests/test_v80.py` passes `37/37` tests bit-exactly with zero oracle mismatches.

- **T (Methodology & Test Environment)**
  - **Host CPU**: `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `avx512f`, `avx512dq`, `avx512bw`, `avx512vl`)
  - **OS / Toolchain**: `Linux-6.12.105+-x86_64-with-glibc2.36`, `/usr/bin/gcc`, `Python 3.11.2`, `numpy 2.1.3`, `sympy`
  - **GPU / External Provers**: `nvcc = false`, `nvidia-smi = false`, `physical_gpu_ready = false`, `z3 = false`, `cvc5 = false`, `lean = false`
  - **Commands**:
    ```bash
    PYTHONPATH=. python3 -m unittest tests/test_v61.py tests/test_v62.py tests/test_v63.py tests/test_v64.py tests/test_v65.py tests/test_v66.py tests/test_v67.py tests/test_v68.py tests/test_v69.py tests/test_v70.py tests/test_v71.py tests/test_v72.py tests/test_v73.py tests/test_v74.py tests/test_v75.py tests/test_v76.py tests/test_v77.py tests/test_v78.py tests/test_v79.py tests/test_v80.py -v
    PYTHONPATH=. python3 -m experiments.v80.gpu_harness
    ```

- **D (Verified Data & Integrity Checksums)**
  - **Unit Tests**: `37 / 37` PASS (`10.610s`, `0` oracle mismatches across all `v6.1`–`v8.0` tests).
  - **Coverage**: `19 / 19` historical milestones (`v61`–`v79`) verified with `has_dir=1`, `has_readme=1`, `has_unit_test=1`, and raw `csv_logs >= 1`.
  - **Generated Artifacts**:
    - `experiments/v80/manifest-v80.json`: SHA-256 `52a564fd850a`
    - `experiments/v80/scorecard-v80.csv`: SHA-256 `06074a5c122c`
  - **Audited GPU & Formal Artifacts**:
    | Artifact | Kind | Path | Present | SHA-256 (12) | `nvcc_ptx_verified` (CPU container) |
    | --- | --- | --- | :---: | :---: | :---: |
    | `v65_cuda_xactor_ipc` | `cuda` | `experiments/v65/gno_v65_xactor_ipc.cu` | 1 | `5420ed3e926c` | 0 |
    | `v70_smtlib2_obligations` | `smtlib2` | `experiments/v70/gno_v70_obligations.smt2` | 1 | `06c3a8de791f` | 0 |
    | `v72_cuda_bsr8` | `cuda` | `experiments/v72/gno_v72_bsr8_kernel.cu` | 1 | `ef2b7e651830` | 0 |
    | `v72_wgsl_bsr8` | `wgsl` | `experiments/v72/gno_v72_bsr8_kernel.wgsl` | 1 | `74518302ee15` | 0 |
    | `v79_cuda_prefix_compact` | `cuda` | `experiments/v79/gno_v79_prefix_compact.cu` | 1 | `09ced28051e7` | 0 |
    | `v79_wgsl_prefix_compact` | `wgsl` | `experiments/v79/gno_v79_prefix_compact.wgsl` | 1 | `bb9f0a1c5a71` | 0 |

- **C (Conclusions)**
  - **H1, H2, H3 Confirmed**: The full `v6.1`–`v8.0` stack is reproducible, self-auditing, and passes `37/37` bit-exact unit and formal verification tests in `10.610s` on CPU/AVX-512DQ.
  - **End-to-End Highlights Across `v7.0`–`v7.9`**:
    - **Formal Verification (`v7.0`)**: `132` fusion proof cases (`28` mutant counterexamples), `20,736` exhaustive Wavefront OCC graphs, `174`-state SPSC ring BFS, and 3-block `QF_BV` SMT-LIB2 obligations.
    - **Hierarchical Sparse + BSR-8×8 + Delta-BSC-8×8 (`v7.1`–`v7.3`)**: Up to `727.7×` vs dense GEMV on idle sparse ticks (`v7.1`), `44.89×` Dense / `2.85×` CSR on structured block-sparse workloads (`v7.2`), and `200.6×` Dense with `-87.7%` checkpoint bytes under `25%` transactional aborts (`v7.3`).
    - **Cost-Floor SLA Batching (`v7.4`–`v7.6`)**: Cured v7.5's blind AIMD burst-floor regression (`36.1% → 11.1%` violations on `sla_12us`; `1.4%` violations and `1.08 µs` P95 on `sla_2us`; `10.11×` throughput vs `B=1` on unseen 5-phase holdout).
    - **Self-Booting Microkernel (`v7.7`)**: `716.13×` speedup over POSIX reference OS (`89.93 µs` vs `64,401.70 µs`), `0` mallocs vs `864`, `0` mutex ops vs `8,480`, `23/23` stale capability rejections, `0` digest mismatches.
    - **Dynamic Pointer & Order-Preserving Stream Compaction (`v7.8`–`v7.9`)**: `80.37×` vs heap pointer-chasing (`v7.8`) and `7.95×` vs bitmap-only with `0` unnecessary moves under pure churn + strict `order_preserved=1` (`v7.9`).

- **U (Uncertainties, Limitations & Physical GPU Next Steps)**
  - **Physical GPU Execution (`physical_gpu_ready = false`)**: All runtime latency/throughput numbers across `v6.1`–`v7.9` are CPU/AVX-512DQ emulated measurements. None of the CUDA `.cu` kernels (`v65`, `v72`, `v79`) or WebGPU `.wgsl` shaders (`v72`, `v79`) have been executed on physical GPU hardware in this environment.
  - **External SMT/Theorem Prover Discharge**: `z3`, `cvc5`, and `lean` are absent in this container; `experiments/v70/gno_v70_obligations.smt2` is verified well-formed and ready for external solver discharge via `z3 experiments/v70/gno_v70_obligations.smt2`.
  - **Running on a Physical GPU Host**:
    ```bash
    # 1. Verify hardware probe flips physical_gpu_ready=True and compiles all .cu kernels to PTX
    PYTHONPATH=. python3 -m experiments.v80.gpu_harness
    # 2. Discharge formal SMT-LIB2 obligations (if z3 is installed)
    z3 experiments/v70/gno_v70_obligations.smt2
    ```
