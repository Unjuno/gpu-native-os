# GPU-Native OS v7.9 (`GNO-PREFIX-COMPACT-GPU`) — Order-Preserving Prefix-Sum Stream Compaction, Scan-to-Churn Adaptive Arena & CUDA/WGSL Codegen

> **Hardware Honesty (`physical_gpu_ready = false`)**: All CPU timings ran on `Intel(R) Xeon(R) 6985P-C` (`x86_64`, 2 online vCPUs, `gcc -O3 -march=native`, `AVX-512DQ` active, Python `3.11.2`). Reference CUDA (`gno_v79_prefix_compact.cu`, `__ballot_sync` + `__popc`) and WebGPU WGSL (`gno_v79_prefix_compact.wgsl`, workgroup Blelloch scan) kernels are emitted and structurally verified, with zero fabricated GPU timings.

## Motivation (Directly From v7.8 Trade-Offs)

v7.8 (`GNO-DYNAMIC-PTR-COMPACT`) proved that `swap_last_compact` beats pointer-chasing by `80.37×`, but exposed two structural limits: (1) it regressed by `1.90×` vs `bitmap_only` on write-only churn (`churn_only_0scan`), and (2) it destroys physical handle ordering (`order_preserved = 0`) and serializes on `atomicSub` under massively parallel GPU frees.

v7.9 introduces **`prefix_adaptive_v79`**:
- Defers compaction during alloc/free bursts (`0` moves when no scans occur), directly curing v7.8's write-only churn regression.
- On scan, executes a 2-pass **64-bit word-popcount exclusive prefix-sum stream compaction** into 64B-aligned dense AVX-512DQ SoA buffers, preserving **strict ascending handle order (`order_preserved = 1`)** and mapping 1-to-1 to GPU warp/workgroup stream compaction.

## H / T / D / C / U Scientific Record

### H — Falsifiable Hypotheses
- **H1 (`churn_only_0scan`)**: `prefix_adaptive_v79` performs `0` compaction moves and beats `swap_last_v78` cleanly while tracking `bitmap_only`.
- **H2 (`frag25_heavy_scan` & `frag50_mixed_scan`)**: `prefix_adaptive_v79` preserves `order_preserved = 1` (vs `0` for `swap_last_v78`), beats `bitmap_only` by `>2×–7×`, and quantifies the exact CPU cost of order-preserving compaction vs unordered `swap_last_v78`.

### T — Experimental Setup & Protocol
- `max_handles = 16,384`, `16` epochs, `repeats = 7` after warmup, `0` digest mismatches across all modes and independent Python handle-dictionary oracle.

### D — Verified Results (`prefix-compact-v79.csv`, `mismatches = 0`)

| Workload | Mode | P50 (µs) | P99 (µs) | Comp Passes | Comp Moves | Order Preserved | Bit-Exact |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `frag25_heavy_scan` | `bitmap_only` | 3,529.49 | 5,519.85 | 0 | 0 | YES | PASS |
| `frag25_heavy_scan` | `swap_last_v78` | 293.21 | 4,349.99 | 0 | 16,380 | **NO** | PASS |
| `frag25_heavy_scan` | **`prefix_adaptive_v79`** | **443.87** | 4,489.98 | 16 | 65,536 | **YES** | PASS |
| `frag50_mixed_scan` | `bitmap_only` | 3,074.68 | 3,167.45 | 0 | 0 | YES | PASS |
| `frag50_mixed_scan` | `swap_last_v78` | 629.91 | 2,492.17 | 0 | 16,382 | **NO** | PASS |
| `frag50_mixed_scan` | **`prefix_adaptive_v79`** | **1,433.50** | 6,147.10 | 16 | 131,072 | **YES** | PASS |
| `churn_only_0scan` | `bitmap_only` | 92.65 | 130.54 | 0 | 0 | YES | PASS |
| `churn_only_0scan` | `swap_last_v78` | 166.20 | 190.81 | 0 | 28,667 | **NO** | PASS |
| `churn_only_0scan` | **`prefix_adaptive_v79`** | **107.92** | **113.71** | **0** | **0** | **YES** | PASS |

- **H1 Verdict — PASS**: On `churn_only_0scan`, `prefix_adaptive_v79` performs `0` passes / `0` moves (`107.92 µs`), beating `swap_last_v78` (`166.20 µs`) by **`1.54×`**.
- **H2 Verdict — PASS (with honest CPU cost quantification)**: `prefix_adaptive_v79` preserves strict ascending handle order (`ord=1`) and beats `bitmap_only` by **`7.95×`** on `frag25_heavy_scan` and **`2.14×`** on `frag50_mixed_scan`. Honestly, on single-threaded CPU, rebuilding the dense buffer on each epoch's first scan costs `1.51×–2.28×` vs unordered `swap_last_v78` — quantifying the exact price of deterministic order preservation on CPU before GPU parallel execution.

### C — Honest Counter-Hypotheses & Scope Limits
- On single-core CPU with frequent interleaved churn+scan and no ordering requirement, `swap_last_v78` remains faster; `prefix_adaptive_v79` is preferred whenever deterministic handle order, zero write-only churn overhead, or massively parallel GPU compaction (`__ballot_sync` / Blelloch scan) is required.

### U — Checksums & Reproducibility
- Unit tests (`test_v61.py`..`test_v79.py`): **36 / 36 PASS** (`26.310s`).
- Artifact SHA-256 (12-hex prefix):
  - `experiments/v79/prefix-compact-v79.csv`: `5c8612f658ee`
  - `experiments/v79/gno_v79_prefix_compact.cu`: `09ced28051e7`
  - `experiments/v79/gno_v79_prefix_compact.wgsl`: `bb9f0a1c5a71`
