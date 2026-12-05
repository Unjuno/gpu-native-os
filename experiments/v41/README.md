# GPU-Native OS v4.1: In-Kernel Self-Hosting Shell & Syscall Dispatch Ring (`GNO-SELF`)

## Hypothesis (H)
- **H1 (Zero-Host-Roundtrip Self-Hosting Speedup)**: Executing a `1,000`-command mixed OS shell batch (`write`, `cat`, `echo`, `ls`, `sync`, `rm`) inside the native in-kernel `GNO-SELF` flat command ring (`inkernel_c11_selfhost`) will eliminate all host Python parsing and `ctypes` FFI round-trips, targeting **`>= 20×`** speedup over `host_python_shell`.
- **H2 (Sub-Microsecond Per-Command Syscall Latency)**: `inkernel_c11_selfhost` will achieve **`< 0.50 µs/cmd`** (`> 2.0 M cmds/s`) end-to-end including FNV-1a opcode lexing, VFS lookup/mutation, and sparse dirty-mask sync.
- **H3 (Bit-Exact VFS & Transcript Equivalence)**: `inkernel_c11_selfhost`, `host_python_shell`, and an independent pure-Python reference model (`PySelfHostOracle`) will produce 100% identical `cmds_executed`, `file_count`, `sync_count`, and `out_hash`.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (`gcc 12.2.0 -O3 -march=native -std=c11 -fPIC -shared`)
- **Methodology**: 15 interleaved repeats per mode (`host_python_shell` vs `inkernel_c11_selfhost`), `1,000` mixed OS shell commands per run.
- **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ CUDA kernel emitted in `gno_v41_selfhost_megakernel.cu`).

## Data (D)
Raw per-repeat measurements: `measurements-v41.csv` (SHA-256 prefix: `58b5592359a5`).

| Execution Mode | P50 Total (1,000 cmds) | Latency / Cmd | Throughput | Speedup | Oracle Exact |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `host_python_shell` (Python lex + FFI) | `415.71 µs` | `0.4157 µs/cmd` | `2.40 M cmds/s` | `1.00×` | PASS |
| `inkernel_c11_selfhost` (`GNO-SELF`) | **`35.53 µs`** | **`0.0355 µs/cmd`** (`35.5 ns`) | **`28.15 M cmds/s`** | **`11.70×`** | PASS |

- **H1 Result (MIXED — 11.70× vs 20× stretch)**: Achieved **`11.70×`** speedup; the `20×` stretch target was not met because the minimal `host_python_shell` baseline already bypassed TTY rendering (`0.4157 µs/cmd` on Xeon 6985P-C).
- **H2 Result (PASS)**: **`0.0355 µs/cmd` (`35.5 ns/cmd`, `28.15 M syscalls/s`)** — **14× faster** than the `0.50 µs/cmd` target.
- **H3 Result (PASS)**: 100% bit-exact vs `PySelfHostOracle` (`cmds=1000`, `files=8`, `syncs=100`, `out_hash=0xc55dd33b`).

## Conclusions (C) & Uncertainties (U)
- **C**: Moving shell lexing and syscall dispatch into a flat GPU-friendly `GnoCmdRing` with O(1) FNV-1a opcode hashing achieves **35.5 nanoseconds per OS command (`28.15 M cmds/s`)** with zero host pointers and zero per-command FFI round-trips.
- **U (`physical_gpu_ready = false`)**: `gno_v41_selfhost_megakernel.cu` (SHA-256 prefix: `85472079276a`) targets SM70+ persistent control-warp execution; physical GPU `nvcc` compilation and HBM string-scan latency remain UNCERTAIN until executed on physical GPU hardware.
