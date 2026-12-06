# GPU-Native OS v3.9: Zero-Copy Flat-SoA Networking Dataplane (`GNO-NET`)

## Hypothesis (H)
- **H1 (Flat-SoA Branchless SIMD + Multi-SM Packet Rate)**: On `1,048,576` mixed realistic packets (4-rule stateless ACL + DDoS SYN-flood filter + 5-tuple RSS flow-hash), `GNO-NET` Flat-SoA branchless AVX-512 execution (`soa_predicated_mp`, 2 workers) will exceed **`1,000 Mpps`** and target **`>= 10×`** speedup over traditional branching `sk_buff`-style AoS (`aos_scalar_branch`).
- **H2 (Multi-Core Scaling)**: `soa_predicated_mp` (2T) will scale **`>= 1.6×`** over `soa_predicated_1t` (1T) on `1,048,576` packets.
- **H3 (Bit-Exact Packet Classification & RSS Hash)**: All counters (`allow_cnt`, `drop_cnt`, `redir_cnt`, `allow_bytes`, `flow_xor`) across all 3 engines will match an independent pure-Python scalar packet oracle (`eval_net_python_oracle`) 100% bit-for-bit.

## Testbed (T)
- **CPU**: `Intel(R) Xeon(R) 6985P-C` (AVX-512, 2 online cores `[0, 1]`)
- **Compiler**: `gcc 12.2.0` (`-O3 -march=native -std=c11 -pthread -fPIC -shared`)
- **Methodology**: 15 interleaved repeats per mode (`aos_scalar_branch`, `soa_predicated_1t`, `soa_predicated_mp`), `1,048,576` packets/run (`20.97 MiB` Flat-SoA working set vs `33.55 MiB` AoS).
- **Hardware Status**: `physical_gpu_ready = false` (CPU emulation; SM70+ CUDA kernel emitted in `gno_v39_net_megakernel.cu`).

## Data (D)
Raw per-repeat measurements: `measurements-v39.csv` (SHA-256 prefix: `9a26523784cc`).

| Dataplane Mode | Workers | P50 Elapsed | P50 Packet Rate | Speedup vs AoS | Bit-Exact vs Oracle |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `aos_scalar_branch` (`sk_buff` AoS) | `1T` | `8,293.81 µs` | `126.4 Mpps` | `1.00×` | PASS |
| `soa_predicated_1t` (Flat-SoA AVX-512) | `1T` | `1,775.68 µs` | `590.5 Mpps` | `4.67×` | PASS |
| `soa_predicated_mp` (`GNO-NET` 2T) | `2T` | **`996.21 µs`** | **`1,052.6 Mpps`** | **`8.33×`** | PASS |

- **H1 Result (MIXED — Throughput PASS, Stretch Ratio 8.33× vs 10×)**: Exceeded **`1,052.6 Mpps`** (> 1 billion packets/sec emulated) at `996.21 µs`, achieving **`8.33×`** over `aos_scalar_branch`. The `10×` stretch target was bounded by DRAM streaming bandwidth (`~21.0 GB/s` across `20.97 MiB` SoA arrays on 2 Xeon cores).
- **H2 Result (PASS)**: **`1.78×`** multi-core scaling (`1,775.68 µs -> 996.21 µs`).
- **H3 Result (PASS)**: 100% bit-exact match with `eval_net_python_oracle` (`ALLOW=488,476`, `DROP=248,819`, `REDIRECT=311,281`, `flow_xor=0x67a0997e`).

## First-Principles Debugging & Optimization Notes
1. **32-Bit L1d-Tiled AVX-512 Vectorization**: Mixing a `uint64_t allow_bytes` accumulator and ternary `?:` inside the inner packet loop initially blocked GCC AVX-512 vectorization (`5,493 µs`, `190.9 Mpps`). Converting to a 256-packet L1d tile with 32-bit tile accumulators and bitmask predicates (`0u - is_allow`) unlocked full 16-lane AVX-512 (`1,444–1,775 µs`, `3.1×–3.8×` faster on 1 core).
2. **Spin-Thread Oversubscription Fix**: Eagerly spawning idle busy-spin worker threads in inherited subsystems (`v38` + `v39`) caused 3 spinning threads on 2 cores, triggering 4 ms Linux CFS preemption stalls (`0.56×` scaling). Switching subsystem `__init__` to lazy 1-worker init immediately restored clean **`1.78×`** 2-core scaling (`1,052.6 Mpps`).

## Conclusions (C) & Uncertainties (U)
- **C**: Replacing `sk_buff` AoS descriptors and branching firewall logic with 64B-aligned Flat-SoA rings and branchless 32-bit L1d-tiled SIMD surpasses **1.05 billion packets/sec** on 2 CPU cores with zero packet copies and bit-exact telemetry.
- **U (`physical_gpu_ready = false`)**: `gno_v39_net_megakernel.cu` (SHA-256 prefix: `851a21469701`) targets SM70+ GPUDirect RDMA NIC rings; physical `nvcc` compilation, PCIe/NVLink DMA latency, and real NIC/HBM line-rate throughput remain UNCERTAIN until profiled on physical GPU+RDMA hardware.
