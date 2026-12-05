# GPU-Native OS v3.5 — Persistent Disk Images (`GNO-FSIMG` Cold-Boot + SHA-256 Integrity) & In-OS Source Editor

v3.5 closes the persistence gap so developers can edit `.gnoc` source files inside the OS (`edit` / `head`), compile `/bin/*` executables (`cc`), save a bitmask-compacted `GNOI` disk image (`save_img`), shut down, and **cold-boot a brand-new OS instance directly from disk (`--image my_gpu_os.gnoi` / `load_img`)** with 100% bit-exact VFS restoration and SHA-256 corruption rejection.

## Developer Quickstart

```bash
# 1. Run the cold-boot persistence + in-OS editor + 3-stage DAG demo & export PNG
python3 -m experiments.v35.cli --demo --save-png experiments/v35/gno_v35_terminal.png

# 2. Boot interactively with a persistent disk image
python3 -m experiments.v35.cli --interactive --image my_gpu_os.gnoi

# 3. Run full cold-boot + corruption-rejection verification & 15-repeat benchmarks
python3 experiments/v35/experiment.py

# 4. Run all 26 CI regression suites (v0.5 through v3.5)
python3 -m unittest discover -s tests -v

# 5. Compile the unified v3.5 SM70+ CUDA megakernel (with warp-cooperative GDS compaction)
nvcc -O3 -arch=sm_70 -c experiments/v35/gno_v35_megakernel.cu -o gno_v35_megakernel.o
```

## Verification & Benchmarks (H / T / D / C / U)

- **Environment**: `Intel(R) Xeon(R) 6985P-C` (AVX-512), `Linux-6.12.105+-x86_64`, Python `3.11.2`, `gcc 12.2.0`, CPU affinity `[0]`, 15 interleaved repeats, `physical_gpu_ready = false`.
- **Raw Data**: [`measurements-v35.csv`](./measurements-v35.csv)

### H1 — Bit-Exact Cold-Boot Restoration & SHA-256 Tamper Rejection (CONFIRMED)
- Cold-booting a brand-new `GnoV30NativeKernel` from `save_sparse_image` restored the exact pre-shutdown VFS SHA-256 (`21c725aa72a2`), preserved edited `/home/scorer.gnoc` and compiled `/bin/s3_custom`, and immediately executed `dag_n /bin/s1 /bin/s2 /bin/s3_custom 65536`.
- Flipping 1 bit in the serialized `GNOI` image was cleanly rejected via SHA-256 verification.
- Full CI regression (`test_v05`–`test_v35`): **26/26 PASS** (`71.875s`).

### H2 — Bitmask-Compacted Sparse Disk Image vs Raw Full Dump (CONFIRMED, 15 repeats P50)

| Image Format | Image Size (Bytes) | Size Reduction | Save + SHA-256 + Cold-Boot Load P50 |
|---|---:|---:|---:|
| `raw_save_load` (`GNOR` full VFS dump) | `145,676 B` | `0.0%` | `178.97 µs` |
| `sparse_save_load` (`GNOI` active-mask compacted) | **`5,980 B`** | **`-95.9%` (`24.4×` smaller)** | **`165.63 µs`** (`1.08×` faster) |

### U — Explicit Limitations
- `physical_gpu_ready = false`: physical GPUDirect Storage (GDS) NVMe throughput of `gno_vfs_compact_image_cuda` and real NVIDIA GPU `nvcc` metrics remain **UNCERTAIN** and open for community benchmarking.
