// GPU-Native OS v6.3 (`GNO-MAT-EVO`): Vendor-Neutral WebGPU/WGSL Sparse Delta-CSR Kernel
struct SparseEntry { row: u32, col: u32, coeff: u32, pad: u32 };

@group(0) @binding(0) var<storage, read>       entries: array<SparseEntry>;
@group(0) @binding(1) var<storage, read_write> reg_soa: array<u32>;

@compute @workgroup_size(64)
fn gno_v63_sparse_delta_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pid = gid.x;
    let n = arrayLength(&entries);
    for (var i: u32 = 0u; i < n; i = i + 1u) {
        let e = entries[i];
        let src = reg_soa[e.col * 64u + pid];
        reg_soa[e.row * 64u + pid] = reg_soa[e.row * 64u + pid] + src * e.coeff;
    }
}
