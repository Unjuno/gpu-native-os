// gno_v84_mat_compose.wgsl
// Target: WebGPU WGSL 1.0, exact split-32-bit mod-2^64 8-vector batched SpMV.
// Each u64 is stored as little-endian vec2<u32>(lo, hi).
// Dispatch: dispatchWorkgroups((num_rows + 31u) / 32u, 1u, 1u).

struct Params {
    num_rows: u32,
    num_cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> row_ptr: array<u32>;
@group(0) @binding(2) var<storage, read> col_idx: array<u32>;
@group(0) @binding(3) var<storage, read> vals: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> x: array<vec2<u32>>;      // [num_cols * 8]
@group(0) @binding(5) var<storage, read_write> y: array<vec2<u32>>; // [num_rows * 8]

fn add_u64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    let hi = a.y + b.y + carry;
    return vec2<u32>(lo, hi);
}

fn mul_u64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let a0 = a.x & 0xFFFFu;
    let a1 = a.x >> 16u;
    let b0 = b.x & 0xFFFFu;
    let b1 = b.x >> 16u;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | (mid << 16u);
    let hi_lo = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);

    let hi = hi_lo + a.x * b.y + a.y * b.x;
    return vec2<u32>(lo, hi);
}

@compute @workgroup_size(8, 32, 1)
fn gno_v84_spmv_batch8_u64(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let b = lid.x;
    let row = wg_id.x * 32u + lid.y;
    if (row >= params.num_rows) {
        return;
    }

    let row_start = row_ptr[row];
    let row_end = row_ptr[row + 1u];
    var acc = vec2<u32>(0u, 0u);

    for (var p = row_start; p < row_end; p += 1u) {
        let col = col_idx[p];
        let v = vals[p];
        let xv = x[col * 8u + b];
        acc = add_u64(acc, mul_u64(v, xv));
    }

    y[row * 8u + b] = acc;
}
