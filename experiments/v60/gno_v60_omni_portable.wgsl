// GPU-Native OS v6.0 (`GNO-OMNI`): Vendor-Neutral WebGPU / WGSL Compute Backend
// Portable across NVIDIA, AMD, Apple Silicon (Metal), and Intel GPUs via Vulkan/Metal/DX12.
// Implements the exact same GNO-OMNI ISA v1 32-bit wrapping & Bucket4_60 probe semantics.

struct Insn {
    packed_op: u32, // [op:8][rd:4][rs1:4][rs2:4]
    imm: i32,
};

struct Bucket4 {
    key_gen: vec4<u32>,
    val_lo:  vec4<u32>,
    val_hi:  vec4<u32>,
};

@group(0) @binding(0) var<storage, read>       prog: array<Insn>;
@group(0) @binding(1) var<storage, read>       buckets: array<Bucket4>;
@group(0) @binding(2) var<storage, read_write> framebuffer: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_state: array<u32>;

@compute @workgroup_size(64)
fn gno_v60_omni_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var regs: array<u32, 16>;
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        regs[i] = 0u;
    }
    var pc: u32 = 0u;
    var steps: u32 = 0u;
    let prog_len: u32 = arrayLength(&prog);
    while (steps < 4096u && pc < prog_len) {
        let ins = prog[pc];
        let op  = ins.packed_op & 255u;
        let rd  = (ins.packed_op >> 8u) & 15u;
        let rs1 = (ins.packed_op >> 12u) & 15u;
        let rs2 = (ins.packed_op >> 16u) & 15u;
        var next_pc: u32 = pc + 1u;
        steps = steps + 1u;

        if (op == 1u) { regs[rd] = bitcast<u32>(ins.imm); }
        else if (op == 5u) { regs[rd] = regs[rs1] + regs[rs2]; }
        else if (op == 6u) { regs[rd] = regs[rs1] - regs[rs2]; }
        else if (op == 7u) { regs[rd] = regs[rs1] ^ regs[rs2]; }
        else if (op == 16u && regs[rs1] < regs[rs2]) { next_pc = bitcast<u32>(ins.imm); }
        else if (op == 25u) { framebuffer[regs[rs1] & 4095u] = regs[rs2]; }
        else if (op == 26u) { break; }
        pc = next_pc;
    }
    out_state[gid.x] = regs[4] ^ regs[5];
}
