// =============================================================================
// gno_v61_uni_kernel.wgsl
// GPU-Native OS v6.1 (`GNO-UNI`): Cross-Vendor WebGPU / WGSL Compute Kernel
//
// Portability target: NVIDIA, AMD, Apple Silicon, Intel, and Browser WebGPU.
// Implements the exact GNO-ISA v2 bytecode VM + Unified Capability Arena Fabric
// (capability checks, direct framebuffer plot, unified tensor MAC) using 32-bit
// paired word emulation where WGSL lacks native u64.
//
// NOTE: physical_gpu_ready = false (not yet executed on physical WebGPU device).
// =============================================================================

struct CapEntry {
    cap_id  : u32,
    perms   : u32,
    gen_tag : u32,
    revoked : u32,
};

struct InsnWord {
    lo : u32, // imm32
    hi : u32, // [31:24]=op, [23:20]=rd, [19:16]=rs1, [15:12]=rs2, [11:0]=cap_id
};

@group(0) @binding(0) var<storage, read>       prog_insns : array<InsnWord>;
@group(0) @binding(1) var<storage, read_write> caps       : array<CapEntry>;
@group(0) @binding(2) var<storage, read_write> fb_pixels  : array<u32>;
@group(0) @binding(3) var<storage, read>       tensor_a   : array<u32>;
@group(0) @binding(4) var<storage, read>       tensor_b   : array<u32>;
@group(0) @binding(5) var<storage, read_write> out_hashes : array<u32>;

const OP_MOVI       : u32 = 0x01u;
const OP_ADD        : u32 = 0x02u;
const OP_SUB        : u32 = 0x03u;
const OP_MUL        : u32 = 0x04u;
const OP_XOR        : u32 = 0x05u;
const OP_CAP_REVOKE : u32 = 0x32u;
const OP_FB_PLOT    : u32 = 0x40u;
const OP_TENSOR_MAC : u32 = 0x50u;
const OP_HALT       : u32 = 0xFFu;

const CAP_FB        : u32 = 8u;
const CAP_TENSOR    : u32 = 16u;
const FB_MASK       : u32 = 4095u;
const TENSOR_MASK   : u32 = 4095u;

fn mix32(x_in: u32) -> u32 {
    var x = x_in + 0x9E3779B9u;
    x = (x ^ (x >> 16u)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13u)) * 0xC2B2AE35u;
    return x ^ (x >> 16u);
}

@compute @workgroup_size(64)
fn gno_v61_uni_main(@builtin(global_invocation_id) gid : vec3<u32>) {
    var regs : array<u32, 16>;
    for (var r: u32 = 0u; r < 16u; r = r + 1u) {
        regs[r] = 0u;
    }

    let n_insns = arrayLength(&prog_insns);
    let n_caps  = arrayLength(&caps);
    var state_xor : u32 = 0u;

    for (var pc: u32 = 0u; pc < n_insns; pc = pc + 1u) {
        let w   = prog_insns[pc];
        let op  = (w.hi >> 24u) & 0xFFu;
        let rd  = (w.hi >> 20u) & 0xFu;
        let rs1 = (w.hi >> 16u) & 0xFu;
        let rs2 = (w.hi >> 12u) & 0xFu;
        let cid = w.hi & 0xFFFu;
        let imm = w.lo;

        if (op == OP_HALT) {
            break;
        } else if (op == OP_MOVI) {
            regs[rd] = imm;
        } else if (op == OP_ADD) {
            regs[rd] = regs[rs1] + regs[rs2];
        } else if (op == OP_SUB) {
            regs[rd] = regs[rs1] - regs[rs2];
        } else if (op == OP_MUL) {
            regs[rd] = regs[rs1] * regs[rs2];
        } else if (op == OP_XOR) {
            regs[rd] = regs[rs1] ^ regs[rs2];
        } else if (op == OP_FB_PLOT) {
            if (cid < n_caps && caps[cid].revoked == 0u && (caps[cid].perms & CAP_FB) != 0u) {
                let pix = regs[rs1] & FB_MASK;
                fb_pixels[pix] = regs[rs2];
                state_xor = state_xor ^ mix32(pix ^ regs[rs2]);
            }
        } else if (op == OP_TENSOR_MAC) {
            if (cid < n_caps && caps[cid].revoked == 0u && (caps[cid].perms & CAP_TENSOR) != 0u) {
                let base_i = regs[rs1] & TENSOR_MASK;
                let len = select(imm, 1u, imm == 0u);
                var acc = regs[rd];
                let bias = regs[rs2];
                for (var j: u32 = 0u; j < len; j = j + 1u) {
                    let idx = (base_i + j) & TENSOR_MASK;
                    acc = acc + tensor_a[idx] * tensor_b[idx] + bias;
                }
                regs[rd] = acc;
                state_xor = state_xor ^ mix32(acc ^ base_i);
            }
        } else if (op == OP_CAP_REVOKE) {
            if (cid < n_caps && gid.x == 0u) {
                caps[cid].revoked = 1u;
            }
        }
    }

    if (gid.x < arrayLength(&out_hashes)) {
        out_hashes[gid.x] = state_xor;
    }
}
