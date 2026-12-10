/* =========================================================================
 * Lazy-Allocated Compiled Block & Multi-Block Affine Cycle Descriptors
 * ========================================================================= */
#define GNO_V90_MAX_SEGMENTS 16u

typedef struct {
    uint8_t   is_fused;
    uint8_t   use_dense;
    uint8_t   has_scc;
    uint32_t  start;
    uint32_t  count;
    Mat64    *mat;
    Csr64    *csr;
    SccPlan90 scc;
} CompiledSeg;

typedef struct {
    uint32_t    n_segs;
    CompiledSeg segs[GNO_V90_MAX_SEGMENTS];
    uint8_t     pure_affine;
    uint8_t     has_mem_op;
    uint8_t     has_load_op;
    uint8_t     has_store_op;
    uint64_t    dirty_mask;
    uint64_t    read_mask;
    Mat64      *full_mat;
    uint8_t     is_cycle_entry;
    uint8_t     cycle_len;
    uint8_t     cycle_blocks[GNO_V90_MAX_CYCLE_LEN];
    uint32_t    cycle_exit_pc;
    uint32_t    cycle_cond_reg;
    uint32_t    cycle_instr_sum;
    uint8_t     powers_ready;
    uint8_t     powers_scc_mode;
    Mat64      *M_cycle;
    Mat64      *P_dense;
    Csr64      *P_csr;
    SccPlan90  *P_scc;
    uint32_t    powers_bits;
} CompiledBlock;

static void free_compiled_blocks(CompiledBlock *cblocks, uint32_t n_blocks) {
    if (!cblocks) return;
    for (uint32_t k = 0u; k < n_blocks; k++) {
        for (uint32_t s = 0u; s < cblocks[k].n_segs; s++) {
            free(cblocks[k].segs[s].mat);
            free(cblocks[k].segs[s].csr);
            free_scc_plan(&cblocks[k].segs[s].scc);
        }
        free(cblocks[k].full_mat);
        free(cblocks[k].M_cycle);
        free(cblocks[k].P_dense);
        free(cblocks[k].P_csr);
        if (cblocks[k].P_scc) {
            for (uint32_t p = 0u; p < cblocks[k].powers_bits; p++) {
                free_scc_plan(&cblocks[k].P_scc[p]);
            }
            free(cblocks[k].P_scc);
        }
    }
    free(cblocks);
}

static void compile_block(
    const GnoV90Instr *instrs,
    const GnoV90BlockDesc *blk,
    const GnoV90Policy *pol,
    int use_scc_ir,
    CompiledBlock *cb,
    uint32_t *max_amp_seen,
    uint32_t *max_act_dim_seen
) {
    memset(cb, 0, sizeof(*cb));
    cb->pure_affine = 1u;
    uint32_t off = blk->instr_offset;
    uint32_t n = blk->n_instr;

    for (uint32_t i = 0u; i < n; i++) {
        const GnoV90Instr *ins = &instrs[off + i];
        if (!is_affine_op(ins->op)) cb->pure_affine = 0u;
        if (ins->op == GNO_V90_OP_LOAD_IND) {
            cb->has_mem_op = 1u;
            cb->has_load_op = 1u;
            if (ins->dst < GNO_V90_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V90_DIM) cb->read_mask |= (1ULL << ins->src);
        } else if (ins->op == GNO_V90_OP_STORE_IND ||
                   ins->op == GNO_V90_OP_ATOMIC_ADD_IND ||
                   ins->op == GNO_V90_OP_ATOMIC_XOR_IND) {
            cb->has_mem_op = 1u;
            cb->has_store_op = 1u;
            if (ins->dst < GNO_V90_DIM) cb->read_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V90_DIM) cb->read_mask |= (1ULL << ins->src);
        } else {
            if (ins->dst < GNO_V90_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->op == GNO_V90_OP_SWAP && ins->src < GNO_V90_CONST_LANE) {
                cb->dirty_mask |= (1ULL << ins->src);
                cb->read_mask |= (1ULL << ins->src) | (1ULL << ins->dst);
            } else {
                if (ins->src < GNO_V90_DIM) cb->read_mask |= (1ULL << ins->src);
                if (ins->op != GNO_V90_OP_MOV && ins->op != GNO_V90_OP_LOADI && ins->dst < GNO_V90_DIM) {
                    cb->read_mask |= (1ULL << ins->dst);
                }
            }
        }
    }
    if (blk->term_kind == GNO_V90_TERM_LOOP_DEC && blk->cond_reg < GNO_V90_CONST_LANE) {
        cb->dirty_mask |= (1ULL << blk->cond_reg);
        cb->read_mask |= (1ULL << blk->cond_reg);
    } else if ((blk->term_kind == GNO_V90_TERM_BRANCH_BIT || blk->term_kind == GNO_V90_TERM_BRANCH_LT) &&
               blk->cond_reg < GNO_V90_DIM) {
        cb->read_mask |= (1ULL << blk->cond_reg);
    }

    uint32_t i = 0u;
    while (i < n && cb->n_segs < GNO_V90_MAX_SEGMENTS) {
        if (!is_affine_op(instrs[off + i].op)) {
            uint32_t st = i;
            while (i < n && !is_affine_op(instrs[off + i].op)) i++;
            CompiledSeg *seg = &cb->segs[cb->n_segs++];
            seg->is_fused = 0u;
            seg->start = off + st;
            seg->count = i - st;
            continue;
        }
        uint32_t st = i;
        uint64_t seg_dirty = 0ULL;
        while (i < n && is_affine_op(instrs[off + i].op)) {
            const GnoV90Instr *ins = &instrs[off + i];
            if (ins->dst < GNO_V90_CONST_LANE) seg_dirty |= (1ULL << ins->dst);
            if (ins->op == GNO_V90_OP_SWAP && ins->src < GNO_V90_CONST_LANE) seg_dirty |= (1ULL << ins->src);
            i++;
        }
        uint32_t K = i - st;
        uint32_t r = popcnt64(seg_dirty);
        CompiledSeg *seg = &cb->segs[cb->n_segs++];
        seg->start = off + st;
        seg->count = K;

        if (K >= pol->min_blk_instr_for_fuse && (r * r <= 2u * K)) {
            Mat64 *tmp_m = (Mat64 *)malloc(sizeof(Mat64));
            if (tmp_m) {
                mat64_identity(tmp_m);
                for (uint32_t j = 0u; j < K; j++) mat64_apply_affine_instr(tmp_m, &instrs[off + st + j]);
                if (use_scc_ir) {
                    if (build_scc_plan_from_mat64(tmp_m, &seg->scc) == 0) {
                        seg->has_scc = 1u;
                        seg->is_fused = 1u;
                        if (seg->scc.gather_amp_milli > *max_amp_seen) *max_amp_seen = seg->scc.gather_amp_milli;
                        if (seg->scc.d_dirty > *max_act_dim_seen) *max_act_dim_seen = seg->scc.d_dirty;
                    }
                    free(tmp_m);
                } else {
                    seg->mat = tmp_m;
                    seg->csr = (Csr64 *)malloc(sizeof(Csr64));
                    if (seg->csr) {
                        mat64_to_csr(seg->mat, seg->csr);
                        uint32_t dens = (seg->csr->nnz_non_id * 1000u) / (GNO_V90_CONST_LANE * GNO_V90_DIM);
                        seg->use_dense = (dens >= pol->density_thresh_permille) ? 1u : 0u;
                        seg->is_fused = 1u;
                    } else {
                        free(seg->mat); seg->mat = NULL;
                        seg->is_fused = 0u;
                    }
                }
            }
        } else {
            seg->is_fused = 0u;
        }
    }
}

static void detect_multiblock_affine_cycles(
    const GnoV90Instr *instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledBlock *cblocks
) {
    for (uint32_t k0 = 0u; k0 < n_blocks; k0++) {
        if (!cblocks[k0].pure_affine || cblocks[k0].has_mem_op) continue;
        uint8_t chain[GNO_V90_MAX_CYCLE_LEN];
        uint32_t visited_mask = 0u;
        uint32_t cur = k0;
        uint32_t len = 0u;
        uint32_t instr_sum = 0u;
        int valid = 0;

        while (len < GNO_V90_MAX_CYCLE_LEN) {
            if (cur >= n_blocks || (visited_mask & (1u << cur))) break;
            if (!cblocks[cur].pure_affine || cblocks[cur].has_mem_op) break;
            visited_mask |= (1u << cur);
            chain[len++] = (uint8_t)cur;
            instr_sum += blocks[cur].n_instr;

            const GnoV90BlockDesc *b = &blocks[cur];
            if (b->term_kind == GNO_V90_TERM_JUMP) {
                cur = b->target_true;
            } else if (b->term_kind == GNO_V90_TERM_LOOP_DEC &&
                       b->target_true == k0 &&
                       b->cond_reg < GNO_V90_CONST_LANE) {
                valid = 1;
                break;
            } else {
                break;
            }
        }
        if (!valid) continue;

        uint32_t tail_blk = chain[len - 1u];
        uint32_t creg = blocks[tail_blk].cond_reg;

        int creg_clobbered = 0;
        for (uint32_t idx = 0u; idx < len; idx++) {
            uint32_t bk = chain[idx];
            uint32_t off = blocks[bk].instr_offset;
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                const GnoV90Instr *ins = &instrs[off + j];
                if (ins->dst == creg || (ins->op == GNO_V90_OP_SWAP && ins->src == creg)) {
                    creg_clobbered = 1;
                    break;
                }
            }
            if (creg_clobbered) break;
        }
        if (creg_clobbered) continue;

        Mat64 *M_cyc = (Mat64 *)malloc(sizeof(Mat64));
        if (!M_cyc) continue;
        mat64_identity(M_cyc);
        for (uint32_t idx = 0u; idx < len; idx++) {
            uint32_t bk = chain[idx];
            uint32_t off = blocks[bk].instr_offset;
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                mat64_apply_affine_instr(M_cyc, &instrs[off + j]);
            }
        }

        cblocks[k0].is_cycle_entry = 1u;
        cblocks[k0].cycle_len = (uint8_t)len;
        for (uint32_t idx = 0u; idx < len; idx++) cblocks[k0].cycle_blocks[idx] = chain[idx];
        cblocks[k0].cycle_exit_pc = blocks[tail_blk].target_false;
        cblocks[k0].cycle_cond_reg = creg;
        cblocks[k0].cycle_instr_sum = instr_sum;
        cblocks[k0].M_cycle = M_cyc;
    }
}

static void ensure_cycle_powers(
    CompiledBlock *cb,
    uint32_t max_bits,
    int use_scc_ir,
    uint32_t *max_amp_seen,
    uint32_t *max_act_dim_seen
) {
    if (cb->powers_ready || !cb->M_cycle) return;
    if (max_bits > GNO_V90_MAX_POWERS) max_bits = GNO_V90_MAX_POWERS;
    if (max_bits == 0u) max_bits = 1u;

    if (use_scc_ir) {
        /* Active-subspace compact dyadic squaring O(d_act^3) instead of O(64^3)! */
        uint64_t act_mask = 0ULL;
        for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) {
            int is_id = 1;
            for (uint32_t c = 0u; c < GNO_V90_DIM; c++) {
                uint64_t v = cb->M_cycle->a[r][c];
                if ((c == r && v != 1ULL) || (c != r && v != 0ULL)) is_id = 0;
            }
            if (!is_id) {
                act_mask |= (1ULL << r);
                for (uint32_t c = 0u; c < GNO_V90_CONST_LANE; c++) {
                    if (cb->M_cycle->a[r][c] != 0ULL) act_mask |= (1ULL << c);
                }
            }
        }
        uint8_t act_regs[GNO_V90_DIM];
        uint32_t d_act = 0u;
        uint64_t am = act_mask;
        while (am) {
            uint32_t r = (uint32_t)__builtin_ctzll(am);
            am &= am - 1ULL;
            act_regs[d_act++] = (uint8_t)r;
        }

        cb->P_scc = (SccPlan90 *)calloc(max_bits, sizeof(SccPlan90));
        if (!cb->P_scc) return;
        Mat64 cur_m = *cb->M_cycle;
        Mat64 nxt_m;
        for (uint32_t p = 0u; p < max_bits; p++) {
            if (build_scc_plan_from_mat64(&cur_m, &cb->P_scc[p]) != 0) {
                for (uint32_t q = 0u; q < p; q++) free_scc_plan(&cb->P_scc[q]);
                free(cb->P_scc); cb->P_scc = NULL;
                return;
            }
            if (cb->P_scc[p].gather_amp_milli > *max_amp_seen) *max_amp_seen = cb->P_scc[p].gather_amp_milli;
            if (cb->P_scc[p].d_dirty > *max_act_dim_seen) *max_act_dim_seen = cb->P_scc[p].d_dirty;
            if (p + 1u < max_bits) {
                compact_square_mat64(&cur_m, &nxt_m, act_regs, d_act);
                cur_m = nxt_m;
            }
        }
        cb->powers_bits = max_bits;
        cb->powers_scc_mode = 1u;
        cb->powers_ready = 1u;
    } else {
        cb->P_dense = (Mat64 *)malloc(sizeof(Mat64) * GNO_V90_MAX_POWERS);
        cb->P_csr   = (Csr64 *)malloc(sizeof(Csr64) * GNO_V90_MAX_POWERS);
        if (!cb->P_dense || !cb->P_csr) {
            free(cb->P_dense); free(cb->P_csr);
            cb->P_dense = NULL; cb->P_csr = NULL;
            return;
        }
        cb->P_dense[0] = *cb->M_cycle;
        mat64_to_csr(&cb->P_dense[0], &cb->P_csr[0]);
        for (uint32_t p = 1u; p < max_bits; p++) {
            mat64_mul(&cb->P_dense[p - 1u], &cb->P_dense[p - 1u], &cb->P_dense[p]);
            mat64_to_csr(&cb->P_dense[p], &cb->P_csr[p]);
        }
        cb->powers_bits = max_bits;
        cb->powers_scc_mode = 0u;
        cb->powers_ready = 1u;
    }
}

/* =========================================================================
 * Scalar Single-Context Direct Execution
 * ========================================================================= */
static inline void exec_instr_reg_direct(
    const GnoV90Instr *ins,
    uint64_t *reg,
    uint64_t *mem,
    uint32_t mem_mask,
    uint64_t *mem_ops
) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    if (ins->op == GNO_V90_OP_LOAD_IND) {
        if (src < GNO_V90_DIM) {
            uint32_t addr = (uint32_t)((reg[src] + ins->imm) & (uint64_t)mem_mask);
            uint64_t val = mem[addr];
            if (dst < GNO_V90_CONST_LANE) reg[dst] = val;
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V90_OP_STORE_IND) {
        if (dst < GNO_V90_DIM && src < GNO_V90_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask);
            mem[addr] = reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V90_OP_ATOMIC_ADD_IND) {
        if (dst < GNO_V90_DIM && src < GNO_V90_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask);
            mem[addr] += reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V90_OP_ATOMIC_XOR_IND) {
        if (dst < GNO_V90_DIM && src < GNO_V90_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask);
            mem[addr] ^= reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (dst >= GNO_V90_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V90_OP_MOV:     if (src < GNO_V90_DIM) reg[dst] = reg[src]; break;
        case GNO_V90_OP_ADD:     if (src < GNO_V90_DIM) reg[dst] += reg[src]; break;
        case GNO_V90_OP_SUB:     if (src < GNO_V90_DIM) reg[dst] -= reg[src]; break;
        case GNO_V90_OP_ADDI:    reg[dst] += ins->imm; break;
        case GNO_V90_OP_MULI:    reg[dst] *= ins->imm; break;
        case GNO_V90_OP_MAC:     if (src < GNO_V90_DIM) reg[dst] += ins->imm * reg[src]; break;
        case GNO_V90_OP_SWAP:
            if (src < GNO_V90_CONST_LANE && src != dst) {
                uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t;
            }
            break;
        case GNO_V90_OP_LOADI:   reg[dst] = ins->imm; break;
        case GNO_V90_OP_XOR:     if (src < GNO_V90_DIM) reg[dst] ^= reg[src]; break;
        case GNO_V90_OP_XORI:    reg[dst] ^= ins->imm; break;
        case GNO_V90_OP_AND:     if (src < GNO_V90_DIM) reg[dst] &= reg[src]; break;
        case GNO_V90_OP_ANDI:    reg[dst] &= ins->imm; break;
        case GNO_V90_OP_OR:      if (src < GNO_V90_DIM) reg[dst] |= reg[src]; break;
        case GNO_V90_OP_SHLI:    reg[dst] <<= (ins->imm & 63ULL); break;
        case GNO_V90_OP_SHRI:    reg[dst] >>= (ins->imm & 63ULL); break;
        case GNO_V90_OP_CMOV_LT: if (src < GNO_V90_DIM && reg[dst] < reg[src]) reg[dst] = reg[src]; break;
        default: break;
    }
}

static inline uint32_t eval_terminator_reg(const GnoV90BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V90_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V90_TERM_HALT:       return GNO_V90_HALT_PC;
        case GNO_V90_TERM_JUMP:       return blk->target_true;
        case GNO_V90_TERM_BRANCH_BIT: return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V90_TERM_BRANCH_LT:  return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V90_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) { reg[cr] -= 1ULL; return blk->target_true; }
            reg[cr] = 0ULL;
            return blk->target_false;
        default: return GNO_V90_HALT_PC;
    }
}

static void exec_single_context_direct(
    const GnoV90Instr *instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    uint64_t *S,
    uint32_t *pc,
    uint32_t b,
    uint32_t B,
    uint64_t *mem,
    uint32_t mem_mask,
    uint32_t start_steps,
    uint32_t max_steps,
    uint64_t *instr_execs,
    uint64_t *mem_ops
) {
    uint32_t cur_pc = pc[b];
    uint32_t steps = start_steps;
    if (cur_pc >= n_blocks || steps >= max_steps) return;
    uint64_t reg[GNO_V90_DIM];
    for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) reg[r] = S[(size_t)r * B + b];
    reg[GNO_V90_CONST_LANE] = 1ULL;

    while (cur_pc < n_blocks && steps < max_steps) {
        const GnoV90BlockDesc *blk = &blocks[cur_pc];
        uint32_t off = blk->instr_offset;
        uint32_t n = blk->n_instr;
        for (uint32_t i = 0u; i < n; i++) {
            exec_instr_reg_direct(&instrs[off + i], reg, mem, mem_mask, mem_ops);
        }
        *instr_execs += n;
        cur_pc = eval_terminator_reg(blk, reg);
        steps++;
    }
    for (uint32_t r = 0u; r < GNO_V90_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
    pc[b] = cur_pc;
}

/* =========================================================================
 * Vectorized SoA Unfused Segment Execution (Speculative TxLog)
 * ========================================================================= */
static void exec_unfused_segment_soa(
    const GnoV90Instr *instrs,
    uint32_t start,
    uint32_t count,
    uint64_t *sub_S,
    uint32_t sub_W,
    const uint64_t *mem,
    uint32_t mem_mask,
    TxLog *tx_logs,
    const uint32_t *idx_map,
    uint64_t *mem_ops
) {
    for (uint32_t k = 0u; k < count; k++) {
        const GnoV90Instr *ins = &instrs[start + k];
        uint32_t dst = ins->dst;
        uint32_t src = ins->src;
        uint64_t imm = ins->imm;

        if (ins->op == GNO_V90_OP_LOAD_IND) {
            if (src < GNO_V90_DIM) {
                const uint64_t *addr_row = sub_S + (size_t)src * sub_W;
                uint64_t *d = (dst < GNO_V90_CONST_LANE) ? (sub_S + (size_t)dst * sub_W) : NULL;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint32_t addr = (uint32_t)((addr_row[i] + imm) & (uint64_t)mem_mask);
                    uint32_t lid = idx_map ? idx_map[i] : i;
                    uint64_t val = tx_read_word(&tx_logs[lid], mem, addr);
                    if (d) d[i] = val;
                }
                *mem_ops += sub_W;
            }
            continue;
        }
        if (ins->op == GNO_V90_OP_STORE_IND ||
            ins->op == GNO_V90_OP_ATOMIC_ADD_IND ||
            ins->op == GNO_V90_OP_ATOMIC_XOR_IND) {
            if (dst < GNO_V90_DIM && src < GNO_V90_DIM) {
                const uint64_t *addr_row = sub_S + (size_t)dst * sub_W;
                const uint64_t *val_row  = sub_S + (size_t)src * sub_W;
                uint8_t op_kind = (ins->op == GNO_V90_OP_STORE_IND) ? TX_OP_STORE :
                                  (ins->op == GNO_V90_OP_ATOMIC_ADD_IND ? TX_OP_ATOMIC_ADD : TX_OP_ATOMIC_XOR);
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint32_t addr = (uint32_t)((addr_row[i] + imm) & (uint64_t)mem_mask);
                    uint32_t lid = idx_map ? idx_map[i] : i;
                    tx_append_op(&tx_logs[lid], op_kind, addr, val_row[i]);
                }
                *mem_ops += sub_W;
            }
            continue;
        }
        if (dst >= GNO_V90_CONST_LANE) continue;
        uint64_t *d = sub_S + (size_t)dst * sub_W;
        const uint64_t *s = (src < GNO_V90_DIM) ? (sub_S + (size_t)src * sub_W) : NULL;

        switch (ins->op) {
            case GNO_V90_OP_MOV:     if (s) memcpy(d, s, (size_t)sub_W * sizeof(uint64_t)); break;
            case GNO_V90_OP_ADD:     if (s) { for (uint32_t i = 0u; i < sub_W; i++) d[i] += s[i]; } break;
            case GNO_V90_OP_SUB:     if (s) { for (uint32_t i = 0u; i < sub_W; i++) d[i] -= s[i]; } break;
            case GNO_V90_OP_ADDI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] += imm; break;
            case GNO_V90_OP_MULI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] *= imm; break;
            case GNO_V90_OP_MAC:     if (s) vec_fmadd_u64(d, s, imm, sub_W); break;
            case GNO_V90_OP_SWAP:
                if (src < GNO_V90_CONST_LANE && src != dst) {
                    uint64_t *sr = sub_S + (size_t)src * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) { uint64_t t = d[i]; d[i] = sr[i]; sr[i] = t; }
                }
                break;
            case GNO_V90_OP_LOADI:   for (uint32_t i = 0u; i < sub_W; i++) d[i] = imm; break;
            case GNO_V90_OP_XOR:     if (s) { for (uint32_t i = 0u; i < sub_W; i++) d[i] ^= s[i]; } break;
            case GNO_V90_OP_XORI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] ^= imm; break;
            case GNO_V90_OP_AND:     if (s) { for (uint32_t i = 0u; i < sub_W; i++) d[i] &= s[i]; } break;
            case GNO_V90_OP_ANDI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] &= imm; break;
            case GNO_V90_OP_OR:      if (s) { for (uint32_t i = 0u; i < sub_W; i++) d[i] |= s[i]; } break;
            case GNO_V90_OP_SHLI:    { uint32_t sh = (uint32_t)(imm & 63ULL); for (uint32_t i = 0u; i < sub_W; i++) d[i] <<= sh; } break;
            case GNO_V90_OP_SHRI:    { uint32_t sh = (uint32_t)(imm & 63ULL); for (uint32_t i = 0u; i < sub_W; i++) d[i] >>= sh; } break;
            case GNO_V90_OP_CMOV_LT: if (s) { for (uint32_t i = 0u; i < sub_W; i++) if (d[i] < s[i]) d[i] = s[i]; } break;
            default: break;
        }
    }
}

static void exec_compiled_block_on_subbatch(
    const GnoV90Instr *instrs,
    const CompiledBlock *cb,
    uint64_t *sub_S,
    uint64_t *sub_tmp,
    uint32_t sub_W,
    const uint64_t *mem,
    uint32_t mem_mask,
    TxLog *tx_logs,
    const uint32_t *idx_map,
    uint64_t *mem_ops,
    uint32_t *out_scc_fused
) {
    for (uint32_t s = 0u; s < cb->n_segs; s++) {
        const CompiledSeg *seg = &cb->segs[s];
        if (seg->is_fused) {
            if (seg->has_scc) {
                apply_scc_contiguous_v90(&seg->scc, sub_S, sub_tmp, sub_W);
                (*out_scc_fused)++;
            } else if (seg->use_dense) {
                apply_dense_batch(seg->mat, sub_S, sub_tmp, sub_W);
            } else {
                apply_csr_batch(seg->csr, sub_S, sub_tmp, sub_W);
            }
        } else {
            exec_unfused_segment_soa(instrs, seg->start, seg->count, sub_S, sub_W, mem, mem_mask, tx_logs, idx_map, mem_ops);
        }
    }
}

/* =========================================================================
 * Pre-allocated Wave Workspace
 * ========================================================================= */
typedef struct {
    uint64_t *Sw;
    uint64_t *Sw_tmp;
    uint64_t *sub_S;
    uint64_t *sub_tmp;
    uint32_t *pc_w;
    uint32_t *steps_w;
    uint32_t *steps_ckpt;
    uint32_t *sorted_idx;
    uint32_t *act_idx;
    uint32_t *trip_w;
    uint32_t *active_ids;
    uint8_t  *comm_flags;
    TxLog    *tx_w;
    uint32_t *comm_wr_gen;
    uint32_t *abort_rd_gen;
    uint32_t *abort_wr_gen;
    uint8_t  *abort_wr_kind;
    uint32_t  cap_W;
} WaveWorkspace;

static int alloc_wave_workspace(WaveWorkspace *ws, uint32_t cap_W, uint32_t mem_words) {
    memset(ws, 0, sizeof(*ws));
    ws->cap_W         = cap_W;
    ws->Sw            = (uint64_t *)malloc((size_t)GNO_V90_DIM * cap_W * sizeof(uint64_t));
    ws->Sw_tmp        = (uint64_t *)malloc((size_t)GNO_V90_DIM * cap_W * sizeof(uint64_t));
    ws->sub_S         = (uint64_t *)malloc((size_t)GNO_V90_DIM * cap_W * sizeof(uint64_t));
    ws->sub_tmp       = (uint64_t *)malloc((size_t)GNO_V90_DIM * cap_W * sizeof(uint64_t));
    ws->pc_w          = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->steps_w       = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->steps_ckpt    = (uint32_t *)calloc(cap_W, sizeof(uint32_t));
    ws->sorted_idx    = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->act_idx       = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->trip_w        = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->active_ids    = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->comm_flags    = (uint8_t  *)malloc((size_t)cap_W * sizeof(uint8_t));
    ws->tx_w          = (TxLog    *)malloc((size_t)cap_W * sizeof(TxLog));
    ws->comm_wr_gen   = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    ws->abort_rd_gen  = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    ws->abort_wr_gen  = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    ws->abort_wr_kind = (uint8_t  *)calloc(mem_words, sizeof(uint8_t));
    if (!ws->Sw || !ws->Sw_tmp || !ws->sub_S || !ws->sub_tmp || !ws->pc_w || !ws->steps_w ||
        !ws->steps_ckpt || !ws->sorted_idx || !ws->act_idx || !ws->trip_w || !ws->active_ids ||
        !ws->comm_flags || !ws->tx_w || !ws->comm_wr_gen || !ws->abort_rd_gen ||
        !ws->abort_wr_gen || !ws->abort_wr_kind) {
        return -1;
    }
    return 0;
}

static void free_wave_workspace(WaveWorkspace *ws) {
    free(ws->Sw); free(ws->Sw_tmp); free(ws->sub_S); free(ws->sub_tmp);
    free(ws->pc_w); free(ws->steps_w); free(ws->steps_ckpt);
    free(ws->sorted_idx); free(ws->act_idx); free(ws->trip_w);
    free(ws->active_ids); free(ws->comm_flags); free(ws->tx_w);
    free(ws->comm_wr_gen); free(ws->abort_rd_gen); free(ws->abort_wr_gen); free(ws->abort_wr_kind);
    memset(ws, 0, sizeof(*ws));
}

/* =========================================================================
 * Execute CFG on Compact Batch [64][W]
 * ========================================================================= */
static void run_cfg_on_wave_tensor(
    const GnoV90Instr *instrs,
    const GnoV90BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledBlock *cblocks,
    uint64_t *Sw,
    uint64_t *Sw_tmp,
    uint32_t *pc_w,
    uint32_t *steps_w,
    TxLog *tx_w,
    uint32_t W,
    const uint64_t *mem,
    uint32_t mem_mask,
    uint32_t max_steps,
    const GnoV90Policy *pol,
    int use_scc_ir,
    int stop_at_mem_block,
    WaveWorkspace *ws,
    uint32_t *out_supersteps,
    uint32_t *out_cycle_collapses,
    uint32_t *out_max_cycle_len,
    uint32_t *out_scc_fused,
    uint32_t *out_scc_staged,
    uint32_t *max_amp_seen,
    uint32_t *max_act_dim_seen,
    uint64_t *out_instr_execs,
    uint64_t *out_mem_ops
) {
    uint32_t *sorted_idx = ws->sorted_idx;
    uint32_t *act_idx    = ws->act_idx;
    uint32_t *trip_w     = ws->trip_w;
    uint64_t *sub_S      = ws->sub_S;
    uint64_t *sub_tmp    = ws->sub_tmp;

    for (uint32_t i = 0u; i < W; i++) Sw[(size_t)GNO_V90_CONST_LANE * W + i] = 1ULL;

    for (;;) {
        uint32_t counts[GNO_V90_MAX_BLOCKS];
        uint32_t offsets[GNO_V90_MAX_BLOCKS];
        memset(counts, 0, sizeof(uint32_t) * n_blocks);
        uint32_t active_total = 0u;
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps) {
                if (stop_at_mem_block && cblocks[p].has_mem_op) continue;
                counts[p]++;
                active_total++;
            }
        }
        if (active_total == 0u) break;
        (*out_supersteps)++;

        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < n_blocks; k++) { offsets[k] = pos; pos += counts[k]; }
        uint32_t cur_pos[GNO_V90_MAX_BLOCKS];
        memcpy(cur_pos, offsets, sizeof(uint32_t) * n_blocks);
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps) {
                if (stop_at_mem_block && cblocks[p].has_mem_op) continue;
                sorted_idx[cur_pos[p]++] = i;
            }
        }

        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t sub_W = counts[k];
            if (sub_W == 0u) continue;
            const uint32_t *bidx = sorted_idx + offsets[k];
            const GnoV90BlockDesc *blk = &blocks[k];
            CompiledBlock *cb = &cblocks[k];

            if (cb->is_cycle_entry && cb->M_cycle) {
                uint32_t m = cb->cycle_len;
                uint32_t creg = cb->cycle_cond_reg;
                uint32_t max_t = 0u;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint32_t b = bidx[i];
                    uint32_t rem = max_steps - steps_w[b];
                    uint32_t max_full = rem / m;
                    uint64_t cval = Sw[(size_t)creg * W + b];
                    uint64_t want = (cval <= 1ULL) ? 1ULL : cval;
                    uint32_t t = (want > (uint64_t)max_full) ? max_full : (uint32_t)want;
                    if (t > 65535u) t = 65535u;
                    trip_w[i] = t;
                    if (t > max_t) max_t = t;
                }

                if (max_t >= pol->min_t_for_dyadic) {
                    uint32_t bits = 0u;
                    while ((1u << bits) <= max_t && bits < GNO_V90_MAX_POWERS) bits++;
                    ensure_cycle_powers(cb, bits, use_scc_ir, max_amp_seen, max_act_dim_seen);
                    if (cb->powers_ready) {
                        (*out_cycle_collapses)++;
                        if (m > *out_max_cycle_len) *out_max_cycle_len = m;

                        uint64_t cyc_live = 0ULL;
                        if (!cb->powers_scc_mode) {
                            for (uint32_t ci = 0u; ci < m; ci++) {
                                uint32_t bk = cb->cycle_blocks[ci];
                                cyc_live |= cblocks[bk].read_mask | cblocks[bk].dirty_mask;
                            }
                            cyc_live &= ~(1ULL << GNO_V90_CONST_LANE);
                        }

                        uint32_t avail_bits = (bits <= cb->powers_bits) ? bits : cb->powers_bits;
                        for (uint32_t bit = 0u; bit < avail_bits; bit++) {
                            uint32_t mask = 1u << bit;
                            uint32_t act_W = 0u;
                            for (uint32_t i = 0u; i < sub_W; i++) {
                                if (trip_w[i] & mask) act_idx[act_W++] = bidx[i];
                            }
                            if (act_W == 0u) continue;

                            if (cb->powers_scc_mode) {
                                const SccPlan90 *plan = &cb->P_scc[bit];
                                if (act_W == W) {
                                    apply_scc_contiguous_v90(plan, Sw, Sw_tmp, W);
                                    (*out_scc_fused)++;
                                } else if (plan->gather_amp_milli <= pol->max_gather_amp_milli) {
                                    apply_scc_indexed_fused_v90(plan, Sw, W, act_idx, act_W);
                                    (*out_scc_fused)++;
                                } else {
                                    apply_scc_staged_v90(plan, Sw, W, act_idx, act_W, sub_S, sub_tmp);
                                    (*out_scc_staged)++;
                                }
                            } else {
                                const Csr64 *p_csr = &cb->P_csr[bit];
                                const Mat64 *p_mat = &cb->P_dense[bit];
                                uint32_t dens = (p_csr->nnz_non_id * 1000u) / (GNO_V90_CONST_LANE * GNO_V90_DIM);

                                if (act_W == W) {
                                    if (dens >= pol->density_thresh_permille) apply_dense_batch(p_mat, Sw, Sw_tmp, W);
                                    else                                      apply_csr_batch(p_csr, Sw, Sw_tmp, W);
                                } else {
                                    uint64_t lm = cyc_live;
                                    while (lm) {
                                        uint32_t r = (uint32_t)__builtin_ctzll(lm);
                                        lm &= lm - 1ULL;
                                        const uint64_t *src_r = Sw + (size_t)r * W;
                                        uint64_t *dst_r = sub_S + (size_t)r * act_W;
                                        for (uint32_t i = 0u; i < act_W; i++) dst_r[i] = src_r[act_idx[i]];
                                    }
                                    uint64_t *cl = sub_S + (size_t)GNO_V90_CONST_LANE * act_W;
                                    for (uint32_t i = 0u; i < act_W; i++) cl[i] = 1ULL;

                                    if (dens >= pol->density_thresh_permille) apply_dense_batch(p_mat, sub_S, sub_tmp, act_W);
                                    else                                      apply_csr_batch(p_csr, sub_S, sub_tmp, act_W);

                                    lm = cyc_live;
                                    while (lm) {
                                        uint32_t r = (uint32_t)__builtin_ctzll(lm);
                                        lm &= lm - 1ULL;
                                        uint64_t *dst_r = Sw + (size_t)r * W;
                                        const uint64_t *src_r = sub_S + (size_t)r * act_W;
                                        for (uint32_t i = 0u; i < act_W; i++) dst_r[act_idx[i]] = src_r[i];
                                    }
                                }
                            }
                        }

                        uint32_t partial_W = 0u;
                        for (uint32_t i = 0u; i < sub_W; i++) {
                            uint32_t b = bidx[i];
                            uint32_t t = trip_w[i];
                            if (t == 0u) {
                                act_idx[partial_W++] = b;
                                continue;
                            }
                            *out_instr_execs += (uint64_t)t * cb->cycle_instr_sum;
                            steps_w[b] += t * m;
                            uint64_t cval = Sw[(size_t)creg * W + b];
                            if (cval <= (uint64_t)t) {
                                Sw[(size_t)creg * W + b] = 0ULL;
                                pc_w[b] = cb->cycle_exit_pc;
                            } else {
                                Sw[(size_t)creg * W + b] = cval - (uint64_t)t;
                                pc_w[b] = k;
                            }
                        }
                        if (partial_W == 0u) continue;
                        sub_W = partial_W;
                        bidx = act_idx;
                    }
                }
            }

            /* Fast path: single fused SCC segment on divergent sub-batch without full block gather/scatter */
            if (sub_W < W && cb->n_segs == 1u && cb->segs[0].is_fused && cb->segs[0].has_scc) {
                const SccPlan90 *plan = &cb->segs[0].scc;
                if (plan->gather_amp_milli <= pol->max_gather_amp_milli) {
                    apply_scc_indexed_fused_v90(plan, Sw, W, bidx, sub_W);
                    (*out_scc_fused)++;
                } else {
                    apply_scc_staged_v90(plan, Sw, W, bidx, sub_W, sub_S, sub_tmp);
                    (*out_scc_staged)++;
                }
            } else if (sub_W == W) {
                exec_compiled_block_on_subbatch(instrs, cb, Sw, Sw_tmp, W, mem, mem_mask, tx_w, NULL, out_mem_ops, out_scc_fused);
            } else {
                uint64_t live = (cb->read_mask | cb->dirty_mask) & ~(1ULL << GNO_V90_CONST_LANE);
                uint64_t lm = live;
                while (lm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(lm);
                    lm &= lm - 1ULL;
                    const uint64_t *src_r = Sw + (size_t)r * W;
                    uint64_t *dst_r = sub_S + (size_t)r * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) dst_r[i] = src_r[bidx[i]];
                }
                uint64_t *cl = sub_S + (size_t)GNO_V90_CONST_LANE * sub_W;
                for (uint32_t i = 0u; i < sub_W; i++) cl[i] = 1ULL;

                exec_compiled_block_on_subbatch(instrs, cb, sub_S, sub_tmp, sub_W, mem, mem_mask, tx_w, bidx, out_mem_ops, out_scc_fused);

                uint64_t dm = cb->dirty_mask & ~(1ULL << GNO_V90_CONST_LANE);
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    uint64_t *dst_r = Sw + (size_t)r * W;
                    const uint64_t *src_r = sub_S + (size_t)r * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) dst_r[bidx[i]] = src_r[i];
                }
            }

            *out_instr_execs += (uint64_t)sub_W * blk->n_instr;

            uint32_t cr = blk->cond_reg < GNO_V90_DIM ? blk->cond_reg : 0u;
            uint64_t *cr_row = Sw + (size_t)cr * W;
            for (uint32_t i = 0u; i < sub_W; i++) {
                uint32_t b = bidx[i];
                steps_w[b]++;
                switch (blk->term_kind) {
                    case GNO_V90_TERM_HALT:       pc_w[b] = GNO_V90_HALT_PC; break;
                    case GNO_V90_TERM_JUMP:       pc_w[b] = blk->target_true; break;
                    case GNO_V90_TERM_BRANCH_BIT:
                        pc_w[b] = ((cr_row[b] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
                        break;
                    case GNO_V90_TERM_BRANCH_LT:
                        pc_w[b] = (cr_row[b] < blk->cond_imm) ? blk->target_true : blk->target_false;
                        break;
                    case GNO_V90_TERM_LOOP_DEC:
                        if (cr_row[b] > 1ULL) { cr_row[b] -= 1ULL; pc_w[b] = blk->target_true; }
                        else                  { cr_row[b] = 0ULL;  pc_w[b] = blk->target_false; }
                        break;
                    default: pc_w[b] = GNO_V90_HALT_PC; break;
                }
            }
        }
    }
}
