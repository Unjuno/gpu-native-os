static inline void exec_instr_reg_direct(
    const GnoV87Instr *ins,
    uint64_t *reg,
    uint64_t *mem,
    uint32_t mem_mask,
    uint64_t *mem_ops
) {
    uint32_t dst = ins->dst;
    uint32_t src = ins->src;
    uint64_t imm = ins->imm;
    if (ins->op == GNO_V87_OP_LOAD_IND) {
        if (dst < GNO_V87_CONST_LANE && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[src] + imm) & mem_mask);
            reg[dst] = mem[addr];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V87_OP_STORE_IND) {
        if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            mem[addr] = reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V87_OP_ATOMIC_ADD_IND) {
        if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            mem[addr] += reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V87_OP_ATOMIC_XOR_IND) {
        if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            mem[addr] ^= reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V87_OP_ATOMIC_MIN_IND) {
        if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            if (reg[src] < mem[addr]) mem[addr] = reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V87_OP_ATOMIC_MAX_IND) {
        if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            if (reg[src] > mem[addr]) mem[addr] = reg[src];
            (*mem_ops)++;
        }
        return;
    }
    if (ins->op == GNO_V87_OP_CAS_IND) {
        if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
            uint32_t addr = (uint32_t)((reg[dst] + imm) & mem_mask);
            uint32_t new_reg = (src + 1u) & 63u;
            uint64_t old = mem[addr];
            if (old == reg[src]) mem[addr] = reg[new_reg];
            if (src < GNO_V87_CONST_LANE) reg[src] = old;
            (*mem_ops)++;
        }
        return;
    }
    if (dst >= GNO_V87_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V87_OP_MOV:     if (src < GNO_V87_DIM) reg[dst] = reg[src]; break;
        case GNO_V87_OP_ADD:     if (src < GNO_V87_DIM) reg[dst] += reg[src]; break;
        case GNO_V87_OP_SUB:     if (src < GNO_V87_DIM) reg[dst] -= reg[src]; break;
        case GNO_V87_OP_ADDI:    reg[dst] += imm; break;
        case GNO_V87_OP_MULI:    reg[dst] *= imm; break;
        case GNO_V87_OP_MAC:     if (src < GNO_V87_DIM) reg[dst] += imm * reg[src]; break;
        case GNO_V87_OP_SWAP:
            if (src < GNO_V87_CONST_LANE && src != dst) {
                uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t;
            }
            break;
        case GNO_V87_OP_LOADI:   reg[dst] = imm; break;
        case GNO_V87_OP_XOR:     if (src < GNO_V87_DIM) reg[dst] ^= reg[src]; break;
        case GNO_V87_OP_XORI:    reg[dst] ^= imm; break;
        case GNO_V87_OP_AND:     if (src < GNO_V87_DIM) reg[dst] &= reg[src]; break;
        case GNO_V87_OP_ANDI:    reg[dst] &= imm; break;
        case GNO_V87_OP_OR:      if (src < GNO_V87_DIM) reg[dst] |= reg[src]; break;
        case GNO_V87_OP_SHLI:    reg[dst] <<= (imm & 63u); break;
        case GNO_V87_OP_SHRI:    reg[dst] >>= (imm & 63u); break;
        case GNO_V87_OP_CMOV_LT: if (src < GNO_V87_DIM && reg[dst] < imm) reg[dst] = reg[src]; break;
        default: break;
    }
}

static inline uint32_t eval_terminator_reg(const GnoV87BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V87_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V87_TERM_HALT:       return GNO_V87_HALT_PC;
        case GNO_V87_TERM_JUMP:       return blk->target_true;
        case GNO_V87_TERM_BRANCH_BIT:
            return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V87_TERM_BRANCH_LT:
            return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V87_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) { reg[cr] -= 1ULL; return blk->target_true; }
            else                { reg[cr] = 0ULL;  return blk->target_false; }
        default: return GNO_V87_HALT_PC;
    }
}

static void exec_single_context_direct(
    const GnoV87Instr *instrs,
    const GnoV87BlockDesc *blocks,
    uint32_t n_blocks,
    uint64_t *S,
    uint32_t *pc,
    uint32_t b,
    uint32_t B,
    uint64_t *mem,
    uint32_t mem_mask,
    uint32_t start_step,
    uint32_t max_steps,
    uint64_t *instr_execs,
    uint64_t *mem_ops
) {
    uint32_t cur_pc = pc[b];
    if (cur_pc >= n_blocks || start_step >= max_steps) return;
    uint64_t reg[GNO_V87_DIM];
    for (uint32_t r = 0u; r < GNO_V87_DIM; r++) reg[r] = S[(size_t)r * B + b];
    uint32_t step = start_step;
    while (cur_pc < n_blocks && step < max_steps) {
        const GnoV87BlockDesc *blk = &blocks[cur_pc];
        uint32_t off = blk->instr_offset;
        for (uint32_t i = 0u; i < blk->n_instr; i++) {
            exec_instr_reg_direct(&instrs[off + i], reg, mem, mem_mask, mem_ops);
        }
        *instr_execs += blk->n_instr;
        cur_pc = eval_terminator_reg(blk, reg);
        step++;
    }
    pc[b] = cur_pc;
    for (uint32_t r = 0u; r < GNO_V87_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
}

/* =========================================================================
 * Vectorized Block Execution on Compact SoA Batch [64][W]
 * ========================================================================= */
static void exec_unfused_segment_soa(
    const GnoV87Instr *instrs,
    uint32_t start,
    uint32_t count,
    uint64_t *S,
    uint32_t W,
    const uint64_t *mem,
    uint32_t mem_mask,
    TxLog *tx_logs,
    uint64_t *rtaint_w,
    const uint32_t *idx_map,
    uint64_t *mem_ops
) {
    for (uint32_t i = 0u; i < count; i++) {
        const GnoV87Instr *ins = &instrs[start + i];
        uint32_t dst = ins->dst;
        uint32_t src = ins->src;
        uint64_t imm = ins->imm;

        if (ins->op == GNO_V87_OP_LOAD_IND) {
            if (dst < GNO_V87_CONST_LANE && src < GNO_V87_DIM) {
                uint64_t *d = S + (size_t)dst * W;
                const uint64_t *s = S + (size_t)src * W;
                uint64_t dst_bit = (1ULL << dst);
                for (uint32_t b = 0u; b < W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    if (rtaint_w) {
                        if ((rtaint_w[orig] >> src) & 1ULL) tx_logs[orig].tainted_barrier = 1u;
                        rtaint_w[orig] |= dst_bit;
                    }
                    uint32_t addr = (uint32_t)((s[b] + imm) & mem_mask);
                    d[b] = tx_read_word(&tx_logs[orig], mem, addr);
                }
                *mem_ops += W;
            }
            continue;
        }
        if (ins->op == GNO_V87_OP_CAS_IND) {
            if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
                uint32_t new_reg = (src + 1u) & 63u;
                const uint64_t *pa = S + (size_t)dst * W;
                uint64_t *sv = S + (size_t)src * W;
                const uint64_t *nv = S + (size_t)new_reg * W;
                uint64_t src_bit = (src < GNO_V87_CONST_LANE) ? (1ULL << src) : 0ULL;
                for (uint32_t b = 0u; b < W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    if (rtaint_w) {
                        if ((rtaint_w[orig] >> dst) & 1ULL) tx_logs[orig].tainted_barrier = 1u;
                        rtaint_w[orig] |= src_bit;
                    }
                    uint32_t addr = (uint32_t)((pa[b] + imm) & mem_mask);
                    uint64_t old = tx_read_word(&tx_logs[orig], mem, addr);
                    if (old == sv[b]) {
                        tx_append_op(&tx_logs[orig], TX_OP_STORE, addr, nv[b]);
                    }
                    if (src < GNO_V87_CONST_LANE) sv[b] = old;
                }
                *mem_ops += W;
            }
            continue;
        }
        if (ins->op == GNO_V87_OP_STORE_IND ||
            ins->op == GNO_V87_OP_ATOMIC_ADD_IND ||
            ins->op == GNO_V87_OP_ATOMIC_XOR_IND ||
            ins->op == GNO_V87_OP_ATOMIC_MIN_IND ||
            ins->op == GNO_V87_OP_ATOMIC_MAX_IND) {
            if (dst < GNO_V87_DIM && src < GNO_V87_DIM) {
                uint8_t kind = TX_OP_STORE;
                if (ins->op == GNO_V87_OP_ATOMIC_ADD_IND)      kind = TX_OP_ATOMIC_ADD;
                else if (ins->op == GNO_V87_OP_ATOMIC_XOR_IND) kind = TX_OP_ATOMIC_XOR;
                else if (ins->op == GNO_V87_OP_ATOMIC_MIN_IND) kind = TX_OP_ATOMIC_MIN;
                else if (ins->op == GNO_V87_OP_ATOMIC_MAX_IND) kind = TX_OP_ATOMIC_MAX;
                const uint64_t *pa = S + (size_t)dst * W;
                const uint64_t *sv = S + (size_t)src * W;
                for (uint32_t b = 0u; b < W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    if (rtaint_w && ((rtaint_w[orig] >> dst) & 1ULL)) {
                        tx_logs[orig].tainted_barrier = 1u;
                    }
                    uint32_t addr = (uint32_t)((pa[b] + imm) & mem_mask);
                    tx_append_op(&tx_logs[orig], kind, addr, sv[b]);
                }
                *mem_ops += W;
            }
            continue;
        }

        if (dst >= GNO_V87_CONST_LANE) continue;
        uint64_t *d = S + (size_t)dst * W;
        uint64_t *s = (src < GNO_V87_DIM) ? (S + (size_t)src * W) : NULL;
        switch (ins->op) {
            case GNO_V87_OP_MOV:  if (s) memcpy(d, s, (size_t)W * sizeof(uint64_t)); break;
            case GNO_V87_OP_ADD:  if (s) for (uint32_t b = 0u; b < W; b++) d[b] += s[b]; break;
            case GNO_V87_OP_SUB:  if (s) for (uint32_t b = 0u; b < W; b++) d[b] -= s[b]; break;
            case GNO_V87_OP_ADDI: for (uint32_t b = 0u; b < W; b++) d[b] += imm; break;
            case GNO_V87_OP_MULI: for (uint32_t b = 0u; b < W; b++) d[b] *= imm; break;
            case GNO_V87_OP_MAC:  if (s) vec_fmadd_u64(d, s, imm, W); break;
            case GNO_V87_OP_SWAP:
                if (s && src < GNO_V87_CONST_LANE && src != dst) {
                    for (uint32_t b = 0u; b < W; b++) { uint64_t t = d[b]; d[b] = s[b]; s[b] = t; }
                }
                break;
            case GNO_V87_OP_LOADI:   for (uint32_t b = 0u; b < W; b++) d[b] = imm; break;
            case GNO_V87_OP_XOR:     if (s) for (uint32_t b = 0u; b < W; b++) d[b] ^= s[b]; break;
            case GNO_V87_OP_XORI:    for (uint32_t b = 0u; b < W; b++) d[b] ^= imm; break;
            case GNO_V87_OP_AND:     if (s) for (uint32_t b = 0u; b < W; b++) d[b] &= s[b]; break;
            case GNO_V87_OP_ANDI:    for (uint32_t b = 0u; b < W; b++) d[b] &= imm; break;
            case GNO_V87_OP_OR:      if (s) for (uint32_t b = 0u; b < W; b++) d[b] |= s[b]; break;
            case GNO_V87_OP_SHLI:    for (uint32_t b = 0u; b < W; b++) d[b] <<= (imm & 63u); break;
            case GNO_V87_OP_SHRI:    for (uint32_t b = 0u; b < W; b++) d[b] >>= (imm & 63u); break;
            case GNO_V87_OP_CMOV_LT: if (s) for (uint32_t b = 0u; b < W; b++) if (d[b] < imm) d[b] = s[b]; break;
            default: break;
        }
        if (rtaint_w) {
            uint64_t dbit = (1ULL << dst);
            if (ins->op == GNO_V87_OP_LOADI) {
                for (uint32_t b = 0u; b < W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    rtaint_w[orig] &= ~dbit;
                }
            } else if (ins->op == GNO_V87_OP_MOV) {
                if (src < GNO_V87_DIM) {
                    for (uint32_t b = 0u; b < W; b++) {
                        uint32_t orig = idx_map ? idx_map[b] : b;
                        if ((rtaint_w[orig] >> src) & 1ULL) rtaint_w[orig] |= dbit;
                        else rtaint_w[orig] &= ~dbit;
                    }
                }
            } else if (ins->op == GNO_V87_OP_SWAP) {
                if (src < GNO_V87_CONST_LANE && src != dst) {
                    uint64_t sbit = (1ULL << src);
                    for (uint32_t b = 0u; b < W; b++) {
                        uint32_t orig = idx_map ? idx_map[b] : b;
                        uint64_t td = (rtaint_w[orig] >> dst) & 1ULL;
                        uint64_t ts = (rtaint_w[orig] >> src) & 1ULL;
                        if (ts) rtaint_w[orig] |= dbit; else rtaint_w[orig] &= ~dbit;
                        if (td) rtaint_w[orig] |= sbit; else rtaint_w[orig] &= ~sbit;
                    }
                }
            } else if (ins->op == GNO_V87_OP_ADD || ins->op == GNO_V87_OP_SUB ||
                       ins->op == GNO_V87_OP_MAC || ins->op == GNO_V87_OP_XOR ||
                       ins->op == GNO_V87_OP_AND || ins->op == GNO_V87_OP_OR ||
                       ins->op == GNO_V87_OP_CMOV_LT) {
                if (src < GNO_V87_DIM) {
                    for (uint32_t b = 0u; b < W; b++) {
                        uint32_t orig = idx_map ? idx_map[b] : b;
                        if ((rtaint_w[orig] >> src) & 1ULL) rtaint_w[orig] |= dbit;
                    }
                }
            }
        }
    }
}

static void exec_compiled_block_on_subbatch(
    const GnoV87Instr *instrs,
    const CompiledBlock *cb,
    uint64_t *sub_S,
    uint64_t *sub_tmp,
    uint32_t sub_W,
    const uint64_t *mem,
    uint32_t mem_mask,
    TxLog *tx_logs,
    uint64_t *rtaint_w,
    const uint32_t *idx_map,
    uint64_t *mem_ops
) {
    for (uint32_t s = 0u; s < cb->n_segs; s++) {
        const CompiledSeg *seg = &cb->segs[s];
        if (seg->is_fused) {
            if (seg->use_dense) apply_dense_batch(seg->mat, sub_S, sub_tmp, sub_W);
            else                apply_csr_batch(seg->csr, sub_S, sub_tmp, sub_W);
            if (rtaint_w && cb->read_mask) {
                for (uint32_t b = 0u; b < sub_W; b++) {
                    uint32_t orig = idx_map ? idx_map[b] : b;
                    if (rtaint_w[orig] & cb->read_mask) rtaint_w[orig] |= cb->dirty_mask;
                }
            }
        } else {
            exec_unfused_segment_soa(instrs, seg->start, seg->count, sub_S, sub_W, mem, mem_mask, tx_logs, rtaint_w, idx_map, mem_ops);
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
    uint64_t *rtaint_w;
    uint32_t *comm_wr_gen;
    uint32_t *abort_rd_gen;
    uint32_t *abort_wr_gen;
    uint8_t  *abort_wr_kind;
    uint32_t  cap_W;
} WaveWorkspace;

static int alloc_wave_workspace(WaveWorkspace *ws, uint32_t cap_W, uint32_t mem_words) {
    memset(ws, 0, sizeof(*ws));
    ws->cap_W         = cap_W;
    ws->Sw            = (uint64_t *)malloc((size_t)GNO_V87_DIM * cap_W * sizeof(uint64_t));
    ws->Sw_tmp        = (uint64_t *)malloc((size_t)GNO_V87_DIM * cap_W * sizeof(uint64_t));
    ws->sub_S         = (uint64_t *)malloc((size_t)GNO_V87_DIM * cap_W * sizeof(uint64_t));
    ws->sub_tmp       = (uint64_t *)malloc((size_t)GNO_V87_DIM * cap_W * sizeof(uint64_t));
    ws->pc_w          = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->steps_w       = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->steps_ckpt    = (uint32_t *)calloc((size_t)cap_W, sizeof(uint32_t));
    ws->sorted_idx    = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->act_idx       = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->trip_w        = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->active_ids    = (uint32_t *)malloc((size_t)cap_W * sizeof(uint32_t));
    ws->comm_flags    = (uint8_t *)malloc((size_t)cap_W * sizeof(uint8_t));
    ws->tx_w          = (TxLog *)malloc((size_t)cap_W * sizeof(TxLog));
    ws->rtaint_w      = (uint64_t *)calloc((size_t)cap_W, sizeof(uint64_t));
    ws->comm_wr_gen   = (uint32_t *)calloc((size_t)mem_words, sizeof(uint32_t));
    ws->abort_rd_gen  = (uint32_t *)calloc((size_t)mem_words, sizeof(uint32_t));
    ws->abort_wr_gen  = (uint32_t *)calloc((size_t)mem_words, sizeof(uint32_t));
    ws->abort_wr_kind = (uint8_t *)calloc((size_t)mem_words, sizeof(uint8_t));
    if (!ws->Sw || !ws->Sw_tmp || !ws->sub_S || !ws->sub_tmp || !ws->pc_w || !ws->steps_w ||
        !ws->steps_ckpt || !ws->sorted_idx || !ws->act_idx || !ws->trip_w || !ws->active_ids ||
        !ws->comm_flags || !ws->tx_w || !ws->rtaint_w || !ws->comm_wr_gen || !ws->abort_rd_gen ||
        !ws->abort_wr_gen || !ws->abort_wr_kind) {
        return -1;
    }
    return 0;
}

static void free_wave_workspace(WaveWorkspace *ws) {
    free(ws->Sw);
    free(ws->Sw_tmp);
    free(ws->sub_S);
    free(ws->sub_tmp);
    free(ws->pc_w);
    free(ws->steps_w);
    free(ws->steps_ckpt);
    free(ws->sorted_idx);
    free(ws->act_idx);
    free(ws->trip_w);
    free(ws->active_ids);
    free(ws->comm_flags);
    free(ws->tx_w);
    free(ws->rtaint_w);
    free(ws->comm_wr_gen);
    free(ws->abort_rd_gen);
    free(ws->abort_wr_gen);
    free(ws->abort_wr_kind);
}

/* =========================================================================
 * Execute CFG on Compact Batch [64][W]
 * ========================================================================= */
static void run_cfg_on_wave_tensor(
    const GnoV87Instr *instrs,
    const GnoV87BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledBlock *cblocks,
    const uint8_t *block_reaches_mem,
    uint64_t *Sw,
    uint64_t *Sw_tmp,
    uint32_t *pc_w,
    uint32_t *steps_w,
    TxLog *tx_w,
    uint64_t *rtaint_w,
    uint32_t W,
    const uint64_t *mem,
    uint32_t mem_mask,
    uint32_t max_steps,
    const GnoV87Policy *pol,
    int stop_at_mem_block,
    WaveWorkspace *ws,
    uint32_t *out_supersteps,
    uint32_t *out_cycle_collapses,
    uint32_t *out_max_cycle_len,
    uint64_t *out_instr_execs,
    uint64_t *out_mem_ops
) {
    uint32_t *sorted_idx = ws->sorted_idx;
    uint32_t *act_idx    = ws->act_idx;
    uint32_t *trip_w     = ws->trip_w;
    uint64_t *sub_S      = ws->sub_S;
    uint64_t *sub_tmp    = ws->sub_tmp;

    for (uint32_t i = 0u; i < W; i++) Sw[(size_t)GNO_V87_CONST_LANE * W + i] = 1ULL;

    for (;;) {
        uint32_t counts[GNO_V87_MAX_BLOCKS];
        uint32_t offsets[GNO_V87_MAX_BLOCKS];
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
        uint32_t cur_pos[GNO_V87_MAX_BLOCKS];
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
            const GnoV87BlockDesc *blk = &blocks[k];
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
                    while ((1u << bits) <= max_t && bits < GNO_V87_MAX_POWERS) bits++;
                    ensure_cycle_powers(cb, bits);
                    if (cb->powers_ready) {
                        (*out_cycle_collapses)++;
                        if (m > *out_max_cycle_len) *out_max_cycle_len = m;

                        uint64_t cyc_live = 0ULL;
                        for (uint32_t ci = 0u; ci < m; ci++) {
                            uint32_t bk = cb->cycle_blocks[ci];
                            cyc_live |= cblocks[bk].read_mask | cblocks[bk].dirty_mask;
                        }
                        cyc_live &= ~(1ULL << GNO_V87_CONST_LANE);

                        for (uint32_t bit = 0u; bit < bits; bit++) {
                            uint32_t mask = 1u << bit;
                            uint32_t act_W = 0u;
                            for (uint32_t i = 0u; i < sub_W; i++) {
                                if (trip_w[i] & mask) act_idx[act_W++] = bidx[i];
                            }
                            if (act_W == 0u) continue;
                            const Csr64 *p_csr = &cb->P_csr[bit];
                            const Mat64 *p_mat = &cb->P_dense[bit];
                            uint32_t dens = (p_csr->nnz_non_id * 1000u) / (GNO_V87_CONST_LANE * GNO_V87_DIM);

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
                                uint64_t *cl = sub_S + (size_t)GNO_V87_CONST_LANE * act_W;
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
                            if (rtaint_w) {
                                uint64_t cyc_r = 0ULL, cyc_d = 0ULL;
                                for (uint32_t ci = 0u; ci < m; ci++) {
                                    uint32_t bk = cb->cycle_blocks[ci];
                                    cyc_r |= cblocks[bk].read_mask;
                                    cyc_d |= cblocks[bk].dirty_mask;
                                }
                                if (rtaint_w[b] & cyc_r) rtaint_w[b] |= cyc_d;
                                if (((rtaint_w[b] >> creg) & 1ULL) && block_reaches_mem &&
                                    cb->cycle_exit_pc < n_blocks && block_reaches_mem[cb->cycle_exit_pc]) {
                                    tx_w[b].tainted_barrier = 1u;
                                }
                            }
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

            if (sub_W == W) {
                exec_compiled_block_on_subbatch(instrs, cb, Sw, Sw_tmp, W, mem, mem_mask, tx_w, rtaint_w, NULL, out_mem_ops);
            } else {
                uint64_t live = (cb->read_mask | cb->dirty_mask) & ~(1ULL << GNO_V87_CONST_LANE);
                uint64_t lm = live;
                while (lm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(lm);
                    lm &= lm - 1ULL;
                    const uint64_t *src_r = Sw + (size_t)r * W;
                    uint64_t *dst_r = sub_S + (size_t)r * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) dst_r[i] = src_r[bidx[i]];
                }
                uint64_t *cl = sub_S + (size_t)GNO_V87_CONST_LANE * sub_W;
                for (uint32_t i = 0u; i < sub_W; i++) cl[i] = 1ULL;

                exec_compiled_block_on_subbatch(instrs, cb, sub_S, sub_tmp, sub_W, mem, mem_mask, tx_w, rtaint_w, bidx, out_mem_ops);

                uint64_t dm = cb->dirty_mask & ~(1ULL << GNO_V87_CONST_LANE);
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm);
                    dm &= dm - 1ULL;
                    uint64_t *dst_r = Sw + (size_t)r * W;
                    const uint64_t *src_r = sub_S + (size_t)r * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) dst_r[bidx[i]] = src_r[i];
                }
            }

            *out_instr_execs += (uint64_t)sub_W * blk->n_instr;

            uint32_t cr = blk->cond_reg < GNO_V87_DIM ? blk->cond_reg : 0u;
            uint64_t *cr_row = Sw + (size_t)cr * W;
            int br_mem_reach = (block_reaches_mem &&
                ((blk->target_true < n_blocks && block_reaches_mem[blk->target_true]) ||
                 (blk->target_false < n_blocks && block_reaches_mem[blk->target_false])));
            for (uint32_t i = 0u; i < sub_W; i++) {
                uint32_t b = bidx[i];
                steps_w[b]++;
                switch (blk->term_kind) {
                    case GNO_V87_TERM_HALT:       pc_w[b] = GNO_V87_HALT_PC; break;
                    case GNO_V87_TERM_JUMP:       pc_w[b] = blk->target_true; break;
                    case GNO_V87_TERM_BRANCH_BIT:
                        if (rtaint_w && br_mem_reach && ((rtaint_w[b] >> cr) & 1ULL)) tx_w[b].tainted_barrier = 1u;
                        pc_w[b] = ((cr_row[b] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
                        break;
                    case GNO_V87_TERM_BRANCH_LT:
                        if (rtaint_w && br_mem_reach && ((rtaint_w[b] >> cr) & 1ULL)) tx_w[b].tainted_barrier = 1u;
                        pc_w[b] = (cr_row[b] < blk->cond_imm) ? blk->target_true : blk->target_false;
                        break;
                    case GNO_V87_TERM_LOOP_DEC:
                        if (rtaint_w && br_mem_reach && ((rtaint_w[b] >> cr) & 1ULL)) tx_w[b].tainted_barrier = 1u;
                        if (cr_row[b] > 1ULL) { cr_row[b] -= 1ULL; pc_w[b] = blk->target_true; }
                        else                  { cr_row[b] = 0ULL;  pc_w[b] = blk->target_false; }
                        break;
                    default: pc_w[b] = GNO_V87_HALT_PC; break;
                }
            }
        }
    }
}

/* =========================================================================
 * Apply Ordered TxLog Memory Ops (STORE / ATOMIC_ADD / ATOMIC_XOR)
 * ========================================================================= */
static inline void apply_tx_ops(const TxLog *lg, uint64_t *mem, uint32_t *comm_wr_gen, uint32_t gen, uint32_t *any_write) {
    for (uint32_t o = 0u; o < lg->n_ops; o++) {
        uint32_t a = lg->op_addr[o];
        uint8_t  k = lg->op_kind[o];
        if (k == TX_OP_STORE)           mem[a]  = lg->op_val[o];
        else if (k == TX_OP_ATOMIC_ADD) mem[a] += lg->op_val[o];
        else if (k == TX_OP_ATOMIC_XOR) mem[a] ^= lg->op_val[o];
        else if (k == TX_OP_ATOMIC_MIN) { if (lg->op_val[o] < mem[a]) mem[a] = lg->op_val[o]; }
        else if (k == TX_OP_ATOMIC_MAX) { if (lg->op_val[o] > mem[a]) mem[a] = lg->op_val[o]; }
        if (comm_wr_gen) comm_wr_gen[a] = gen;
        if (any_write) *any_write = 1u;
    }
}

/* =========================================================================
 * Strict-Order Prefix-Commit Validation (v8.5 Baseline / Tainted Fallback)
 * ========================================================================= */
static uint32_t validate_and_commit_prefix(
    const TxLog *tx_w,
    uint32_t W,
    uint64_t *mem,
    uint32_t *comm_wr_gen,
    uint32_t mem_words,
    uint32_t *cur_gen_io,
    int *first_overflow_out
) {
    *first_overflow_out = 0;
    (*cur_gen_io)++;
    if (*cur_gen_io == 0u) {
        memset(comm_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        *cur_gen_io = 1u;
    }
    uint32_t gen = *cur_gen_io;
    uint32_t any_write = 0u;
    uint32_t commit_count = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        if (lg->op_overflow) {
            if (i == 0u) *first_overflow_out = 1;
            break;
        }
        int raw_conflict = 0;
        if (lg->read_overflow && any_write) {
            raw_conflict = 1;
        } else {
            for (uint32_t r = 0u; r < lg->n_reads; r++) {
                if (comm_wr_gen[lg->r_addr[r]] == gen) { raw_conflict = 1; break; }
            }
        }
        if (raw_conflict) break;
        apply_tx_ops(lg, mem, comm_wr_gen, gen, &any_write);
        commit_count = i + 1u;
    }
    return commit_count;
}

/* =========================================================================
 * v8.6 Exact OOO Conflict-Graph Independent-Set + Commutative-Atomic Commit
 * Precondition: compile-time taint analysis proved addr_load_tainted == 0.
 * ========================================================================= */
static uint32_t validate_and_commit_indep_set(
    const TxLog *tx_w,
    uint32_t W,
    uint64_t *mem,
    WaveWorkspace *ws,
    uint32_t mem_words,
    uint32_t *cur_gen_io,
    int *first_overflow_out,
    uint32_t *out_ooo_commits,
    uint32_t *out_tainted_barriers,
    int check_tainted_barrier
) {
    *first_overflow_out = 0;
    (*cur_gen_io)++;
    if (*cur_gen_io == 0u) {
        memset(ws->comm_wr_gen,  0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_rd_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        *cur_gen_io = 1u;
    }
    uint32_t gen = *cur_gen_io;
    uint32_t *comm_wr_gen   = ws->comm_wr_gen;
    uint32_t *abort_rd_gen  = ws->abort_rd_gen;
    uint32_t *abort_wr_gen  = ws->abort_wr_gen;
    uint8_t  *abort_wr_kind = ws->abort_wr_kind;
    uint8_t  *comm_flags    = ws->comm_flags;

    uint32_t any_comm_write = 0u;
    uint32_t any_abort_write = 0u;
    uint32_t any_abort_rd_ovf = 0u;
    uint32_t any_abort_op_ovf = 0u;
    uint32_t seen_abort = 0u;
    uint32_t commit_cnt = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        int conflict = 0;

        if (lg->op_overflow) {
            if (i == 0u) { *first_overflow_out = 1; comm_flags[0] = 0u; return 0u; }
            conflict = 1;
        }
        if (!conflict && lg->read_overflow && (any_comm_write || any_abort_write)) conflict = 1;
        if (!conflict && any_abort_op_ovf && (lg->n_reads > 0u || lg->n_ops > 0u)) conflict = 1;
        if (!conflict && any_abort_rd_ovf && lg->n_ops > 0u) conflict = 1;

        /* Check RAW against both earlier committed AND earlier aborted contexts */
        for (uint32_t r = 0u; !conflict && r < lg->n_reads; r++) {
            uint32_t a = lg->r_addr[r];
            if (comm_wr_gen[a] == gen || abort_wr_gen[a] == gen) {
                conflict = 1;
            }
        }

        /* Check WAR & WAW against earlier aborted contexts (with commutative atomic bypass!) */
        for (uint32_t o = 0u; !conflict && o < lg->n_ops; o++) {
            uint32_t a = lg->op_addr[o];
            uint8_t  k = lg->op_kind[o];
            if (abort_rd_gen[a] == gen) {
                conflict = 1;
                break;
            }
            if (abort_wr_gen[a] == gen) {
                uint8_t ak = abort_wr_kind[a];
                if (k == TX_OP_STORE) {
                    conflict = 1;
                } else if (k == TX_OP_ATOMIC_ADD && ak != ABORT_KIND_ADD_ONLY) {
                    conflict = 1;
                } else if (k == TX_OP_ATOMIC_XOR && ak != ABORT_KIND_XOR_ONLY) {
                    conflict = 1;
                } else if (k == TX_OP_ATOMIC_MIN && ak != ABORT_KIND_MIN_ONLY) {
                    conflict = 1;
                } else if (k == TX_OP_ATOMIC_MAX && ak != ABORT_KIND_MAX_ONLY) {
                    conflict = 1;
                }
            }
        }

        if (!conflict) {
            apply_tx_ops(lg, mem, comm_wr_gen, gen, &any_comm_write);
            comm_flags[i] = 1u;
            commit_cnt++;
            if (seen_abort) (*out_ooo_commits)++;
        } else {
            if (check_tainted_barrier && lg->tainted_barrier) {
                for (uint32_t j = i; j < W; j++) comm_flags[j] = 0u;
                if (out_tainted_barriers) (*out_tainted_barriers)++;
                break;
            }
            comm_flags[i] = 0u;
            seen_abort = 1u;
            if (lg->read_overflow) any_abort_rd_ovf = 1u;
            if (lg->op_overflow)   any_abort_op_ovf = 1u;
            for (uint32_t r = 0u; r < lg->n_reads; r++) {
                abort_rd_gen[lg->r_addr[r]] = gen;
            }
            for (uint32_t o = 0u; o < lg->n_ops; o++) {
                uint32_t a = lg->op_addr[o];
                uint8_t  k = lg->op_kind[o];
                uint8_t want = ABORT_KIND_NON_COMM;
                if (k == TX_OP_ATOMIC_ADD)      want = ABORT_KIND_ADD_ONLY;
                else if (k == TX_OP_ATOMIC_XOR) want = ABORT_KIND_XOR_ONLY;
                else if (k == TX_OP_ATOMIC_MIN) want = ABORT_KIND_MIN_ONLY;
                else if (k == TX_OP_ATOMIC_MAX) want = ABORT_KIND_MAX_ONLY;
                if (abort_wr_gen[a] != gen) {
                    abort_wr_gen[a]  = gen;
                    abort_wr_kind[a] = want;
                } else if (abort_wr_kind[a] != want) {
                    abort_wr_kind[a] = ABORT_KIND_NON_COMM;
                }
                any_abort_write = 1u;
            }
        }
    }
    return commit_cnt;
}

static uint64_t hash_state_mem(const uint64_t *S, const uint32_t *pc, const uint64_t *mem, uint32_t B, uint32_t mem_words) {
    uint64_t x = 0ULL;
    for (uint32_t r = 0u; r < GNO_V87_DIM; r++) {
        const uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) {
            x ^= row[b] + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
        }
    }
    for (uint32_t b = 0u; b < B; b++) {
        x ^= (uint64_t)pc[b] + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
    }
    for (uint32_t w = 0u; w < mem_words; w++) {
        x ^= mem[w] + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
    }
    return x;
}

/* =========================================================================
 * Public Entrypoint
 * ========================================================================= */
