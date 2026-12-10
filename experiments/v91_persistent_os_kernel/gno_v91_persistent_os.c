/* Modularized translation unit: compiler & arena/cache in local .inc files */
#include "gno_v91_scc_compiler.inc"
#include "gno_v91_cache_arena.inc"

/* =========================================================================
 * Scalar & Wave Execution Helpers
 * ========================================================================= */
static inline void exec_instr_reg_direct(const GnoV91Instr *ins, uint64_t *reg, uint64_t *mem, uint32_t mem_mask) {
    uint32_t dst = ins->dst, src = ins->src;
    if (ins->op == GNO_V91_OP_LOAD_IND) {
        if (src < GNO_V91_DIM) {
            uint64_t val = mem[(uint32_t)((reg[src] + ins->imm) & (uint64_t)mem_mask)];
            if (dst < GNO_V91_CONST_LANE) reg[dst] = val;
        }
        return;
    }
    if (ins->op == GNO_V91_OP_STORE_IND) {
        if (dst < GNO_V91_DIM && src < GNO_V91_DIM) mem[(uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask)] = reg[src];
        return;
    }
    if (ins->op == GNO_V91_OP_ATOMIC_ADD_IND) {
        if (dst < GNO_V91_DIM && src < GNO_V91_DIM) mem[(uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask)] += reg[src];
        return;
    }
    if (ins->op == GNO_V91_OP_ATOMIC_XOR_IND) {
        if (dst < GNO_V91_DIM && src < GNO_V91_DIM) mem[(uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask)] ^= reg[src];
        return;
    }
    if (dst >= GNO_V91_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V91_OP_MOV:     if (src < GNO_V91_DIM) reg[dst] = reg[src]; break;
        case GNO_V91_OP_ADD:     if (src < GNO_V91_DIM) reg[dst] += reg[src]; break;
        case GNO_V91_OP_SUB:     if (src < GNO_V91_DIM) reg[dst] -= reg[src]; break;
        case GNO_V91_OP_ADDI:    reg[dst] += ins->imm; break;
        case GNO_V91_OP_MULI:    reg[dst] *= ins->imm; break;
        case GNO_V91_OP_MAC:     if (src < GNO_V91_DIM) reg[dst] += ins->imm * reg[src]; break;
        case GNO_V91_OP_SWAP:
            if (src < GNO_V91_CONST_LANE && src != dst) { uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t; }
            break;
        case GNO_V91_OP_LOADI:   reg[dst] = ins->imm; break;
        case GNO_V91_OP_XOR:     if (src < GNO_V91_DIM) reg[dst] ^= reg[src]; break;
        case GNO_V91_OP_XORI:    reg[dst] ^= ins->imm; break;
        case GNO_V91_OP_AND:     if (src < GNO_V91_DIM) reg[dst] &= reg[src]; break;
        case GNO_V91_OP_ANDI:    reg[dst] &= ins->imm; break;
        case GNO_V91_OP_OR:      if (src < GNO_V91_DIM) reg[dst] |= reg[src]; break;
        case GNO_V91_OP_SHLI:    reg[dst] <<= (ins->imm & 63ULL); break;
        case GNO_V91_OP_SHRI:    reg[dst] >>= (ins->imm & 63ULL); break;
        case GNO_V91_OP_CMOV_LT: if (src < GNO_V91_DIM && reg[dst] < reg[src]) reg[dst] = reg[src]; break;
        default: break;
    }
}

static inline uint32_t eval_terminator_reg(const GnoV91BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V91_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V91_TERM_HALT:       return GNO_V91_HALT_PC;
        case GNO_V91_TERM_JUMP:       return blk->target_true;
        case GNO_V91_TERM_BRANCH_BIT: return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V91_TERM_BRANCH_LT:  return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V91_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) { reg[cr] -= 1ULL; return blk->target_true; }
            reg[cr] = 0ULL; return blk->target_false;
        default: return GNO_V91_HALT_PC;
    }
}

static void exec_single_context_direct(
    const GnoV91Instr *instrs, const GnoV91BlockDesc *blocks, uint32_t n_blocks,
    uint64_t *S, uint32_t *pc, uint32_t b, uint32_t B,
    uint64_t *mem, uint32_t mem_mask, uint32_t start_steps, uint32_t max_steps, uint64_t *instr_execs
) {
    uint32_t cur_pc = pc[b], steps = start_steps;
    if (cur_pc >= n_blocks || steps >= max_steps) return;
    uint64_t reg[GNO_V91_DIM];
    for (uint32_t r = 0u; r < GNO_V91_CONST_LANE; r++) reg[r] = S[(size_t)r * B + b];
    reg[GNO_V91_CONST_LANE] = 1ULL;
    while (cur_pc < n_blocks && steps < max_steps) {
        const GnoV91BlockDesc *blk = &blocks[cur_pc];
        for (uint32_t i = 0u; i < blk->n_instr; i++) exec_instr_reg_direct(&instrs[blk->instr_offset + i], reg, mem, mem_mask);
        *instr_execs += blk->n_instr;
        cur_pc = eval_terminator_reg(blk, reg);
        steps++;
    }
    for (uint32_t r = 0u; r < GNO_V91_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
    pc[b] = cur_pc;
}

static void exec_unfused_segment_soa(
    const GnoV91Instr *instrs, uint32_t start, uint32_t count,
    uint64_t *sub_S, uint32_t sub_W, const uint64_t *mem, uint32_t mem_mask,
    TxLog *tx_logs, const uint32_t *idx_map
) {
    for (uint32_t k = 0u; k < count; k++) {
        const GnoV91Instr *ins = &instrs[start + k];
        uint32_t dst = ins->dst, src = ins->src;
        uint64_t imm = ins->imm;
        if (ins->op == GNO_V91_OP_LOAD_IND) {
            if (src < GNO_V91_DIM) {
                const uint64_t *ar = sub_S + (size_t)src * sub_W;
                uint64_t *d = (dst < GNO_V91_CONST_LANE) ? (sub_S + (size_t)dst * sub_W) : NULL;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint64_t val = tx_read_word(&tx_logs[idx_map ? idx_map[i] : i], mem, (uint32_t)((ar[i] + imm) & (uint64_t)mem_mask));
                    if (d) d[i] = val;
                }
            }
            continue;
        }
        if (ins->op >= GNO_V91_OP_STORE_IND && ins->op <= GNO_V91_OP_ATOMIC_XOR_IND) {
            if (dst < GNO_V91_DIM && src < GNO_V91_DIM) {
                const uint64_t *ar = sub_S + (size_t)dst * sub_W, *vr = sub_S + (size_t)src * sub_W;
                uint8_t ok = (ins->op == GNO_V91_OP_STORE_IND) ? TX_OP_STORE : (ins->op == GNO_V91_OP_ATOMIC_ADD_IND ? TX_OP_ATOMIC_ADD : TX_OP_ATOMIC_XOR);
                for (uint32_t i = 0u; i < sub_W; i++) {
                    tx_append_op(&tx_logs[idx_map ? idx_map[i] : i], ok, (uint32_t)((ar[i] + imm) & (uint64_t)mem_mask), vr[i]);
                }
            }
            continue;
        }
        if (dst >= GNO_V91_CONST_LANE) continue;
        uint64_t *d = sub_S + (size_t)dst * sub_W;
        const uint64_t *s = (src < GNO_V91_DIM) ? (sub_S + (size_t)src * sub_W) : NULL;
        switch (ins->op) {
            case GNO_V91_OP_MOV:     if (s) memcpy(d, s, (size_t)sub_W * sizeof(uint64_t)); break;
            case GNO_V91_OP_ADD:     if (s) for (uint32_t i = 0u; i < sub_W; i++) d[i] += s[i]; break;
            case GNO_V91_OP_SUB:     if (s) for (uint32_t i = 0u; i < sub_W; i++) d[i] -= s[i]; break;
            case GNO_V91_OP_ADDI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] += imm; break;
            case GNO_V91_OP_MULI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] *= imm; break;
            case GNO_V91_OP_MAC:     if (s) vec_fmadd_u64(d, s, imm, sub_W); break;
            case GNO_V91_OP_SWAP:
                if (src < GNO_V91_CONST_LANE && src != dst) {
                    uint64_t *sr = sub_S + (size_t)src * sub_W;
                    for (uint32_t i = 0u; i < sub_W; i++) { uint64_t t = d[i]; d[i] = sr[i]; sr[i] = t; }
                }
                break;
            case GNO_V91_OP_LOADI:   for (uint32_t i = 0u; i < sub_W; i++) d[i] = imm; break;
            case GNO_V91_OP_XOR:     if (s) for (uint32_t i = 0u; i < sub_W; i++) d[i] ^= s[i]; break;
            case GNO_V91_OP_XORI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] ^= imm; break;
            case GNO_V91_OP_AND:     if (s) for (uint32_t i = 0u; i < sub_W; i++) d[i] &= s[i]; break;
            case GNO_V91_OP_ANDI:    for (uint32_t i = 0u; i < sub_W; i++) d[i] &= imm; break;
            case GNO_V91_OP_OR:      if (s) for (uint32_t i = 0u; i < sub_W; i++) d[i] |= s[i]; break;
            case GNO_V91_OP_SHLI:    { uint32_t sh = (uint32_t)(imm & 63ULL); for (uint32_t i = 0u; i < sub_W; i++) d[i] <<= sh; } break;
            case GNO_V91_OP_SHRI:    { uint32_t sh = (uint32_t)(imm & 63ULL); for (uint32_t i = 0u; i < sub_W; i++) d[i] >>= sh; } break;
            case GNO_V91_OP_CMOV_LT: if (s) for (uint32_t i = 0u; i < sub_W; i++) if (d[i] < s[i]) d[i] = s[i]; break;
            default: break;
        }
    }
}

static void exec_compiled_block_on_subbatch(
    const GnoV91Instr *instrs, const CompiledBlock *cb,
    uint64_t *sub_S, uint64_t *sub_tmp, uint32_t sub_W,
    const uint64_t *mem, uint32_t mem_mask, TxLog *tx_logs, const uint32_t *idx_map, uint32_t *scc_fused
) {
    for (uint32_t s = 0u; s < cb->n_segs; s++) {
        const CompiledSeg *seg = &cb->segs[s];
        if (seg->is_fused) {
            if (seg->has_scc) { apply_scc_contiguous(&seg->scc, sub_S, sub_tmp, sub_W); (*scc_fused)++; }
            else if (seg->use_dense) apply_dense_batch(seg->mat, sub_S, sub_tmp, sub_W);
            else                     apply_csr_batch(seg->csr, sub_S, sub_tmp, sub_W);
        } else {
            exec_unfused_segment_soa(instrs, seg->start, seg->count, sub_S, sub_W, mem, mem_mask, tx_logs, idx_map);
        }
    }
}

static void run_cfg_on_wave_tensor(
    const GnoV91Instr *instrs, const GnoV91BlockDesc *blocks, uint32_t n_blocks, CompiledBlock *cblocks,
    uint64_t *Sw, uint64_t *Sw_tmp, uint32_t *pc_w, uint32_t *steps_w, TxLog *tx_w, uint32_t W,
    const uint64_t *mem, uint32_t mem_mask, uint32_t max_steps, const GnoV91Policy *pol,
    int use_scc_ir, int stop_at_mem_block, WaveArena *ws,
    uint32_t *scc_fused, uint32_t *scc_staged, uint64_t *instr_execs
) {
    for (uint32_t i = 0u; i < W; i++) Sw[(size_t)GNO_V91_CONST_LANE * W + i] = 1ULL;
    for (;;) {
        uint32_t counts[GNO_V91_MAX_BLOCKS], offsets[GNO_V91_MAX_BLOCKS], cur_pos[GNO_V91_MAX_BLOCKS];
        memset(counts, 0, sizeof(uint32_t) * n_blocks);
        uint32_t active_total = 0u;
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps && !(stop_at_mem_block && cblocks[p].has_mem_op)) {
                counts[p]++; active_total++;
            }
        }
        if (active_total == 0u) break;
        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < n_blocks; k++) { offsets[k] = pos; cur_pos[k] = pos; pos += counts[k]; }
        for (uint32_t i = 0u; i < W; i++) {
            uint32_t p = pc_w[i];
            if (p < n_blocks && steps_w[i] < max_steps && !(stop_at_mem_block && cblocks[p].has_mem_op)) {
                ws->sorted_idx[cur_pos[p]++] = i;
            }
        }
        for (uint32_t k = 0u; k < n_blocks; k++) {
            uint32_t sub_W = counts[k];
            if (sub_W == 0u) continue;
            const uint32_t *bidx = ws->sorted_idx + offsets[k];
            const GnoV91BlockDesc *blk = &blocks[k];
            CompiledBlock *cb = &cblocks[k];

            if (cb->is_cycle_entry && cb->M_cycle) {
                uint32_t m = cb->cycle_len, creg = cb->cycle_cond_reg, max_t = 0u;
                for (uint32_t i = 0u; i < sub_W; i++) {
                    uint32_t b = bidx[i], max_full = (max_steps - steps_w[b]) / m;
                    uint64_t cval = Sw[(size_t)creg * W + b], want = (cval <= 1ULL) ? 1ULL : cval;
                    uint32_t t = (want > (uint64_t)max_full) ? max_full : (uint32_t)want;
                    if (t > 65535u) t = 65535u;
                    ws->trip_w[i] = t;
                    if (t > max_t) max_t = t;
                }
                if (max_t >= pol->min_t_for_dyadic) {
                    uint32_t bits = 0u;
                    while ((1u << bits) <= max_t && bits < GNO_V91_MAX_POWERS) bits++;
                    ensure_cycle_powers(cb, bits, use_scc_ir);
                    if (cb->powers_ready) {
                        uint64_t cyc_live = 0ULL;
                        if (!cb->powers_scc_mode) {
                            for (uint32_t ci = 0u; ci < m; ci++) cyc_live |= cblocks[cb->cycle_blocks[ci]].read_mask | cblocks[cb->cycle_blocks[ci]].dirty_mask;
                            cyc_live &= ~(1ULL << GNO_V91_CONST_LANE);
                        }
                        uint32_t avail_bits = (bits <= cb->powers_bits) ? bits : cb->powers_bits;
                        for (uint32_t bit = 0u; bit < avail_bits; bit++) {
                            uint32_t mask = 1u << bit, act_W = 0u;
                            for (uint32_t i = 0u; i < sub_W; i++) if (ws->trip_w[i] & mask) ws->act_idx[act_W++] = bidx[i];
                            if (act_W == 0u) continue;
                            if (cb->powers_scc_mode) {
                                const SccPlan91 *plan = &cb->P_scc[bit];
                                if (act_W == W) { apply_scc_contiguous(plan, Sw, Sw_tmp, W); (*scc_fused)++; }
                                else if (plan->gather_amp_milli <= pol->max_gather_amp_milli) { apply_scc_indexed_fused(plan, Sw, W, ws->act_idx, act_W); (*scc_fused)++; }
                                else { apply_scc_staged(plan, Sw, W, ws->act_idx, act_W, ws->sub_S, ws->sub_tmp); (*scc_staged)++; }
                            } else {
                                const Csr64 *p_csr = &cb->P_csr[bit];
                                const Mat64 *p_mat = &cb->P_dense[bit];
                                uint32_t dens = (p_csr->nnz_non_id * 1000u) / (GNO_V91_CONST_LANE * GNO_V91_DIM);
                                if (act_W == W) {
                                    if (dens >= pol->density_thresh_permille) apply_dense_batch(p_mat, Sw, Sw_tmp, W);
                                    else                                      apply_csr_batch(p_csr, Sw, Sw_tmp, W);
                                } else {
                                    uint64_t lm = cyc_live;
                                    while (lm) {
                                        uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL;
                                        for (uint32_t i = 0u; i < act_W; i++) ws->sub_S[(size_t)r * act_W + i] = Sw[(size_t)r * W + ws->act_idx[i]];
                                    }
                                    for (uint32_t i = 0u; i < act_W; i++) ws->sub_S[(size_t)GNO_V91_CONST_LANE * act_W + i] = 1ULL;
                                    if (dens >= pol->density_thresh_permille) apply_dense_batch(p_mat, ws->sub_S, ws->sub_tmp, act_W);
                                    else                                      apply_csr_batch(p_csr, ws->sub_S, ws->sub_tmp, act_W);
                                    lm = cyc_live;
                                    while (lm) {
                                        uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL;
                                        for (uint32_t i = 0u; i < act_W; i++) Sw[(size_t)r * W + ws->act_idx[i]] = ws->sub_S[(size_t)r * act_W + i];
                                    }
                                }
                            }
                        }
                        uint32_t partial_W = 0u;
                        for (uint32_t i = 0u; i < sub_W; i++) {
                            uint32_t b = bidx[i], t = ws->trip_w[i];
                            if (t == 0u) { ws->act_idx[partial_W++] = b; continue; }
                            *instr_execs += (uint64_t)t * cb->cycle_instr_sum;
                            steps_w[b] += t * m;
                            uint64_t cval = Sw[(size_t)creg * W + b];
                            if (cval <= (uint64_t)t) { Sw[(size_t)creg * W + b] = 0ULL; pc_w[b] = cb->cycle_exit_pc; }
                            else                     { Sw[(size_t)creg * W + b] = cval - (uint64_t)t; pc_w[b] = k; }
                        }
                        if (partial_W == 0u) continue;
                        sub_W = partial_W; bidx = ws->act_idx;
                    }
                }
            }

            if (sub_W < W && cb->n_segs == 1u && cb->segs[0].is_fused && cb->segs[0].has_scc) {
                const SccPlan91 *plan = &cb->segs[0].scc;
                if (plan->gather_amp_milli <= pol->max_gather_amp_milli) { apply_scc_indexed_fused(plan, Sw, W, bidx, sub_W); (*scc_fused)++; }
                else { apply_scc_staged(plan, Sw, W, bidx, sub_W, ws->sub_S, ws->sub_tmp); (*scc_staged)++; }
            } else if (sub_W == W) {
                exec_compiled_block_on_subbatch(instrs, cb, Sw, Sw_tmp, W, mem, mem_mask, tx_w, NULL, scc_fused);
            } else {
                uint64_t live = (cb->read_mask | cb->dirty_mask) & ~(1ULL << GNO_V91_CONST_LANE);
                uint64_t lm = live;
                while (lm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL;
                    for (uint32_t i = 0u; i < sub_W; i++) ws->sub_S[(size_t)r * sub_W + i] = Sw[(size_t)r * W + bidx[i]];
                }
                for (uint32_t i = 0u; i < sub_W; i++) ws->sub_S[(size_t)GNO_V91_CONST_LANE * sub_W + i] = 1ULL;
                exec_compiled_block_on_subbatch(instrs, cb, ws->sub_S, ws->sub_tmp, sub_W, mem, mem_mask, tx_w, bidx, scc_fused);
                uint64_t dm = cb->dirty_mask & ~(1ULL << GNO_V91_CONST_LANE);
                while (dm) {
                    uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL;
                    for (uint32_t i = 0u; i < sub_W; i++) Sw[(size_t)r * W + bidx[i]] = ws->sub_S[(size_t)r * sub_W + i];
                }
            }
            *instr_execs += (uint64_t)sub_W * blk->n_instr;

            uint32_t cr = blk->cond_reg < GNO_V91_DIM ? blk->cond_reg : 0u;
            uint64_t *cr_row = Sw + (size_t)cr * W;
            for (uint32_t i = 0u; i < sub_W; i++) {
                uint32_t b = bidx[i];
                steps_w[b]++;
                switch (blk->term_kind) {
                    case GNO_V91_TERM_HALT:       pc_w[b] = GNO_V91_HALT_PC; break;
                    case GNO_V91_TERM_JUMP:       pc_w[b] = blk->target_true; break;
                    case GNO_V91_TERM_BRANCH_BIT: pc_w[b] = ((cr_row[b] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false; break;
                    case GNO_V91_TERM_BRANCH_LT:  pc_w[b] = (cr_row[b] < blk->cond_imm) ? blk->target_true : blk->target_false; break;
                    case GNO_V91_TERM_LOOP_DEC:
                        if (cr_row[b] > 1ULL) { cr_row[b] -= 1ULL; pc_w[b] = blk->target_true; }
                        else                  { cr_row[b] = 0ULL;  pc_w[b] = blk->target_false; }
                        break;
                    default: pc_w[b] = GNO_V91_HALT_PC; break;
                }
            }
        }
    }
}

static inline void apply_tx_ops(const TxLog *lg, uint64_t *mem, uint32_t *comm_wr_gen, uint32_t gen, uint32_t *any_write) {
    for (uint32_t o = 0u; o < lg->n_ops; o++) {
        uint32_t a = lg->op_addr[o];
        uint8_t  k = lg->op_kind[o];
        if (k == TX_OP_STORE)           mem[a]  = lg->op_val[o];
        else if (k == TX_OP_ATOMIC_ADD) mem[a] += lg->op_val[o];
        else if (k == TX_OP_ATOMIC_XOR) mem[a] ^= lg->op_val[o];
        if (comm_wr_gen) comm_wr_gen[a] = gen;
        if (any_write)   *any_write = 1u;
    }
}

static uint32_t validate_and_commit_prefix(const TxLog *tx_w, uint32_t W, uint64_t *mem, WaveArena *ws, uint32_t mem_words, int *first_ovf) {
    *first_ovf = 0;
    ws->cur_gen++;
    if (ws->cur_gen == 0u) { memset(ws->comm_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t)); ws->cur_gen = 1u; }
    uint32_t gen = ws->cur_gen, any_write = 0u, commit_cnt = 0u;
    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        if (lg->op_overflow) { if (i == 0u) *first_ovf = 1; break; }
        if (lg->read_overflow && any_write) break;
        int conflict = 0;
        for (uint32_t r = 0u; r < lg->n_reads; r++) if (ws->comm_wr_gen[lg->r_addr[r]] == gen) { conflict = 1; break; }
        if (conflict) break;
        apply_tx_ops(lg, mem, ws->comm_wr_gen, gen, &any_write);
        commit_cnt++;
    }
    return commit_cnt;
}

static uint32_t validate_and_commit_indep_set(const TxLog *tx_w, uint32_t W, uint64_t *mem, WaveArena *ws, uint32_t mem_words, int *first_ovf, uint32_t *out_ooo) {
    *first_ovf = 0;
    ws->cur_gen++;
    if (ws->cur_gen == 0u) {
        memset(ws->comm_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_rd_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        memset(ws->abort_wr_gen, 0, (size_t)mem_words * sizeof(uint32_t));
        ws->cur_gen = 1u;
    }
    uint32_t gen = ws->cur_gen;
    uint32_t any_comm_write = 0u, any_abort_write = 0u, any_abort_rd_ovf = 0u, any_abort_op_ovf = 0u;
    uint32_t seen_abort = 0u, commit_cnt = 0u;

    for (uint32_t i = 0u; i < W; i++) {
        const TxLog *lg = &tx_w[i];
        int conflict = 0;
        if (lg->op_overflow) { if (i == 0u) { *first_ovf = 1; ws->comm_flags[0] = 0u; return 0u; } conflict = 1; }
        if (!conflict && lg->read_overflow && (any_comm_write || any_abort_write)) conflict = 1;
        if (!conflict && any_abort_op_ovf && (lg->n_reads > 0u || lg->n_ops > 0u)) conflict = 1;
        if (!conflict && any_abort_rd_ovf && lg->n_ops > 0u) conflict = 1;
        for (uint32_t r = 0u; !conflict && r < lg->n_reads; r++) {
            uint32_t a = lg->r_addr[r];
            if (ws->comm_wr_gen[a] == gen || ws->abort_wr_gen[a] == gen) conflict = 1;
        }
        for (uint32_t o = 0u; !conflict && o < lg->n_ops; o++) {
            uint32_t a = lg->op_addr[o]; uint8_t k = lg->op_kind[o];
            if (ws->abort_rd_gen[a] == gen) { conflict = 1; break; }
            if (ws->abort_wr_gen[a] == gen) {
                uint8_t ak = ws->abort_wr_kind[a];
                if (k == TX_OP_STORE || (k == TX_OP_ATOMIC_ADD && ak != ABORT_KIND_ADD_ONLY) || (k == TX_OP_ATOMIC_XOR && ak != ABORT_KIND_XOR_ONLY)) conflict = 1;
            }
        }
        if (!conflict) {
            apply_tx_ops(lg, mem, ws->comm_wr_gen, gen, &any_comm_write);
            ws->comm_flags[i] = 1u; commit_cnt++;
            if (seen_abort) (*out_ooo)++;
        } else {
            ws->comm_flags[i] = 0u; seen_abort = 1u;
            if (lg->read_overflow) any_abort_rd_ovf = 1u;
            if (lg->op_overflow)   any_abort_op_ovf = 1u;
            for (uint32_t r = 0u; r < lg->n_reads; r++) ws->abort_rd_gen[lg->r_addr[r]] = gen;
            for (uint32_t o = 0u; o < lg->n_ops; o++) {
                uint32_t a = lg->op_addr[o]; uint8_t k = lg->op_kind[o];
                uint8_t want = (k == TX_OP_ATOMIC_ADD) ? ABORT_KIND_ADD_ONLY : (k == TX_OP_ATOMIC_XOR ? ABORT_KIND_XOR_ONLY : ABORT_KIND_NON_COMM);
                if (ws->abort_wr_gen[a] != gen) { ws->abort_wr_gen[a] = gen; ws->abort_wr_kind[a] = want; }
                else if (ws->abort_wr_kind[a] != want) ws->abort_wr_kind[a] = ABORT_KIND_NON_COMM;
                any_abort_write = 1u;
            }
        }
    }
    return commit_cnt;
}

static uint64_t hash_batch_state(const uint64_t *S, const uint32_t *pc, uint32_t B) {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (uint32_t r = 0u; r < GNO_V91_CONST_LANE; r++) {
        const uint64_t *row = S + (size_t)r * B;
        for (uint32_t b = 0u; b < B; b++) {
            uint64_t x = row[b] ^ ((uint64_t)r * 0x9E3779B97F4A7C15ULL + (uint64_t)b * 0xBF58476D1CE4E5B9ULL);
            h ^= x; h = (h << 13) | (h >> 51); h *= 0x94D049BB133111EBULL;
        }
    }
    for (uint32_t b = 0u; b < B; b++) {
        h ^= ((uint64_t)pc[b] + 0xD1B54A32D192ED03ULL * (uint64_t)(b + 1u));
        h = (h << 7) | (h >> 57);
    }
    return h;
}

static uint64_t hash_mem_array(const uint64_t *mem, uint32_t mem_words) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (uint32_t w = 0u; w < mem_words; w++) {
        h ^= mem[w] + 0x9E3779B97F4A7C15ULL * (uint64_t)(w + 1u);
        h = (h << 11) | (h >> 53);
        h *= 0xBF58476D1CE4E5B9ULL;
    }
    return h;
}

/* =========================================================================
 * Main Entry Point: Multi-Program Persistent OS Command-Buffer Stream
 * ========================================================================= */
int gno_v91_run_os_stream(
    const GnoV91Instr *all_instrs,
    uint32_t n_all_instrs,
    const GnoV91BlockDesc *all_blocks,
    uint32_t n_all_blocks,
    const GnoV91ProgramDesc *programs,
    uint32_t n_programs,
    const GnoV91DispatchCmd *cmds,
    uint32_t n_cmds,
    const uint32_t *stream_init_pc,
    const uint32_t *stream_init_lc,
    uint32_t mem_words,
    uint32_t mem_seed,
    uint32_t mode,
    const GnoV91Policy *policy,
    GnoV91StreamResult *out
) {
    if (!all_instrs || !all_blocks || !programs || !cmds || !stream_init_pc || !out || n_programs == 0u || n_cmds == 0u) return -1;
    if (mem_words == 0u || (mem_words & (mem_words - 1u)) != 0u) return -2;
    (void)n_all_instrs; (void)n_all_blocks;

    GnoV91Policy pol;
    if (policy) {
        pol = *policy;
    } else {
        pol.density_thresh_permille = 350u;
        pol.min_blk_instr_for_fuse  = 8u;
        pol.min_t_for_dyadic        = 2u;
        pol.init_window             = 128u;
        pol.min_window              = 16u;
        pol.headroom_permille       = 1500u;
        pol.grow_permille           = 2000u;
        pol.serial_fallback_thresh  = 12u;
        pol.enable_prefix_hoist     = 1u;
        pol.indep_init_window       = 256u;
        pol.indep_shrink_permille   = 400u;
        pol.enable_blind_fastpath   = 1u;
        pol.max_gather_amp_milli    = 2500u;
        pol.l1_cap                  = 4u;
        pol.l2_cap                  = 16u;
        pol.promote_hits            = 2u;
    }
    if (pol.min_window == 0u) pol.min_window = 8u;
    if (pol.init_window < pol.min_window) pol.init_window = pol.min_window;
    if (pol.indep_init_window < pol.min_window) pol.indep_init_window = pol.min_window;
    if (pol.headroom_permille < 1000u) pol.headroom_permille = 1000u;
    if (pol.grow_permille < 1000u) pol.grow_permille = 1000u;
    if (pol.min_t_for_dyadic < 2u) pol.min_t_for_dyadic = 2u;

    memset(out, 0, sizeof(*out));
    out->mode = mode;
    out->n_dispatches = n_cmds;
    out->mem_words = mem_words;
    out->avx512_active = GNO_V91_HAS_AVX512;

    uint64_t *mem = (uint64_t *)malloc((size_t)mem_words * sizeof(uint64_t));
    if (!mem) return -3;
    uint64_t mem_rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)mem_seed * 0x9E3779B97F4A7C15ULL);
    for (uint32_t w = 0u; w < mem_words; w++) mem[w] = splitmix64_next(&mem_rng);
    const uint32_t mem_mask = mem_words - 1u;

    int use_scc_ir     = (mode >= GNO_V91_MODE_M2_V90_COLD_NOCACHE) ? 1 : 0;
    int use_flow_taint = (mode >= GNO_V91_MODE_M2_V90_COLD_NOCACHE) ? 1 : 0;
    int use_cache      = (mode >= GNO_V91_MODE_M3_V91_FLAT_LRU) ? 1 : 0;
    int persistent_ws  = (mode >= GNO_V91_MODE_M3_V91_FLAT_LRU) ? 1 : 0;

    PlanCache91 cache;
    if (mode == GNO_V91_MODE_M3_V91_FLAT_LRU) {
        init_plan_cache(&cache, pol.l1_cap, 0u, 1u);
    } else if (mode == GNO_V91_MODE_M4_V91_L1L2_SR) {
        init_plan_cache(&cache, pol.l1_cap, pol.l2_cap, pol.promote_hits);
    }

    WaveArena arena;
    memset(&arena, 0, sizeof(arena));

    uint64_t stream_hash = 0xD1B54A32D192ED03ULL;
    double t_start = now_us();

    for (uint32_t ci = 0u; ci < n_cmds; ci++) {
        const GnoV91DispatchCmd *cmd = &cmds[ci];
        if (cmd->catalog_idx >= n_programs || cmd->batch_size == 0u) {
            free_wave_arena(&arena);
            if (use_cache) { free_plan_cache(&cache); }
            free(mem);
            return -4;
        }
        const GnoV91ProgramDesc *pdesc = &programs[cmd->catalog_idx];
        const GnoV91BlockDesc *blocks = all_blocks + pdesc->block_offset;
        uint32_t n_blocks = pdesc->n_blocks, B = cmd->batch_size, max_steps = pdesc->max_steps;

        if (!persistent_ws) free_wave_arena(&arena);
        if (ensure_wave_arena(&arena, B, mem_words, &out->workspace_allocs) != 0) {
            if (use_cache) { free_plan_cache(&cache); }
            free(mem);
            return -5;
        }

        /* Deterministic per-dispatch initial register state */
        uint64_t rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)cmd->seed * 0x9E3779B97F4A7C15ULL);
        for (uint32_t r = 0u; r < GNO_V91_CONST_LANE; r++) {
            uint64_t *row = arena.S + (size_t)r * B;
            for (uint32_t b = 0u; b < B; b++) row[b] = splitmix64_next(&rng);
        }
        for (uint32_t b = 0u; b < B; b++) arena.S[(size_t)GNO_V91_CONST_LANE * B + b] = 1ULL;
        if (stream_init_lc && cmd->init_lc_offset != 0xFFFFFFFFu) {
            const uint32_t *lc = stream_init_lc + cmd->init_lc_offset;
            for (uint32_t b = 0u; b < B; b++) arena.S[b] = (uint64_t)lc[b];
        }
        memcpy(arena.pc, stream_init_pc + cmd->init_pc_offset, (size_t)B * sizeof(uint32_t));
        memset(arena.steps_ckpt, 0, (size_t)B * sizeof(uint32_t));

        if (mode == GNO_V91_MODE_M0_SCALAR_SERIAL) {
            double te0 = now_us();
            for (uint32_t b = 0u; b < B; b++) {
                exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b, B, mem, mem_mask, 0u, max_steps, &out->total_instr_execs);
            }
            out->exec_us += (now_us() - te0);
            out->total_waves += B;
        } else {
            CompiledProgramPlan cold_plan;
            CompiledProgramPlan *plan = NULL;
            if (use_cache) {
                plan = cache_lookup_or_compile(
                    &cache, all_instrs, blocks, pdesc, &pol, use_scc_ir, use_flow_taint,
                    &out->l1_hits, &out->l2_hits, &out->cache_misses, &out->version_invalidations, &out->compile_us
                );
            } else {
                out->cache_misses++;
                double tc0 = now_us();
                if (compile_program_plan(all_instrs, blocks, n_blocks, pdesc->prog_id, pdesc->prog_version, &pol, use_scc_ir, use_flow_taint, &cold_plan) == 0) {
                    plan = &cold_plan;
                }
                out->compile_us += (now_us() - tc0);
            }
            if (!plan) { free_wave_arena(&arena); if (use_cache) { free_plan_cache(&cache); } free(mem); return -6; }

            if (!plan->has_any_store) {
                double te0 = now_us();
                memset(arena.steps_w, 0, (size_t)B * sizeof(uint32_t));
                for (uint32_t i = 0u; i < B; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                run_cfg_on_wave_tensor(all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_w, arena.tx_w,
                                       B, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &arena,
                                       &out->total_scc_fused, &out->total_scc_staged, &out->total_instr_execs);
                out->exec_us += (now_us() - te0);
                out->total_waves += 1u;
            } else if (!plan->has_any_load && pol.enable_blind_fastpath) {
                const uint32_t tile_cap = (B <= 256u) ? B : 256u;
                for (uint32_t base = 0u; base < B; base += tile_cap) {
                    uint32_t W = (base + tile_cap <= B) ? tile_cap : (B - base);
                    double te0 = now_us();
                    uint64_t lm = plan->global_live_mask;
                    while (lm) { uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL; memcpy(arena.Sw + (size_t)r * W, arena.S + (size_t)r * B + base, (size_t)W * sizeof(uint64_t)); }
                    memcpy(arena.pc_w, arena.pc + base, (size_t)W * sizeof(uint32_t));
                    memset(arena.steps_w, 0, (size_t)W * sizeof(uint32_t));
                    for (uint32_t i = 0u; i < W; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                    run_cfg_on_wave_tensor(all_instrs, blocks, n_blocks, plan->cblocks, arena.Sw, arena.Sw_tmp, arena.pc_w, arena.steps_w, arena.tx_w,
                                           W, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &arena,
                                           &out->total_scc_fused, &out->total_scc_staged, &out->total_instr_execs);
                    double te1 = now_us(); out->exec_us += (te1 - te0);
                    for (uint32_t i = 0u; i < W; i++) apply_tx_ops(&arena.tx_w[i], mem, NULL, 0u, NULL);
                    uint64_t dm = plan->global_dirty_mask;
                    while (dm) { uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL; memcpy(arena.S + (size_t)r * B + base, arena.Sw + (size_t)r * W, (size_t)W * sizeof(uint64_t)); }
                    memcpy(arena.pc + base, arena.pc_w, (size_t)W * sizeof(uint32_t));
                    out->commit_us += (now_us() - te1);
                }
                out->total_waves += 1u;
            } else if (!plan->addr_load_tainted) {
                if (pol.enable_prefix_hoist && plan->has_pure_reg_block) {
                    double tp0 = now_us();
                    run_cfg_on_wave_tensor(all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_ckpt, arena.tx_w,
                                           B, mem, mem_mask, max_steps, &pol, use_scc_ir, 1, &arena,
                                           &out->total_scc_fused, &out->total_scc_staged, &out->total_instr_execs);
                    out->exec_us += (now_us() - tp0);
                }
                uint32_t rem = B;
                for (uint32_t i = 0u; i < B; i++) arena.active_ids[i] = i;
                uint32_t mem_cap = (mem_words / 2u);
                if (mem_cap < pol.min_window) mem_cap = pol.min_window;
                uint32_t cur_W = pol.indep_init_window;
                if (cur_W > mem_cap) cur_W = mem_cap;
                if (cur_W > B) cur_W = B;
                uint32_t low_streak = 0u;
                uint32_t eff_fb = pol.serial_fallback_thresh;
                if (use_scc_ir && plan->has_any_cycle && eff_fb > 4u) eff_fb = 4u;

                while (rem > 0u) {
                    if (eff_fb > 0u && low_streak >= 2u) {
                        double te0 = now_us();
                        for (uint32_t i = 0u; i < rem; i++) {
                            uint32_t b = arena.active_ids[i];
                            exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b, B, mem, mem_mask, arena.steps_ckpt[b], max_steps, &out->total_instr_execs);
                        }
                        out->exec_us += (now_us() - te0);
                        out->total_waves += 1u;
                        break;
                    }
                    uint32_t W = (cur_W < rem) ? cur_W : rem;
                    if (W == 0u) W = 1u;
                    out->total_waves++;
                    double te0 = now_us();
                    uint64_t lm = plan->global_live_mask;
                    while (lm) {
                        uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL;
                        const uint64_t *src_r = arena.S + (size_t)r * B;
                        uint64_t *dst_r = arena.Sw + (size_t)r * W;
                        for (uint32_t i = 0u; i < W; i++) dst_r[i] = src_r[arena.active_ids[i]];
                    }
                    for (uint32_t i = 0u; i < W; i++) {
                        uint32_t b = arena.active_ids[i];
                        arena.pc_w[i] = arena.pc[b]; arena.steps_w[i] = arena.steps_ckpt[b];
                        arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u;
                    }
                    run_cfg_on_wave_tensor(all_instrs, blocks, n_blocks, plan->cblocks, arena.Sw, arena.Sw_tmp, arena.pc_w, arena.steps_w, arena.tx_w,
                                           W, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &arena,
                                           &out->total_scc_fused, &out->total_scc_staged, &out->total_instr_execs);
                    double te1 = now_us(); out->exec_us += (te1 - te0);

                    int first_ovf = 0;
                    uint32_t commit_cnt = validate_and_commit_indep_set(arena.tx_w, W, mem, &arena, mem_words, &first_ovf, &out->total_ooo_commits);
                    if (first_ovf) {
                        uint32_t b0 = arena.active_ids[0];
                        exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b0, B, mem, mem_mask, arena.steps_ckpt[b0], max_steps, &out->total_instr_execs);
                        arena.comm_flags[0] = 1u; commit_cnt = 1u;
                    } else if (commit_cnt > 0u) {
                        uint32_t n_c = 0u;
                        for (uint32_t i = 0u; i < W; i++) {
                            if (arena.comm_flags[i]) {
                                uint32_t b = arena.active_ids[i];
                                arena.sorted_idx[n_c] = i; arena.act_idx[n_c] = b; arena.pc[b] = arena.pc_w[i]; n_c++;
                            }
                        }
                        uint64_t dm = plan->global_dirty_mask;
                        while (dm) {
                            uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL;
                            uint64_t *dst_r = arena.S + (size_t)r * B;
                            const uint64_t *src_r = arena.Sw + (size_t)r * W;
                            for (uint32_t j = 0u; j < n_c; j++) dst_r[arena.act_idx[j]] = src_r[arena.sorted_idx[j]];
                        }
                    }
                    uint32_t aborts = W - commit_cnt;
                    out->total_aborts += aborts;
                    uint32_t new_rem = 0u;
                    for (uint32_t i = 0u; i < W; i++) if (!arena.comm_flags[i]) arena.active_ids[new_rem++] = arena.active_ids[i];
                    for (uint32_t i = W; i < rem; i++) arena.active_ids[new_rem++] = arena.active_ids[i];
                    rem = new_rem;
                    out->commit_us += (now_us() - te1);

                    if (eff_fb > 0u && commit_cnt < eff_fb && W >= pol.min_window) low_streak++; else low_streak = 0u;
                    if (aborts == 0u) {
                        uint64_t g = ((uint64_t)cur_W * pol.grow_permille) / 1000ULL;
                        if (g < (uint64_t)cur_W + 16ULL) g = (uint64_t)cur_W + 16ULL;
                        cur_W = (g > (uint64_t)B) ? B : (uint32_t)g;
                    } else if ((uint64_t)commit_cnt * 1000ULL < (uint64_t)W * pol.indep_shrink_permille) {
                        uint64_t nw = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                        if (nw < (uint64_t)pol.min_window) nw = (uint64_t)pol.min_window;
                        cur_W = (nw > (uint64_t)B) ? B : (uint32_t)nw;
                    }
                }
            } else {
                /* Load-tainted prefix-commit OCC fallback */
                if (pol.enable_prefix_hoist && plan->has_pure_reg_block) {
                    double tp0 = now_us();
                    run_cfg_on_wave_tensor(all_instrs, blocks, n_blocks, plan->cblocks, arena.S, arena.Sw_tmp, arena.pc, arena.steps_ckpt, arena.tx_w,
                                           B, mem, mem_mask, max_steps, &pol, use_scc_ir, 1, &arena,
                                           &out->total_scc_fused, &out->total_scc_staged, &out->total_instr_execs);
                    out->exec_us += (now_us() - tp0);
                }
                uint32_t committed = 0u, cur_W = (pol.init_window < B) ? pol.init_window : B, low_streak = 0u;
                while (committed < B) {
                    uint32_t rem = B - committed;
                    if (pol.serial_fallback_thresh > 0u && low_streak >= 2u) {
                        double te0 = now_us();
                        for (uint32_t b = committed; b < B; b++) {
                            exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, b, B, mem, mem_mask, arena.steps_ckpt[b], max_steps, &out->total_instr_execs);
                        }
                        out->exec_us += (now_us() - te0);
                        out->total_waves += 1u;
                        break;
                    }
                    uint32_t W = (cur_W < rem) ? cur_W : rem;
                    if (W == 0u) W = 1u;
                    out->total_waves++;
                    double te0 = now_us();
                    uint64_t lm = plan->global_live_mask;
                    while (lm) { uint32_t r = (uint32_t)__builtin_ctzll(lm); lm &= lm - 1ULL; memcpy(arena.Sw + (size_t)r * W, arena.S + (size_t)r * B + committed, (size_t)W * sizeof(uint64_t)); }
                    memcpy(arena.pc_w, arena.pc + committed, (size_t)W * sizeof(uint32_t));
                    memcpy(arena.steps_w, arena.steps_ckpt + committed, (size_t)W * sizeof(uint32_t));
                    for (uint32_t i = 0u; i < W; i++) { arena.tx_w[i].n_reads = 0u; arena.tx_w[i].n_ops = 0u; arena.tx_w[i].read_overflow = 0u; arena.tx_w[i].op_overflow = 0u; }
                    run_cfg_on_wave_tensor(all_instrs, blocks, n_blocks, plan->cblocks, arena.Sw, arena.Sw_tmp, arena.pc_w, arena.steps_w, arena.tx_w,
                                           W, mem, mem_mask, max_steps, &pol, use_scc_ir, 0, &arena,
                                           &out->total_scc_fused, &out->total_scc_staged, &out->total_instr_execs);
                    double te1 = now_us(); out->exec_us += (te1 - te0);
                    int first_ovf = 0;
                    uint32_t commit_cnt = validate_and_commit_prefix(arena.tx_w, W, mem, &arena, mem_words, &first_ovf);
                    if (first_ovf) {
                        exec_single_context_direct(all_instrs, blocks, n_blocks, arena.S, arena.pc, committed, B, mem, mem_mask, arena.steps_ckpt[committed], max_steps, &out->total_instr_execs);
                        commit_cnt = 1u;
                    } else if (commit_cnt > 0u) {
                        uint64_t dm = plan->global_dirty_mask;
                        while (dm) { uint32_t r = (uint32_t)__builtin_ctzll(dm); dm &= dm - 1ULL; memcpy(arena.S + (size_t)r * B + committed, arena.Sw + (size_t)r * W, (size_t)commit_cnt * sizeof(uint64_t)); }
                        memcpy(arena.pc + committed, arena.pc_w, (size_t)commit_cnt * sizeof(uint32_t));
                    }
                    out->commit_us += (now_us() - te1);
                    uint32_t aborts = W - commit_cnt;
                    out->total_aborts += aborts;
                    committed += commit_cnt;
                    if (pol.serial_fallback_thresh > 0u && commit_cnt < pol.serial_fallback_thresh && W >= pol.min_window) low_streak++; else low_streak = 0u;
                    if (aborts == 0u) {
                        uint64_t g = ((uint64_t)cur_W * pol.grow_permille) / 1000ULL;
                        if (g < (uint64_t)cur_W + 16ULL) g = (uint64_t)cur_W + 16ULL;
                        cur_W = (g > (uint64_t)B) ? B : (uint32_t)g;
                    } else {
                        uint64_t nw = ((uint64_t)commit_cnt * pol.headroom_permille) / 1000ULL;
                        if (nw < (uint64_t)pol.min_window) nw = (uint64_t)pol.min_window;
                        cur_W = (nw > (uint64_t)B) ? B : (uint32_t)nw;
                    }
                }
            }
            if (!use_cache) free_program_plan(&cold_plan);
        }

        out->total_tx_committed += B;
        uint64_t bh = hash_batch_state(arena.S, arena.pc, B);
        stream_hash ^= bh + 0x9E3779B97F4A7C15ULL * (uint64_t)(ci + 1u);
        stream_hash = (stream_hash << 17) | (stream_hash >> 47);
        stream_hash *= 0xBF58476D1CE4E5B9ULL;
    }

    double total_us = now_us() - t_start;
    if (total_us < 1e-6) total_us = 1e-6;
    out->total_us = total_us;
    out->m_tx_per_sec = (double)out->total_tx_committed / total_us;
    out->final_mem_xor_64 = hash_mem_array(mem, mem_words);
    out->stream_xor_64 = stream_hash ^ out->final_mem_xor_64;

    free_wave_arena(&arena);
    if (use_cache) free_plan_cache(&cache);
    free(mem);
    return 0;
}
