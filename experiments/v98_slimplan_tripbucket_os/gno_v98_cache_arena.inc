/* =========================================================================
 * Compiled Program Plan (Reg4SCC + Direct Composite-Power + Incremental Dyadic)
 * ========================================================================= */
#define GNO_V98_MAX_SEGMENTS 16u

typedef struct {
    uint8_t    is_fused;
    uint8_t    has_scc;
    uint32_t   start;
    uint32_t   count;
    SccPlan98 *scc; /* Innovation A (v9.8): lazily allocated only when is_fused && has_scc */
} CompiledSeg;

typedef struct {
    uint8_t   valid;
    uint32_t  trip_count;
    uint64_t  lru_tick;
    SccPlan98 scc;
} DirectPowEntry98;

typedef struct {
    DirectPowEntry98 entries[GNO_V98_MAX_DIRECT_POW];
    uint64_t         tick;
} DirectPowCache98;

typedef struct {
    uint32_t             n_segs;
    CompiledSeg          segs[GNO_V98_MAX_SEGMENTS];
    uint32_t             affine_instr_count; /* K_affine: fusible affine instructions in this block */
    uint8_t              pure_affine;
    uint8_t              in_loop_cycle;      /* 1 if block belongs to a pure-affine LOOP_DEC cycle */
    uint8_t              has_mem_op;
    uint8_t              has_load_op;
    uint8_t              has_store_op;
    uint64_t             dirty_mask;
    uint64_t             read_mask;
    uint8_t              is_cycle_entry;
    uint8_t              cycle_len;
    uint8_t              cycle_blocks[GNO_V98_MAX_CYCLE_LEN];
    uint32_t             cycle_exit_pc;
    uint32_t             cycle_cond_reg;
    uint32_t             cycle_instr_sum;
    uint8_t              powers_ready;
    Mat64               *M_cycle;
    uint64_t            *P_mat_compact;      /* Compact d_act*(d_act+1) dyadic power matrices M^(2^b) */
    uint8_t              p_act_regs[GNO_V98_DIM];
    uint8_t              p_d_act;
    WccCyclePartition98 *wcc_part;           /* Innovation A (v9.8): lazily allocated on cycle blocks */
    uint8_t              wcc_part_ready;
    SccPlan98           *P_scc;
    uint32_t             powers_bits;
    uint32_t             scc_built_mask;     /* Bitmask of materialized P_scc[b] entries */
    DirectPowCache98    *direct_pow_cache;   /* Innovation A (v9.8): lazily allocated on direct-pow cycles */
} CompiledBlock;

#define GNO_V98_LEGACY_BLOCK_EXTRA_BYTES (GNO_V98_MAX_SEGMENTS * sizeof(SccPlan98) + sizeof(DirectPowCache98) + sizeof(WccCyclePartition98))

typedef struct {
    uint8_t        valid;
    uint8_t        tier;               /* 0 = Tier-0 cold direct SoA, 1 = Tier-1 full SCC + cycles */
    uint32_t       prog_id;
    uint32_t       prog_version;
    uint64_t       lru_tick;
    uint32_t       hit_count;
    uint32_t       hits_since_compile;
    uint32_t       n_blocks;
    uint32_t       affine_instr_count;
    CompiledBlock *cblocks;
    void          *legacy_inline_pad;  /* Non-NULL only in M1..M3 to preserve exact v9.7 inline footprint */
    uint64_t       global_live_mask;
    uint64_t       global_dirty_mask;
    uint64_t       post_prefix_live_mask;  /* Innovation C (v9.8): live mask reachable from mem blocks */
    uint64_t       post_prefix_dirty_mask; /* Innovation C (v9.8): dirty mask reachable from mem blocks */
    uint8_t        has_any_mem;
    uint8_t        has_any_load;
    uint8_t        has_any_store;
    uint8_t        has_pure_reg_block;
    uint8_t        has_any_cycle;
    uint32_t       addr_load_tainted;
} CompiledProgramPlan;

static void free_program_plan(CompiledProgramPlan *plan) {
    if (!plan || !plan->valid) return;
    if (plan->cblocks) {
        for (uint32_t k = 0u; k < plan->n_blocks; k++) {
            CompiledBlock *cb = &plan->cblocks[k];
            for (uint32_t s = 0u; s < cb->n_segs; s++) {
                if (cb->segs[s].scc) {
                    free_scc_plan(cb->segs[s].scc);
                    free(cb->segs[s].scc);
                }
            }
            free(cb->M_cycle);
            free(cb->P_mat_compact);
            free(cb->wcc_part);
            if (cb->P_scc) {
                for (uint32_t p = 0u; p < cb->powers_bits; p++) free_scc_plan(&cb->P_scc[p]);
                free(cb->P_scc);
            }
            if (cb->direct_pow_cache) {
                for (uint32_t d = 0u; d < GNO_V98_MAX_DIRECT_POW; d++) {
                    if (cb->direct_pow_cache->entries[d].valid) {
                        free_scc_plan(&cb->direct_pow_cache->entries[d].scc);
                    }
                }
                free(cb->direct_pow_cache);
            }
        }
        free(plan->cblocks);
    }
    free(plan->legacy_inline_pad);
    memset(plan, 0, sizeof(*plan));
}

/* Innovation C (v9.8): CFG reachability from memory blocks for post-prefix narrow OCC masks */
static void compute_post_prefix_masks(
    const GnoV98BlockDesc *blocks,
    uint32_t n_blocks,
    CompiledProgramPlan *plan
) {
    uint32_t reach = 0u;
    uint32_t queue[GNO_V98_MAX_BLOCKS];
    uint32_t qh = 0u, qt = 0u;
    for (uint32_t k = 0u; k < n_blocks && k < GNO_V98_MAX_BLOCKS; k++) {
        if (plan->cblocks[k].has_mem_op) {
            reach |= (1u << k);
            queue[qt++] = k;
        }
    }
    while (qh < qt) {
        uint32_t u = queue[qh++];
        const GnoV98BlockDesc *b = &blocks[u];
        if (b->term_kind == GNO_V98_TERM_HALT) continue;
        uint32_t nxt[2] = { b->target_true, b->target_false };
        uint32_t n_nxt = (b->term_kind == GNO_V98_TERM_JUMP) ? 1u : 2u;
        for (uint32_t e = 0u; e < n_nxt; e++) {
            uint32_t v = nxt[e];
            if (v < n_blocks && v < GNO_V98_MAX_BLOCKS && !(reach & (1u << v))) {
                reach |= (1u << v);
                queue[qt++] = v;
            }
        }
    }
    uint64_t plive = 0ULL, pdirty = 0ULL;
    for (uint32_t k = 0u; k < n_blocks && k < GNO_V98_MAX_BLOCKS; k++) {
        if (reach & (1u << k)) {
            plive  |= plan->cblocks[k].read_mask | plan->cblocks[k].dirty_mask;
            pdirty |= plan->cblocks[k].dirty_mask;
        }
    }
    plan->post_prefix_live_mask  = plive  & ~(1ULL << GNO_V98_CONST_LANE);
    plan->post_prefix_dirty_mask = pdirty & ~(1ULL << GNO_V98_CONST_LANE);
}

/* =========================================================================
 * Pre-Fusion LOOP_DEC Cycle Block Detection & Dual-Gate WCC (v9.5+)
 * ========================================================================= */
static uint8_t mark_loop_cycle_blocks(
    const GnoV98Instr *instrs,
    const GnoV98BlockDesc *blocks,
    uint32_t n_blocks,
    uint8_t in_loop_cycle[GNO_V98_MAX_BLOCKS]
) {
    memset(in_loop_cycle, 0, sizeof(uint8_t) * GNO_V98_MAX_BLOCKS);
    uint8_t pure_aff[GNO_V98_MAX_BLOCKS];
    for (uint32_t k = 0u; k < n_blocks; k++) {
        uint8_t pa = 1u;
        uint32_t off = blocks[k].instr_offset, n = blocks[k].n_instr;
        for (uint32_t i = 0u; i < n; i++) {
            if (!is_affine_op(instrs[off + i].op)) { pa = 0u; break; }
        }
        pure_aff[k] = pa;
    }

    uint8_t has_any_cycle = 0u;
    for (uint32_t k0 = 0u; k0 < n_blocks; k0++) {
        if (!pure_aff[k0]) continue;
        uint8_t chain[GNO_V98_MAX_CYCLE_LEN];
        uint32_t visited = 0u, cur = k0, len = 0u;
        int valid = 0;
        while (len < GNO_V98_MAX_CYCLE_LEN) {
            if (cur >= n_blocks || (visited & (1u << cur))) break;
            if (!pure_aff[cur]) break;
            visited |= (1u << cur);
            chain[len++] = (uint8_t)cur;
            const GnoV98BlockDesc *b = &blocks[cur];
            if (b->term_kind == GNO_V98_TERM_JUMP) {
                cur = b->target_true;
            } else if (b->term_kind == GNO_V98_TERM_LOOP_DEC &&
                       b->target_true == k0 &&
                       b->cond_reg < GNO_V98_CONST_LANE) {
                valid = 1;
                break;
            } else {
                break;
            }
        }
        if (!valid) continue;
        uint32_t tail_blk = chain[len - 1u];
        uint32_t creg = blocks[tail_blk].cond_reg;
        int clob = 0;
        for (uint32_t idx = 0u; idx < len && !clob; idx++) {
            uint32_t bk = chain[idx];
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                const GnoV98Instr *ins = &instrs[blocks[bk].instr_offset + j];
                if (ins->dst == creg || (ins->op == GNO_V98_OP_SWAP && ins->src == creg)) {
                    clob = 1;
                    break;
                }
            }
        }
        if (clob) continue;
        for (uint32_t idx = 0u; idx < len; idx++) in_loop_cycle[chain[idx]] = 1u;
        has_any_cycle = 1u;
    }
    return has_any_cycle;
}

static int eval_wcc_fusion_gate(
    const GnoV98Instr *instrs,
    uint32_t start,
    uint32_t K,
    uint32_t r_mono,
    uint8_t in_loop_cycle,
    const GnoV98Policy *pol,
    int use_wcc_fusion,
    int use_depth_aware_wcc,
    int *was_depth_rejected
) {
    if (was_depth_rejected) *was_depth_rejected = 0;
    if (K < pol->min_blk_instr_for_fuse) return 0;

    int mono_ok = (r_mono * r_mono <= 2u * K);
    if (mono_ok) return 1;
    if (!use_wcc_fusion) return 0;

    uint32_t r_wcc = 0u;
    uint32_t wcc_cost = compute_affine_run_wcc_cost(instrs, start, K, &r_wcc);
    int wcc_budget_ok = ((uint64_t)wcc_cost * 1000ULL <= (uint64_t)pol->wcc_cost_budget_milli * (uint64_t)K);
    if (!wcc_budget_ok) return 0;

    if (!use_depth_aware_wcc) {
        return 2;
    }
    if (in_loop_cycle) {
        return 3;
    }
    int depth_ok = (1000ULL * (uint64_t)K >= (uint64_t)pol->wcc_min_depth_milli * (uint64_t)r_wcc);
    if (depth_ok) {
        return 2;
    }
    if (was_depth_rejected) *was_depth_rejected = 1;
    return 0;
}

static void scan_block_metadata(
    const GnoV98Instr *instrs,
    const GnoV98BlockDesc *blk,
    const GnoV98Policy *pol,
    int use_wcc_fusion,
    int use_depth_aware_wcc,
    uint8_t in_loop_cycle,
    CompiledBlock *cb,
    uint32_t *wcc_depth_rejected
) {
    memset(cb, 0, sizeof(*cb));
    cb->pure_affine = 1u;
    cb->in_loop_cycle = in_loop_cycle;
    uint32_t off = blk->instr_offset, n = blk->n_instr;
    uint32_t run_start = off;
    uint32_t run_len = 0u;
    uint64_t run_dirty = 0ULL;

    for (uint32_t i = 0u; i < n; i++) {
        const GnoV98Instr *ins = &instrs[off + i];
        if (is_affine_op(ins->op)) {
            if (run_len == 0u) run_start = off + i;
            run_len++;
            if (ins->dst < GNO_V98_CONST_LANE) run_dirty |= (1ULL << ins->dst);
            if (ins->op == GNO_V98_OP_SWAP && ins->src < GNO_V98_CONST_LANE) run_dirty |= (1ULL << ins->src);
        } else {
            cb->pure_affine = 0u;
            if (run_len >= pol->min_blk_instr_for_fuse) {
                int depth_rej = 0;
                int gate = eval_wcc_fusion_gate(
                    instrs, run_start, run_len, popcnt64(run_dirty), in_loop_cycle,
                    pol, use_wcc_fusion, use_depth_aware_wcc, &depth_rej
                );
                if (gate > 0) cb->affine_instr_count += run_len;
                else if (depth_rej && wcc_depth_rejected) (*wcc_depth_rejected)++;
            }
            run_len = 0u;
            run_dirty = 0ULL;
        }

        if (ins->op == GNO_V98_OP_LOAD_IND) {
            cb->has_mem_op = 1u; cb->has_load_op = 1u;
            if (ins->dst < GNO_V98_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V98_DIM) cb->read_mask |= (1ULL << ins->src);
        } else if (ins->op >= GNO_V98_OP_STORE_IND && ins->op <= GNO_V98_OP_ATOMIC_XOR_IND) {
            cb->has_mem_op = 1u; cb->has_store_op = 1u;
            if (ins->dst < GNO_V98_DIM) cb->read_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V98_DIM) cb->read_mask |= (1ULL << ins->src);
        } else {
            if (ins->dst < GNO_V98_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->op == GNO_V98_OP_SWAP && ins->src < GNO_V98_CONST_LANE) {
                cb->dirty_mask |= (1ULL << ins->src);
                cb->read_mask  |= (1ULL << ins->src) | (1ULL << ins->dst);
            } else {
                if (ins->src < GNO_V98_DIM) cb->read_mask |= (1ULL << ins->src);
                if (ins->op != GNO_V98_OP_MOV && ins->op != GNO_V98_OP_LOADI && ins->dst < GNO_V98_DIM) cb->read_mask |= (1ULL << ins->dst);
            }
        }
    }

    if (run_len >= pol->min_blk_instr_for_fuse) {
        int depth_rej = 0;
        int gate = eval_wcc_fusion_gate(
            instrs, run_start, run_len, popcnt64(run_dirty), in_loop_cycle,
            pol, use_wcc_fusion, use_depth_aware_wcc, &depth_rej
        );
        if (gate > 0) cb->affine_instr_count += run_len;
        else if (depth_rej && wcc_depth_rejected) (*wcc_depth_rejected)++;
    }

    if (blk->term_kind == GNO_V98_TERM_LOOP_DEC && blk->cond_reg < GNO_V98_CONST_LANE) {
        cb->dirty_mask |= (1ULL << blk->cond_reg);
        cb->read_mask  |= (1ULL << blk->cond_reg);
    } else if ((blk->term_kind == GNO_V98_TERM_BRANCH_BIT || blk->term_kind == GNO_V98_TERM_BRANCH_LT) && blk->cond_reg < GNO_V98_DIM) {
        cb->read_mask |= (1ULL << blk->cond_reg);
    }
}

static void compile_block_tier0(
    const GnoV98Instr *instrs,
    const GnoV98BlockDesc *blk,
    const GnoV98Policy *pol,
    int use_wcc_fusion,
    int use_depth_aware_wcc,
    uint8_t in_loop_cycle,
    CompiledBlock *cb,
    uint32_t *wcc_depth_rejected
) {
    scan_block_metadata(instrs, blk, pol, use_wcc_fusion, use_depth_aware_wcc, in_loop_cycle, cb, wcc_depth_rejected);
    if (blk->n_instr > 0u) {
        cb->n_segs = 1u;
        cb->segs[0].is_fused = 0u;
        cb->segs[0].start = blk->instr_offset;
        cb->segs[0].count = blk->n_instr;
    }
}

static void append_unfused_segment(CompiledBlock *cb, uint32_t start, uint32_t count) {
    if (count == 0u) return;
    if (cb->n_segs > 0u && !cb->segs[cb->n_segs - 1u].is_fused) {
        cb->segs[cb->n_segs - 1u].count += count;
    } else if (cb->n_segs < GNO_V98_MAX_SEGMENTS) {
        CompiledSeg *seg = &cb->segs[cb->n_segs++];
        seg->is_fused = 0u;
        seg->has_scc = 0u;
        seg->start = start;
        seg->count = count;
    }
}

static void compile_block_segments_tier1(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blk, const GnoV98Policy *pol,
    int use_wcc_fusion, int use_depth_aware_wcc, CompiledBlock *cb,
    uint32_t *wcc_relaxed_fusions, uint32_t *wcc_cycle_unlocked
) {
    for (uint32_t s_i = 0u; s_i < cb->n_segs; s_i++) {
        if (cb->segs[s_i].scc) { free_scc_plan(cb->segs[s_i].scc); free(cb->segs[s_i].scc); }
    }
    cb->n_segs = 0u;
    memset(cb->segs, 0, sizeof(cb->segs));
    uint32_t off = blk->instr_offset, n = blk->n_instr, i = 0u;
    while (i < n) {
        if (!is_affine_op(instrs[off + i].op)) {
            uint32_t st = i;
            while (i < n && !is_affine_op(instrs[off + i].op)) i++;
            append_unfused_segment(cb, off + st, i - st);
            continue;
        }
        uint32_t st = i;
        uint64_t seg_dirty = 0ULL;
        while (i < n && is_affine_op(instrs[off + i].op)) {
            const GnoV98Instr *ins = &instrs[off + i];
            if (ins->dst < GNO_V98_CONST_LANE) seg_dirty |= (1ULL << ins->dst);
            if (ins->op == GNO_V98_OP_SWAP && ins->src < GNO_V98_CONST_LANE) seg_dirty |= (1ULL << ins->src);
            i++;
        }
        uint32_t K = i - st;
        int depth_rej = 0;
        int gate = eval_wcc_fusion_gate(
            instrs, off + st, K, popcnt64(seg_dirty), cb->in_loop_cycle,
            pol, use_wcc_fusion, use_depth_aware_wcc, &depth_rej
        );

        /* Reserve final slot for an unfused catch-all if trailing instructions remain */
        int can_alloc_fused = (gate > 0) &&
            (cb->n_segs + 1u < GNO_V98_MAX_SEGMENTS || (cb->n_segs < GNO_V98_MAX_SEGMENTS && i == n));
        if (can_alloc_fused) {
            Mat64 *tmp_m = (Mat64 *)malloc(sizeof(Mat64));
            int fused_ok = 0;
            if (tmp_m) {
                mat64_identity(tmp_m);
                for (uint32_t j = 0u; j < K; j++) mat64_apply_affine_instr(tmp_m, &instrs[off + st + j]);
                CompiledSeg *seg = &cb->segs[cb->n_segs];
                SccPlan98 *sp = (SccPlan98 *)calloc(1u, sizeof(SccPlan98));
                if (sp && build_scc_plan_from_mat64(tmp_m, sp) == 0) {
                    seg->scc = sp;
                    seg->start = off + st;
                    seg->count = K;
                    seg->has_scc = 1u;
                    seg->is_fused = 1u;
                    cb->n_segs++;
                    fused_ok = 1;
                    if (gate >= 2 && wcc_relaxed_fusions) (*wcc_relaxed_fusions)++;
                    if (gate == 3 && wcc_cycle_unlocked)  (*wcc_cycle_unlocked)++;
                } else {
                    if (sp) { free_scc_plan(sp); free(sp); }
                }
                free(tmp_m);
            }
            if (!fused_ok) {
                append_unfused_segment(cb, off + st, K);
            }
        } else {
            append_unfused_segment(cb, off + st, K);
            if (cb->n_segs == GNO_V98_MAX_SEGMENTS && i < n) {
                /* Catch-all: append remaining instructions to last unfused segment */
                cb->segs[cb->n_segs - 1u].count += (n - i);
                i = n;
            }
        }
    }
}

static void detect_affine_cycles(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, uint32_t n_blocks, CompiledProgramPlan *plan
) {
    for (uint32_t k0 = 0u; k0 < n_blocks; k0++) {
        if (!plan->cblocks[k0].pure_affine || plan->cblocks[k0].has_mem_op) continue;
        uint8_t chain[GNO_V98_MAX_CYCLE_LEN];
        uint32_t visited = 0u, cur = k0, len = 0u, isum = 0u;
        int valid = 0;
        while (len < GNO_V98_MAX_CYCLE_LEN) {
            if (cur >= n_blocks || (visited & (1u << cur))) break;
            if (!plan->cblocks[cur].pure_affine || plan->cblocks[cur].has_mem_op) break;
            visited |= (1u << cur);
            chain[len++] = (uint8_t)cur;
            isum += blocks[cur].n_instr;
            const GnoV98BlockDesc *b = &blocks[cur];
            if (b->term_kind == GNO_V98_TERM_JUMP) cur = b->target_true;
            else if (b->term_kind == GNO_V98_TERM_LOOP_DEC && b->target_true == k0 && b->cond_reg < GNO_V98_CONST_LANE) { valid = 1; break; }
            else break;
        }
        if (!valid) continue;
        uint32_t tail_blk = chain[len - 1u], creg = blocks[tail_blk].cond_reg;
        int clob = 0;
        for (uint32_t idx = 0u; idx < len && !clob; idx++) {
            uint32_t bk = chain[idx];
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                const GnoV98Instr *ins = &instrs[blocks[bk].instr_offset + j];
                if (ins->dst == creg || (ins->op == GNO_V98_OP_SWAP && ins->src == creg)) { clob = 1; break; }
            }
        }
        if (clob) continue;
        Mat64 *M_cyc = (Mat64 *)malloc(sizeof(Mat64));
        if (!M_cyc) continue;
        mat64_identity(M_cyc);
        for (uint32_t idx = 0u; idx < len; idx++) {
            uint32_t bk = chain[idx];
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) mat64_apply_affine_instr(M_cyc, &instrs[blocks[bk].instr_offset + j]);
        }
        plan->cblocks[k0].is_cycle_entry = 1u;
        plan->cblocks[k0].cycle_len = (uint8_t)len;
        for (uint32_t idx = 0u; idx < len; idx++) plan->cblocks[k0].cycle_blocks[idx] = chain[idx];
        plan->cblocks[k0].cycle_exit_pc = blocks[tail_blk].target_false;
        plan->cblocks[k0].cycle_cond_reg = creg;
        plan->cblocks[k0].cycle_instr_sum = isum;
        plan->cblocks[k0].M_cycle = M_cyc;
        plan->has_any_cycle = 1u;
    }
}

static int compile_program_tier0(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, uint32_t n_blocks,
    uint32_t prog_id, uint32_t prog_version, const GnoV98Policy *pol,
    int use_wcc_fusion, int use_depth_aware_wcc, int use_slim_plan,
    CompiledProgramPlan *plan, uint32_t *wcc_depth_rejected, uint64_t *slim_plan_bytes_saved
) {
    memset(plan, 0, sizeof(*plan));
    plan->cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
    if (!plan->cblocks) return -1;
    if (!use_slim_plan) {
        plan->legacy_inline_pad = calloc(n_blocks, GNO_V98_LEGACY_BLOCK_EXTRA_BYTES);
        if (!plan->legacy_inline_pad) { free(plan->cblocks); plan->cblocks = NULL; return -1; }
    } else if (slim_plan_bytes_saved) {
        (*slim_plan_bytes_saved) += (uint64_t)n_blocks * (uint64_t)GNO_V98_LEGACY_BLOCK_EXTRA_BYTES;
    }
    plan->n_blocks = n_blocks;
    plan->prog_id = prog_id;
    plan->prog_version = prog_version;

    uint8_t in_loop_cycle[GNO_V98_MAX_BLOCKS];
    plan->has_any_cycle = mark_loop_cycle_blocks(instrs, blocks, n_blocks, in_loop_cycle);

    uint8_t block_has_mem[GNO_V98_MAX_BLOCKS];
    memset(block_has_mem, 0, sizeof(block_has_mem));
    for (uint32_t k = 0u; k < n_blocks; k++) {
        compile_block_tier0(
            instrs, &blocks[k], pol, use_wcc_fusion, use_depth_aware_wcc,
            in_loop_cycle[k], &plan->cblocks[k], wcc_depth_rejected
        );
        plan->affine_instr_count += plan->cblocks[k].affine_instr_count;
        plan->global_live_mask   |= plan->cblocks[k].read_mask | plan->cblocks[k].dirty_mask;
        plan->global_dirty_mask  |= plan->cblocks[k].dirty_mask;
        block_has_mem[k] = plan->cblocks[k].has_mem_op;
        if (plan->cblocks[k].has_mem_op)   plan->has_any_mem = 1u;
        if (plan->cblocks[k].has_load_op)  plan->has_any_load = 1u;
        if (plan->cblocks[k].has_store_op) plan->has_any_store = 1u;
        if (!plan->cblocks[k].has_mem_op)  plan->has_pure_reg_block = 1u;
    }
    plan->addr_load_tainted = analyze_taint_v90(instrs, blocks, n_blocks, block_has_mem, plan->has_any_mem);
    plan->global_live_mask  &= ~(1ULL << GNO_V98_CONST_LANE);
    plan->global_dirty_mask &= ~(1ULL << GNO_V98_CONST_LANE);
    compute_post_prefix_masks(blocks, n_blocks, plan);
    plan->tier = 0u;
    plan->valid = 1u;
    return 0;
}

static void upgrade_plan_to_tier1(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, const GnoV98Policy *pol,
    int use_wcc_fusion, int use_depth_aware_wcc, CompiledProgramPlan *plan,
    uint32_t *wcc_relaxed_fusions, uint32_t *wcc_cycle_unlocked
) {
    if (!plan || !plan->valid || plan->tier >= 1u) return;
    for (uint32_t k = 0u; k < plan->n_blocks; k++) {
        compile_block_segments_tier1(
            instrs, &blocks[k], pol, use_wcc_fusion, use_depth_aware_wcc,
            &plan->cblocks[k], wcc_relaxed_fusions, wcc_cycle_unlocked
        );
    }
    detect_affine_cycles(instrs, blocks, plan->n_blocks, plan);
    plan->tier = 1u;
}

static int compile_program_plan(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, uint32_t n_blocks,
    uint32_t prog_id, uint32_t prog_version, const GnoV98Policy *pol,
    int use_wcc_fusion, int use_depth_aware_wcc, int use_slim_plan,
    CompiledProgramPlan *plan, uint32_t *wcc_relaxed_fusions,
    uint32_t *wcc_depth_rejected, uint32_t *wcc_cycle_unlocked,
    uint64_t *slim_plan_bytes_saved
) {
    memset(plan, 0, sizeof(*plan));
    plan->cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
    if (!plan->cblocks) return -1;
    if (!use_slim_plan) {
        plan->legacy_inline_pad = calloc(n_blocks, GNO_V98_LEGACY_BLOCK_EXTRA_BYTES);
        if (!plan->legacy_inline_pad) { free(plan->cblocks); plan->cblocks = NULL; return -1; }
    } else if (slim_plan_bytes_saved) {
        (*slim_plan_bytes_saved) += (uint64_t)n_blocks * (uint64_t)GNO_V98_LEGACY_BLOCK_EXTRA_BYTES;
    }
    plan->n_blocks = n_blocks;
    plan->prog_id = prog_id;
    plan->prog_version = prog_version;

    uint8_t in_loop_cycle[GNO_V98_MAX_BLOCKS];
    plan->has_any_cycle = mark_loop_cycle_blocks(instrs, blocks, n_blocks, in_loop_cycle);

    uint8_t block_has_mem[GNO_V98_MAX_BLOCKS];
    memset(block_has_mem, 0, sizeof(block_has_mem));
    for (uint32_t k = 0u; k < n_blocks; k++) {
        scan_block_metadata(
            instrs, &blocks[k], pol, use_wcc_fusion, use_depth_aware_wcc,
            in_loop_cycle[k], &plan->cblocks[k], wcc_depth_rejected
        );
        compile_block_segments_tier1(
            instrs, &blocks[k], pol, use_wcc_fusion, use_depth_aware_wcc,
            &plan->cblocks[k], wcc_relaxed_fusions, wcc_cycle_unlocked
        );
        plan->affine_instr_count += plan->cblocks[k].affine_instr_count;
        plan->global_live_mask   |= plan->cblocks[k].read_mask | plan->cblocks[k].dirty_mask;
        plan->global_dirty_mask  |= plan->cblocks[k].dirty_mask;
        block_has_mem[k] = plan->cblocks[k].has_mem_op;
        if (plan->cblocks[k].has_mem_op)   plan->has_any_mem = 1u;
        if (plan->cblocks[k].has_load_op)  plan->has_any_load = 1u;
        if (plan->cblocks[k].has_store_op) plan->has_any_store = 1u;
        if (!plan->cblocks[k].has_mem_op)  plan->has_pure_reg_block = 1u;
    }
    detect_affine_cycles(instrs, blocks, n_blocks, plan);

    plan->addr_load_tainted = analyze_taint_v90(instrs, blocks, n_blocks, block_has_mem, plan->has_any_mem);
    plan->global_live_mask  &= ~(1ULL << GNO_V98_CONST_LANE);
    plan->global_dirty_mask &= ~(1ULL << GNO_V98_CONST_LANE);
    compute_post_prefix_masks(blocks, n_blocks, plan);
    plan->tier = 1u;
    plan->valid = 1u;
    return 0;
}

/* =========================================================================
 * Innovation B (v9.7): Compact Dyadic Packing, Incremental Extension,
 * Lazy Bit-Mask SCC Materialization, and Direct Composite-Power (M^T) Cache
 * ========================================================================= */
static inline void pack_compact_power(
    uint64_t *dst_base, uint32_t bit, const Mat64 *m, const uint8_t *act_regs, uint32_t d_act
) {
    if (!dst_base || d_act == 0u) return;
    size_t stride = (size_t)d_act * (size_t)(d_act + 1u);
    uint64_t *dst = dst_base + (size_t)bit * stride;
    for (uint32_t ii = 0u; ii < d_act; ii++) {
        uint32_t r = act_regs[ii];
        uint64_t *row = dst + (size_t)ii * (size_t)(d_act + 1u);
        for (uint32_t jj = 0u; jj < d_act; jj++) {
            row[jj] = m->a[r][act_regs[jj]];
        }
        row[d_act] = m->a[r][GNO_V98_CONST_LANE];
    }
}

static inline void unpack_compact_power(
    const CompiledBlock *cb, uint32_t bit, Mat64 *out_m
) {
    mat64_identity(out_m);
    uint32_t d = (uint32_t)cb->p_d_act;
    if (d == 0u || !cb->P_mat_compact) return;
    size_t stride = (size_t)d * (size_t)(d + 1u);
    const uint64_t *src = cb->P_mat_compact + (size_t)bit * stride;
    for (uint32_t ii = 0u; ii < d; ii++) {
        uint32_t r = cb->p_act_regs[ii];
        out_m->a[r][r] = 0ULL;
        const uint64_t *row = src + (size_t)ii * (size_t)(d + 1u);
        for (uint32_t jj = 0u; jj < d; jj++) {
            out_m->a[r][cb->p_act_regs[jj]] = row[jj];
        }
        out_m->a[r][GNO_V98_CONST_LANE] = row[d];
    }
}

static int materialize_lazy_cycle_scc_bit(
    CompiledBlock *cb, uint32_t bit, uint32_t *cycle_scc_bits_built
) {
    if (!cb || !cb->P_scc || bit >= cb->powers_bits) return -1;
    uint32_t mask = 1u << bit;
    if (cb->scc_built_mask & mask) return 0;

    Mat64 m;
    unpack_compact_power(cb, bit, &m);
    if (build_scc_plan_from_mat64(&m, &cb->P_scc[bit]) != 0) return -1;
    cb->scc_built_mask |= mask;
    if (cycle_scc_bits_built) (*cycle_scc_bits_built)++;
    return 0;
}

static int ensure_cycle_powers(
    CompiledBlock *cb, uint32_t need_bits, uint32_t initial_used_mask,
    int use_wcc_cycle_pow, int use_lazy_cycle_scc, int use_direct_pow,
    uint64_t *macs_mono, uint64_t *macs_wcc,
    uint32_t *cycle_scc_bits_built, uint32_t *cycle_pow_incremental_exts
) {
    if (!cb->M_cycle) return 0;
    if (need_bits > GNO_V98_MAX_POWERS) need_bits = GNO_V98_MAX_POWERS;
    if (need_bits == 0u) need_bits = 1u;
    if (cb->powers_ready && cb->powers_bits >= need_bits) return 0;

    /* Innovation B (v9.7): Incremental Dyadic Power Extension (no free/rebuild of bits 0..old_bits-1) */
    if (cb->powers_ready && use_direct_pow && cb->powers_bits > 0u &&
        (cb->p_d_act == 0u || cb->P_mat_compact != NULL)) {
        uint32_t old_bits = cb->powers_bits;
        uint32_t d_act = (uint32_t)cb->p_d_act;
        SccPlan98 *new_scc = (SccPlan98 *)realloc(cb->P_scc, (size_t)need_bits * sizeof(SccPlan98));
        if (!new_scc) return 0;
        memset(new_scc + old_bits, 0, (size_t)(need_bits - old_bits) * sizeof(SccPlan98));
        cb->P_scc = new_scc;

        size_t compact_stride = (size_t)d_act * (size_t)(d_act + 1u);
        if (d_act > 0u) {
            uint64_t *new_mat = (uint64_t *)realloc(
                cb->P_mat_compact, (size_t)need_bits * compact_stride * sizeof(uint64_t)
            );
            if (!new_mat) return 0;
            cb->P_mat_compact = new_mat;
        }

        Mat64 cur_m, nxt_m;
        unpack_compact_power(cb, old_bits - 1u, &cur_m);
        uint64_t step_mono = (uint64_t)d_act * (uint64_t)d_act * (uint64_t)(d_act + 1u);
        for (uint32_t p = old_bits; p < need_bits; p++) {
            if (macs_mono) *macs_mono += step_mono;
            if (use_wcc_cycle_pow && cb->wcc_part_ready) {
                wcc_square_mat64(&cur_m, &nxt_m, cb->wcc_part);
                if (macs_wcc) *macs_wcc += cb->wcc_part->macs_per_square;
            } else {
                compact_square_mat64(&cur_m, &nxt_m, cb->p_act_regs, d_act);
                if (macs_wcc) *macs_wcc += step_mono;
            }
            cur_m = nxt_m;
            pack_compact_power(cb->P_mat_compact, p, &cur_m, cb->p_act_regs, d_act);
            uint32_t pmask = 1u << p;
            if (!use_lazy_cycle_scc || (initial_used_mask & pmask)) {
                if (build_scc_plan_from_mat64(&cur_m, &cb->P_scc[p]) == 0) {
                    cb->scc_built_mask |= pmask;
                    if (cycle_scc_bits_built) (*cycle_scc_bits_built)++;
                }
            }
        }
        cb->powers_bits = need_bits;
        if (cycle_pow_incremental_exts) (*cycle_pow_incremental_exts)++;
        return 1;
    }

    if (cb->powers_ready) {
        if (cb->P_scc) {
            for (uint32_t p = 0u; p < cb->powers_bits; p++) free_scc_plan(&cb->P_scc[p]);
            free(cb->P_scc);
            cb->P_scc = NULL;
        }
        free(cb->P_mat_compact);
        cb->P_mat_compact = NULL;
        cb->p_d_act = 0u;
        cb->wcc_part_ready = 0u;
        cb->powers_ready = 0u;
        cb->powers_bits = 0u;
        cb->scc_built_mask = 0u;
    }

    uint64_t act_mask = 0ULL;
    for (uint32_t r = 0u; r < GNO_V98_CONST_LANE; r++) {
        int is_id = 1;
        for (uint32_t c = 0u; c < GNO_V98_DIM; c++) {
            uint64_t v = cb->M_cycle->a[r][c];
            if ((c == r && v != 1ULL) || (c != r && v != 0ULL)) is_id = 0;
        }
        if (!is_id) {
            act_mask |= (1ULL << r);
            for (uint32_t c = 0u; c < GNO_V98_CONST_LANE; c++) if (cb->M_cycle->a[r][c] != 0ULL) act_mask |= (1ULL << c);
        }
    }
    uint8_t act_regs[GNO_V98_DIM];
    uint32_t d_act = 0u;
    uint64_t am = act_mask;
    while (am) { uint32_t r = (uint32_t)__builtin_ctzll(am); am &= am - 1ULL; act_regs[d_act++] = (uint8_t)r; }

    if (use_wcc_cycle_pow) {
        if (!cb->wcc_part) cb->wcc_part = (WccCyclePartition98 *)calloc(1u, sizeof(WccCyclePartition98));
        if (!cb->wcc_part) return -1;
        build_wcc_cycle_partition(cb->M_cycle, act_regs, d_act, cb->wcc_part);
        cb->wcc_part_ready = 1u;
    } else {
        cb->wcc_part_ready = 0u;
    }

    cb->P_scc = (SccPlan98 *)calloc(need_bits, sizeof(SccPlan98));
    if (!cb->P_scc) return 0;

    cb->p_d_act = (uint8_t)d_act;
    if (d_act > 0u) memcpy(cb->p_act_regs, act_regs, d_act);

    uint32_t need_mask = (need_bits >= 32u) ? 0xFFFFFFFFu : ((1u << need_bits) - 1u);
    int need_compact = (use_direct_pow || (use_lazy_cycle_scc && ((initial_used_mask & need_mask) != need_mask)));
    size_t compact_stride = (size_t)d_act * (size_t)(d_act + 1u);
    if (need_compact && d_act > 0u) {
        cb->P_mat_compact = (uint64_t *)malloc((size_t)need_bits * compact_stride * sizeof(uint64_t));
        if (!cb->P_mat_compact) {
            free(cb->P_scc);
            cb->P_scc = NULL;
            return 0;
        }
    }

    cb->scc_built_mask = 0u;
    Mat64 cur_m = *cb->M_cycle, nxt_m;
    uint64_t step_mono = (uint64_t)d_act * (uint64_t)d_act * (uint64_t)(d_act + 1u);
    for (uint32_t p = 0u; p < need_bits; p++) {
        if (cb->P_mat_compact) {
            pack_compact_power(cb->P_mat_compact, p, &cur_m, act_regs, d_act);
        }
        uint32_t pmask = 1u << p;
        if (!use_lazy_cycle_scc || (initial_used_mask & pmask)) {
            if (build_scc_plan_from_mat64(&cur_m, &cb->P_scc[p]) != 0) {
                for (uint32_t q = 0u; q < p; q++) free_scc_plan(&cb->P_scc[q]);
                free(cb->P_scc);
                cb->P_scc = NULL;
                free(cb->P_mat_compact);
                cb->P_mat_compact = NULL;
                cb->scc_built_mask = 0u;
                return 0;
            }
            cb->scc_built_mask |= pmask;
            if (cycle_scc_bits_built) (*cycle_scc_bits_built)++;
        }
        if (p + 1u < need_bits) {
            if (macs_mono) *macs_mono += step_mono;
            if (use_wcc_cycle_pow && cb->wcc_part_ready) {
                wcc_square_mat64(&cur_m, &nxt_m, cb->wcc_part);
                if (macs_wcc) *macs_wcc += cb->wcc_part->macs_per_square;
            } else {
                compact_square_mat64(&cur_m, &nxt_m, act_regs, d_act);
                if (macs_wcc) *macs_wcc += step_mono;
            }
            cur_m = nxt_m;
        }
    }
    cb->powers_bits = need_bits;
    cb->powers_ready = 1u;
    return 1;
}

static const SccPlan98 *get_or_build_direct_pow_scc(
    CompiledBlock *cb,
    uint32_t trip_count,
    uint32_t *direct_pow_compiles,
    uint32_t *direct_pow_hits
) {
    if (!cb || !cb->powers_ready || !cb->wcc_part_ready || !cb->wcc_part || trip_count == 0u) return NULL;
    if (!cb->direct_pow_cache) {
        cb->direct_pow_cache = (DirectPowCache98 *)calloc(1u, sizeof(DirectPowCache98));
        if (!cb->direct_pow_cache) return NULL;
    }
    DirectPowCache98 *dpc = cb->direct_pow_cache;
    dpc->tick++;

    /* 1. Lookup in 4-slot LRU cache */
    for (uint32_t i = 0u; i < GNO_V98_MAX_DIRECT_POW; i++) {
        if (dpc->entries[i].valid && dpc->entries[i].trip_count == trip_count) {
            dpc->entries[i].lru_tick = dpc->tick;
            if (direct_pow_hits) (*direct_pow_hits)++;
            return &dpc->entries[i].scc;
        }
    }

    /* 2. Compose M^T = prod_{b: T_b=1} M^(2^b) via block-diagonal WCC multiply */
    Mat64 acc, bit_m, nxt;
    int has_acc = 0;
    uint32_t t = trip_count;
    for (uint32_t b = 0u; b < cb->powers_bits && t != 0u; b++, t >>= 1u) {
        if (!(t & 1u)) continue;
        unpack_compact_power(cb, b, &bit_m);
        if (!has_acc) {
            acc = bit_m;
            has_acc = 1;
        } else {
            wcc_mul_mat64(&bit_m, &acc, &nxt, cb->wcc_part);
            acc = nxt;
        }
    }
    if (!has_acc) return NULL;

    /* 3. Pick free or LRU slot */
    uint32_t slot = 0u;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < GNO_V98_MAX_DIRECT_POW; i++) {
        if (!dpc->entries[i].valid) { slot = i; break; }
        if (dpc->entries[i].lru_tick < best_tick) { best_tick = dpc->entries[i].lru_tick; slot = i; }
    }
    if (dpc->entries[slot].valid) {
        free_scc_plan(&dpc->entries[slot].scc);
        dpc->entries[slot].valid = 0u;
    }

    if (build_scc_plan_from_mat64(&acc, &dpc->entries[slot].scc) != 0) return NULL;
    dpc->entries[slot].valid = 1u;
    dpc->entries[slot].trip_count = trip_count;
    dpc->entries[slot].lru_tick = dpc->tick;
    if (direct_pow_compiles) (*direct_pow_compiles)++;
    return &dpc->entries[slot].scc;
}

/* =========================================================================
 * Persistent WaveArena & 2-Bit Adaptive Churn-Epoch L1/L2 Plan Cache
 * ========================================================================= */
typedef struct {
    uint64_t *S;
    uint32_t *pc;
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
    uint8_t  *lane_done;
    TxLog    *tx_w;
    uint32_t *comm_wr_gen;
    uint32_t *abort_rd_gen;
    uint32_t *abort_wr_gen;
    uint8_t  *abort_wr_kind;
    uint32_t  cap_B;
    uint32_t  cap_mem;
    uint32_t  cur_gen;
} WaveArena;

static void free_wave_arena(WaveArena *a) {
    free(a->S); free(a->pc); free(a->Sw); free(a->Sw_tmp); free(a->sub_S); free(a->sub_tmp);
    free(a->pc_w); free(a->steps_w); free(a->steps_ckpt); free(a->sorted_idx); free(a->act_idx);
    free(a->trip_w); free(a->active_ids); free(a->comm_flags); free(a->lane_done); free(a->tx_w);
    free(a->comm_wr_gen); free(a->abort_rd_gen); free(a->abort_wr_gen); free(a->abort_wr_kind);
    memset(a, 0, sizeof(*a));
}

static int ensure_wave_arena(WaveArena *a, uint32_t need_B, uint32_t mem_words, uint32_t *alloc_counter) {
    if (a->cap_B >= need_B && a->cap_mem >= mem_words) return 0;
    free_wave_arena(a);
    a->cap_B   = need_B;
    a->cap_mem = mem_words;
    a->S             = (uint64_t *)malloc((size_t)GNO_V98_DIM * need_B * sizeof(uint64_t));
    a->pc            = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->Sw            = (uint64_t *)malloc((size_t)GNO_V98_DIM * need_B * sizeof(uint64_t));
    a->Sw_tmp        = (uint64_t *)malloc((size_t)GNO_V98_DIM * need_B * sizeof(uint64_t));
    a->sub_S         = (uint64_t *)malloc((size_t)GNO_V98_DIM * need_B * sizeof(uint64_t));
    a->sub_tmp       = (uint64_t *)malloc((size_t)GNO_V98_DIM * need_B * sizeof(uint64_t));
    a->pc_w          = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->steps_w       = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->steps_ckpt    = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->sorted_idx    = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->act_idx       = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->trip_w        = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->active_ids    = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->comm_flags    = (uint8_t  *)malloc((size_t)need_B * sizeof(uint8_t));
    a->lane_done     = (uint8_t  *)malloc((size_t)need_B * sizeof(uint8_t));
    a->tx_w          = (TxLog    *)malloc((size_t)need_B * sizeof(TxLog));
    a->comm_wr_gen   = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    a->abort_rd_gen  = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    a->abort_wr_gen  = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    a->abort_wr_kind = (uint8_t  *)calloc(mem_words, sizeof(uint8_t));
    a->cur_gen       = 0u;
    if (alloc_counter) (*alloc_counter)++;
    if (!a->S || !a->pc || !a->Sw || !a->Sw_tmp || !a->sub_S || !a->sub_tmp || !a->pc_w || !a->steps_w ||
        !a->steps_ckpt || !a->sorted_idx || !a->act_idx || !a->trip_w || !a->active_ids || !a->comm_flags || !a->lane_done ||
        !a->tx_w || !a->comm_wr_gen || !a->abort_rd_gen || !a->abort_wr_gen || !a->abort_wr_kind) {
        free_wave_arena(a);
        return -1;
    }
    return 0;
}

typedef struct {
    CompiledProgramPlan l1[16];
    CompiledProgramPlan l2[GNO_V98_MAX_CACHE_SLOTS];
    uint32_t l1_cap;
    uint32_t l2_cap;
    uint32_t promote_hits;
    uint64_t tick;
    uint32_t churn_epoch;
    uint32_t stable_hits_streak;
} PlanCache98;

static void init_plan_cache(PlanCache98 *c, uint32_t l1_cap, uint32_t l2_cap, uint32_t promote_hits) {
    memset(c, 0, sizeof(*c));
    c->l1_cap = (l1_cap > 16u) ? 16u : (l1_cap == 0u ? 1u : l1_cap);
    c->l2_cap = (l2_cap > GNO_V98_MAX_CACHE_SLOTS) ? GNO_V98_MAX_CACHE_SLOTS : l2_cap;
    c->promote_hits = (promote_hits == 0u) ? 1u : promote_hits;
}

static void free_plan_cache(PlanCache98 *c) {
    for (uint32_t i = 0u; i < 16u; i++) free_program_plan(&c->l1[i]);
    for (uint32_t i = 0u; i < GNO_V98_MAX_CACHE_SLOTS; i++) free_program_plan(&c->l2[i]);
}

static uint32_t find_lru_slot(const CompiledProgramPlan *arr, uint32_t cap) {
    uint32_t best = 0u;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t i = 0u; i < cap; i++) {
        if (!arr[i].valid) return i;
        if (arr[i].lru_tick < best_tick) { best_tick = arr[i].lru_tick; best = i; }
    }
    return best;
}

static inline int should_trigger_tier1(int lazy_mode, uint32_t batch_size, uint32_t k_affine, const GnoV98Policy *pol) {
    if (lazy_mode == 0) return 1;
    return (batch_size >= pol->cold_scc_min_b &&
            (uint64_t)batch_size * (uint64_t)k_affine >= (uint64_t)pol->cold_scc_bk_thresh) ? 1 : 0;
}

static inline void cache_record_fresh_hit(PlanCache98 *cache, const GnoV98Policy *pol) {
    cache->stable_hits_streak++;
    if (pol->churn_cool_hits > 0u && cache->stable_hits_streak >= pol->churn_cool_hits) {
        if (cache->churn_epoch > 0u) cache->churn_epoch--;
        cache->stable_hits_streak = 0u;
    }
}

static inline void cache_record_invalidation(PlanCache98 *cache) {
    if (cache->churn_epoch < 3u) cache->churn_epoch++;
    cache->stable_hits_streak = 0u;
}

static CompiledProgramPlan *cache_lookup_or_compile(
    PlanCache98 *cache,
    const GnoV98Instr *all_instrs,
    const GnoV98BlockDesc *prog_blocks,
    const GnoV98ProgramDesc *pdesc,
    const GnoV98Policy *pol,
    int lazy_mode,
    int use_wcc_fusion,
    int use_depth_aware_wcc,
    int use_sticky_tier1,
    int use_hysteresis_sticky,
    int use_churn_epoch,
    int use_slim_plan,
    uint32_t batch_size,
    GnoV98StreamResult *out
) {
    cache->tick++;
    uint32_t pid = pdesc->prog_id, pver = pdesc->prog_version;
    int was_hot_tier1 = 0;
    uint32_t prev_hits = 0u;

    /* 1. Check L1 */
    for (uint32_t i = 0u; i < cache->l1_cap; i++) {
        if (cache->l1[i].valid && cache->l1[i].prog_id == pid) {
            if (cache->l1[i].prog_version == pver) {
                cache->l1[i].lru_tick = cache->tick;
                cache->l1[i].hit_count++;
                cache->l1[i].hits_since_compile++;
                cache_record_fresh_hit(cache, pol);
                out->l1_hits++;
                if (lazy_mode > 0 && cache->l1[i].tier == 0u &&
                    (cache->l1[i].hit_count >= cache->promote_hits ||
                     should_trigger_tier1(lazy_mode, batch_size, cache->l1[i].affine_instr_count, pol))) {
                    double tc0 = now_us();
                    upgrade_plan_to_tier1(
                        all_instrs, prog_blocks, pol, use_wcc_fusion, use_depth_aware_wcc,
                        &cache->l1[i], &out->wcc_relaxed_fusions, &out->wcc_cycle_unlocked
                    );
                    out->compile_us += (now_us() - tc0);
                    out->tier1_upgrades++;
                }
                return &cache->l1[i];
            }
            if (cache->l1[i].tier >= 1u) {
                was_hot_tier1 = 1;
                if (cache->l1[i].hits_since_compile > prev_hits) {
                    prev_hits = cache->l1[i].hits_since_compile;
                }
            }
            free_program_plan(&cache->l1[i]);
            cache_record_invalidation(cache);
            out->version_invalidations++;
        }
    }

    /* 2. Check L2 */
    for (uint32_t i = 0u; i < cache->l2_cap; i++) {
        if (cache->l2[i].valid && cache->l2[i].prog_id == pid) {
            if (cache->l2[i].prog_version == pver) {
                cache->l2[i].lru_tick = cache->tick;
                cache->l2[i].hit_count++;
                cache->l2[i].hits_since_compile++;
                cache_record_fresh_hit(cache, pol);
                out->l2_hits++;
                if (cache->l2[i].hit_count >= cache->promote_hits) {
                    if (lazy_mode > 0 && cache->l2[i].tier == 0u) {
                        double tc0 = now_us();
                        upgrade_plan_to_tier1(
                            all_instrs, prog_blocks, pol, use_wcc_fusion, use_depth_aware_wcc,
                            &cache->l2[i], &out->wcc_relaxed_fusions, &out->wcc_cycle_unlocked
                        );
                        out->compile_us += (now_us() - tc0);
                        out->tier1_upgrades++;
                    }
                    uint32_t v1 = find_lru_slot(cache->l1, cache->l1_cap);
                    CompiledProgramPlan promoted = cache->l2[i];
                    memset(&cache->l2[i], 0, sizeof(cache->l2[i]));
                    if (cache->l1[v1].valid) {
                        cache->l2[i] = cache->l1[v1];
                        cache->l2[i].hit_count = 1u;
                    }
                    cache->l1[v1] = promoted;
                    return &cache->l1[v1];
                }
                if (lazy_mode > 0 && cache->l2[i].tier == 0u &&
                    should_trigger_tier1(lazy_mode, batch_size, cache->l2[i].affine_instr_count, pol)) {
                    double tc0 = now_us();
                    upgrade_plan_to_tier1(
                        all_instrs, prog_blocks, pol, use_wcc_fusion, use_depth_aware_wcc,
                        &cache->l2[i], &out->wcc_relaxed_fusions, &out->wcc_cycle_unlocked
                    );
                    out->compile_us += (now_us() - tc0);
                    out->tier1_upgrades++;
                }
                return &cache->l2[i];
            }
            if (cache->l2[i].tier >= 1u) {
                was_hot_tier1 = 1;
                if (cache->l2[i].hits_since_compile > prev_hits) {
                    prev_hits = cache->l2[i].hits_since_compile;
                }
            }
            free_program_plan(&cache->l2[i]);
            cache_record_invalidation(cache);
            out->version_invalidations++;
        }
    }

    /* 3. Cache miss -> Tier-0 or Tier-1 direct */
    out->cache_misses++;
    double tc0 = now_us();
    CompiledProgramPlan fresh;
    int do_tier0 = 0;
    int sticky_recompiled = 0;

    if (lazy_mode > 0) {
        if (compile_program_tier0(
                all_instrs, prog_blocks, pdesc->n_blocks, pid, pver, pol,
                use_wcc_fusion, use_depth_aware_wcc, use_slim_plan, &fresh, &out->wcc_depth_rejected, &out->slim_plan_bytes_saved) != 0) {
            return NULL;
        }
        int base_sticky = (use_sticky_tier1 && was_hot_tier1 &&
                           fresh.affine_instr_count > 0u && batch_size >= pol->cold_scc_min_b);
        int sticky_trigger = 0;
        if (base_sticky) {
            if (use_hysteresis_sticky) {
                if (prev_hits >= pol->sticky_min_prev_hits || fresh.has_any_cycle) {
                    if (use_churn_epoch && !fresh.has_any_cycle && cache->churn_epoch >= pol->churn_epoch_thresh) {
                        out->churn_epoch_suppressed++;
                    } else {
                        sticky_trigger = 1;
                    }
                } else {
                    out->sticky_churn_skipped++;
                }
            } else {
                sticky_trigger = 1;
            }
        }
        int bk_trigger = should_trigger_tier1(lazy_mode, batch_size, fresh.affine_instr_count, pol);
        if (sticky_trigger || bk_trigger) {
            upgrade_plan_to_tier1(
                all_instrs, prog_blocks, pol, use_wcc_fusion, use_depth_aware_wcc,
                &fresh, &out->wcc_relaxed_fusions, &out->wcc_cycle_unlocked
            );
            out->compile_us += (now_us() - tc0);
            out->tier1_direct_compiles++;
            if (sticky_trigger) {
                out->sticky_tier1_recompiles++;
                sticky_recompiled = 1;
            }
            do_tier0 = 0;
        } else {
            out->compile_us += (now_us() - tc0);
            out->tier0_compiles++;
            do_tier0 = 1;
        }
    } else {
        if (compile_program_plan(
                all_instrs, prog_blocks, pdesc->n_blocks, pid, pver, pol,
                use_wcc_fusion, use_depth_aware_wcc, use_slim_plan, &fresh,
                &out->wcc_relaxed_fusions, &out->wcc_depth_rejected, &out->wcc_cycle_unlocked, &out->slim_plan_bytes_saved) != 0) {
            return NULL;
        }
        out->compile_us += (now_us() - tc0);
        out->tier1_direct_compiles++;
        do_tier0 = 0;
    }

    fresh.lru_tick = cache->tick;
    fresh.hit_count = 1u;
    fresh.hits_since_compile = 0u;

    if (cache->l2_cap > 0u && !sticky_recompiled && (do_tier0 || cache->promote_hits > 1u)) {
        uint32_t s2 = find_lru_slot(cache->l2, cache->l2_cap);
        free_program_plan(&cache->l2[s2]);
        cache->l2[s2] = fresh;
        return &cache->l2[s2];
    } else {
        uint32_t s1 = find_lru_slot(cache->l1, cache->l1_cap);
        if (cache->l1[s1].valid && cache->l2_cap > 0u) {
            uint32_t s2 = find_lru_slot(cache->l2, cache->l2_cap);
            free_program_plan(&cache->l2[s2]);
            cache->l2[s2] = cache->l1[s1];
        } else {
            free_program_plan(&cache->l1[s1]);
        }
        cache->l1[s1] = fresh;
        return &cache->l1[s1];
    }
}

/* =========================================================================
 * OCC Validation, OOO Independent-Set Commit, and Deterministic State Hashing
 * ========================================================================= */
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
    for (uint32_t r = 0u; r < GNO_V98_CONST_LANE; r++) {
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
 * Direct Scalar Execution Helpers
 * ========================================================================= */
static inline void exec_instr_reg_direct(const GnoV98Instr *ins, uint64_t *reg, uint64_t *mem, uint32_t mem_mask) {
    uint32_t dst = ins->dst, src = ins->src;
    if (ins->op == GNO_V98_OP_LOAD_IND) {
        if (src < GNO_V98_DIM) {
            uint64_t val = mem[(uint32_t)((reg[src] + ins->imm) & (uint64_t)mem_mask)];
            if (dst < GNO_V98_CONST_LANE) reg[dst] = val;
        }
        return;
    }
    if (ins->op == GNO_V98_OP_STORE_IND) {
        if (dst < GNO_V98_DIM && src < GNO_V98_DIM) mem[(uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask)] = reg[src];
        return;
    }
    if (ins->op == GNO_V98_OP_ATOMIC_ADD_IND) {
        if (dst < GNO_V98_DIM && src < GNO_V98_DIM) mem[(uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask)] += reg[src];
        return;
    }
    if (ins->op == GNO_V98_OP_ATOMIC_XOR_IND) {
        if (dst < GNO_V98_DIM && src < GNO_V98_DIM) mem[(uint32_t)((reg[dst] + ins->imm) & (uint64_t)mem_mask)] ^= reg[src];
        return;
    }
    if (dst >= GNO_V98_CONST_LANE) return;
    switch (ins->op) {
        case GNO_V98_OP_MOV:     if (src < GNO_V98_DIM) reg[dst] = reg[src]; break;
        case GNO_V98_OP_ADD:     if (src < GNO_V98_DIM) reg[dst] += reg[src]; break;
        case GNO_V98_OP_SUB:     if (src < GNO_V98_DIM) reg[dst] -= reg[src]; break;
        case GNO_V98_OP_ADDI:    reg[dst] += ins->imm; break;
        case GNO_V98_OP_MULI:    reg[dst] *= ins->imm; break;
        case GNO_V98_OP_MAC:     if (src < GNO_V98_DIM) reg[dst] += ins->imm * reg[src]; break;
        case GNO_V98_OP_SWAP:
            if (src < GNO_V98_CONST_LANE && src != dst) { uint64_t t = reg[dst]; reg[dst] = reg[src]; reg[src] = t; }
            break;
        case GNO_V98_OP_LOADI:   reg[dst] = ins->imm; break;
        case GNO_V98_OP_XOR:     if (src < GNO_V98_DIM) reg[dst] ^= reg[src]; break;
        case GNO_V98_OP_XORI:    reg[dst] ^= ins->imm; break;
        case GNO_V98_OP_AND:     if (src < GNO_V98_DIM) reg[dst] &= reg[src]; break;
        case GNO_V98_OP_ANDI:    reg[dst] &= ins->imm; break;
        case GNO_V98_OP_OR:      if (src < GNO_V98_DIM) reg[dst] |= reg[src]; break;
        case GNO_V98_OP_SHLI:    reg[dst] <<= (ins->imm & 63ULL); break;
        case GNO_V98_OP_SHRI:    reg[dst] >>= (ins->imm & 63ULL); break;
        case GNO_V98_OP_CMOV_LT: if (src < GNO_V98_DIM && reg[dst] < reg[src]) reg[dst] = reg[src]; break;
        default: break;
    }
}

static inline uint32_t eval_terminator_reg(const GnoV98BlockDesc *blk, uint64_t *reg) {
    uint32_t cr = blk->cond_reg < GNO_V98_DIM ? blk->cond_reg : 0u;
    switch (blk->term_kind) {
        case GNO_V98_TERM_HALT:       return GNO_V98_HALT_PC;
        case GNO_V98_TERM_JUMP:       return blk->target_true;
        case GNO_V98_TERM_BRANCH_BIT: return ((reg[cr] >> (blk->cond_shift & 63u)) & 1ULL) ? blk->target_true : blk->target_false;
        case GNO_V98_TERM_BRANCH_LT:  return (reg[cr] < blk->cond_imm) ? blk->target_true : blk->target_false;
        case GNO_V98_TERM_LOOP_DEC:
            if (reg[cr] > 1ULL) { reg[cr] -= 1ULL; return blk->target_true; }
            reg[cr] = 0ULL; return blk->target_false;
        default: return GNO_V98_HALT_PC;
    }
}

static void exec_single_context_direct(
    const GnoV98Instr *instrs, const GnoV98BlockDesc *blocks, uint32_t n_blocks,
    uint64_t *S, uint32_t *pc, uint32_t b, uint32_t B,
    uint64_t *mem, uint32_t mem_mask, uint32_t start_steps, uint32_t max_steps, uint64_t *instr_execs
) {
    uint32_t cur_pc = pc[b], steps = start_steps;
    if (cur_pc >= n_blocks || steps >= max_steps) return;
    uint64_t reg[GNO_V98_DIM];
    for (uint32_t r = 0u; r < GNO_V98_CONST_LANE; r++) reg[r] = S[(size_t)r * B + b];
    reg[GNO_V98_CONST_LANE] = 1ULL;
    while (cur_pc < n_blocks && steps < max_steps) {
        const GnoV98BlockDesc *blk = &blocks[cur_pc];
        for (uint32_t i = 0u; i < blk->n_instr; i++) exec_instr_reg_direct(&instrs[blk->instr_offset + i], reg, mem, mem_mask);
        *instr_execs += blk->n_instr;
        cur_pc = eval_terminator_reg(blk, reg);
        steps++;
    }
    for (uint32_t r = 0u; r < GNO_V98_CONST_LANE; r++) S[(size_t)r * B + b] = reg[r];
    pc[b] = cur_pc;
}
