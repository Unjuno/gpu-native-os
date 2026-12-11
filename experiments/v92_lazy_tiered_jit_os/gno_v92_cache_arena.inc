/* =========================================================================
 * Compiled Program Plan (2-Tier Lazy JIT Cacheable Unit in L1/L2 Plan Cache)
 * ========================================================================= */
#define GNO_V92_MAX_SEGMENTS 16u

typedef struct {
    uint8_t   is_fused;
    uint8_t   use_dense;
    uint8_t   has_scc;
    uint32_t  start;
    uint32_t  count;
    Mat64    *mat;
    Csr64    *csr;
    SccPlan92 scc;
} CompiledSeg;

typedef struct {
    uint32_t    n_segs;
    CompiledSeg segs[GNO_V92_MAX_SEGMENTS];
    uint8_t     pure_affine;
    uint8_t     has_mem_op;
    uint8_t     has_load_op;
    uint8_t     has_store_op;
    uint64_t    dirty_mask;
    uint64_t    read_mask;
    uint8_t     is_cycle_entry;
    uint8_t     cycle_len;
    uint8_t     cycle_blocks[GNO_V92_MAX_CYCLE_LEN];
    uint32_t    cycle_exit_pc;
    uint32_t    cycle_cond_reg;
    uint32_t    cycle_instr_sum;
    uint8_t     powers_ready;
    uint8_t     powers_scc_mode;
    Mat64      *M_cycle;
    Mat64      *P_dense;
    Csr64      *P_csr;
    SccPlan92  *P_scc;
    uint32_t    powers_bits;
} CompiledBlock;

typedef struct {
    uint8_t        valid;
    uint8_t        tier;         /* 0 = Tier-0 cold direct SoA, 1 = Tier-1 full SCC + cycles */
    uint32_t       prog_id;
    uint32_t       prog_version;
    uint64_t       lru_tick;
    uint32_t       hit_count;
    uint32_t       n_blocks;
    CompiledBlock *cblocks;
    uint64_t       global_live_mask;
    uint64_t       global_dirty_mask;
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
                free(cb->segs[s].mat);
                free(cb->segs[s].csr);
                free_scc_plan(&cb->segs[s].scc);
            }
            free(cb->M_cycle);
            free(cb->P_dense);
            free(cb->P_csr);
            if (cb->P_scc) {
                for (uint32_t p = 0u; p < cb->powers_bits; p++) free_scc_plan(&cb->P_scc[p]);
                free(cb->P_scc);
            }
        }
        free(plan->cblocks);
    }
    memset(plan, 0, sizeof(*plan));
}

/* Fast O(N) block metadata scan (zero Mat64 alloc, zero Tarjan SCC) */
static void scan_block_metadata(const GnoV92Instr *instrs, const GnoV92BlockDesc *blk, CompiledBlock *cb) {
    memset(cb, 0, sizeof(*cb));
    cb->pure_affine = 1u;
    uint32_t off = blk->instr_offset, n = blk->n_instr;
    for (uint32_t i = 0u; i < n; i++) {
        const GnoV92Instr *ins = &instrs[off + i];
        if (!is_affine_op(ins->op)) cb->pure_affine = 0u;
        if (ins->op == GNO_V92_OP_LOAD_IND) {
            cb->has_mem_op = 1u; cb->has_load_op = 1u;
            if (ins->dst < GNO_V92_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V92_DIM) cb->read_mask |= (1ULL << ins->src);
        } else if (ins->op >= GNO_V92_OP_STORE_IND && ins->op <= GNO_V92_OP_ATOMIC_XOR_IND) {
            cb->has_mem_op = 1u; cb->has_store_op = 1u;
            if (ins->dst < GNO_V92_DIM) cb->read_mask |= (1ULL << ins->dst);
            if (ins->src < GNO_V92_DIM) cb->read_mask |= (1ULL << ins->src);
        } else {
            if (ins->dst < GNO_V92_CONST_LANE) cb->dirty_mask |= (1ULL << ins->dst);
            if (ins->op == GNO_V92_OP_SWAP && ins->src < GNO_V92_CONST_LANE) {
                cb->dirty_mask |= (1ULL << ins->src);
                cb->read_mask  |= (1ULL << ins->src) | (1ULL << ins->dst);
            } else {
                if (ins->src < GNO_V92_DIM) cb->read_mask |= (1ULL << ins->src);
                if (ins->op != GNO_V92_OP_MOV && ins->op != GNO_V92_OP_LOADI && ins->dst < GNO_V92_DIM) cb->read_mask |= (1ULL << ins->dst);
            }
        }
    }
    if (blk->term_kind == GNO_V92_TERM_LOOP_DEC && blk->cond_reg < GNO_V92_CONST_LANE) {
        cb->dirty_mask |= (1ULL << blk->cond_reg);
        cb->read_mask  |= (1ULL << blk->cond_reg);
    } else if ((blk->term_kind == GNO_V92_TERM_BRANCH_BIT || blk->term_kind == GNO_V92_TERM_BRANCH_LT) && blk->cond_reg < GNO_V92_DIM) {
        cb->read_mask |= (1ULL << blk->cond_reg);
    }
}

static void compile_block_tier0(const GnoV92Instr *instrs, const GnoV92BlockDesc *blk, CompiledBlock *cb) {
    scan_block_metadata(instrs, blk, cb);
    if (blk->n_instr > 0u) {
        cb->n_segs = 1u;
        cb->segs[0].is_fused = 0u;
        cb->segs[0].start = blk->instr_offset;
        cb->segs[0].count = blk->n_instr;
    }
}

static void compile_block_segments_tier1(
    const GnoV92Instr *instrs, const GnoV92BlockDesc *blk, const GnoV92Policy *pol,
    int use_scc_ir, CompiledBlock *cb
) {
    cb->n_segs = 0u;
    memset(cb->segs, 0, sizeof(cb->segs));
    uint32_t off = blk->instr_offset, n = blk->n_instr, i = 0u;
    while (i < n && cb->n_segs < GNO_V92_MAX_SEGMENTS) {
        if (!is_affine_op(instrs[off + i].op)) {
            uint32_t st = i;
            while (i < n && !is_affine_op(instrs[off + i].op)) i++;
            CompiledSeg *seg = &cb->segs[cb->n_segs++];
            seg->is_fused = 0u; seg->start = off + st; seg->count = i - st;
            continue;
        }
        uint32_t st = i;
        uint64_t seg_dirty = 0ULL;
        while (i < n && is_affine_op(instrs[off + i].op)) {
            const GnoV92Instr *ins = &instrs[off + i];
            if (ins->dst < GNO_V92_CONST_LANE) seg_dirty |= (1ULL << ins->dst);
            if (ins->op == GNO_V92_OP_SWAP && ins->src < GNO_V92_CONST_LANE) seg_dirty |= (1ULL << ins->src);
            i++;
        }
        uint32_t K = i - st, r = popcnt64(seg_dirty);
        CompiledSeg *seg = &cb->segs[cb->n_segs++];
        seg->start = off + st; seg->count = K;
        if (K >= pol->min_blk_instr_for_fuse && (r * r <= 2u * K)) {
            Mat64 *tmp_m = (Mat64 *)malloc(sizeof(Mat64));
            if (tmp_m) {
                mat64_identity(tmp_m);
                for (uint32_t j = 0u; j < K; j++) mat64_apply_affine_instr(tmp_m, &instrs[off + st + j]);
                if (use_scc_ir) {
                    if (build_scc_plan_from_mat64(tmp_m, &seg->scc) == 0) { seg->has_scc = 1u; seg->is_fused = 1u; }
                    free(tmp_m);
                } else {
                    seg->mat = tmp_m;
                    seg->csr = (Csr64 *)malloc(sizeof(Csr64));
                    if (seg->csr) {
                        mat64_to_csr(seg->mat, seg->csr);
                        uint32_t dens = (seg->csr->nnz_non_id * 1000u) / (GNO_V92_CONST_LANE * GNO_V92_DIM);
                        seg->use_dense = (dens >= pol->density_thresh_permille) ? 1u : 0u;
                        seg->is_fused = 1u;
                    } else { free(seg->mat); seg->mat = NULL; }
                }
            }
        }
    }
}

static void detect_affine_cycles(
    const GnoV92Instr *instrs, const GnoV92BlockDesc *blocks, uint32_t n_blocks, CompiledProgramPlan *plan
) {
    for (uint32_t k0 = 0u; k0 < n_blocks; k0++) {
        if (!plan->cblocks[k0].pure_affine || plan->cblocks[k0].has_mem_op) continue;
        uint8_t chain[GNO_V92_MAX_CYCLE_LEN];
        uint32_t visited = 0u, cur = k0, len = 0u, isum = 0u;
        int valid = 0;
        while (len < GNO_V92_MAX_CYCLE_LEN) {
            if (cur >= n_blocks || (visited & (1u << cur))) break;
            if (!plan->cblocks[cur].pure_affine || plan->cblocks[cur].has_mem_op) break;
            visited |= (1u << cur);
            chain[len++] = (uint8_t)cur;
            isum += blocks[cur].n_instr;
            const GnoV92BlockDesc *b = &blocks[cur];
            if (b->term_kind == GNO_V92_TERM_JUMP) cur = b->target_true;
            else if (b->term_kind == GNO_V92_TERM_LOOP_DEC && b->target_true == k0 && b->cond_reg < GNO_V92_CONST_LANE) { valid = 1; break; }
            else break;
        }
        if (!valid) continue;
        uint32_t tail_blk = chain[len - 1u], creg = blocks[tail_blk].cond_reg;
        int clob = 0;
        for (uint32_t idx = 0u; idx < len && !clob; idx++) {
            uint32_t bk = chain[idx];
            for (uint32_t j = 0u; j < blocks[bk].n_instr; j++) {
                const GnoV92Instr *ins = &instrs[blocks[bk].instr_offset + j];
                if (ins->dst == creg || (ins->op == GNO_V92_OP_SWAP && ins->src == creg)) { clob = 1; break; }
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

/* Tier-0 fast compile: O(N) metadata + flow-sensitive taint, zero Mat64, zero Tarjan SCC */
static int compile_program_tier0(
    const GnoV92Instr *instrs, const GnoV92BlockDesc *blocks, uint32_t n_blocks,
    uint32_t prog_id, uint32_t prog_version, CompiledProgramPlan *plan
) {
    memset(plan, 0, sizeof(*plan));
    plan->cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
    if (!plan->cblocks) return -1;
    plan->n_blocks = n_blocks;
    plan->prog_id = prog_id;
    plan->prog_version = prog_version;

    uint8_t block_has_mem[GNO_V92_MAX_BLOCKS];
    memset(block_has_mem, 0, sizeof(block_has_mem));
    for (uint32_t k = 0u; k < n_blocks; k++) {
        compile_block_tier0(instrs, &blocks[k], &plan->cblocks[k]);
        plan->global_live_mask  |= plan->cblocks[k].read_mask | plan->cblocks[k].dirty_mask;
        plan->global_dirty_mask |= plan->cblocks[k].dirty_mask;
        block_has_mem[k] = plan->cblocks[k].has_mem_op;
        if (plan->cblocks[k].has_mem_op)   plan->has_any_mem = 1u;
        if (plan->cblocks[k].has_load_op)  plan->has_any_load = 1u;
        if (plan->cblocks[k].has_store_op) plan->has_any_store = 1u;
        if (!plan->cblocks[k].has_mem_op)  plan->has_pure_reg_block = 1u;
    }
    plan->addr_load_tainted = analyze_taint_v90(instrs, blocks, n_blocks, block_has_mem, plan->has_any_mem);
    plan->global_live_mask  &= ~(1ULL << GNO_V92_CONST_LANE);
    plan->global_dirty_mask &= ~(1ULL << GNO_V92_CONST_LANE);
    plan->tier = 0u;
    plan->valid = 1u;
    return 0;
}

/* In-place Tier-0 -> Tier-1 upgrade: builds flat-slab Tarjan SCC + multi-block affine cycles */
static void upgrade_plan_to_tier1(
    const GnoV92Instr *instrs, const GnoV92BlockDesc *blocks, const GnoV92Policy *pol,
    CompiledProgramPlan *plan
) {
    if (!plan || !plan->valid || plan->tier >= 1u) return;
    for (uint32_t k = 0u; k < plan->n_blocks; k++) {
        compile_block_segments_tier1(instrs, &blocks[k], pol, 1, &plan->cblocks[k]);
    }
    detect_affine_cycles(instrs, blocks, plan->n_blocks, plan);
    plan->tier = 1u;
}

/* Direct Tier-1 full compile (for M1/M2/M3 and M4 large-batch cold misses) */
static int compile_program_plan(
    const GnoV92Instr *instrs, const GnoV92BlockDesc *blocks, uint32_t n_blocks,
    uint32_t prog_id, uint32_t prog_version, const GnoV92Policy *pol,
    int use_scc_ir, int use_flow_taint, CompiledProgramPlan *plan
) {
    memset(plan, 0, sizeof(*plan));
    plan->cblocks = (CompiledBlock *)calloc(n_blocks, sizeof(CompiledBlock));
    if (!plan->cblocks) return -1;
    plan->n_blocks = n_blocks;
    plan->prog_id = prog_id;
    plan->prog_version = prog_version;

    uint8_t block_has_mem[GNO_V92_MAX_BLOCKS];
    memset(block_has_mem, 0, sizeof(block_has_mem));
    for (uint32_t k = 0u; k < n_blocks; k++) {
        scan_block_metadata(instrs, &blocks[k], &plan->cblocks[k]);
        compile_block_segments_tier1(instrs, &blocks[k], pol, use_scc_ir, &plan->cblocks[k]);
        plan->global_live_mask  |= plan->cblocks[k].read_mask | plan->cblocks[k].dirty_mask;
        plan->global_dirty_mask |= plan->cblocks[k].dirty_mask;
        block_has_mem[k] = plan->cblocks[k].has_mem_op;
        if (plan->cblocks[k].has_mem_op)   plan->has_any_mem = 1u;
        if (plan->cblocks[k].has_load_op)  plan->has_any_load = 1u;
        if (plan->cblocks[k].has_store_op) plan->has_any_store = 1u;
        if (!plan->cblocks[k].has_mem_op)  plan->has_pure_reg_block = 1u;
    }
    detect_affine_cycles(instrs, blocks, n_blocks, plan);

    plan->addr_load_tainted = use_flow_taint
        ? analyze_taint_v90(instrs, blocks, n_blocks, block_has_mem, plan->has_any_mem)
        : analyze_taint_v86(instrs, blocks, n_blocks, plan->has_any_mem);
    plan->global_live_mask  &= ~(1ULL << GNO_V92_CONST_LANE);
    plan->global_dirty_mask &= ~(1ULL << GNO_V92_CONST_LANE);
    plan->tier = 1u;
    plan->valid = 1u;
    return 0;
}

static void ensure_cycle_powers(CompiledBlock *cb, uint32_t need_bits, int use_scc_ir) {
    if (!cb->M_cycle) return;
    if (need_bits > GNO_V92_MAX_POWERS) need_bits = GNO_V92_MAX_POWERS;
    if (need_bits == 0u) need_bits = 1u;
    if (cb->powers_ready && cb->powers_bits >= need_bits) return;

    if (cb->powers_ready) {
        free(cb->P_dense); cb->P_dense = NULL;
        free(cb->P_csr);   cb->P_csr = NULL;
        if (cb->P_scc) {
            for (uint32_t p = 0u; p < cb->powers_bits; p++) free_scc_plan(&cb->P_scc[p]);
            free(cb->P_scc); cb->P_scc = NULL;
        }
        cb->powers_ready = 0u;
        cb->powers_bits = 0u;
    }

    if (use_scc_ir) {
        uint64_t act_mask = 0ULL;
        for (uint32_t r = 0u; r < GNO_V92_CONST_LANE; r++) {
            int is_id = 1;
            for (uint32_t c = 0u; c < GNO_V92_DIM; c++) {
                uint64_t v = cb->M_cycle->a[r][c];
                if ((c == r && v != 1ULL) || (c != r && v != 0ULL)) is_id = 0;
            }
            if (!is_id) {
                act_mask |= (1ULL << r);
                for (uint32_t c = 0u; c < GNO_V92_CONST_LANE; c++) if (cb->M_cycle->a[r][c] != 0ULL) act_mask |= (1ULL << c);
            }
        }
        uint8_t act_regs[GNO_V92_DIM];
        uint32_t d_act = 0u;
        uint64_t am = act_mask;
        while (am) { uint32_t r = (uint32_t)__builtin_ctzll(am); am &= am - 1ULL; act_regs[d_act++] = (uint8_t)r; }

        cb->P_scc = (SccPlan92 *)calloc(need_bits, sizeof(SccPlan92));
        if (!cb->P_scc) return;
        Mat64 cur_m = *cb->M_cycle, nxt_m;
        for (uint32_t p = 0u; p < need_bits; p++) {
            if (build_scc_plan_from_mat64(&cur_m, &cb->P_scc[p]) != 0) {
                for (uint32_t q = 0u; q < p; q++) free_scc_plan(&cb->P_scc[q]);
                free(cb->P_scc); cb->P_scc = NULL;
                return;
            }
            if (p + 1u < need_bits) { compact_square_mat64(&cur_m, &nxt_m, act_regs, d_act); cur_m = nxt_m; }
        }
        cb->powers_bits = need_bits;
        cb->powers_scc_mode = 1u;
        cb->powers_ready = 1u;
    } else {
        cb->P_dense = (Mat64 *)malloc(sizeof(Mat64) * GNO_V92_MAX_POWERS);
        cb->P_csr   = (Csr64 *)malloc(sizeof(Csr64) * GNO_V92_MAX_POWERS);
        if (!cb->P_dense || !cb->P_csr) { free(cb->P_dense); free(cb->P_csr); cb->P_dense = NULL; cb->P_csr = NULL; return; }
        cb->P_dense[0] = *cb->M_cycle;
        mat64_to_csr(&cb->P_dense[0], &cb->P_csr[0]);
        for (uint32_t p = 1u; p < need_bits; p++) {
            mat64_mul(&cb->P_dense[p - 1u], &cb->P_dense[p - 1u], &cb->P_dense[p]);
            mat64_to_csr(&cb->P_dense[p], &cb->P_csr[p]);
        }
        cb->powers_bits = need_bits;
        cb->powers_scc_mode = 0u;
        cb->powers_ready = 1u;
    }
}

/* =========================================================================
 * Persistent WaveArena & 2-Tier Lazy JIT Scan-Resistant L1/L2 Plan Cache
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
    free(a->trip_w); free(a->active_ids); free(a->comm_flags); free(a->tx_w);
    free(a->comm_wr_gen); free(a->abort_rd_gen); free(a->abort_wr_gen); free(a->abort_wr_kind);
    memset(a, 0, sizeof(*a));
}

static int ensure_wave_arena(WaveArena *a, uint32_t need_B, uint32_t mem_words, uint32_t *alloc_counter) {
    if (a->cap_B >= need_B && a->cap_mem >= mem_words) return 0;
    free_wave_arena(a);
    a->cap_B   = need_B;
    a->cap_mem = mem_words;
    a->S             = (uint64_t *)malloc((size_t)GNO_V92_DIM * need_B * sizeof(uint64_t));
    a->pc            = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->Sw            = (uint64_t *)malloc((size_t)GNO_V92_DIM * need_B * sizeof(uint64_t));
    a->Sw_tmp        = (uint64_t *)malloc((size_t)GNO_V92_DIM * need_B * sizeof(uint64_t));
    a->sub_S         = (uint64_t *)malloc((size_t)GNO_V92_DIM * need_B * sizeof(uint64_t));
    a->sub_tmp       = (uint64_t *)malloc((size_t)GNO_V92_DIM * need_B * sizeof(uint64_t));
    a->pc_w          = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->steps_w       = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->steps_ckpt    = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->sorted_idx    = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->act_idx       = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->trip_w        = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->active_ids    = (uint32_t *)malloc((size_t)need_B * sizeof(uint32_t));
    a->comm_flags    = (uint8_t  *)malloc((size_t)need_B * sizeof(uint8_t));
    a->tx_w          = (TxLog    *)malloc((size_t)need_B * sizeof(TxLog));
    a->comm_wr_gen   = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    a->abort_rd_gen  = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    a->abort_wr_gen  = (uint32_t *)calloc(mem_words, sizeof(uint32_t));
    a->abort_wr_kind = (uint8_t  *)calloc(mem_words, sizeof(uint8_t));
    a->cur_gen       = 0u;
    if (alloc_counter) (*alloc_counter)++;
    if (!a->S || !a->pc || !a->Sw || !a->Sw_tmp || !a->sub_S || !a->sub_tmp || !a->pc_w || !a->steps_w ||
        !a->steps_ckpt || !a->sorted_idx || !a->act_idx || !a->trip_w || !a->active_ids || !a->comm_flags ||
        !a->tx_w || !a->comm_wr_gen || !a->abort_rd_gen || !a->abort_wr_gen || !a->abort_wr_kind) {
        free_wave_arena(a);
        return -1;
    }
    return 0;
}

typedef struct {
    CompiledProgramPlan l1[16];
    CompiledProgramPlan l2[GNO_V92_MAX_CACHE_SLOTS];
    uint32_t l1_cap;
    uint32_t l2_cap;
    uint32_t promote_hits;
    uint64_t tick;
} PlanCache92;

static void init_plan_cache(PlanCache92 *c, uint32_t l1_cap, uint32_t l2_cap, uint32_t promote_hits) {
    memset(c, 0, sizeof(*c));
    c->l1_cap = (l1_cap > 16u) ? 16u : (l1_cap == 0u ? 1u : l1_cap);
    c->l2_cap = (l2_cap > GNO_V92_MAX_CACHE_SLOTS) ? GNO_V92_MAX_CACHE_SLOTS : l2_cap;
    c->promote_hits = (promote_hits == 0u) ? 1u : promote_hits;
}

static void free_plan_cache(PlanCache92 *c) {
    for (uint32_t i = 0u; i < 16u; i++) free_program_plan(&c->l1[i]);
    for (uint32_t i = 0u; i < GNO_V92_MAX_CACHE_SLOTS; i++) free_program_plan(&c->l2[i]);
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

static CompiledProgramPlan *cache_lookup_or_compile(
    PlanCache92 *cache,
    const GnoV92Instr *all_instrs,
    const GnoV92BlockDesc *prog_blocks,
    const GnoV92ProgramDesc *pdesc,
    const GnoV92Policy *pol,
    int use_scc_ir,
    int use_flow_taint,
    int lazy_tiered,
    uint32_t batch_size,
    GnoV92StreamResult *out
) {
    cache->tick++;
    uint32_t pid = pdesc->prog_id, pver = pdesc->prog_version;

    /* 1. Check L1 */
    for (uint32_t i = 0u; i < cache->l1_cap; i++) {
        if (cache->l1[i].valid && cache->l1[i].prog_id == pid) {
            if (cache->l1[i].prog_version == pver) {
                cache->l1[i].lru_tick = cache->tick;
                cache->l1[i].hit_count++;
                out->l1_hits++;
                if (lazy_tiered && cache->l1[i].tier == 0u &&
                    (cache->l1[i].hit_count >= cache->promote_hits || batch_size >= pol->cold_scc_batch_thresh)) {
                    double tc0 = now_us();
                    upgrade_plan_to_tier1(all_instrs, prog_blocks, pol, &cache->l1[i]);
                    out->compile_us += (now_us() - tc0);
                    out->tier1_upgrades++;
                }
                return &cache->l1[i];
            }
            free_program_plan(&cache->l1[i]);
            out->version_invalidations++;
        }
    }

    /* 2. Check L2 */
    for (uint32_t i = 0u; i < cache->l2_cap; i++) {
        if (cache->l2[i].valid && cache->l2[i].prog_id == pid) {
            if (cache->l2[i].prog_version == pver) {
                cache->l2[i].lru_tick = cache->tick;
                cache->l2[i].hit_count++;
                out->l2_hits++;
                if (cache->l2[i].hit_count >= cache->promote_hits) {
                    if (lazy_tiered && cache->l2[i].tier == 0u) {
                        double tc0 = now_us();
                        upgrade_plan_to_tier1(all_instrs, prog_blocks, pol, &cache->l2[i]);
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
                if (lazy_tiered && cache->l2[i].tier == 0u && batch_size >= pol->cold_scc_batch_thresh) {
                    double tc0 = now_us();
                    upgrade_plan_to_tier1(all_instrs, prog_blocks, pol, &cache->l2[i]);
                    out->compile_us += (now_us() - tc0);
                    out->tier1_upgrades++;
                }
                return &cache->l2[i];
            }
            free_program_plan(&cache->l2[i]);
            out->version_invalidations++;
        }
    }

    /* 3. Cache miss -> Tier-0 (cold small batch in M4) or Tier-1 direct */
    out->cache_misses++;
    double tc0 = now_us();
    CompiledProgramPlan fresh;
    int do_tier0 = (lazy_tiered && batch_size < pol->cold_scc_batch_thresh) ? 1 : 0;
    if (do_tier0) {
        if (compile_program_tier0(all_instrs, prog_blocks, pdesc->n_blocks, pid, pver, &fresh) != 0) return NULL;
        out->compile_us += (now_us() - tc0);
        out->tier0_compiles++;
    } else {
        if (compile_program_plan(all_instrs, prog_blocks, pdesc->n_blocks, pid, pver, pol, use_scc_ir, use_flow_taint, &fresh) != 0) return NULL;
        out->compile_us += (now_us() - tc0);
        out->tier1_direct_compiles++;
    }
    fresh.lru_tick = cache->tick;
    fresh.hit_count = 1u;

    if (cache->l2_cap > 0u && (do_tier0 || cache->promote_hits > 1u)) {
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

static uint64_t hash_batch_state(const uint64_t *S, const uint32_t *pc, uint32_t B) {
    uint64_t h = 0x517CC1B727220A95ULL;
    for (uint32_t r = 0u; r < GNO_V92_CONST_LANE; r++) {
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
