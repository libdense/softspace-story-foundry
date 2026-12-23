#ifndef SOFTSPACE_STORY_IPR_BRANCH_TREE_H
#define SOFTSPACE_STORY_IPR_BRANCH_TREE_H

/*
 * story_ipr_branch_tree.h - Wave S7 Exact 16 KiB L1d Zero-Copy Narrative Branching Tree
 *
 * Adapts Hyperfactor-IPR `ScCavityTree16K` directly to fiction generation & collapse:
 *   - ONE shared immutable N4 trunk (long-context chapter prefix + crystallized bible)
 *   - 256 live concurrent zero-copy narrative branches (64 B capsule each = exact 16,384 B L1d!)
 *   - Per-branch specialist routing bitmask (16 orthogonal SC-049 slots: voice + lore + POV + tone)
 *   - Backward t<0 goal-prehistory anchor bitmask + StoryProseOracle bp score + Sheaf-IPR H^1 flag
 *   - O(1) involutory N5 XOR delta undo for zero-regression BrFold paragraph splicing & collapse
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define SBT_MAX_BRANCHES    256u
#define SBT_PARAS_PER_SCENE 8u

typedef struct {
    uint16_t branch_id;        /* 0..255 */
    uint16_t parent_id;        /* 0xFFFF = N4 root trunk */
    uint16_t specialist_mask;  /* Bitmask over 16 orthogonal SC-049 mLoRA slots */
    uint16_t depth;            /* IPR round depth (0..64) */
    uint32_t purity_bp;        /* StoryProseOracle score (0..10000 bp) */
    uint32_t neural_prob_bp;   /* RevAct-Sp(4) author voice score (0..10000 bp) */
    uint32_t violation_mask;   /* SPO_V_* bitmask */
    uint32_t goal_anchor_mask; /* Backward t<0 destination anchors satisfied */
    uint32_t para_hashes[SBT_PARAS_PER_SCENE]; /* 32 B: compact content digests per paragraph slot */
    uint8_t  h1_zero;          /* 1 iff Sheaf-IPR H^1 == 0 */
    uint8_t  promoted;         /* 1 iff Da'at literary promotion gate passed */
    uint8_t  n3a_trit;         /* 0=VACUUM/pruned, 1=active frontier, 2=Da'at promoted */
    uint8_t  dirty_para_mask;  /* Bitmask of paragraphs spliced relative to parent */
    uint32_t xor_wal_digest;   /* Involutory N5 XOR rollback digest */
} StoryBranchCapsule64;

typedef struct {
    StoryBranchCapsule64 branches[SBT_MAX_BRANCHES]; /* Exact 256 * 64 B = 16,384 B L1d! */
} StoryBranchTree16K;

#ifdef __cplusplus
static_assert(sizeof(StoryBranchCapsule64) == 64u, "StoryBranchCapsule64 must be exact 64 B");
static_assert(sizeof(StoryBranchTree16K) == 16384u, "StoryBranchTree16K must be exact 16,384 B L1d");
#else
_Static_assert(sizeof(StoryBranchCapsule64) == 64u, "StoryBranchCapsule64 must be exact 64 B");
_Static_assert(sizeof(StoryBranchTree16K) == 16384u, "StoryBranchTree16K must be exact 16,384 B L1d");
#endif

static inline void sbt_init(StoryBranchTree16K *t) {
    memset(t, 0, sizeof(*t));
    for (uint32_t i = 0u; i < SBT_MAX_BRANCHES; ++i) {
        t->branches[i].branch_id = (uint16_t)i;
        t->branches[i].parent_id = 0xFFFFu;
    }
}

/* Zero-copy O(1) narrative branch fork (inherits parent paragraphs + specialist routing, 0 B trunk copy) */
static inline int sbt_fork(StoryBranchTree16K *t, uint16_t parent_id, uint16_t child_id,
                           uint16_t specialist_mask) {
    if (parent_id >= SBT_MAX_BRANCHES || child_id >= SBT_MAX_BRANCHES || parent_id == child_id) return 0;
    StoryBranchCapsule64 *p = &t->branches[parent_id];
    StoryBranchCapsule64 *c = &t->branches[child_id];
    *c = *p;
    c->branch_id = child_id;
    c->parent_id = parent_id;
    c->specialist_mask = specialist_mask;
    c->depth = (uint16_t)(p->depth + 1u);
    c->n3a_trit = 1u;
    c->dirty_para_mask = 0u;
    c->promoted = 0u;
    return 1;
}

/* RG-IPR cross-branch paragraph splice with exact involutory N5 XOR rollback digest */
static inline uint32_t sbt_rg_splice_para(StoryBranchTree16K *t, uint16_t dst_id,
                                          uint16_t src_id, uint8_t para_idx) {
    if (dst_id >= SBT_MAX_BRANCHES || src_id >= SBT_MAX_BRANCHES || para_idx >= SBT_PARAS_PER_SCENE) return 0u;
    StoryBranchCapsule64 *d = &t->branches[dst_id];
    const StoryBranchCapsule64 *s = &t->branches[src_id];
    uint32_t xor_delta = d->para_hashes[para_idx] ^ s->para_hashes[para_idx];
    d->para_hashes[para_idx] ^= xor_delta;
    d->xor_wal_digest ^= xor_delta;
    d->dirty_para_mask |= (uint8_t)(1u << para_idx);
    return xor_delta;
}

/* Involutory N5 undo: applying same xor_delta twice restores exact original paragraph hash (memcmp == 0) */
static inline void sbt_n5_undo_para(StoryBranchTree16K *t, uint16_t dst_id,
                                    uint8_t para_idx, uint32_t xor_delta) {
    if (dst_id >= SBT_MAX_BRANCHES || para_idx >= SBT_PARAS_PER_SCENE) return;
    t->branches[dst_id].para_hashes[para_idx] ^= xor_delta;
    t->branches[dst_id].xor_wal_digest ^= xor_delta;
}

static inline uint32_t sbt_popcount32(uint32_t x) {
    uint32_t c = 0u;
    while (x != 0u) { x &= (x - 1u); c++; }
    return c;
}

/* Lexicographic Hyperfactor-IPR Narrative Collapse: Canon H^1==0 >> Goal Anchors >> ProseOracle >> Neural Style */
static inline int sbt_collapse_best(const StoryBranchTree16K *t, uint16_t active_count,
                                    uint32_t required_goal_mask, uint32_t min_purity_bp) {
    int best_id = -1;
    uint64_t best_key = 0ULL;
    uint32_t n = (active_count <= SBT_MAX_BRANCHES) ? (uint32_t)active_count : SBT_MAX_BRANCHES;
    for (uint32_t i = 0u; i < n; ++i) {
        const StoryBranchCapsule64 *b = &t->branches[i];
        if (b->n3a_trit == 0u || !b->h1_zero) continue;
        if ((b->violation_mask & 0x00008AC0u) != 0u) continue; /* Hard veto: CJK/banned/POV/H1/meta */
        uint32_t goal_hits = sbt_popcount32(b->goal_anchor_mask & required_goal_mask);
        uint32_t prom_bonus = (b->purity_bp >= min_purity_bp) ? 1u : 0u;
        uint64_t key = ((uint64_t)prom_bonus << 48u)
                     | ((uint64_t)goal_hits << 36u)
                     | ((uint64_t)(b->purity_bp & 0xFFFFu) << 16u)
                     | (uint64_t)(b->neural_prob_bp & 0xFFFFu);
        if (best_id < 0 || key > best_key) {
            best_key = key;
            best_id = (int)i;
        }
    }
    return best_id;
}

#endif /* SOFTSPACE_STORY_IPR_BRANCH_TREE_H */
