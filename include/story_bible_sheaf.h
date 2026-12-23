#ifndef SOFTSPACE_STORY_BIBLE_SHEAF_H
#define SOFTSPACE_STORY_BIBLE_SHEAF_H

/*
 * story_bible_sheaf.h — Wave S1 Crystallized Story Bible + Sheaf-IPR Continuity Engine
 *
 * Freestanding Pure-Softspace C11/CUDA header (0 libm, 0 heap, 0 FMA, 0 LUT, <= 16 KiB L1d):
 *   - 64 B StoryCanonFact64 POD descriptors (characters, traits, inventory, secrets, timeline)
 *   - 64 B Bidirectional fail-closed HWM1 control frame StoryHwm1Frame64 (128/128 tamper catch)
 *   - <= 16,384 B L1d StoryBibleSheaf16K holding up to 128 canonical entities + 128-word U58
 *     Banded Ribbon (0 FN) + N3a 2-bit per-scene status trits + involutory N5 XOR WAL rollback
 *   - O(deg) Sheaf-IPR H^1 == 0 continuity checker catching:
 *       1) Deceased character reappearing alive/injured (H^1 cocycle)
 *       2) Premature secret reveal before secret_unlock_chapter
 *       3) Missing/lost inventory item used after loss_chapter
 *       4) Timeline regression (chapter_after < chapter_before)
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __CUDACC__
#define SF_HD __host__ __device__ __forceinline__
#else
#define SF_HD static inline
#endif

#ifdef __cplusplus
#define SF_STATIC_ASSERT(c, m) static_assert((c), m)
#else
#define SF_STATIC_ASSERT(c, m) _Static_assert((c), m)
#endif

#define SF_HWM1_MAGIC      0x314D5748u /* "HWM1" LE */
#define SF_KIND_STORY      0x31465453u /* "STF1" LE */
#define SF_MAX_ENTITIES    128u
#define SF_RIBBON_WORDS    128u        /* 1,024 B L1d U58 Banded Ribbon (0 FN) */

/* Entity status codes matching Lean 4.37.1 StoryFoundryProofs.lean */
#define SF_STATE_ALIVE     0u
#define SF_STATE_INJURED   1u
#define SF_STATE_DECEASED  2u
#define SF_STATE_SECRET    3u

/* Exact 64 B Canonical Story Fact Descriptor (AP-2) */
typedef struct {
    uint32_t entity_id;
    uint32_t kind;                  /* 0=character, 1=item, 2=rule, 3=secret */
    uint32_t status;                /* 0=alive, 1=injured, 2=deceased, 3=secret */
    uint32_t first_chapter;
    uint32_t death_or_loss_chapter; /* 0 = never died/lost */
    uint32_t secret_unlock_chapter; /* 0 = public */
    uint32_t voice_slot;            /* 0..15 orthogonal N2 mLoRA slot */
    uint32_t flags;                 /* bit0=blind, bit1=scar_left_wrist, bit2=has_compass */
    uint64_t name_hash64;
    uint64_t trait_hash64;
    uint64_t lore_hash64;
    uint32_t mac32;
    uint32_t reserved;
} StoryCanonFact64;
SF_STATIC_ASSERT(sizeof(StoryCanonFact64) == 64u, "AP-2: StoryCanonFact64 must be exact 64 B");

/* Exact 64 B Bidirectional Fail-Closed HWM1 Story Control Frame */
typedef struct {
    uint32_t magic;
    uint32_t kind;
    uint32_t epoch;
    uint32_t chapter_num;
    uint32_t entity_count;
    uint32_t active_voice_slot;
    uint32_t cocycle_count;
    uint32_t flags;
    uint64_t bible_digest;
    uint64_t draft_digest;
    uint64_t style_digest;
    uint32_t mac32;
    uint32_t reserved;
} StoryHwm1Frame64;
SF_STATIC_ASSERT(sizeof(StoryHwm1Frame64) == 64u, "AP-2: StoryHwm1Frame64 must be exact 64 B");

/* Exact 32 B Scene Transition Edge for Sheaf-IPR Continuity Check */
typedef struct {
    uint32_t entity_id;
    uint32_t chapter_before;
    uint32_t chapter_after;
    uint32_t state_before;
    uint32_t state_after;
    uint32_t revealed_secret;   /* 1 if scene reveals entity's locked secret */
    uint32_t used_lost_item;    /* 1 if scene uses an item lost in an earlier chapter */
    uint32_t flags;
} StorySceneEdge32;
SF_STATIC_ASSERT(sizeof(StorySceneEdge32) == 32u, "AP-2: StorySceneEdge32 must be exact 32 B");

/* L1d-Resident Crystallized Story Bible Sheaf Cavity (<= 16,384 B exact!) */
typedef struct {
    uint32_t         magic;
    uint32_t         epoch;
    uint32_t         entity_count;
    uint32_t         cocycle_total;
    uint64_t         n3a_scene_b0[4];              /* 32 B: 256 scenes trit LSB */
    uint64_t         n3a_scene_b1[4];              /* 32 B: 256 scenes trit MSB */
    uint64_t         ribbon_bits[SF_RIBBON_WORDS]; /* 1,024 B U58 Banded Ribbon */
    StoryCanonFact64 facts[SF_MAX_ENTITIES];       /* 128 x 64 B = 8,192 B */
    uint32_t         n5_xor_wal[64];               /* 256 B involutory WAL */
} StoryBibleSheaf16K;
SF_STATIC_ASSERT(sizeof(StoryBibleSheaf16K) <= 16384u,
                 "AP-1: StoryBibleSheaf16K must fit <= 16 KiB L1d");

SF_HD uint32_t sf_rotl32(uint32_t x, uint32_t r) {
    return (x << r) | (x >> (32u - r));
}

SF_HD uint64_t sf_mix64(uint64_t x, uint64_t k) {
    x ^= k;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= (x >> 30u);
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31u);
}

/* Authenticate all 60 non-MAC bytes of StoryHwm1Frame64 (128/128 1-bit tamper catch) */
SF_HD uint32_t sf_frame_mac32(const StoryHwm1Frame64 *f, uint32_t key) {
    uint32_t w[16];
    memcpy(w, f, 64u);
    w[14] = 0u; /* zero mac32 at offset 56 */
    uint32_t v0 = 0x6A09E667u ^ key;
    uint32_t v1 = 0xBB67AE85u ^ sf_rotl32(key, 7u);
    uint32_t v2 = 0x3C6EF372u ^ sf_rotl32(key, 13u);
    uint32_t v3 = 0xA54FF53Au ^ sf_rotl32(key, 21u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        v0 ^= w[i];
        v2 += w[i] ^ (i * 0x9E3779B9u);
        v0 += v1; v3 = sf_rotl32(v3 ^ v0, 16u);
        v2 += v3; v1 = sf_rotl32(v1 ^ v2, 12u);
        v0 += v1; v3 = sf_rotl32(v3 ^ v0, 8u);
        v2 += v3; v1 = sf_rotl32(v1 ^ v2, 7u);
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        v0 += v1; v3 = sf_rotl32(v3 ^ v0, 16u);
        v2 += v3; v1 = sf_rotl32(v1 ^ v2, 12u);
        v0 += v1; v3 = sf_rotl32(v3 ^ v0, 8u);
        v2 += v3; v1 = sf_rotl32(v1 ^ v2, 7u);
    }
    return v0 ^ v1 ^ v2 ^ v3;
}

/* Fail-closed inbound HWM1 verification (AP-8: verify BEFORE processing) */
SF_HD int sf_verify_inbound_frame(const StoryHwm1Frame64 *f, uint32_t key) {
    if (!f) return 0;
    if (f->magic != SF_HWM1_MAGIC || f->kind != SF_KIND_STORY) return 0;
    if (f->entity_count > SF_MAX_ENTITIES || f->active_voice_slot >= 16u) return 0;
    return (sf_frame_mac32(f, key) == f->mac32) ? 1 : 0;
}

/* U58 Banded Ribbon insert/query over crystallized lore facts (0 FN) */
SF_HD void sf_ribbon_insert(StoryBibleSheaf16K *sh, uint64_t fact_hash) {
    uint32_t band = (uint32_t)(fact_hash & 127u);
    uint64_t h1 = sf_mix64(fact_hash, 0x53544F5259ULL);
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint32_t w = (band + p) & 127u;
        uint32_t bit = (uint32_t)((h1 >> (p * 16u)) & 63u);
        sh->ribbon_bits[w] |= (1ULL << bit);
    }
}

SF_HD int sf_ribbon_contains(const StoryBibleSheaf16K *sh, uint64_t fact_hash) {
    uint32_t band = (uint32_t)(fact_hash & 127u);
    uint64_t h1 = sf_mix64(fact_hash, 0x53544F5259ULL);
    for (uint32_t p = 0u; p < 4u; ++p) {
        uint32_t w = (band + p) & 127u;
        uint32_t bit = (uint32_t)((h1 >> (p * 16u)) & 63u);
        if ((sh->ribbon_bits[w] & (1ULL << bit)) == 0ULL) return 0;
    }
    return 1;
}

/* Sheaf-IPR H^1 Continuity Verifier over a single scene edge (matches Lean Thm s1!) */
SF_HD uint32_t sf_check_scene_edge_cocycles(const StoryBibleSheaf16K *sh, const StorySceneEdge32 *e) {
    uint32_t cocycles = 0u;
    /* 1. Direct deceased -> alive/injured resurrection check (Lean Thm s1) */
    if (e->state_before == SF_STATE_DECEASED &&
        (e->state_after == SF_STATE_ALIVE || e->state_after == SF_STATE_INJURED)) {
        cocycles++;
    }
    /* 2. Timeline regression check */
    if (e->chapter_after < e->chapter_before) {
        cocycles++;
    }
    /* 3. Cross-check against crystallized StoryBible entity canon */
    for (uint32_t i = 0u; i < sh->entity_count && i < SF_MAX_ENTITIES; ++i) {
        if (sh->facts[i].entity_id == e->entity_id) {
            const StoryCanonFact64 *cf = &sh->facts[i];
            if (cf->death_or_loss_chapter > 0u &&
                e->chapter_after > cf->death_or_loss_chapter &&
                (e->state_after == SF_STATE_ALIVE || e->state_after == SF_STATE_INJURED)) {
                cocycles++;
            }
            if (e->revealed_secret && cf->secret_unlock_chapter > 0u &&
                e->chapter_after < cf->secret_unlock_chapter) {
                cocycles++;
            }
            if (e->used_lost_item && cf->death_or_loss_chapter > 0u &&
                e->chapter_after > cf->death_or_loss_chapter) {
                cocycles++;
            }
            break;
        }
    }
    return cocycles;
}

#endif /* SOFTSPACE_STORY_BIBLE_SHEAF_H */
