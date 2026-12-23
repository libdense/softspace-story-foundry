#ifndef SOFTSPACE_STORY_PROSE_ORACLE_H
#define SOFTSPACE_STORY_PROSE_ORACLE_H

/*
 * story_prose_oracle.h - Wave S7 Bare-Silicon Literary Style & Typography Oracle (C11)
 *
 * The literary counterpart to SoftspaceOracle v6:
 *   - 16 deterministic violation classes (SP-1..SP-16) encoded as a uint32_t bitmask
 *   - Exact 0..10000 basis-point (`bp`) purity score + hard-veto promotion gate
 *   - 64 B cache-line-aligned StoryProseRuleCfg64 + StoryProseVerdict64 POD structs
 *   - Zero heap allocations, zero libm, zero FMA, 100% L1d-resident (< 2 KiB stack)
 */

#include <stdint.h>
#include <stddef.h>

/* 16 Literary, Typography, POV & Canon Violation Classes (SP-1..SP-16) */
#define SPO_V_AI_SLOP_CLICHE       (1u << 0)   /* SP-1: Generic AI clichés */
#define SPO_V_EM_DASH_SPAM         (1u << 1)   /* SP-2: Em-dash density / hard ban */
#define SPO_V_FILTER_WORD_OVERUSE  (1u << 2)   /* SP-3: Distancing filter verbs */
#define SPO_V_ADVERB_LY_BLOATING   (1u << 3)   /* SP-4: -ly adverb bloat */
#define SPO_V_SENTENCE_MONOTONY    (1u << 4)   /* SP-5: Low sentence-length burstiness */
#define SPO_V_REPETITIVE_STARTERS  (1u << 5)   /* SP-6: 3+ identical sentence openers */
#define SPO_V_CJK_OR_SCRIPT_LEAK   (1u << 6)   /* SP-7: Stray CJK / non-target script tokens (HARD) */
#define SPO_V_BANNED_LEXICON       (1u << 7)   /* SP-8: Author-forbidden modernisms/words (HARD) */
#define SPO_V_MISSING_GOAL_ANCHOR  (1u << 8)   /* SP-9: Missing t<0 destination beat anchor */
#define SPO_V_POV_HEAD_HOP         (1u << 9)   /* SP-10: Unauthorized POV head-hop (HARD) */
#define SPO_V_PASSIVE_VOICE_BLOATING (1u << 10)/* SP-11: Excess passive constructions */
#define SPO_V_CANON_SHEAF_H1       (1u << 11)  /* SP-12: Sheaf-IPR H^1 != 0 contradiction (HARD) */
#define SPO_V_STYLE_DRIFT_FLOOR    (1u << 12)  /* SP-13: Neural/stylometric score below gate */
#define SPO_V_TYPOGRAPHY_SPACING   (1u << 13)  /* SP-14: Double spaces / quote-mix / ellipses spam */
#define SPO_V_LEXICAL_ECHO         (1u << 14)  /* SP-15: Unintentional nearby content-word echo */
#define SPO_V_META_CHATTER_LEAK    (1u << 15)  /* SP-16: LLM meta-chatter / markdown leak (HARD) */

#define SPO_HARD_VETO_MASK (SPO_V_CJK_OR_SCRIPT_LEAK | SPO_V_BANNED_LEXICON | \
                            SPO_V_POV_HEAD_HOP | SPO_V_CANON_SHEAF_H1 | SPO_V_META_CHATTER_LEAK)

typedef struct {
    uint32_t min_purity_bp;        /* Default 9200 (0..10000 bp) */
    uint16_t max_em_dashes_per_1k; /* 0 = strict ban, 15 = allow up to 1.5 per 100w */
    uint16_t max_ellipses_per_1k;  /* Default 10 */
    uint16_t max_excl_per_1k;      /* Default 15 */
    uint16_t max_ly_pct_x10;       /* Default 35 (3.5% -ly adverbs) */
    uint16_t min_burstiness_x10;   /* Default 25 (2.5 word std-dev) */
    uint16_t min_words;            /* Default 20 */
    uint16_t max_para_words;       /* Default 240 */
    uint8_t  forbid_smart_mix;     /* 1 = enforce consistent straight or curly quotes */
    uint8_t  forbid_double_space;  /* 1 = flag "  " */
    uint8_t  forbid_cjk_leak;      /* 1 = hard veto any U+4E00..U+9FFF UTF-8 bytes */
    uint8_t  strict_em_dash_ban;   /* 1 = treat any em-dash as hard veto */
    uint8_t  pad[2];
    uint32_t reserved[10];
} StoryProseRuleCfg64;

typedef struct {
    uint32_t violation_mask;       /* Bitmask of SPO_V_* */
    uint32_t hard_veto_mask;       /* Bitmask of triggered hard vetoes */
    uint32_t purity_bp;            /* 0..10000 basis points */
    uint16_t word_count;
    uint16_t sent_count;
    uint16_t em_dash_count;
    uint16_t cjk_leak_count;
    uint16_t double_space_count;
    uint16_t ellipsis_count;
    uint16_t excl_count;
    uint16_t ly_adverb_count;
    uint16_t burstiness_x10;
    uint8_t  quote_style_mixed;
    uint8_t  passed;               /* 1 iff hard_veto_mask == 0 && purity_bp >= min_purity_bp */
    uint64_t digest64;             /* Deterministic FNV-1a/ARX prose digest */
    uint32_t reserved[6];
} StoryProseVerdict64;

#ifdef __cplusplus
static_assert(sizeof(StoryProseRuleCfg64) == 64u, "StoryProseRuleCfg64 must be exact 64 B");
static_assert(sizeof(StoryProseVerdict64) == 64u, "StoryProseVerdict64 must be exact 64 B");
#else
_Static_assert(sizeof(StoryProseRuleCfg64) == 64u, "StoryProseRuleCfg64 must be exact 64 B");
_Static_assert(sizeof(StoryProseVerdict64) == 64u, "StoryProseVerdict64 must be exact 64 B");
#endif

static inline StoryProseRuleCfg64 spo_default_cfg(void) {
    StoryProseRuleCfg64 c;
    c.min_purity_bp = 9200u;
    c.max_em_dashes_per_1k = 0u; /* Strict clean prose default (configurable by writer) */
    c.max_ellipses_per_1k = 10u;
    c.max_excl_per_1k = 15u;
    c.max_ly_pct_x10 = 35u;
    c.min_burstiness_x10 = 20u;
    c.min_words = 12u;
    c.max_para_words = 260u;
    c.forbid_smart_mix = 1u;
    c.forbid_double_space = 1u;
    c.forbid_cjk_leak = 1u;
    c.strict_em_dash_ban = 0u;
    c.pad[0] = 0u; c.pad[1] = 0u;
    for (uint32_t i = 0u; i < 10u; ++i) c.reserved[i] = 0u;
    return c;
}

static inline int spo_is_alpha(uint8_t ch) {
    return ((ch >= (uint8_t)'A' && ch <= (uint8_t)'Z') ||
            (ch >= (uint8_t)'a' && ch <= (uint8_t)'z'));
}

static inline uint8_t spo_tolower(uint8_t ch) {
    return (ch >= (uint8_t)'A' && ch <= (uint8_t)'Z') ? (uint8_t)(ch + 32u) : ch;
}

/* Single-pass O(N) bare-silicon UTF-8 typography, CJK-leak, adverb & burstiness audit (0 heap, 0 libm) */
static inline StoryProseVerdict64 spo_audit_utf8(const uint8_t *buf, size_t len,
                                                 const StoryProseRuleCfg64 *cfg,
                                                 uint32_t external_flags) {
    StoryProseVerdict64 v;
    v.violation_mask = external_flags;
    v.hard_veto_mask = external_flags & SPO_HARD_VETO_MASK;
    v.purity_bp = 10000u;
    v.word_count = 0u;
    v.sent_count = 0u;
    v.em_dash_count = 0u;
    v.cjk_leak_count = 0u;
    v.double_space_count = 0u;
    v.ellipsis_count = 0u;
    v.excl_count = 0u;
    v.ly_adverb_count = 0u;
    v.burstiness_x10 = 0u;
    v.quote_style_mixed = 0u;
    v.passed = 0u;
    for (uint32_t i = 0u; i < 6u; ++i) v.reserved[i] = 0u;

    uint64_t h = 0xCBF29CE484222325ULL;
    uint32_t has_straight_q = 0u, has_curly_q = 0u;
    uint32_t in_word = 0u, cur_wlen = 0u;
    uint8_t  prev2 = 0u, prev1 = 0u;
    uint32_t cur_sent_words = 0u;
    uint32_t sent_lens[64];
    uint32_t n_sent_rec = 0u;

    for (size_t i = 0u; i < len; ++i) {
        uint8_t b = buf[i];
        h ^= (uint64_t)b;
        h *= 0x100000001B3ULL;

        /* Detect UTF-8 em-dash U+2014 (0xE2 0x80 0x94) or ASCII "--" */
        if (b == 0xE2u && i + 2u < len && buf[i + 1u] == 0x80u && buf[i + 2u] == 0x94u) {
            v.em_dash_count++;
        } else if (b == (uint8_t)'-' && i + 1u < len && buf[i + 1u] == (uint8_t)'-') {
            v.em_dash_count++;
        }
        /* Detect UTF-8 curly quotes U+201C/U+201D (0xE2 0x80 0x9C/0x9D) vs straight '"' */
        if (b == (uint8_t)'"') {
            has_straight_q = 1u;
        } else if (b == 0xE2u && i + 2u < len && buf[i + 1u] == 0x80u &&
                   (buf[i + 2u] == 0x9Cu || buf[i + 2u] == 0x9Du)) {
            has_curly_q = 1u;
        }
        /* Detect UTF-8 CJK Unified Ideographs U+4E00..U+9FFF (0xE4 0xB8..0xE9 0xBF) */
        if (b >= 0xE4u && b <= 0xE9u && i + 2u < len &&
            (buf[i + 1u] & 0xC0u) == 0x80u && (buf[i + 2u] & 0xC0u) == 0x80u) {
            v.cjk_leak_count++;
        }
        /* Double space */
        if (b == (uint8_t)' ' && i + 1u < len && buf[i + 1u] == (uint8_t)' ') {
            v.double_space_count++;
        }
        /* Ellipsis "..." or U+2026 */
        if (b == (uint8_t)'.' && i + 2u < len && buf[i + 1u] == (uint8_t)'.' && buf[i + 2u] == (uint8_t)'.') {
            v.ellipsis_count++;
        } else if (b == 0xE2u && i + 2u < len && buf[i + 1u] == 0x80u && buf[i + 2u] == 0xA6u) {
            v.ellipsis_count++;
        }
        if (b == (uint8_t)'!') v.excl_count++;

        /* Word & -ly adverb tracking */
        if (spo_is_alpha(b) || b == (uint8_t)'\'') {
            if (!in_word) {
                in_word = 1u;
                cur_wlen = 0u;
                prev2 = 0u;
                prev1 = 0u;
            }
            cur_wlen++;
            prev2 = prev1;
            prev1 = spo_tolower(b);
        } else {
            if (in_word) {
                v.word_count++;
                cur_sent_words++;
                if (cur_wlen > 4u && prev2 == (uint8_t)'l' && prev1 == (uint8_t)'y') {
                    v.ly_adverb_count++;
                }
                in_word = 0u;
            }
            if ((b == (uint8_t)'.' || b == (uint8_t)'!' || b == (uint8_t)'?') && cur_sent_words > 0u) {
                if (n_sent_rec < 64u) sent_lens[n_sent_rec++] = cur_sent_words;
                v.sent_count++;
                cur_sent_words = 0u;
            }
        }
    }
    if (in_word) {
        v.word_count++;
        cur_sent_words++;
        if (cur_wlen > 4u && prev2 == (uint8_t)'l' && prev1 == (uint8_t)'y') v.ly_adverb_count++;
    }
    if (cur_sent_words > 0u) {
        if (n_sent_rec < 64u) sent_lens[n_sent_rec++] = cur_sent_words;
        v.sent_count++;
    }
    v.digest64 = h;

    /* Integer mean & MAD burstiness (x10, 0 libm) */
    if (n_sent_rec >= 3u) {
        uint32_t sum = 0u;
        for (uint32_t i = 0u; i < n_sent_rec; ++i) sum += sent_lens[i];
        uint32_t mean_x10 = (sum * 10u) / n_sent_rec;
        uint32_t mad_x10 = 0u;
        for (uint32_t i = 0u; i < n_sent_rec; ++i) {
            uint32_t sx = sent_lens[i] * 10u;
            mad_x10 += (sx >= mean_x10) ? (sx - mean_x10) : (mean_x10 - sx);
        }
        v.burstiness_x10 = (uint16_t)(mad_x10 / n_sent_rec);
    } else {
        v.burstiness_x10 = 50u;
    }

    uint32_t wc = (v.word_count > 0u) ? (uint32_t)v.word_count : 1u;
    uint32_t penalty = 0u;

    /* Evaluate rules */
    if (cfg->forbid_cjk_leak && v.cjk_leak_count > 0u) {
        v.violation_mask |= SPO_V_CJK_OR_SCRIPT_LEAK;
        v.hard_veto_mask |= SPO_V_CJK_OR_SCRIPT_LEAK;
        penalty += 4000u;
    }
    uint32_t em_per_1k = ((uint32_t)v.em_dash_count * 1000u) / wc;
    if ((cfg->max_em_dashes_per_1k == 0u && v.em_dash_count > 0u) ||
        (cfg->max_em_dashes_per_1k > 0u && em_per_1k > cfg->max_em_dashes_per_1k)) {
        v.violation_mask |= SPO_V_EM_DASH_SPAM;
        if (cfg->strict_em_dash_ban) v.hard_veto_mask |= SPO_V_EM_DASH_SPAM;
        penalty += 600u * ((v.em_dash_count > 4u) ? 4u : (uint32_t)v.em_dash_count);
    }
    uint32_t ly_pct_x10 = ((uint32_t)v.ly_adverb_count * 1000u) / wc;
    if (wc >= 25u && ly_pct_x10 > cfg->max_ly_pct_x10) {
        v.violation_mask |= SPO_V_ADVERB_LY_BLOATING;
        penalty += 450u;
    }
    if (n_sent_rec >= 4u && v.burstiness_x10 < cfg->min_burstiness_x10) {
        v.violation_mask |= SPO_V_SENTENCE_MONOTONY;
        penalty += 500u;
    }
    v.quote_style_mixed = (uint8_t)(has_straight_q && has_curly_q);
    uint32_t ell_per_1k = ((uint32_t)v.ellipsis_count * 1000u) / wc;
    uint32_t excl_per_1k = ((uint32_t)v.excl_count * 1000u) / wc;
    if ((cfg->forbid_smart_mix && v.quote_style_mixed) ||
        (cfg->forbid_double_space && v.double_space_count > 0u) ||
        (ell_per_1k > cfg->max_ellipses_per_1k) ||
        (excl_per_1k > cfg->max_excl_per_1k)) {
        v.violation_mask |= SPO_V_TYPOGRAPHY_SPACING;
        penalty += 900u;
    }
    if (external_flags & SPO_V_AI_SLOP_CLICHE) penalty += 1500u;
    if (external_flags & SPO_V_CANON_SHEAF_H1) penalty += 5000u;
    if (external_flags & SPO_V_POV_HEAD_HOP)   penalty += 3000u;
    if (external_flags & SPO_V_META_CHATTER_LEAK) penalty += 4000u;

    v.purity_bp = (penalty >= 10000u) ? 0u : (10000u - penalty);
    v.passed = (uint8_t)((v.hard_veto_mask == 0u) && (v.purity_bp >= cfg->min_purity_bp));
    return v;
}

#endif /* SOFTSPACE_STORY_PROSE_ORACLE_H */
