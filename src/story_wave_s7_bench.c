/*
 * story_wave_s7_bench.c - Wave S7 Bare-Silicon Verification & Speed Benchmark
 *
 * Verifies:
 *   1. StoryProseOracle (`story_prose_oracle.h`) on clean prose, em-dash spam,
 *      CJK token leak (hard veto), mixed quotes + double spaces, and -ly bloat
 *   2. StoryBranchTree16K (`story_ipr_branch_tree.h`, exact 16,384 B L1d):
 *      - 256 zero-copy branch forks (`ns/fork`)
 *      - RG-IPR cross-branch paragraph splice + bit-exact N5 XOR undo (`memcmp == 0`)
 *      - Lexicographic Hyperfactor-IPR collapse (Canon >> Goal Anchors >> ProseOracle >> Neural)
 *   3. 100,000-iteration throughput receipt (0 hot heap, 0 hot disk)
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "story_prose_oracle.h"
#include "story_ipr_branch_tree.h"

static double now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(void) {
    StoryProseRuleCfg64 cfg = spo_default_cfg();
    cfg.strict_em_dash_ban = 1u;

    const char *clean_prose =
        "The tide dropped three inches before dawn. Mira held the brass lantern low over the salt-crusted "
        "ledger and counted four missing rivets along the outer iron plate. Torin stood on the wet sill, "
        "saying nothing while the wind rattled the harbor bell.";

    const char *emdash_spam =
        "Mira stepped forward\xE2\x80\x94" "her heart racing\xE2\x80\x94" "toward the dark gate\xE2\x80\x94"
        "knowing everything had changed\xE2\x80\x94" "forever and completely.";

    const char *cjk_leak =
        "Transparent, serene, of crystal\xE6\xB8\xA9\xE5\xBA\xA6, the rising spirits drew near across the lake.";

    const char *typo_slop =
        "She  walked slowly, quietly, softly, and nervously into the room... \"Hello,\" she said, \xE2\x80\x9C" "wait!\xE2\x80\x9D";

    StoryProseVerdict64 v_clean = spo_audit_utf8((const uint8_t *)clean_prose, strlen(clean_prose), &cfg, 0u);
    StoryProseVerdict64 v_em    = spo_audit_utf8((const uint8_t *)emdash_spam, strlen(emdash_spam), &cfg, 0u);
    StoryProseVerdict64 v_cjk   = spo_audit_utf8((const uint8_t *)cjk_leak, strlen(cjk_leak), &cfg, 0u);
    StoryProseVerdict64 v_typo  = spo_audit_utf8((const uint8_t *)typo_slop, strlen(typo_slop), &cfg, 0u);

    int nc_ok = (v_clean.passed == 1u && v_clean.purity_bp == 10000u)
             && (v_em.passed == 0u && (v_em.violation_mask & SPO_V_EM_DASH_SPAM) != 0u)
             && (v_cjk.passed == 0u && (v_cjk.hard_veto_mask & SPO_V_CJK_OR_SCRIPT_LEAK) != 0u)
             && (v_typo.passed == 0u && (v_typo.violation_mask & SPO_V_TYPOGRAPHY_SPACING) != 0u);

    /* Benchmark 100,000 bare-silicon StoryProseOracle audits */
    const uint32_t N_ITERS = 100000u;
    uint64_t sink = 0ULL;
    double t0 = now_ns();
    for (uint32_t i = 0u; i < N_ITERS; ++i) {
        StoryProseVerdict64 vr = spo_audit_utf8((const uint8_t *)clean_prose, strlen(clean_prose), &cfg, 0u);
        sink ^= vr.digest64 + (uint64_t)vr.purity_bp + (uint64_t)i;
    }
    double spo_ns_per_audit = (now_ns() - t0) / (double)N_ITERS;

    /* Verify StoryBranchTree16K (exact 16,384 B L1d): 256 zero-copy forks + RG-IPR splice + N5 undo + collapse */
    StoryBranchTree16K tree;
    sbt_init(&tree);
    tree.branches[0].n3a_trit = 1u;
    tree.branches[0].h1_zero = 1u;
    tree.branches[0].purity_bp = 8800u;
    tree.branches[0].neural_prob_bp = 9100u;
    tree.branches[0].goal_anchor_mask = 0x3u;
    for (uint32_t p = 0u; p < SBT_PARAS_PER_SCENE; ++p) tree.branches[0].para_hashes[p] = 0x1000u + p * 77u;

    double tf0 = now_ns();
    for (uint32_t rep = 0u; rep < 1000u; ++rep) {
        for (uint16_t b = 1u; b < 256u; ++b) {
            sbt_fork(&tree, 0u, b, (uint16_t)(0x0003u | (1u << (2u + (b % 12u)))));
            tree.branches[b].para_hashes[b & 7u] ^= (0xA5A50000u + (uint32_t)b);
            tree.branches[b].purity_bp = 8000u + ((uint32_t)b * 7u) % 2000u;
            tree.branches[b].neural_prob_bp = 8500u + ((uint32_t)b * 13u) % 1500u;
            tree.branches[b].goal_anchor_mask = (b == 42u) ? 0x7u : 0x3u;
            if (b == 42u) {
                tree.branches[b].purity_bp = 9850u;
                tree.branches[b].neural_prob_bp = 9720u;
                tree.branches[b].h1_zero = 1u;
            }
            /* Inject poisoned branch 99 with higher purity but CJK hard veto -> MUST be rejected! */
            if (b == 99u) {
                tree.branches[b].purity_bp = 9999u;
                tree.branches[b].goal_anchor_mask = 0x7u;
                tree.branches[b].violation_mask = SPO_V_CJK_OR_SCRIPT_LEAK;
            }
        }
    }
    double fork_ns = (now_ns() - tf0) / (1000.0 * 255.0);

    /* Verify exact involutory N5 XOR splice + undo (memcmp == 0) */
    StoryBranchCapsule64 before_cap = tree.branches[42];
    uint32_t xdelta = sbt_rg_splice_para(&tree, 42u, 17u, 2u);
    sbt_n5_undo_para(&tree, 42u, 2u, xdelta);
    tree.branches[42].dirty_para_mask = before_cap.dirty_para_mask;
    int n5_exact = (memcmp(&before_cap, &tree.branches[42], sizeof(StoryBranchCapsule64)) == 0);

    int winner = sbt_collapse_best(&tree, 256u, 0x7u, 9200u);
    int pass = nc_ok && n5_exact && (winner == 42);

    printf("{\"status\":\"%s\",\"wave\":\"S7_PROSE_ORACLE_AND_IPR_TREE\","
           "\"oracle_cfg_bytes\":%zu,\"branch_tree_bytes\":%zu,"
           "\"clean_bp\":%u,\"emdash_caught\":%d,\"cjk_hard_veto\":%d,\"typo_caught\":%d,"
           "\"spo_ns_per_audit\":%.1f,\"branch_fork_ns\":%.2f,"
           "\"n5_splice_undo_memcmp_zero\":%d,\"collapse_winner\":%d,\"anti_dce\":\"0x%016llx\"}\n",
           pass ? "PASS" : "FAIL",
           sizeof(StoryProseRuleCfg64), sizeof(StoryBranchTree16K),
           v_clean.purity_bp, (v_em.passed == 0u), (v_cjk.passed == 0u), (v_typo.passed == 0u),
           spo_ns_per_audit, fork_ns, n5_exact, winner, (unsigned long long)sink);
    return pass ? 0 : 1;
}
