---
name: story-ipr-collapse
description: Run full hyperfactor-ipr zero-cost narrative branching, t<0 backward goal-prehistory planning, story-prose-oracle (SP-1..SP-16, 0..10000 bp) typography/style gating, rg-ipr cross-branch paragraph splice collapse, and da'at literary promotion gates.
---

# skill: `story-ipr-collapse`

Use this skill whenever the writer wants maximum prose quality, strict typography enforcement, and zero-regression multi-branch convergence on an important scene or chapter.

## large context vs. crystallization rule

- **pin living story flow in the large context window (`Q4PrefixTree16K` slot 0):** Keep prior chapters, recent dialogue cadence, subtle foreshadowing, and emotional arcs live in the shared immutable `n4` prefix trunk (`0 b` duplicate prefill across all branches).
- **enforce hard invariants via crystallized vaults (`story_bible.hwm1`):** Character deaths/exiles, secret unlock chapters, world rules, pov limits, banned modernisms, and typography laws (`bible/style_rules.md`) are enforced deterministically by `sheaf-ipr` and `story-prose-oracle`.

## 5-stage hyperfactor-ipr narrative collapse loop (`r0 -> r3`)

1. **backward goal-prehistory (`t < 0` `ipr` plan):**
   - Call `mcp` tool `story_ipr_plan_prehistory` with `bible_vault`, `chapter_num`, `pov_character`, `destination_goal`, and `required_anchors`.
   - Use the returned `recommended_sc049_specialists`, `hard_barred_characters`, and `locked_secrets` to ground the scene prompt so forward branches converge cleanly on the destination beat.
2. **round `r0` (zero-cost `n2` specialist-routed parallel branching):**
   - Keep the shared long-context prefix pinned in `Q4PrefixTree16K` slot 0.
   - Generate `b = 4` to `8` parallel branches across complementary orthogonal `sc-049` specialist combinations (`author_voice_master + lore_canon_keeper + active pov character` plus optional scene partner or pacing variants at `< 0.5 ms` swap).
3. **round `r1` & `r2` (hard veto prune + `rg-ipr` cross-branch paragraph splice collapse):**
   - Call `mcp` tool `story_ipr_collapse_scene` with `bible_vault`, `candidates`, `chapter_num`, `pov_character`, `goal_anchors`, `judge_path`, `specialist_tags`, and `min_promote_bp` (default `9400`).
   - The engine automatically prunes any branch with hard vetoes (`SP-7` cjk leak, `SP-8` banned lexicon, `SP-10` pov head-hop, `SP-12` `sheaf-ipr` `h^1 != 0`, `SP-16` llm meta-chatter) and runs `rg-ipr` cross-branch paragraph splicing with bit-exact `n5` xor undo and `brent` cycle protection to assemble the strongest unified scene from surviving branches.
4. **surgical `brfold` polish loop (only if `promoted == false`):**
   - Inspect `brfold_remaining_directives` (exact `paragraph_idx` and `SP-*` violation codes such as `SP-2_EM_DASH_SPAM`, `SP-4_ADVERB_LY_BLOATING`, `SP-5_SENTENCE_MONOTONY`, or `SP-15_LEXICAL_ECHO`).
   - Rewrite only those flagged paragraphs, apply `story_brfold_rewrite`, and re-audit via `story_prose_oracle_audit` until `passed == true` (`purity_bp >= min_promote_bp` and `hard_vetoes == []`).
5. **round `r3` (`da'at` promotion, `rlvr` capture & post-chapter crystallization):**
   - Promote the passing scene to the manuscript and log the returned `rlvr_contrastive_pair` for the next `TRAIN_N2_SEQ_GRPO` refresh.
   - Immediately ask the writer (or propose concrete markdown diffs) to crystallize any newly established plot facts, character fates, or newly unlocked secrets into `bible/*.md` and refresh `story_bible.hwm1` before drafting the next chapter.
