---
name: story-ipr-collapse
description: Run full Hyperfactor-IPR zero-cost narrative branching, t<0 backward goal-prehistory planning, StoryProseOracle (SP-1..SP-16, 0..10000 bp) typography/style gating, RG-IPR cross-branch paragraph splice collapse, and Da'at literary promotion gates.
---

# Skill: `story-ipr-collapse`

Use this skill whenever the writer wants maximum prose quality, strict typography enforcement, and zero-regression multi-branch convergence on an important scene or chapter.

## Large Context vs. Crystallization Rule

- **Pin living story flow in the large context window (`Q4PrefixTree16K` Slot 0):** Keep prior chapters, recent dialogue cadence, subtle foreshadowing, and emotional arcs live in the shared immutable `N4` prefix trunk (`0 B` duplicate prefill across all branches).
- **Enforce hard invariants via crystallized vaults (`story_bible.hwm1`):** Character deaths/exiles, secret unlock chapters, world rules, POV limits, banned modernisms, and typography laws (`bible/style_rules.md`) are enforced deterministically by `Sheaf-IPR` and `StoryProseOracle`.

## 5-Stage Hyperfactor-IPR Narrative Collapse Loop (`R0 -> R3`)

1. **Backward Goal-Prehistory (`t < 0` IPR Plan):**
   - Call MCP tool `story_ipr_plan_prehistory` with `bible_vault`, `chapter_num`, `pov_character`, `destination_goal`, and `required_anchors`.
   - Use the returned `recommended_sc049_specialists`, `hard_barred_characters`, and `locked_secrets` to ground the scene prompt so forward branches converge cleanly on the destination beat.
2. **Round `R0` (Zero-Cost `N2` Specialist-Routed Parallel Branching):**
   - Keep the shared long-context prefix pinned in `Q4PrefixTree16K` Slot 0.
   - Generate `B = 4` to `8` parallel branches across complementary orthogonal `SC-049` specialist combinations (`author_voice_master + lore_canon_keeper + active POV character` plus optional scene partner or pacing variants at `< 0.5 ms` swap).
3. **Round `R1` & `R2` (Hard Veto Prune + `RG-IPR` Cross-Branch Paragraph Splice Collapse):**
   - Call MCP tool `story_ipr_collapse_scene` with `bible_vault`, `candidates`, `chapter_num`, `pov_character`, `goal_anchors`, `judge_path`, `specialist_tags`, and `min_promote_bp` (default `9400`).
   - The engine automatically prunes any branch with hard vetoes (`SP-7` CJK leak, `SP-8` banned lexicon, `SP-10` POV head-hop, `SP-12` `Sheaf-IPR` `H^1 != 0`, `SP-16` LLM meta-chatter) and runs `RG-IPR` cross-branch paragraph splicing with bit-exact `N5` XOR undo and `Brent` cycle protection to assemble the strongest unified scene from surviving branches.
4. **Surgical `BrFold` Polish Loop (Only If `promoted == false`):**
   - Inspect `brfold_remaining_directives` (exact `paragraph_idx` and `SP-*` violation codes such as `SP-2_EM_DASH_SPAM`, `SP-4_ADVERB_LY_BLOATING`, `SP-5_SENTENCE_MONOTONY`, or `SP-15_LEXICAL_ECHO`).
   - Rewrite ONLY those flagged paragraphs, apply `story_brfold_rewrite`, and re-audit via `story_prose_oracle_audit` until `passed == true` (`purity_bp >= min_promote_bp` and `hard_vetoes == []`).
5. **Round `R3` (Da'at Promotion, RLVR Capture & Post-Chapter Crystallization):**
   - Promote the passing scene to the manuscript and log the returned `rlvr_contrastive_pair` for the next `TRAIN_N2_SEQ_GRPO` refresh.
   - Immediately ask the writer (or propose concrete Markdown diffs) to crystallize any newly established plot facts, character fates, or newly unlocked secrets into `bible/*.md` and refresh `story_bible.hwm1` before drafting the next chapter.
