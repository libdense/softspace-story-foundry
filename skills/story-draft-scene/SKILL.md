---
name: story-draft-scene
description: Run the 3-engine hybrid writing loop (deepseek plotter -> qwen4 b=4 scene drafter with orthogonal n2 specialists -> revact-sp(4) style judge + sheaf-ipr + story-prose-oracle + brfold surgical paragraph rewrite) strictly inside 8 gb vram.
---

# skill: `story-draft-scene`

Use this skill to draft a new scene or chapter in the writer's trained voice while enforcing crystallized story bible continuity and typography rules.

## procedure

1. **stage 1 (plot beat sheet, `deepseek-v4.1-flash`, `1.66 gb` vram):**
   - Call `story_ipr_plan_prehistory` (`t < 0` goal constraints) and load `vault/story_bible_crystallized.json` (verified from `story_bible.hwm1`).
   - Generate a concise scene beat sheet specifying pov character, chapter number, active characters, setting constraints, and forbidden reveals.
   - Release `deepseek` gpu context before stage 2 (`<= 6.8 gib` strict 8 gb vram budget).
2. **stage 2 (`b=4` parallel scene drafting, `qwen4-35b-a3b` 1t x `jolt`, `6.36 gib` vram):**
   - Pin prior chapters and the beat sheet once in `Q4PrefixTree16K` slot 0 (`0 b` duplicate prefix prefill).
   - Hot-mount `author_voice_master.mlora.hwm1`, `lore_canon_keeper.mlora.hwm1`, and the active pov character cartridge (`char_<slug>.mlora.hwm1`, `< 0.5 ms` swap).
   - Draft `b = 4` candidate continuations in parallel.
3. **stage 3 (always-resident verification & `rg-ipr` collapse, `<= 160 mib` vram):**
   - Call `mcp` tool `story_ipr_collapse_scene` (or `story_select_b4_scene`) with `bible_vault`, `judge_path`, `candidates`, `chapter_num`, `pov_character`, and `goal_anchors`.
   - Enforce strict lexicographic priority: `h^1 == 0` canon safety and `story-prose-oracle` hard vetoes always beat stylistic flourish.
4. **stage 4 (`brfold` surgical paragraph polish with `n5` rollback):**
   - Inspect `brfold_remaining_directives` (or `weakest_paragraph_idx`). If any paragraph fails `story-prose-oracle` or slips into ai-slop, rewrite only that paragraph and call `story_brfold_rewrite`.
   - Verify `n5_rewind_exact == true` and re-audit with `story_prose_oracle_audit`. Only commit if both continuity (`h1_zero == true`) and `purity_bp` strictly improve; otherwise unwind via the `n5` xor patch.
5. **stage 5 (writer approval, `rlvr` flywheel & post-chapter crystallization):**
   - Present the promoted scene, `story-prose-oracle` `bp` receipt, and style breakdown to the writer. Save the `(chosen, rejected)` pair for the next `TRAIN_N2_SEQ_GRPO` update and propose crystallizing newly established canon facts into `bible/*.md`.
