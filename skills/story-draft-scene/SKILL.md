---
name: story-draft-scene
description: Run the 3-engine hybrid writing loop (DeepSeek plotter -> Qwen4 B=4 scene drafter with orthogonal N2 specialists -> StoryStyle-Judge + Sheaf-IPR + BrFold surgical paragraph rewrite) strictly inside 8 GB VRAM.
---

# Skill: `story-draft-scene`

Use this skill to draft a new scene or chapter in the writer's trained voice while enforcing Story Bible continuity.

## Procedure

1. **Stage 1 (Plot Beat Sheet, DeepSeek-V4.1-Flash, 1.66 GB VRAM):**
   - Load `vault/story_bible.json` (verified from `story_bible.hwm1`) and generate a concise scene beat sheet specifying POV character, chapter number, active characters, setting constraints, and forbidden reveals.
   - Release DeepSeek GPU context before Stage 2 (`<= 6.8 GiB` strict 8 GB VRAM budget).
2. **Stage 2 (B=4 Parallel Scene Drafting, Qwen4-35B-A3B-1T x Jolt, 6.36 GiB VRAM):**
   - Hot-mount `author_voice_master.mlora.hwm1`, `lore_canon_keeper.mlora.hwm1`, and the active POV character cartridge (`char_<slug>.mlora.hwm1`, `< 0.5 ms` swap).
   - Draft `B = 4` candidate continuations over the shared `Q4PrefixTree16K` prompt prefix (`0 B` duplicate prefix prefill).
3. **Stage 3 (Always-Resident Verification & Selection, <= 160 MiB VRAM):**
   - Call MCP tool `story_select_b4_scene` with `bible_vault`, `judge_path`, `candidates`, and `chapter_num`.
   - Enforce strict lexicographic priority: `H^1 == 0` canon safety always beats stylistic flourish.
4. **Stage 4 (BrFold Surgical Paragraph Polish with N5 Rollback):**
   - Inspect `winner.style.weakest_paragraph_idx`. If any paragraph scores below `0.65` or contains AI-slop phrases, rewrite only that paragraph and call `story_brfold_rewrite`.
   - Verify `n5_rewind_exact == true` and re-score with `story_score_style` + `story_check_continuity`. Only commit if both continuity (`h1_zero == true`) and style score strictly improve; otherwise unwind via the `N5` XOR patch.
5. **Stage 5 (Writer Approval & Flywheel):**
   - Present the winning scene, continuity receipt, and style breakdown to the writer. Save the `(winner, worst_rejected)` pair to the project's RLVR queue for the next `story-train-voice` update.
