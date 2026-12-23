---
name: story-train-voice
description: Train the writer's personal StoryStyle-Judge and Grassmannian-orthogonal (SC-049) N2 mLoRA cartridges (author_voice_master, lore_canon_keeper, and per-character voice specialists) from author prose samples and the crystallized Story Bible.
---

# Skill: `story-train-voice`

Use this skill when the writer supplies prose samples in `samples/` and wants to train their personal writing style and per-character voice specialists without catastrophic forgetting.

## Procedure

1. Verify that `vault/story_bible.hwm1` already exists (if not, run `story-crystallize` first).
2. Confirm the writer has:
   - `samples/author_prose_samples.txt` (paragraphs separated by blank lines representing their authentic voice), and
   - `samples/ai_slop_contrastives.txt` (generic AI-style counterexamples to suppress).
3. Call MCP tool `story_train_specialists` with `bible_vault`, `author_samples`, `slop_samples`, and `out_dir` (or run `python3 -B -O story_foundry/story_train_pipeline.py ...`).
4. Check all mandatory quality gates in the returned receipt:
   - `judge.train_accuracy >= 0.90` (target `1.00` separation on clean contrastives).
   - `max_sc049_crosstalk < 1e-12` (proving character voices and lore cartridges sit in mutually orthogonal `SC-049` subspaces).
   - `all_tamper_128 == true` (`128/128` 1-bit tamper catch on every `.mlora.hwm1` cartridge).
   - `all_n5_unwind_exact == true` (bit-exact `N5` XOR rewind verified for every specialist).
5. When a live `qwen4-35b-a3b` (`qwen4_swarm_cuda`) server is running, also invoke live `TRAIN_N2_GRPO_BATCH` updates using the contrastive `(chosen, rejected)` pairs produced during drafting so the base model's `N2` adapter improves after every writer-approved scene.
