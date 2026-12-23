---
name: story-train-voice
description: Train the writer's custom revact-sp(4) neural style judge and grassmannian-orthogonal (sc-049) n2 mlora cartridges (author_voice_master, lore_canon_keeper, and per-character voice specialists) from author prose samples and the crystallized story bible.
---

# skill: `story-train-voice`

Use this skill when the writer supplies prose samples in `samples/` (or a full book corpus) and wants to train their personal writing style and per-character voice specialists without catastrophic forgetting.

## procedure

1. Verify that `vault/story_bible.hwm1` already exists (if not, run `story-crystallize` first).
2. Confirm the writer has:
   - `samples/author_prose_samples.txt` (paragraphs separated by blank lines representing their authentic voice), and
   - `samples/ai_slop_contrastives.txt` (generic ai-style counterexamples to suppress).
3. Call `mcp` tool `story_train_specialists` with `bible_vault`, `author_samples`, `slop_samples`, and `out_dir` (or run `python3 -B -O story_foundry/story_train_pipeline.py ...`).
4. Check all mandatory quality gates in the returned receipt:
   - `judge_separation_accuracy >= 0.90` (target `1.00` separation on clean contrastives).
   - `max_sc049_crosstalk < 1e-12` (proving character voices and lore cartridges sit in mutually orthogonal `sc-049` subspaces).
   - `all_tamper_128 == true` (`128/128` 1-bit tamper catch on every `.mlora.hwm1` cartridge).
   - `all_n5_unwind_exact == true` (bit-exact `n5` xor rewind verified for every specialist).
5. For multi-chapter or full-book corpora, also train the custom `1.12m`-param gpu neural `revact-sp(4)` model (`bin/story_revact_neural_sm75_sm86 --train`, `18.8 mib` vram, `0 b` activation tape) so `story_score_neural_judge` scores drafts in `< 1 ms`.
6. When a live `qwen4-35b-a3b` (`qwen4_swarm_cuda`) server is running, invoke live `TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH` updates via `story_foundry/story_live_engines.py` using the contrastive `(chosen, rejected)` pairs produced during drafting so the `7.50 mib` `n2` adapter improves after every writer-approved scene.
