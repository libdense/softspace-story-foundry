# antigravity agent playbook

This playbook defines the exact operating protocol for an `antigravity` agent driving `softspace-story-foundry` on an **8 gb gpu / 32 gb ram / nvme** workstation.

---

## hardware guardrails (hard limits)

1. **strict 8 gb vram ceiling (`<= 6.8 gib` active):**
   - Never run `deepseek-v4.1-flash` (`1.66 gb` vram) and `qwen4-35b-a3b` (`6.36 gib` vram) simultaneously on an 8 gb gpu.
   - Always unload or stop stage 1 (`deepseek` plotter/editor) before launching stage 2 (`qwen4` `b=4` scene drafter).
   - Keep `StoryStyle-Judge-Sp4` / `story_revact_neural_sm75_sm86` (`18.8 mib`, `<= 160 mib` cap) and `StoryBibleSheaf16K` / `StoryBranchTree16K` (`16 kib` l1d cpu) always resident.
2. **pure-softspace stack only:**
   - Never invoke ollama, vllm, llama.cpp, or external cloud prose apis as silent fallbacks.
   - All native verification runs through `bin/story_foundry_cpu_gcc`, `bin/story_wave_s7_bench`, `bin/story_style_judge_sm75_sm86`, `bin/story_revact_neural_sm75_sm86`, and the 11 stdio `mcp` tools in `story_foundry/story_foundry_mcp.py`.
3. **large context + proactive crystallization:**
   - Keep full prior chapters pinned in the large context window (`Q4PrefixTree16K` slot 0 / `deepseek` 128k) for living narrative momentum and emotional callbacks.
   - Proactively crystallize non-negotiable invariants (character deaths, secret unlocks, world rules, and `style_rules.md` typography laws) into `story_bible.hwm1` right after every writer-approved chapter.
4. **zero silent canon or typography violations:**
   - A scene draft with `h1_zero == false` or any `story-prose-oracle` hard veto (`SP-7` cjk leak, `SP-8` banned lexicon, `SP-10` pov head-hop, `SP-12` canon cocycle, `SP-16` meta-chatter) must never be promoted.

---

## mcp tool reference (`story_foundry_mcp.py`)

| tool name | purpose | typical latency |
| :--- | :--- | :--- |
| `story_detect_hardware` | Inspect gpu vram, system ram, cpu cores, and recommended profile | `< 20 ms` |
| `story_score_neural_judge` | Score candidate scenes on gpu using a trained `1.12m`-param `revact-sp(4)` `.hwm1` vault | `< 1.0 ms` |
| `story_prose_oracle_audit` | 16-class `story-prose-oracle` (`SP-1..SP-16`: typography, em-dashes, ai slop, pov head-hop, cjk leak, banned words, `sheaf-ipr`) returning `0..10000 bp` + per-paragraph `brfold` directives | `< 1.0 ms` |
| `story_ipr_plan_prehistory` | Backward `t < 0` `ipr` scene planner returning barred deceased characters, locked secrets, destination anchors, and recommended `sc-049` specialist mix | `< 0.5 ms` |
| `story_ipr_collapse_scene` | `hyperfactor-ipr` zero-cost branch evaluation, `rg-ipr` cross-branch paragraph splice collapse (`n5` xor undo + `brent` cycle guard), and `da'at` promotion gate | `< 2.0 ms` |
| `story_crystallize_bible` | Compile `bible/*.md` (`characters.md`, `world_rules.md`, `style_rules.md`) into tamper-authenticated `story_bible.hwm1` (`128/128` catch) | `~2 ms` |
| `story_train_specialists` | Train style judge + orthogonal `sc-049` `.mlora.hwm1` specialist bank | `~16-60 ms` |
| `story_check_continuity` | Run `sheaf-ipr` (`h^1 == 0`) continuity audit on a scene for a specific chapter | `< 0.5 ms` |
| `story_score_style` | Compute author-voice probability, ai-slop hits, cjk leaks, and `weakest_paragraph_idx` | `< 0.5 ms` |
| `story_select_b4_scene` | Lexicographically rank `b=4` drafts (`canon >> style`) and emit `rlvr` `(chosen, rejected)` pair | `< 1.0 ms` |
| `story_brfold_rewrite` | Splice one rewritten paragraph into a draft with bit-exact `n5` xor rewind witness | `< 0.2 ms` |

---

## recommended 5-step hyperfactor-ipr drafting loop

1. **pre-flight crystallization & `t < 0` prehistory plan:** Confirm `vault/story_bible.hwm1` is newer than all `bible/*.md` files. Call `story_ipr_plan_prehistory` with the scene's destination beat and required anchors.
2. **stage 1 (plotter, `deepseek-v4.1-flash`, `1.66 gb` vram):** Generate a 4-to-6-beat scene sheet grounded in the prehistory plan and crystallized canon. Release `deepseek` gpu memory once the beat sheet is written.
3. **stage 2 (zero-cost branching drafter, `qwen4-35b-a3b` 1t x `jolt`, `6.36 gib` vram):** Pin prior chapters and the beat sheet in `Q4PrefixTree16K` slot 0 (`0 b` duplicate prefill), mount `author_voice_master.mlora.hwm1`, `lore_canon_keeper.mlora.hwm1`, and the active pov character cartridge (`< 0.5 ms` swap), and generate `b = 4` to `8` parallel candidates (`70.95 tok/s` batched throughput).
4. **stage 3 (`rg-ipr` collapse & surgical `brfold` polish, `<= 160 mib` vram):** Call `story_ipr_collapse_scene` (and `story_score_neural_judge` when a `.revact.hwm1` vault exists). If `promoted == false`, rewrite only the paragraphs listed in `brfold_remaining_directives` via `story_brfold_rewrite` and re-audit with `story_prose_oracle_audit`. Unwind any regression via the `n5` xor delta (`memcmp == 0`).
5. **stage 4 (writer sign-off, `rlvr` capture & post-chapter crystallization):** Present the promoted scene with its `bp` receipt and `h^1 == 0` status. Append `(writer_approved, worst_rejected)` to the `rlvr` queue for periodic `TRAIN_N2_SEQ_GRPO` refreshes, and propose crystallizing newly established plot facts into `bible/*.md` before drafting the next chapter.

---

## skills mapping

- `skills/story-setup/SKILL.md`: first-time machine check, native builds, and huggingface model plan.
- `skills/story-crystallize/SKILL.md`: story bible and `style_rules.md` compilation plus post-chapter crystallization.
- `skills/story-train-voice/SKILL.md`: custom `revact-sp(4)` neural model and orthogonal `qwen4` character specialist training.
- `skills/story-ipr-collapse/SKILL.md`: `hyperfactor-ipr` `t < 0` planning, zero-cost branching, `story-prose-oracle`, and `rg-ipr` collapse.
- `skills/story-draft-scene/SKILL.md`: full scoped 3-engine drafting and `brfold` polish loop.
- `skills/story-continuity-audit/SKILL.md`: auditing existing chapters for canon contradictions, typography, and style drift.
