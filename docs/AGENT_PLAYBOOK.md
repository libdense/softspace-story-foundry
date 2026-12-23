# Antigravity Agent Playbook

This playbook defines the exact operating protocol for an Antigravity agent driving `softspace-story-foundry` on an **8 GB GPU / 32 GB RAM / NVMe** workstation.

---

## Hardware Guardrails (Hard Limits)

1. **Strict 8 GB VRAM Ceiling (`<= 6.8 GiB` active):**
   - Never run `deepseek-v4.1-flash` (`1.66 GB` VRAM) and `qwen4-35b-a3b` (`6.36 GiB` VRAM) simultaneously on an 8 GB GPU.
   - Always unload or stop Stage 1 (DeepSeek plotter/editor) before launching Stage 2 (Qwen4 `B=4` scene drafter).
   - Keep `StoryStyle-Judge-Sp4` (`<= 160 MiB` VRAM) and `StoryBibleSheaf16K` (`16 KiB` L1d CPU) always resident.
2. **Pure-Softspace Stack Only:**
   - Never invoke Ollama, vLLM, llama.cpp, or external cloud prose APIs as silent fallbacks.
   - All native verification runs through `bin/story_foundry_cpu_gcc`, `bin/story_style_judge_sm75_sm86`, and the 7 stdio MCP tools in `story_foundry/story_foundry_mcp.py`.
3. **Zero Silent Canon Violations:**
   - A scene draft with `h1_zero == false` must never be accepted or ranked above a clean draft, regardless of prose style score.

---

## MCP Tool Reference (`story_foundry_mcp.py`)

| Tool Name | Purpose | Typical Latency |
| :--- | :--- | :--- |
| `story_detect_hardware` | Inspect GPU VRAM, system RAM, CPU cores, and recommended profile | `< 20 ms` |
| `story_score_neural_judge` | Score candidate scenes on GPU using a trained 1.12M-param `RevAct-Sp(4)` `.hwm1` vault | `< 1.0 ms` |
| `story_prose_oracle_audit` | 16-class `StoryProseOracle` (`SP-1..SP-16`: typography, em-dashes, AI slop, POV head-hop, CJK leak, banned words, `Sheaf-IPR`) returning `0..10000 bp` + per-paragraph `BrFold` directives | `< 1.0 ms` |
| `story_ipr_plan_prehistory` | Backward `t < 0` IPR scene planner returning barred deceased characters, locked secrets, destination anchors, and recommended `SC-049` specialist mix | `< 0.5 ms` |
| `story_ipr_collapse_scene` | Hyperfactor-IPR zero-cost branch evaluation, `RG-IPR` cross-branch paragraph splice collapse (`N5` XOR undo + `Brent` cycle guard), and Da'at promotion gate | `< 2.0 ms` |
| `story_crystallize_bible` | Compile `bible/*.md` (`characters.md`, `world_rules.md`, `style_rules.md`) into tamper-authenticated `story_bible.hwm1` (`128/128` catch) | `~2 ms` |
| `story_train_specialists` | Train Style Judge + orthogonal `SC-049` `.mlora.hwm1` specialist bank | `~25 ms` (offline bank) |
| `story_check_continuity` | Run `sheaf-ipr` (`H^1 == 0`) continuity audit on a scene for a specific chapter | `< 0.5 ms` |
| `story_score_style` | Compute author-voice probability, AI-slop hits, and `weakest_paragraph_idx` | `< 0.5 ms` |
| `story_select_b4_scene` | Lexicographically rank `B=4` drafts (`Canon >> Style`) and emit RLVR `(chosen, rejected)` pair | `< 1.0 ms` |
| `story_brfold_rewrite` | Splice one rewritten paragraph into a draft with bit-exact `n5` XOR rewind witness | `< 0.2 ms` |

---

## Recommended 5-Step Drafting Loop

1. **Pre-Flight Canon Check:** Confirm `vault/story_bible.hwm1` is newer than all `bible/*.md` files. If the writer edited any bible file, run `story_crystallize_bible` first.
2. **Stage 1 (Plotter, `deepseek-v4.1-flash`, `1.66 GB` VRAM):**
   - Pass the chapter number, active character cards, and forbidden reveals from `vault/story_bible.json`.
   - Generate a 4-to-6-beat scene sheet. Release DeepSeek GPU memory once the beat sheet is written to disk.
3. **Stage 2 (Drafter, `qwen4-35b-a3b` 1T x `jolt`, `6.36 GiB` VRAM):**
   - Mount `author_voice_master.mlora.hwm1`, `lore_canon_keeper.mlora.hwm1`, and the active POV character's `char_<slug>.mlora.hwm1` cartridge (`< 0.5 ms` swap).
   - Generate `B = 4` candidate drafts in parallel over the shared `Q4PrefixTree16K` prompt prefix (`70.95 tok/s` batched throughput).
4. **Stage 3 (Always-Resident Selection & `brfold` Polish):**
   - Call `story_select_b4_scene` across the 4 candidates.
   - If the winner still has a weak paragraph (`score < 0.65` or `slop_hits > 0`), draft a replacement for only `weakest_paragraph_idx`, apply `story_brfold_rewrite`, and re-verify both `story_check_continuity` and `story_score_style`.
   - If the rewrite regresses either continuity or style, unwind immediately via the `n5` XOR delta (`memcmp == 0`).
5. **Stage 4 (Writer Sign-Off & Continuous Voice Flywheel):**
   - Present the winning scene alongside its `h1_zero` receipt and style score.
   - When the writer edits a sentence or approves the draft, append `(writer_approved, rejected_candidate)` to the project's RLVR queue. Periodically run `story_train_specialists` (and `TRAIN_N2_GRPO_BATCH` against live `qwen4_swarm_cuda`) so the local specialist bank absorbs the writer's refinements with zero forgetting.

---

## Skills Mapping

- `skills/story-setup/SKILL.md`: First-time machine check, native builds, and model download plan.
- `skills/story-crystallize/SKILL.md`: Bible compilation and `hwm1` seal verification.
- `skills/story-train-voice/SKILL.md`: Author-style and orthogonal character specialist training.
- `skills/story-draft-scene/SKILL.md`: Full scoped 3-engine drafting and `brfold` polish loop.
- `skills/story-continuity-audit/SKILL.md`: Auditing existing chapters for canon contradictions and style drift.
