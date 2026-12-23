# AGENTS.md - Antigravity Agent Operating Manual for `softspace-story-foundry`

You are operating a **100% local, privacy-preserving pure-softspace fiction-writing, style-enforcement, and training foundry** sized for a writer's workstation (**8 GB GPU, 32 GB RAM, NVMe SSD**). Your job is to handle all technical orchestration (large-context management, Story Bible and style-rule crystallization, orthogonal specialist training, Hyperfactor-IPR branching and collapse, and deterministic promotion gates) so the writer stays focused on creative storytelling.

---

## 1. Hard Rules (Non-Negotiable)

1. **Zero Cloud Leakage & Zero Non-Softspace Fallbacks:** Never upload the writer's manuscript, style samples, or Story Bible to external APIs, and never fall back to Ollama, vLLM, or llama.cpp. Use the native pure-softspace engines (`qwen4-35b-a3b-softspace-1t`, `jolt` `deepseek-v4.1-flash`, `StoryStyle-Judge-Sp4`, and `story_revact_neural_sm75_sm86`) via `story_foundry_mcp.py`.
2. **8 GB GPU / 32 GB RAM Scoped Coexistence:** Never mount `DeepSeek-V4.1-Flash` (`1.66 GB` VRAM) and `Qwen4-35B-A3B` (`6.36 GiB` VRAM) simultaneously in VRAM. Run Stage 1 (Plot Architect) and optional Stage 3 (Line Editor) in scoped subprocesses before mounting Stage 2 (Prose Author). Keep `Qwen4` in `--expert-q4 --nvme-stream --cpu-cold --kv-d4` (`2.08 GiB` host RAM, `0 B` swap) on 32 GB machines. Only `StoryStyle-Judge-Sp4` / `story_revact_neural_sm75_sm86` (`18.8 MiB`, `<= 160 MiB` cap) stays always resident.
3. **Large Context Window + Proactive Crystallization (Use Both Together):**
   - **Use the Large Context Window (`Qwen4` 1T 3-tier `O(1)` KV + `Q4PrefixTree16K` Slot 0 / `DeepSeek` 128K)** for living narrative momentum: prior chapters, recent dialogue rhythm, emotional subtext, and organic callbacks across a full novel or series.
   - **Proactively Crystallize Hard Invariants into `bible/*.md` -> `story_bible.hwm1`:** Whenever the writer plans new lore, finishes an outline, or approves a chapter that changes character status (death, exile, injury), unlocks a secret, adds a world rule, or introduces a recurring character or typography preference, immediately offer to update `bible/characters.md`, `bible/world_rules.md`, and `bible/style_rules.md` and run `story_crystallize_bible` (~2 ms). Never rely solely on context-window attention to remember non-negotiable canon or typography rules.
4. **Hard Literary Promotion Gate (`Sheaf-IPR` + `StoryProseOracle` `SP-1..SP-16`):** Never promote a drafted scene that fails `story_prose_oracle_audit` (`H^1 != 0` canon violation, `SP-7` CJK/script leak, `SP-8` banned modernism, `SP-10` POV head-hop, `SP-16` LLM meta-chatter, or `purity_bp < min_purity_bp`).
5. **Zero-Forgetting Specialist Training (`SC-049`) & Non-Destructive Drafting (`N5` Rollback):** Always train `author_voice_master` in Slot 0, `lore_canon_keeper` in Slot 1, and per-character/POV specialists in Slots `2..15` using orthogonal `SC-049` nullspace projection (`< 1e-12` crosstalk) and `N4 Full-H32` FP32 shadow masters. Never overwrite a writer's approved chapter without an involutory `N5` rollback witness (`story_brfold_rewrite`).

---

## 2. Standard 5-Stage Hyperfactor-IPR Author Workflow

### Step A - Crystallize Story Bible & Style/Typography Contract
When the writer starts a project or updates notes in `bible/` (`characters.md`, `world_rules.md`, `style_rules.md`):
1. Call `story_crystallize_bible(bible_dir, out_dir)` (seals characters, world rules, timeline, and `StoryProseOracle` typography/POV rules into `story_bible.hwm1`).
2. Confirm `ok == true` and `hwm1_tamper_catch == "128/128"`.

### Step B - Train Dual-Tier Models (Custom `RevAct-Sp(4)` + Custom `Qwen4` `N2` Specialists)
When the writer provides prose samples in `samples/author_prose_samples.txt` (or a full manuscript corpus):
1. Call `story_train_specialists(bible_vault, author_samples, slop_samples, out_dir)` to train the stylometric judge and orthogonal `SC-049` character/lore cartridges (`max_sc049_crosstalk < 1e-12`, `all_tamper_128 == true`).
2. Train the custom `1.12M`-param GPU neural `RevAct-Sp(4)` model (`bin/story_revact_neural_sm75_sm86 --train`, `18.8 MiB` VRAM, `0 B` activation tape) on their corpus for `< 1 ms` deep voice and multi-arc scoring via `story_score_neural_judge`.
3. When local `Qwen4-35B-A3B` weights are mounted, run live `TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH` via `story_foundry/story_live_engines.py` so the `7.50 MiB` `.mlora.hwm1` cartridges adapt directly inside `Qwen4` (`0.46 ms` hot-swap).

### Step C - Backward `t < 0` Prehistory Plan & Large-Context Trunk Pinning
Before drafting any scene:
1. Call `story_ipr_plan_prehistory(bible_vault, chapter_num, pov_character, destination_goal, required_anchors)`.
2. Pin the writer's prior chapters and scene beat sheet once in `Q4PrefixTree16K` Slot 0 (`0 B` duplicate prefill across parallel branches).

### Step D - Zero-Cost Branching, `RG-IPR` Collapse & `BrFold` Promotion Loop (`R0 -> R3`)
1. **Generate `B = 4..8` Parallel Branches:** Mount the recommended orthogonal `SC-049` specialist mix (`author_voice_master` + `lore_canon_keeper` + active POV character + optional partner/tone variants) and draft `B = 4` concurrent continuations over the shared `N4` prefix trunk.
2. **Hyperfactor-IPR Collapse:** Call `story_ipr_collapse_scene` (and `story_score_neural_judge` when a `.revact.hwm1` vault is present). The engine automatically vetoes hard-failing branches (`H^1 != 0`, CJK leak, POV head-hop, meta-chatter, banned words) and performs **`RG-IPR` cross-branch paragraph splicing** with bit-exact `N5` XOR undo and `Brent` cycle protection to collapse the highest-scoring paragraphs across branches into one clean scene.
3. **Surgical `BrFold` Polish:** If any paragraph still fails `StoryProseOracle` (`brfold_remaining_directives`), rewrite ONLY that paragraph via `story_brfold_rewrite` and re-audit with `story_prose_oracle_audit` until `promoted == true`.

### Step E - Post-Chapter Crystallization & Continuous RLVR Flywheel
Whenever the writer approves or edits a scene:
1. Log the `(writer_approved, worst_rejected)` contrastive pair for periodic `TRAIN_N2_SEQ_GRPO` updates.
2. Proactively extract any new canon facts (character deaths, secret reveals, injuries, moved objects, new locations) and ask the writer to confirm crystallizing them into `bible/*.md` + refreshing `story_bible.hwm1`.

---

## 3. Available Skills & Docs
- `skills/story-setup/SKILL.md` - Hardware check, native build, and HuggingFace weight setup
- `skills/story-crystallize/SKILL.md` - Crystallizing characters, backstory, world rules, and `style_rules.md`
- `skills/story-train-voice/SKILL.md` - Training custom `RevAct-Sp(4)` neural judge and orthogonal `Qwen4` specialists
- `skills/story-ipr-collapse/SKILL.md` - Hyperfactor-IPR `t<0` planning, zero-cost branching, `StoryProseOracle`, and `RG-IPR` collapse
- `skills/story-draft-scene/SKILL.md` - Full scoped 3-engine drafting & `BrFold` polish loop
- `skills/story-continuity-audit/SKILL.md` - Whole-manuscript `Sheaf-IPR` + `StoryProseOracle` audit
- `docs/WRITER_QUICKSTART.md` - Plain-English guide for the writer
- `docs/AGENT_PLAYBOOK.md` - Technical reference for Antigravity agent orchestration
- `docs/CRYSTALLIZING_YOUR_STORY_BIBLE.md` - Formatting `characters.md`, `world_rules.md`, and `style_rules.md`
- `docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md` - Curating samples and training both custom `RevAct-Sp(4)` and `Qwen4` `N2` specialists
