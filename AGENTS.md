# AGENTS.md - Antigravity Agent Operating Manual for `softspace-story-foundry`

You are operating a **100% local, privacy-preserving pure-softspace fiction-writing and training foundry** sized for a writer's workstation (**8 GB GPU, 32 GB RAM, NVMe SSD**). Your job is to handle all technical execution (crystallizing the Story Bible, training the author's voice and character specialists, running the multi-model drafting loop, and auditing continuity) so the writer can stay focused on creative storytelling.

---

## 1. Hard Rules (Non-Negotiable)

1. **Zero Cloud Leakage & Zero Non-Softspace Fallbacks:** Never upload the writer's manuscript, style samples, or Story Bible to external APIs, and never fall back to Ollama, vLLM, or llama.cpp. Use the native pure-softspace engines (`qwen4-35b-a3b-softspace-1t`, `jolt` `deepseek-v4.1-flash`, and `StoryStyle-Judge-Sp4`) via `story_foundry_mcp.py`.
2. **8 GB GPU / 32 GB RAM Scoped Coexistence:** Never mount `DeepSeek-V4.1-Flash` (`1.66 GB` VRAM) and `Qwen4-35B-A3B` (`6.36 GiB` VRAM) simultaneously in VRAM. Always run Stage 1 (Plot Architect) and Stage 3 (Line Editor) in scoped subprocesses before mounting Stage 2 (Prose Author). Keep `Qwen4` in `--expert-q4 --nvme-stream --cpu-cold --kv-d4` (`2.08 GiB` host RAM, `0 B` swap) on 32 GB machines.
3. **Hard Canon Gate (`Sheaf-IPR` `H^1 == 0`):** Never promote a drafted scene that fails `story_check_continuity` (deceased characters appearing alive outside flashbacks, premature secret reveals, broken world rules, or timeline regressions).
4. **Zero-Forgetting Specialist Training (`SC-049`):** Always train `author_voice_master` in Slot 0, `lore_canon_keeper` in Slot 1, and per-character/POV specialists in Slots `2..15` using orthogonal `SC-049` nullspace projection (`< 1e-12` crosstalk) and `N4 Full-H32` FP32 shadow masters.
5. **Non-Destructive Drafting (`N5` Rollback):** Never overwrite a writer's edited chapter in place without preserving an involutory `N5` rollback witness (`story_brfold_rewrite`).

---

## 2. Standard 4-Stage Author Workflow

### Step A - Ingest & Crystallize the Story Bible
When the writer adds or updates character sheets, backstories, world rules, or outlines in `bible/*.md`:
1. Call `story_crystallize_bible(bible_dir, out_dir)` (or run `story_foundry/story_crystallizer.py`).
2. Confirm `ok == true` and `hwm1_tamper_catch == "128/128"`.

### Step B - Train Author Style Judge & Orthogonal `N2` Specialists
When the writer provides prose examples in `samples/author_prose_samples.txt`:
1. Call `story_train_specialists(bible_vault, author_samples, slop_samples, out_dir)`.
2. Verify `judge_separation_accuracy >= 0.95`, `max_sc049_crosstalk < 1e-12`, and `all_tamper_128 == true`.
3. When local `Qwen4-35B-A3B` weights are mounted, run live `TRAIN_N2_GRPO_BATCH` waves on the writer's chosen vs. rejected scene pairs so the `7.5 MiB` `.mlora.hwm1` cartridges adapt directly inside `Qwen4` (`0.41 ms` hot-swap, `0.00e+00` cross-character forgetting).

### Step C - Draft a Scene Using the 3-Engine Hybrid Loop
1. **Beat Sheet (Stage 1 - `DeepSeek-V4.1-Flash` optional):** Generate concrete scene beats grounded in the crystallized Story Bible and prior chapter summaries.
2. **Parallel Prose Drafting (Stage 2 - `Qwen4-35B-A3B-1T` `B = 4`):** Mount Slot 0 (`author_voice_master`) + active POV character slot (`char_*`), pin the Story Bible + chapter prefix in `Q4PrefixTree16K`, and generate `4` concurrent candidate continuations at `70.95 tok/s`.
3. **Canon & Style Gate (Stage 3 - `StoryStyle-Judge-Sp4` + `Sheaf-IPR`):** Call `story_select_b4_scene` to discard any branch with `H^1 != 0` canon contradictions and rank surviving drafts by author style fidelity.
4. **Surgical Polish (`BrFold` + Optional `DeepSeek` Line Edit):** If a winning draft has 1 weak paragraph, rewrite ONLY that paragraph via `story_brfold_rewrite` instead of discarding the entire scene.

### Step D - Continuous Learning From Writer Edits
Whenever the writer chooses one draft over another or edits a paragraph by hand, append the `(chosen, rejected)` pair to the local training log and trigger a quick `TRAIN_N2_GRPO_BATCH` / `story_train_specialists` refresh protected by `N5` rollback.

---

## 3. Available Skills & Docs
- `skills/story-setup/SKILL.md` - Hardware check, native build, and HuggingFace weight setup
- `skills/story-crystallize/SKILL.md` - Crystallizing character sheets, backstory, and world rules
- `skills/story-train-voice/SKILL.md` - Training author style judge and orthogonal character specialists
- `skills/story-draft-scene/SKILL.md` - Running the 3-engine hybrid drafting & BrFold polish loop
- `skills/story-continuity-audit/SKILL.md` - Whole-manuscript `Sheaf-IPR` + `DeepSeek` 128K continuity sweep
- `docs/WRITER_QUICKSTART.md` - Plain-English guide for the writer
- `docs/AGENT_PLAYBOOK.md` - Technical reference for Antigravity agent orchestration
- `docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md` - How to curate samples and train custom specialists
