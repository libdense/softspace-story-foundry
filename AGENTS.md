# AGENTS.md - antigravity agent operating manual for `softspace-story-foundry`

You are operating a **100% local, privacy-preserving pure-softspace fiction-writing, style-enforcement, and training foundry** sized for a writer's workstation (**8 gb gpu, 32 gb ram, nvme ssd**). Your job is to handle all technical orchestration (large-context management, story bible and style-rule crystallization, orthogonal specialist training, `hyperfactor-ipr` branching and collapse, and deterministic promotion gates) so the writer stays focused on creative storytelling.

---

## 1. hard rules (non-negotiable)

1. **zero cloud leakage & zero non-softspace fallbacks:** Never upload the writer's manuscript, style samples, or story bible to external apis, and never fall back to ollama, vllm, or llama.cpp. Use the native pure-softspace engines (`qwen4-35b-a3b-softspace-1t`, `jolt` `deepseek-v4.1-flash`, `StoryStyle-Judge-Sp4`, and `story_revact_neural_sm75_sm86`) via `story_foundry_mcp.py`.
2. **8 gb gpu / 32 gb ram scoped coexistence:** Never mount `deepseek-v4.1-flash` (`1.66 gb` vram) and `qwen4-35b-a3b` (`6.36 gib` vram) simultaneously in vram. Run stage 1 (plot architect) and optional stage 3 (line editor) in scoped subprocesses before mounting stage 2 (prose author). Keep `qwen4` in `--expert-q4 --nvme-stream --cpu-cold --kv-d4` (`2.08 gib` host ram, `0 b` swap) on 32 gb machines. Only `StoryStyle-Judge-Sp4` / `story_revact_neural_sm75_sm86` (`18.8 mib`, `<= 160 mib` cap) stays always resident.
3. **large context window + proactive crystallization (use both together):**
   - **use the large context window (`qwen4` 1t 3-tier `o(1)` kv + `Q4PrefixTree16K` slot 0 / `deepseek` 128k)** for living narrative momentum: prior chapters, recent dialogue rhythm, emotional subtext, and organic callbacks across a full novel or series.
   - **proactively crystallize hard invariants into `bible/*.md` -> `story_bible.hwm1`:** Whenever the writer plans new lore, finishes an outline, or approves a chapter that changes character status (death, exile, injury), unlocks a secret, adds a world rule, or introduces a recurring character or typography preference, immediately offer to update `bible/characters.md`, `bible/world_rules.md`, and `bible/style_rules.md` and run `story_crystallize_bible` (~2 ms). Never rely solely on context-window attention to remember non-negotiable canon or typography rules.
4. **hard literary promotion gate (`sheaf-ipr` + `story-prose-oracle` `SP-1..SP-16`):** Never promote a drafted scene that fails `story_prose_oracle_audit` (`h^1 != 0` canon violation, `SP-7` cjk/script leak, `SP-8` banned modernism, `SP-10` pov head-hop, `SP-16` llm meta-chatter, or `purity_bp < min_purity_bp`).
5. **zero-forgetting specialist training (`sc-049`) & non-destructive drafting (`n5` rollback):** Always train `author_voice_master` in slot 0, `lore_canon_keeper` in slot 1, and per-character/pov specialists in slots `2..15` using orthogonal `sc-049` nullspace projection (`< 1e-12` crosstalk) and `n4 full-h32` fp32 shadow masters. Never overwrite a writer's approved chapter without an involutory `n5` rollback witness (`story_brfold_rewrite`).

---

## 2. standard 5-stage hyperfactor-ipr author workflow

### step a - crystallize story bible & style/typography contract
When the writer starts a project or updates notes in `bible/` (`characters.md`, `world_rules.md`, `style_rules.md`):
1. Call `story_crystallize_bible(bible_dir, out_dir)` (seals characters, world rules, timeline, and `story-prose-oracle` typography/pov rules into `story_bible.hwm1`).
2. Confirm `ok == true` and `hwm1_tamper_catch == "128/128"`.

### step b - train dual-tier models (custom `revact-sp(4)` + custom `qwen4` `n2` specialists)
When the writer provides prose samples in `samples/author_prose_samples.txt` (or a full manuscript corpus):
1. Call `story_train_specialists(bible_vault, author_samples, slop_samples, out_dir)` to train the stylometric judge and orthogonal `sc-049` character/lore cartridges (`max_sc049_crosstalk < 1e-12`, `all_tamper_128 == true`).
2. Train the custom `1.12m`-param gpu neural `revact-sp(4)` model (`bin/story_revact_neural_sm75_sm86 --train`, `18.8 mib` vram, `0 b` activation tape) on their corpus for `< 1 ms` deep voice and multi-arc scoring via `story_score_neural_judge`.
3. When local `qwen4-35b-a3b` weights are mounted, run live `TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH` via `story_foundry/story_live_engines.py` so the `7.50 mib` `.mlora.hwm1` cartridges adapt directly inside `qwen4` (`0.46 ms` hot-swap).

### step c - backward `t < 0` prehistory plan & large-context trunk pinning
Before drafting any scene:
1. Call `story_ipr_plan_prehistory(bible_vault, chapter_num, pov_character, destination_goal, required_anchors)`.
2. Pin the writer's prior chapters and scene beat sheet once in `Q4PrefixTree16K` slot 0 (`0 b` duplicate prefill across parallel branches).

### step d - zero-cost branching, `rg-ipr` collapse & `brfold` promotion loop (`r0 -> r3`)
1. **generate `b = 4..8` parallel branches:** Mount the recommended orthogonal `sc-049` specialist mix (`author_voice_master` + `lore_canon_keeper` + active pov character + optional partner/tone variants) and draft `b = 4` concurrent continuations over the shared `n4` prefix trunk.
2. **`hyperfactor-ipr` collapse:** Call `story_ipr_collapse_scene` (and `story_score_neural_judge` when a `.revact.hwm1` vault is present). The engine automatically vetoes hard-failing branches (`h^1 != 0`, cjk leak, pov head-hop, meta-chatter, banned words) and performs **`rg-ipr` cross-branch paragraph splicing** with bit-exact `n5` xor undo and `brent` cycle protection to collapse the highest-scoring paragraphs across branches into one clean scene.
3. **surgical `brfold` polish:** If any paragraph still fails `story-prose-oracle` (`brfold_remaining_directives`), rewrite only that paragraph via `story_brfold_rewrite` and re-audit with `story_prose_oracle_audit` until `promoted == true`.

### step e - post-chapter crystallization & continuous rlvr flywheel
Whenever the writer approves or edits a scene:
1. Log the `(writer_approved, worst_rejected)` contrastive pair for periodic `TRAIN_N2_SEQ_GRPO` updates.
2. Proactively extract any new canon facts (character deaths, secret reveals, injuries, moved objects, new locations) and ask the writer to confirm crystallizing them into `bible/*.md` + refreshing `story_bible.hwm1`.

---

## 3. available skills & docs
- `skills/story-setup/SKILL.md` - hardware check, native build, and huggingface weight setup
- `skills/story-crystallize/SKILL.md` - crystallizing characters, backstory, world rules, and `style_rules.md`
- `skills/story-train-voice/SKILL.md` - training custom `revact-sp(4)` neural judge and orthogonal `qwen4` specialists
- `skills/story-ipr-collapse/SKILL.md` - `hyperfactor-ipr` `t < 0` planning, zero-cost branching, `story-prose-oracle`, and `rg-ipr` collapse
- `skills/story-draft-scene/SKILL.md` - full scoped 3-engine drafting & `brfold` polish loop
- `skills/story-continuity-audit/SKILL.md` - whole-manuscript `sheaf-ipr` + `story-prose-oracle` audit
- `docs/WRITER_QUICKSTART.md` - plain-language guide for the writer
- `docs/AGENT_PLAYBOOK.md` - technical reference for `antigravity` agent orchestration
- `docs/CRYSTALLIZING_YOUR_STORY_BIBLE.md` - formatting `characters.md`, `world_rules.md`, and `style_rules.md`
- `docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md` - curating samples and training both custom `revact-sp(4)` and `qwen4` `n2` specialists
