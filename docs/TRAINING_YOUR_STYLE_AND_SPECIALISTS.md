# training your writing style & character specialists

`softspace-story-foundry` trains a writer's voice without overwriting the base model or blending characters together. Instead of destructive full-model fine-tuning, it combines a custom from-scratch gpu neural discriminator (`revact-sp(4)`) with a bank of mathematically orthogonal `n2` `.mlora.hwm1` cartridges on top of `qwen4-35b-a3b`.

---

## 1. curating strong training data

### authentic author prose (`samples/author_prose_samples.txt`)
- Include **15 to 60 clean paragraphs** (or a full manuscript corpus) written directly by you in the target voice of the book.
- Separate paragraphs with a blank line.
- Mix dialogue, interior reflection, physical action, and sensory description so the style judge captures your real sentence-length variance, punctuation cadence, and vocabulary density.
- Avoid pasting raw rough outlines or bullet lists into `author_prose_samples.txt`; put outlines inside `bible/` instead.

### ai-slop contrastives (`samples/ai_slop_contrastives.txt`)
- Start with the curated contrastive samples included in `examples/starter_novel/samples/ai_slop_contrastives.txt`.
- Whenever a model produces a paragraph that feels overly ornate, melodramatic, or filled with cliches (such as "tapestry of", "delve into", "testament to", "symphony of", "unspoken weight", or excessive em-dash interruptions), paste that rejected paragraph into `ai_slop_contrastives.txt` and re-train.
- Because the style judge trains in milliseconds to seconds, adding 3 to 5 rejected outputs immediately sharpens future `b=4` candidate ranking and `rg-ipr` collapse.

---

## 2. how orthogonal `sc-049` specialist cartridges work

When you run:

```sh
python3 -B -O story_foundry/story_train_pipeline.py \
  --bible-vault my_novel/vault/story_bible.hwm1 \
  --author-samples my_novel/samples/author_prose_samples.txt \
  --slop-samples my_novel/samples/ai_slop_contrastives.txt \
  --out-dir my_novel/vault
```

the pipeline constructs up to 16 independent `n2` cartridges:

- `author_voice_master.mlora.hwm1` (slot 0): global narrative rhythm, diction, and anti-slop suppression.
- `lore_canon_keeper.mlora.hwm1` (slot 1): setting vocabulary, crystallized entities, and world-rule terminology from `story_bible.hwm1`.
- `char_<slug>.mlora.hwm1` (slots 2..15): one specialist cartridge per living character parsed from `bible/characters.md`, keyed to that character's voice notes and backstory.

Every cartridge is projected through **two-pass modified gram-schmidt (`sc-049`)** against all previously trained cartridges before sealing. In our formal `lean 4.37.1` proof (`s3_sc049_character_voice_orthogonality`) and live runs, maximum pairwise subspace crosstalk stays below `1e-12` (`1.75e-17` starter novel, `3.33e-17` 9-cartridge *divine comedy* bank). Updating one character's dialogue cadence mathematically cannot drift another character's voice or erase your lore rules.

Every cartridge is also:
- Evaluated with **`k = 4` `n5` lookahead** and gated by the **hutter `2x` mdl rule** (`s2_hutter_mdl_style_gate_sound`) so noisy updates are rejected automatically.
- Sealed in an **`hwm1` authenticated binary container** verified for **`128/128` 1-bit tamper rejection**.
- Paired with an involutory **`n5` xor rewind check** (`memcmp == 0`) so unmounting or rolling back a specialist leaves zero residual weight drift.

---

## 3. custom from-scratch gpu neural model (`revact-sp(4)`) & live `qwen4` `n2` training

`softspace-story-foundry` trains **both** a standalone custom neural model and custom-adapted `qwen4-35b-a3b` cartridges:

1. **custom from-scratch `1.12m`-parameter gpu `revact-sp(4)` model (`bin/story_revact_neural_sm75_sm86`):**
   - Trains from scratch directly on your full book or epic manuscript inside **`18.83 mib` vram** (`0 b` activation tape via exact invertible 4-layer `revact-sp(4)` coupling, `revact_max_inv_err = 9.54e-7`, `128/128` `hwm1` tamper catch).
   - Separates your authentic voice from ai-slop (`100.0%` on 16 strictly unseen cantos in our 100-canto *divine comedy* demo in `2.27 s`) and learns multi-arc tonal register (*inferno* vs. *purgatorio* vs. *paradiso*) with zero external embeddings.
   - Scores candidate drafts on gpu in `0.259 ms` via `mcp` tool `story_score_neural_judge`.

2. **live `qwen4-35b-a3b` orthogonal `n2` `.mlora.hwm1` training (`story_foundry/story_live_engines.py`):**
   - Initializes fresh **`7.50 mib` rank-12 grassmannian-orthogonal** `HWM1/MLR1/DAAT` cartridges (`b = 0` exact base parity, bit-exact `imp-3 mac32` matching `hwm1_n2_mlora.cuh`) via `build_fresh_qwen4_mlora_cartridge()`.
   - Connects directly to `qwen4_swarm_cuda --serve` via `Qwen4LiveSession` and runs live `TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH` contrastive updates (`+advantage` on authentic author prose, `-advantage` on ai-slop contrastives) with `n4 full-h32` fp32 shadow masters (`15 mib` vram) and `n5` rollback safety (`0.46 ms` hot-swap, `128/128` live tamper rejection).
   - Keep `author_voice_master.mlora.hwm1` mounted on every scene and hot-swap the active pov character cartridge (`< 0.5 ms`) between scenes without reloading base weights.

### running the full 100-canto *divine comedy* demo

```sh
python3 -B -O examples/divine_comedy_demo/fetch_divine_comedy.py
python3 -B -O examples/divine_comedy_demo/run_divine_comedy_demo.py \
  --corpus examples/divine_comedy_demo/corpus/pg8800.txt \
  --out-dir examples/divine_comedy_demo/vault \
  --epochs 140 --lr 0.045 --batch 32
```

Add `--live-qwen4 --qwen4-bin <path> --qwen4-model-dir <path> --qwen4-pack-file <path>` to also execute live `qwen4-35b-a3b` `7.50 mib` `mlora` training and before-vs-after `b=4` dante scene generation.
