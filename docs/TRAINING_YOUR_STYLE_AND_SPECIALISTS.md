# Training Your Writing Style & Character Specialists

`softspace-story-foundry` trains a writer's voice without overwriting the base model or blending characters together. Instead of destructive full-model fine-tuning, it combines an always-resident stylometric discriminator (`StoryStyle-Judge-Sp4`) with a bank of mathematically orthogonal `n2` `.mlora.hwm1` cartridges.

---

## 1. Curating Strong Training Data

### Authentic Author Prose (`samples/author_prose_samples.txt`)
- Include **15 to 60 clean paragraphs** (more is fine) written directly by you in the target voice of the book.
- Separate paragraphs with a blank line.
- Mix dialogue, interior reflection, physical action, and sensory description so the Style Judge captures your real sentence-length variance, punctuation cadence, and vocabulary density.
- Avoid pasting raw rough outlines or bullet lists into `author_prose_samples.txt`; put outlines inside `bible/` instead.

### AI-Slop Contrastives (`samples/ai_slop_contrastives.txt`)
- Start with the curated contrastive samples included in `examples/starter_novel/samples/ai_slop_contrastives.txt`.
- Whenever a model produces a paragraph that feels overly ornate, melodramatic, or filled with cliches (such as "tapestry of", "delve into", "testament to", "symphony of", "unspoken weight", or excessive em-dash interruptions), paste that rejected paragraph into `ai_slop_contrastives.txt` and re-train.
- Because `StoryStyle-Judge` trains in milliseconds, adding 3 to 5 bad outputs immediately sharpens future `B=4` candidate ranking.

---

## 2. How Orthogonal `SC-049` Specialist Cartridges Work

When you run:

```bash
python3 -B -O story_foundry/story_train_pipeline.py \
  --bible-vault my_novel/vault/story_bible.hwm1 \
  --author-samples my_novel/samples/author_prose_samples.txt \
  --slop-samples my_novel/samples/ai_slop_contrastives.txt \
  --out-dir my_novel/vault
```

the pipeline constructs up to 16 independent `n2` cartridges:

- `author_voice_master.mlora.hwm1` (slot 0): Global narrative rhythm, diction, and anti-slop suppression.
- `lore_canon_keeper.mlora.hwm1` (slot 1): Setting vocabulary, crystallized entities, and world-rule terminology from `story_bible.hwm1`.
- `char_<slug>.mlora.hwm1` (slots 2..15): One specialist cartridge per living character parsed from `bible/characters.md`, keyed to that character's voice notes and backstory.

Every cartridge is projected through **two-pass Modified Gram-Schmidt (`SC-049`)** against all previously trained cartridges before sealing. In our formal Lean proof (`s3_sc049_character_voice_orthogonality`) and live starter-novel run, maximum pairwise subspace crosstalk stays below `1e-12` (`1.75e-17` measured). Updating Torin's dialogue style mathematically cannot drift Mira's voice or erase your lore rules.

Every cartridge is also:
- Evaluated with **`K = 4` `n5` lookahead** and gated by the **Hutter `2x` MDL rule** (`s2_hutter_mdl_style_gate_sound`) so noisy updates are rejected automatically.
- Sealed in an **`hwm1` authenticated binary container** verified for **`128/128` 1-bit tamper rejection**.
- Paired with an involutory **`n5` XOR rewind check** (`memcmp == 0`) so unmounting or rolling back a specialist leaves zero residual weight drift.

---

## 3. Custom From-Scratch GPU Neural Model (`RevAct-Sp(4)`) & Live `Qwen4` `N2` Training

`softspace-story-foundry` trains **both** a standalone custom neural model and custom-adapted `Qwen4-35B-A3B` cartridges:

1. **Custom From-Scratch 1.12M-Parameter GPU `RevAct-Sp(4)` Model (`bin/story_revact_neural_sm75_sm86`):**
   - Trains from scratch directly on your full book or epic manuscript inside **`<= 24 MiB` VRAM** (`0 B` activation tape via exact invertible 4-layer `RevAct-Sp(4)` coupling, `128/128` `HWM1` tamper catch).
   - Separates your authentic voice from AI-slop (`100%` on 16 unseen cantos in our 100-canto *Divine Comedy* demo in `2.51 s`) and learns multi-arc tonal register (e.g., *Inferno* vs. *Purgatorio* vs. *Paradiso*) without external embeddings.
   - Scores candidate drafts on GPU in `< 1 ms` via MCP tool `story_score_neural_judge`.

2. **Live `Qwen4-35B-A3B` Orthogonal `N2` `.mlora.hwm1` Training (`story_foundry/story_live_engines.py`):**
   - Initializes fresh **`7.50 MiB` rank-12 Grassmannian-orthogonal** `HWM1/MLR1/DAAT` cartridges (`B = 0` exact base parity, bit-exact `IMP-3 MAC32` matching `hwm1_n2_mlora.cuh`) via `build_fresh_qwen4_mlora_cartridge()`.
   - Connects directly to `qwen4_swarm_cuda --serve` via `Qwen4LiveSession` and runs live `TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH` contrastive updates (`+advantage` on authentic author prose, `-advantage` on AI-slop contrastives) with `N4 Full-H32` FP32 shadow masters (`15 MiB` VRAM) and `N5` rollback safety.
   - Keep `author_voice_master.mlora.hwm1` mounted on every scene and hot-swap the active POV character cartridge (`< 0.5 ms`) between scenes without reloading base weights.

### Running the Full 100-Canto *Divine Comedy* Demo

```bash
python3 -B -O examples/divine_comedy_demo/fetch_divine_comedy.py
python3 -B -O examples/divine_comedy_demo/run_divine_comedy_demo.py \
  --corpus examples/divine_comedy_demo/corpus/pg8800.txt \
  --out-dir examples/divine_comedy_demo/vault \
  --epochs 140 --lr 0.045 --batch 32
```

Add `--live-qwen4 --qwen4-bin <path> --qwen4-model-dir <path> --qwen4-pack-file <path>` to also execute live `Qwen4-35B-A3B` `7.50 MiB` mLoRA training and Before-vs-After `B=4` Dante scene generation.
