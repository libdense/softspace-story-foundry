# writer quickstart guide

This guide walks you through setting up `softspace-story-foundry` on an **8 gb gpu / 32 gb ram / nvme** workstation so your `antigravity` agent can outline, draft, and revise fiction in your own voice while enforcing your story bible and typography rules.

---

## what you need before starting

1. **your hardware:** an nvidia gpu with 8 gb vram (`rtx 2080`, `rtx 3070`, `rtx 4060`, or similar `sm_75`/`sm_86`+ card), 32 gb system ram, and nvme ssd space for your local base model weights.
2. **your story notes (`bible/`):** plain markdown files describing your characters (`characters.md`), world rules and timeline (`world_rules.md`), and personal style/typography contract (`style_rules.md`). You can copy `examples/starter_novel/bible/` as a template.
3. **your prose samples (`samples/`):** 15 to 60 paragraphs of writing you genuinely like in the exact voice you want for the book, separated by blank lines.

---

## step 1: verify your workstation

Open a terminal inside `softspace-story-foundry` and run:

```sh
python3 -B -O story_foundry/setup_writer_env.py
```

This checks your gpu vram, ram, cpu threads, and compiler toolchain, and prints the recommended local execution profile (`hybrid_8gb_32gb_nvme`).

To see the exact commands for downloading the pure-softspace base models (`qwen4-35b-a3b` and `deepseek-v4.1-flash`) from huggingface into a local folder:

```sh
python3 -B -O story_foundry/setup_writer_env.py --print-download-plan --models-dir ./models
```

---

## step 2: create your novel workspace

Copy the starter novel directory to create your own project:

```sh
cp -r examples/starter_novel my_novel
rm -rf my_novel/vault
```

Edit two sets of files inside `my_novel/`:

- `my_novel/bible/characters.md`: add each character's status (`alive`, `deceased`), death chapter (if any), voice notes, backstory, and secrets with the chapter where each secret is allowed to be revealed.
- `my_novel/bible/world_rules.md`: list your hard world rules (physics, magic limits, geography) and your chapter-by-chapter timeline.
- `my_novel/bible/style_rules.md`: set your `story-prose-oracle` typography and style laws (em-dash ban or cap, pov mode, banned modernisms, adverb limits, and minimum promotion score in `bp`).
- `my_novel/samples/author_prose_samples.txt`: paste your own prose paragraphs (blank line between each paragraph).
- `my_novel/samples/ai_slop_contrastives.txt`: keep the default ai-slop examples and optionally add generic ai rewrites of your own scenes so the style judge learns the exact quirks you dislike.

---

## step 3: crystallize your story bible & style contract

Tell your `antigravity` agent **"Crystallize my story bible in `my_novel/bible`"** (or run directly):

```sh
python3 -B -O story_foundry/story_crystallizer.py \
  --bible-dir my_novel/bible \
  --out-dir my_novel/vault
```

This compiles your notes and `style_rules.md` into `my_novel/vault/story_bible.hwm1` in a few milliseconds (`128/128` 1-bit tamper catch). Whenever you update a character's fate, unlock a secret, or adjust a typography rule, re-run this step so every future scene audit enforces your latest canon automatically.

---

## step 4: train your author voice & character specialists

Tell your agent **"Train my writing style and character specialists in `my_novel`"** (or run):

```sh
python3 -B -O story_foundry/story_train_pipeline.py \
  --bible-vault my_novel/vault/story_bible.hwm1 \
  --author-samples my_novel/samples/author_prose_samples.txt \
  --slop-samples my_novel/samples/ai_slop_contrastives.txt \
  --out-dir my_novel/vault
```

This creates:

- `story_style_judge.json`: your personal style scorer and ai-slop detector.
- `slot_00_author_voice_master.mlora.hwm1`: your core narration voice cartridge.
- `slot_01_lore_canon_keeper.mlora.hwm1`: your world-rule and setting consistency cartridge.
- `slot_XX_char_<name>.mlora.hwm1`: one dedicated, mathematically orthogonal (`sc-049`) cartridge per living character so teaching one character's speech rhythm never contaminates another character's voice.

For full-book or multi-chapter corpora, you can also train the custom `1.12m`-parameter gpu `revact-sp(4)` neural judge (`bin/story_revact_neural_sm75_sm86`) in a few seconds inside `19 mib` vram (see `docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md`).

---

## step 5: draft, collapse & revise with your antigravity agent

Once your `antigravity` `mcp` server is connected (see `README.md`), work naturally with your agent:

- **"Outline chapter 4 from Mira's pov using `my_novel/vault`."** The agent calls `story_ipr_plan_prehistory` (`t < 0` goal constraints) and uses `deepseek-v4.1-flash` to plan tight beats that respect your crystallized canon.
- **"Draft scene 4.1 with 4 parallel branches and collapse into the cleanest version."** The agent pins prior chapters in the shared `Q4PrefixTree16K` long-context trunk, mounts your `author_voice_master` and active pov character cartridges, generates 4 parallel candidates, vetoes canon/typography/cjk violations via `story-prose-oracle`, and runs `rg-ipr` cross-branch paragraph collapse (`story_ipr_collapse_scene`).
- **"Polish paragraph 2 without touching the rest of the scene."** The agent uses `brfold` surgical splicing with bit-exact `n5` rewind, keeping your approved paragraphs byte-for-byte identical.
- **"Audit chapter 4 for continuity, typography, or style drift."** The agent runs `story_prose_oracle_audit` and `story_check_continuity` in under a millisecond and flags exact sentences that break canon or slip into generic phrasing.
