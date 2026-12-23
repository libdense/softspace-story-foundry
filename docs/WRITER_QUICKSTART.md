# Writer Quickstart Guide

This guide walks you through setting up `softspace-story-foundry` on an **8 GB GPU / 32 GB RAM / NVMe** computer so your Antigravity agent can help you outline, draft, and revise fiction in your own voice while enforcing your story bible.

---

## What You Need Before Starting

1. **Your Hardware:** An NVIDIA GPU with 8 GB VRAM (RTX 2080, RTX 3070, RTX 4060, or similar `sm_75`/`sm_86`+ card), 32 GB system RAM, and NVMe SSD space for your local base model weights.
2. **Your Story Notes (`bible/`):** Plain Markdown files describing your characters, backstories, world rules, and timeline. You can copy `examples/starter_novel/bible/` as a template.
3. **Your Prose Samples (`samples/`):** 15 to 60 paragraphs of writing you genuinely like in the exact voice you want for the book, separated by blank lines.

---

## Step 1: Verify Your Workstation

Open a terminal inside `softspace-story-foundry` and run:

```bash
python3 -B -O story_foundry/setup_writer_env.py
```

This checks your GPU VRAM, RAM, CPU threads, and compiler toolchain, and prints the recommended local execution profile (`hybrid_8gb_32gb_nvme`).

To see the exact commands for downloading the pure-softspace base models (`qwen4-35b-a3b` and `deepseek-v4.1-flash`) from HuggingFace into a local folder:

```bash
python3 -B -O story_foundry/setup_writer_env.py --print-download-plan --models-dir ./models
```

---

## Step 2: Create Your Novel Workspace

Copy the starter novel directory to create your own project:

```bash
cp -r examples/starter_novel my_novel
rm -rf my_novel/vault
```

Edit two sets of files inside `my_novel/`:

- `my_novel/bible/characters.md`: Add each character's status (`alive`, `deceased`), death chapter (if any), voice notes, backstory, and secrets with the chapter where each secret is allowed to be revealed.
- `my_novel/bible/world_rules.md`: List your hard world rules (physics, magic limits, geography) and your chapter-by-chapter timeline.
- `my_novel/samples/author_prose_samples.txt`: Paste your own prose paragraphs (blank line between each paragraph).
- `my_novel/samples/ai_slop_contrastives.txt`: Keep the default AI-slop examples and optionally add generic AI rewrites of your own scenes so the Style Judge learns the exact quirks you dislike.

---

## Step 3: Crystallize Your Story Bible

Tell your Antigravity agent **"Crystallize my story bible in `my_novel/bible`"** (or run the command directly):

```bash
python3 -B -O story_foundry/story_crystallizer.py \
  --bible-dir my_novel/bible \
  --out-dir my_novel/vault
```

This compiles your notes into `my_novel/vault/story_bible.hwm1` in roughly 2 milliseconds. Whenever you update a character's fate or add a new world rule, re-run this step so the continuity guard stays synchronized with your latest outline.

---

## Step 4: Train Your Author Voice & Character Specialists

Tell your agent **"Train my writing style and character specialists in `my_novel`"** (or run):

```bash
python3 -B -O story_foundry/story_train_pipeline.py \
  --bible-vault my_novel/vault/story_bible.hwm1 \
  --author-samples my_novel/samples/author_prose_samples.txt \
  --slop-samples my_novel/samples/ai_slop_contrastives.txt \
  --out-dir my_novel/vault
```

This creates:

- `story_style_judge.json`: Your personal style scorer and AI-slop detector.
- `author_voice_master.mlora.hwm1`: Your core narration voice cartridge.
- `lore_canon_keeper.mlora.hwm1`: Your world-rule and setting consistency cartridge.
- `char_<name>.mlora.hwm1`: One dedicated, mathematically orthogonal (`SC-049`) cartridge per living character so teaching one character's speech rhythm never contaminates another character's voice.

---

## Step 5: Draft & Revise with Your Antigravity Agent

Once your Antigravity MCP server is connected (see `README.md`), work naturally with your agent:

- **"Outline Chapter 4 from Mira's POV using `my_novel/vault`."** The agent uses `deepseek-v4.1-flash` to plan tight beats that respect your crystallized canon.
- **"Draft Scene 4.1 with 4 parallel candidates and pick the strongest one."** The agent swaps to `qwen4-35b-a3b` with your `author_voice_master` and `char_mira_vance` cartridges mounted, generates 4 candidates over a shared prefix, rejects any candidate with a canon violation (`H^1 != 0`), and ranks the clean candidates by your personal style score.
- **"Polish paragraph 2 without touching the rest of the scene."** The agent uses `brfold` surgical splicing with bit-exact `n5` rewind, keeping your approved paragraphs byte-for-byte identical.
- **"Audit Chapter 4 for continuity or style drift."** The agent runs `story_check_continuity` and `story_score_style` in milliseconds and flags exact sentences that break canon or slip into generic phrasing.
