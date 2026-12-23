# softspace-story-foundry

**One 8 gb consumer gpu trains your personal writing style, enforces your crystallized story bible and typography rules at sub-microsecond speed, and drafts long-context fiction through zero-cost `hyperfactor-ipr` narrative branching with zero cloud leakage.**

Local fiction writing with language models usually breaks down in three places: generic ai-slop phrasing that erases the author's voice, plot holes across long chapters when models forget who died or which secret is still locked, and multi-model pipelines that exceed 8 gb vram or swap to disk.

`softspace-story-foundry` unifies three scoped pure-softspace engines, a 16-class literary typography oracle (`story-prose-oracle`), a `hyperfactor-ipr` zero-cost branching and `rg-ipr` paragraph-collapse engine, and an 11-tool `antigravity` `mcp` agent harness inside a single **8 gb gpu / 32 gb ram / nvme** workstation with zero ollama, vllm, or llama.cpp fallbacks:

1. **plotter & structural editor (`deepseek-v4.1-flash` via `jolt`):** `1.66 gb` peak vram, `213.8-392.2 tok/s` direct nvme streaming, `18,374.6 tok/s` batched 128k prefill for outlines, beat sheets, and structural revision passes.
2. **primary novel drafter (`qwen4-35b-a3b` 1t context via `jolt`):** `6.36 gib` peak vram, `2.08 gib` `io_uring` low-ram footprint (`0 b` swap on 32 gb ram), `70.95 tok/s` batched `b=4` generation over a shared `Q4PrefixTree16K` long-context trunk, plus `< 0.5 ms` hot-swapping of up to 16 orthogonal `sc-049` `n2` `mlora` voice cartridges.
3. **always-resident neural style judge, typography oracle & canon guard (`revact-sp(4)` + `story-prose-oracle` + `sheaf-ipr`):** `18.83 mib` coexistence vram (`<= 160 mib` cap, `0 b` activation tape), `16 kib` l1d `sheaf-ipr` (`h^1 == 0`) canon verifier, `586 ns` c11 typography/pov/anti-slop oracle (`SP-1..SP-16`, `0..10000 bp`), and `brfold` surgical paragraph splicing with bit-exact `n5` xor rollback.

[writer quickstart](docs/WRITER_QUICKSTART.md) · [story bible & style rules](docs/CRYSTALLIZING_YOUR_STORY_BIBLE.md) · [training style & specialists](docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md) · [agent playbook](docs/AGENT_PLAYBOOK.md) · [da'at receipt](DAAT_STORY_FOUNDRY_RECEIPT.md) · [4 lean 4.37.1 proofs](lean/StoryFoundryProofs.lean)

---

## run

Check your workstation profile, compile the native c11 and portable `sm_75`/`sm_86` cuda engines, and run the complete starter-novel verification suite:

```sh
git clone https://github.com/libdense/softspace-story-foundry.git
cd softspace-story-foundry
python3 -B -O story_foundry/setup_writer_env.py
make cpu
make cuda      # optional: requires nvidia cuda toolkit (sm_75 / sm_86)
make test      # runs c11, cuda, starter novel e2e, hyperfactor-ipr collapse, and 11-tool mcp self-test
make lean      # optional: verifies all 4 pure-kernel lean 4.37.1 theorems
```

### inspect the starter novel workflow

`examples/starter_novel/` ships with a complete working project containing character sheets (`bible/characters.md`), world rules and timeline (`bible/world_rules.md`), typography and pov laws (`bible/style_rules.md`), authentic author prose (`samples/author_prose_samples.txt`), and negative ai-slop contrastives (`samples/ai_slop_contrastives.txt`):

```sh
# crystallize the story bible and style_rules.md into a sealed hwm1 vault
python3 -B -O story_foundry/story_crystallizer.py \
  --bible-dir examples/starter_novel/bible \
  --out-dir examples/starter_novel/vault \
  --test-scene examples/starter_novel/samples/author_prose_samples.txt --chapter 2

# train the style judge and orthogonal sc-049 character/lore specialists
python3 -B -O story_foundry/story_train_pipeline.py \
  --bible-vault examples/starter_novel/vault/story_bible.hwm1 \
  --author-samples examples/starter_novel/samples/author_prose_samples.txt \
  --slop-samples examples/starter_novel/samples/ai_slop_contrastives.txt \
  --out-dir examples/starter_novel/vault

# run hyperfactor-ipr zero-cost branch evaluation, rg-ipr collapse, and da'at promotion self-test
python3 -B -O story_foundry/story_ipr_engine.py \
  --vault-dir examples/starter_novel/vault --selftest
```

### connect your antigravity agent

Register the included stdio `mcp` server (`story_foundry/story_foundry_mcp.py`, `11` local tools) in your `antigravity` configuration:

```json
{
  "mcpServers": {
    "softspace-story-foundry": {
      "command": "python3",
      "args": ["-B", "-O", "story_foundry/story_foundry_mcp.py"]
    }
  }
}
```

Open this repository in `antigravity`. `AGENTS.md` and the 6 skills under `skills/` automatically instruct your agent to pair the large context window (`Q4PrefixTree16K` / `deepseek` 128k) for organic narrative flow with proactive post-chapter crystallization (`story_bible.hwm1`, `style_rules.md`, and orthogonal `sc-049` character cartridges).

---

## architecture

| stage | component | memory budget | role |
| :--- | :--- | :--- | :--- |
| **s1** | `story_crystallizer.py` + `story_bible_sheaf.h` | `16 kib` l1d + `~4-9 kb` `.hwm1` vault | Compiles writer markdown (`characters.md`, `world_rules.md`, `style_rules.md`) into a tamper-sealed `hwm1` vault (`128/128` 1-bit catch) and verifies `sheaf-ipr` (`h^1 == 0`) continuity |
| **s2** | `story_style_judge_sm75_sm86.cu` + `story_style_judge.py` | `<= 160 mib` vram (`0 b` gpu stack/spills) | Portable `sm_75`/`sm_86` `revact-sp(4)` verification kernel (`76.46 gevals/s` rtx 3070) + sub-millisecond 8-feature stylometry, ai-slop, and cjk-leak filter |
| **s3** | `story_train_pipeline.py` | `15 mib` fp32 `n4` master + `.mlora.hwm1` bank | Trains `author_voice_master`, `lore_canon_keeper`, and per-character voice cartridges inside mutually orthogonal `sc-049` subspaces (`< 1e-12` crosstalk, `0` forgetting) |
| **s4** | `story_hybrid_orchestrator.py` | `<= 6.8 gib` peak vram (`0 b` swap) | Scoped handoff between `deepseek` plotter and `qwen4` `b=4` drafter; lexicographic ranking (`canon >> style`) + `brfold` single-paragraph splice with bit-exact `n5` xor unwind |
| **s5** | `story_foundry_mcp.py` + `AGENTS.md` + `skills/` | `0 b` gpu overhead (stdio json-rpc 2.0) | Plug-and-play `antigravity` agent harness with `11` `mcp` tools, `6` domain skills, hardware profiler, and starter novel project |
| **s6** | `story_revact_neural_sm75_sm86.cu` + `story_live_engines.py` + `examples/divine_comedy_demo/` | `18.83 mib` vram (`0 b` activation tape) + `7.50 mib` `.mlora.hwm1` | Custom from-scratch `1.12m`-param gpu `revact-sp(4)` neural style/arc model (`2.27 s` on 100-canto *divine comedy*) + live `qwen4_swarm_cuda` `--serve` driver (`TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH`, bit-exact `imp-3 mac32` sealer) |
| **s7** | `story_prose_oracle.{h,py}` + `story_ipr_branch_tree.h` + `story_ipr_engine.py` | `64 b` oracle pod + `16 kib` l1d `StoryBranchTree16K` (`256` branches) | Literary counterpart to `softspace-oracle`: 16-class `story-prose-oracle` (`SP-1..SP-16`, `0..10000 bp`, `586 ns`/audit) + `hyperfactor-ipr` `t<0` goal-prehistory, `3.22 ns` zero-copy narrative branching, `rg-ipr` cross-branch paragraph collapse, and `da'at` promotion gates |
| **proofs** | `lean/StoryFoundryProofs.lean` | pure-kernel `lean 4.37.1` | `4` formal theorems (`0 sorry`, `0` custom axioms, `0 native_decide`, `0 mathlib`) proving canon contradiction soundness, hutter `2x` mdl gating, `sc-049` orthogonality, and exact `n5` draft rewind |

---

## verified bare-silicon & formal metrics

- **gpu style verification kernel (`sm_75` / `sm_86`):** `76.46 gevals/s` (`102,881,136` real anti-dce evaluations in `1.346 ms` hot gpu / `1.456 ms` wall on an `rtx 3070`), `0.223 ms` 1,000-layer reversible `revact-sp(4)` forward+inverse (`0 b` activation tape), `0` `cudaMemset`, `0 b` gpu stack/spills, `0` ampere-only `ldgsts`, `0` fma.
- **6-way cross-architecture bit-exact parity:** Exact checksum match (`0x00c60d2ad8cb55c7`) across `rtx 3070` cuda (`sm_86`), `x86_64` gcc, `x86_64` clang, asan/ubsan (`0` findings), and `arm64` neon (`9.80-10.66 mib` peak rss).
- **custom from-scratch gpu neural model (`revact-sp(4)`, `1,117,188` params, `18.83 mib` vram, `0 b` tape):** Trained live on 84 cantos of dante's *divine comedy* (cary translation, `100` cantos / `111,673` words) in **`2.27 s`** on an `rtx 3070` (`revact_max_inv_err = 9.54e-7`, `128/128` 1-bit tamper catch), achieving **`100.0%`** author-vs-slop accuracy on 16 strictly held-out unseen cantos (`340` passages), **`58.24%`** 3-way unseen canticle classification (*inferno* probe `82.6%`, *paradiso* probe `75.1%`), `0.259 ms` gpu score latency, and `0.0385 -> 0.9615` `brfold` lift (`n5_rewind_exact == true`).
- **live `qwen4-35b-a3b` `7.50 mib` `n2` `mlora` training (`story_live_engines.py`):** Verified end-to-end on dante's *divine comedy* (`0.46 ms` hot-swap, `12/12` live contrastive `TRAIN_N2_SEQ_GRPO` steps, `128/128` live tamper rejection via `MOUNT_N2_MLORA`, `n5_unmount_exact == true`, and `virgil_in_paradiso_caught == true`).
- **`story-prose-oracle` & `hyperfactor-ipr` narrative collapse (`s7`):** `586-688 ns`/audit in c11 (`x86_64`), `3.22-3.65 ns` zero-copy narrative branch forks inside exact `16,384 b` l1d `StoryBranchTree16K`, `memcmp == 0` `n5` splice/undo, and live collapse of 4 individually failing branches (`3,213-5,100 bp`) into one clean **`10,000 bp`** `da'at`-promoted scene (`+6,787 bp` gain).
- **formal & purity verification:** `4/4` theorems verified by `lean -DwarningAsError=true lean/StoryFoundryProofs.lean`; `23/23` source files pass `softspace-oracle v6 --strict-zero-lut` (`purity=1.0`, `0` violations, `0` bottlenecks).

---

## documentation

- [writer quickstart](docs/WRITER_QUICKSTART.md): plain-language guide for setting up your novel folder, preparing prose samples, and working with your local agent.
- [crystallizing your story bible & style rules](docs/CRYSTALLIZING_YOUR_STORY_BIBLE.md): formatting `characters.md`, `world_rules.md`, and `style_rules.md` alongside the large context window.
- [training your style & specialists](docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md): curating prose contrastives, training both the custom `revact-sp(4)` neural model and orthogonal `qwen4` `n2` cartridges, and running the 100-canto *divine comedy* demo.
- [agent playbook](docs/AGENT_PLAYBOOK.md): technical manual for `antigravity` agents driving the 3-engine 8 gb vram pipeline, `hyperfactor-ipr` collapse loop, and all 11 `mcp` tools.
- [da'at verification receipt](DAAT_STORY_FOUNDRY_RECEIPT.md) · [ipr peer review log](PEER_REVIEW_IPR_LOG_STORY_FOUNDRY.md): complete bare-silicon receipts, cross-architecture parity logs, and audit history.

---

## sources & license

Published by **aquarius lab** and **merlin numa** under the **apache license, version 2.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Upstream model weights downloaded locally remain governed by their respective huggingface licenses.

[aquariuslab.org](https://aquariuslab.org/) · [github.com/aquariuslab](https://github.com/aquariuslab) · [softspace-local-ai](https://github.com/libdense/softspace-local-ai) · [qwen4-35b-a3b-softspace-1t](https://github.com/libdense/qwen4-35b-a3b-softspace-1t) · [hyperfactor-ipr](https://github.com/libdense/hyperfactored-ipr) · [@merlin_numa](https://x.com/merlin_numa) · [@aquariuslab](https://x.com/aquariuslab)
