# softspace-story-foundry

Turnkey pure-softspace local AI fiction-writing suite, author-voice trainer, story-bible crystallizer, and Antigravity agent harness built for a single consumer workstation (**8 GB GPU, 32 GB RAM, NVMe SSD**).

`softspace-story-foundry` combines three scoped local engines inside an 8 GB VRAM ceiling with zero Ollama, vLLM, or llama.cpp fallbacks:

1. **Plotter & Structural Editor (`deepseek-v4.1-flash` via `jolt`):** `1.66 GB` peak VRAM, `213.8-392.2 tok/s` direct NVMe streaming, `18,374.6 tok/s` batched prefill for outlines, beat sheets, and continuity-aware revision passes.
2. **Primary Novel Drafter (`qwen4-35b-a3b` 1T context via `jolt`):** `6.36 GiB` peak VRAM, `2.08 GiB` `io_uring` low-RAM footprint (`0 B` swap on 32 GB RAM), `70.95 tok/s` batched `B=4` scene generation over a shared `Q4PrefixTree16K` prompt prefix, plus `< 0.5 ms` orthogonal `n2` `mlora` hot-swapping.
3. **Always-Resident Style Judge & Canon Guard (`StoryStyle-Judge-Sp4` + `StoryBibleSheaf16K`):** `<= 160 MiB` coexistence VRAM, `RevAct-Sp(4)` `0 B` activation tape, `16 KiB` L1d `sheaf-ipr` (`H^1 == 0`) continuity checker, and `brfold` surgical single-paragraph rewriting with bit-exact `n5` XOR rollback.

---

## Architecture at a Glance

| Stage | Component | Memory Budget | Role |
| :--- | :--- | :--- | :--- |
| **Wave S1** | `story_crystallizer.py` + `story_bible_sheaf.h` | `16 KiB` L1d + `~4 KB` `.hwm1` vault | Compiles writer Markdown (`characters.md`, `world_rules.md`) into an authenticated `hwm1` vault (`128/128` 1-bit tamper catch) and checks scenes for `H^1 == 0` canon consistency |
| **Wave S2** | `story_style_judge_sm75_sm86.cu` + `story_style_judge.py` | `<= 160 MiB` VRAM (`0 B` GPU stack/spills) | Portable `sm_75` / `sm_86` `RevAct-Sp(4)` style verifier (`76.46 Gevals/s` RTX 3070) + sub-millisecond 8-feature stylometry and AI-slop filter |
| **Wave S3** | `story_train_pipeline.py` | `15 MiB` FP32 `n4` master + `~16 KB-7.5 MiB` `.mlora.hwm1` | Trains `author_voice_master`, `lore_canon_keeper`, and per-character voice cartridges inside mutually orthogonal `SC-049` subspaces (`< 1e-12` crosstalk, `0` forgetting) |
| **Wave S4** | `story_hybrid_orchestrator.py` | `<= 6.8 GiB` peak VRAM (`0 B` swap) | Scoped handoff between DeepSeek plotter and Qwen4 `B=4` drafter; lexicographic ranking (`Canon H^1 == 0 >> Author Style`) + `brfold` paragraph splice with `n5` XOR unwind |
| **Wave S5** | `story_foundry_mcp.py` + `AGENTS.md` + `skills/` | `0 B` GPU overhead (stdio JSON-RPC 2.0) | Plug-and-play Antigravity agent harness with 7 MCP tools, 5 domain skills, hardware profiler, and a complete starter novel |
| **Wave S6** | `story_revact_neural_sm75_sm86.cu` + `story_live_engines.py` + `examples/divine_comedy_demo/` | `18.83 MiB` VRAM (`0 B` activation tape) + `7.50 MiB` `.mlora.hwm1` | Custom from-scratch **1.12M-param GPU `RevAct-Sp(4)` neural author/arc model** (`2.27 s` full 100-canto Dante training) + live `qwen4_swarm_cuda` `--serve` driver (`TRAIN_N2_SEQ_GRPO` / `TRAIN_N2_GRPO_BATCH` + bit-exact `IMP-3 MAC32` sealer) |
| **Wave S7** | `story_prose_oracle.{h,py}` + `story_ipr_branch_tree.h` + `story_ipr_engine.py` | `64 B` oracle POD + `16 KiB` L1d `StoryBranchTree16K` (`256` branches) | Literary counterpart to `SoftspaceOracle`: **16-class `StoryProseOracle` (`SP-1..SP-16`, `0..10000 bp`)** enforcing writer-defined `bible/style_rules.md` typography/POV/anti-slop/CJK rules (`586 ns`/audit), plus **Hyperfactor-IPR `t<0` goal-prehistory, `3.22 ns` zero-copy narrative branching, `RG-IPR` cross-branch paragraph collapse, and Da'at promotion gates** (`11` MCP tools, `6` skills) |
| **Proofs** | `lean/StoryFoundryProofs.lean` | Pure-kernel Lean `4.37.1` | 4 formal theorems (`0 sorry`, `0` custom axioms, `0 native_decide`, `0 Mathlib`) covering canon contradiction soundness, Hutter `2x` MDL gating, `SC-049` orthogonality, and exact `n5` draft rewind |

---

## Verified Bare-Silicon & Formal Metrics

- **GPU Style Verification Kernel (`sm_75` / `sm_86`):** `76.46 Gevals/s` (`102,881,136` real anti-DCE evaluations in `1.346 ms` hot GPU / `1.456 ms` wall on RTX 3070), `0.223 ms` 1,000-layer reversible `RevAct-Sp(4)` forward+inverse (`0 B` activation tape), `0` `cudaMemset`, `0 B` GPU stack/spills, `0` Ampere-only `LDGSTS`, `0` FMA.
- **Cross-Architecture Bit-Exact Parity:** Exact checksum match (`0x00c60d2ad8cb55c7`) across RTX 3070 CUDA (`sm_86`), x86_64 GCC, x86_64 Clang, ASan/UBSan, and ARM64 NEON (`orangepi5plus`, `renegade1`).
- **Story Bible Crystallization & Canon Guard:** Compiles the starter novel bible into a `4,023 B` authenticated `hwm1` vault in `~2 ms` with `128/128` 1-bit tamper rejection, `0` false positives on clean author prose, and `100%` catch on deceased-character resurrections, premature secret reveals, and forbidden world-rule violations.
- **Orthogonal Specialist Training (`SC-049`):** Trains 5 independent specialists (`author_voice_master`, `lore_canon_keeper`, and 3 character voices) with `100%` author-vs-slop separation, `1.75e-17` max pairwise subspace crosstalk (`< 1e-12` bound), `128/128` tamper authentication per cartridge, and `100%` exact `n5` rollback.
- **Custom From-Scratch GPU Neural Model (`RevAct-Sp(4)`, 1,117,188 params, `18.83 MiB` VRAM, `0 B` activation tape):** Trained live on 84 cantos of Dante's *Divine Comedy* (Cary translation, `100` cantos / `111,673` words) in **`2.27 s`** on RTX 3070 (`revact_max_inv_err = 9.54e-7`, `128/128` 1-bit tamper catch), achieving **`100.0%`** author-vs-slop accuracy on 16 strictly held-out unseen cantos (`340` passages), **`58.24%`** 3-way unseen canticle classification (*Inferno* vs. *Purgatorio* vs. *Paradiso*, `82.6%` Inferno / `75.1%` Paradiso probe confidence), and `0.0385 -> 0.9615` `brfold` paragraph lift (`n5_rewind_exact == true`).
- **Live `Qwen4-35B-A3B` Adapter Bridge (`story_live_engines.py`):** Self-contained pure-stdlib BPE tokenizer, bit-exact `IMP-3 MAC32` `7.50 MiB` `.mlora.hwm1` cartridge initializer, and live `--serve` client verified end-to-end on Dante's *Divine Comedy* (`0.46 ms` hot-swap, `12/12` live `TRAIN_N2_SEQ_GRPO` steps, `128/128` live tamper catch, `n5_unmount_exact == true`, plus stray CJK-token filtering in `story_style_judge.py`).
- **Formal Verification:** `4/4` theorems checked by `lean -DwarningAsError=true lean/StoryFoundryProofs.lean`.

---

## Quick Start

### 1. Check Your Machine & Build Native Kernels

```bash
python3 -B -O story_foundry/setup_writer_env.py
make cpu
make cuda      # optional: requires NVIDIA CUDA toolkit (sm_75 / sm_86)
make test      # builds and runs C11, CUDA, starter novel E2E, and MCP self-test
make lean      # optional: verifies all 4 Lean 4.37.1 theorems
```

### 2. Inspect the Starter Novel Workflow

`examples/starter_novel/` is a complete working project containing character sheets (`bible/characters.md`), world rules and timeline (`bible/world_rules.md`), authentic author prose (`samples/author_prose_samples.txt`), and negative AI-slop contrastives (`samples/ai_slop_contrastives.txt`).

```bash
# Crystallize the Story Bible into a sealed HWM1 vault
python3 -B -O story_foundry/story_crystallizer.py \
  --bible-dir examples/starter_novel/bible \
  --out-dir examples/starter_novel/vault \
  --test-scene examples/starter_novel/samples/author_prose_samples.txt --chapter 2

# Train the Style Judge and orthogonal SC-049 character/lore specialists
python3 -B -O story_foundry/story_train_pipeline.py \
  --bible-vault examples/starter_novel/vault/story_bible.hwm1 \
  --author-samples examples/starter_novel/samples/author_prose_samples.txt \
  --slop-samples examples/starter_novel/samples/ai_slop_contrastives.txt \
  --out-dir examples/starter_novel/vault

# Run B=4 candidate ranking + BrFold surgical paragraph splice self-test
python3 -B -O story_foundry/story_hybrid_orchestrator.py \
  --vault-dir examples/starter_novel/vault --selftest
```

### 3. Connect Your Antigravity Agent

Register the included stdio MCP server (`story_foundry/story_foundry_mcp.py`) in your Antigravity MCP configuration:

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

Open this repository in Antigravity. `AGENTS.md` and the 5 skills under `skills/` automatically teach your agent how to crystallize your bible, train your style and character specialists, orchestrate scoped 8 GB GPU handoffs, and audit every scene.

---

## Documentation

- [Writer Quickstart](docs/WRITER_QUICKSTART.md): Plain-language guide for setting up your novel folder, preparing writing samples, and collaborating with your local agent.
- [Crystallizing Your Story Bible](docs/CRYSTALLIZING_YOUR_STORY_BIBLE.md): How to structure `characters.md` and `world_rules.md` so `sheaf-ipr` blocks plot holes automatically.
- [Training Your Style & Specialists](docs/TRAINING_YOUR_STYLE_AND_SPECIALISTS.md): Curating voice samples, training orthogonal per-character cartridges, and wiring live `TRAIN_N2_GRPO_BATCH` updates on `qwen4-35b-a3b`.
- [Agent Playbook](docs/AGENT_PLAYBOOK.md): Operating manual for Antigravity agents driving the 3-engine 8 GB VRAM pipeline and the 7 MCP tools.
- [Da'at Verification Receipt](DAAT_STORY_FOUNDRY_RECEIPT.md) & [IPR Peer Review Log](PEER_REVIEW_IPR_LOG_STORY_FOUNDRY.md): Complete bare-silicon verification logs, parity checksums, and audit receipts.

---

## Companion Repositories & Links

- **Local 8 GB GPU Inference Stack (`jolt` + `qwen4` + `deepseek`):** https://github.com/libdense/softspace-local-ai
- **1-Trillion-Token Qwen4 Engine:** https://github.com/libdense/qwen4-35b-a3b-softspace-1t
- **Hyperfactor-IPR Research Monograph:** https://github.com/libdense/hyperfactored-ipr
- **Aquarius Lab:** https://aquariuslab.org/ | https://github.com/aquariuslab | https://x.com/aquariuslab | https://x.com/merlin_numa

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
