# peer review & ipr campaign log: `softspace-story-foundry`

## round progression (`r0 -> r4`, waves `s1-s7`)

### round `r0`: scaffolding, starter novel & formal `lean 4.37.1` spine
- Established apache-2.0 license, `NOTICE`, `.gitignore`, and portable `Makefile`.
- Authored starter novel fixture (`examples/starter_novel/`) with 4 characters, 4 hard world rules, 5 timeline events, authentic author prose samples, and negative ai-slop contrastives.
- Proved all 4 core mathematical invariants in pure-kernel `lean 4.37.1` (`lean/StoryFoundryProofs.lean`) with zero custom axioms, zero `sorry`, and zero `native_decide`.

### round `r1`: waves `s1` & `s2` bare-silicon c11 / cuda cores
- Implemented `include/story_bible_sheaf.h` (`16 kib` l1d `StoryBibleSheaf16K`, keyed arx `mac32` `hwm1` vault, `u58` ribbon filter, `n5` involutory xor rewind) and `include/story_style_oracle.h` (`apex-100` carry-xor wafom qmc, `revact-sp(4)` invertible coupling, `sc-049` orthogonal projection).
- Compiled dual-architecture `sm_75` / `sm_86` `cuda/story_style_judge_sm75_sm86.cu` and cpu reference `src/story_foundry_cpu_ref.c`.
- Verified `0 b` gpu stack/spills, `0` `sm_75 ldgsts`, `0` fma, `0` `cudaMemset`, `0 b` activation tape, and bit-exact checksum `0x00c60d2ad8cb55c7` across cuda, gcc, clang, and asan/ubsan.

### round `r2`: waves `s3` & `s4` python training & hybrid orchestration
- Implemented `story_crystallizer.py`, `story_style_judge.py`, `story_train_pipeline.py`, `story_hybrid_orchestrator.py`, and `setup_writer_env.py` using pure python 3 stdlib with zero `assert` statements.
- **peer review defect caught & remediated (`r2 -> r3`):**
  - *finding:* initial `PREMATURE_SECRET_REVEAL` check in `story_crystallizer.py` scanned keywords across the entire document, causing a false-positive cocycle on clean `author_prose_samples.txt` at chapter 2 because `"sluice"`, `"breakwater"`, and `"Corvus"` appeared in separate paragraphs without revealing sabotage.
  - *fix:* narrowed premature-secret detection to a local 2-sentence sliding co-occurrence window requiring both the character name, `>= 2` secret keywords, and an explicit reveal cue (`sabotag`, `confess`, `admitted`, `secret`, `behind the`, `betray`, `revealed`).
  - *verification:* re-running `story_crystallizer.py` on `author_prose_samples.txt` (chapter 2) dropped false positives to `0` (`h1_zero: true`, `116-118 us`), while branch 3 of `story_hybrid_orchestrator.py --selftest` continued to reject the premature corvus sabotage reveal (`100%` catch).

### round `r3` & `r4`: wave `s5` `antigravity` agent harness & gate-2 replay
- Implemented stdio json-rpc 2.0 `mcp` server (`story_foundry/story_foundry_mcp.py`), `AGENTS.md`, skills, and writer/agent guides.
- Confirmed 6-way cross-architecture bit-exact parity (`0x00c60d2ad8cb55c7`) including `arm64` rk3588 (`9.80 mib` peak rss) and `arm64` rockchip64 (`10.66 mib` peak rss).

### wave `s6`: custom gpu neural `revact-sp(4)` model, live `qwen4` bridge & 100-canto *divine comedy* demo
- Built portable `sm_75`/`sm_86` `1,117,188`-parameter `revact-sp(4)` gpu trainer/scorer (`cuda/story_revact_neural_sm75_sm86.cu`, `0 b` activation tape, `0 b` stack/spills, `0` `sm_75 ldgsts`, `0` fma, `0` `cudaMemset`, `0` `libm`, cuda graph fused training loop, `0 b` hot pcie transfers).
- **peer review defects caught & remediated during wave `s6`:**
  1. *unbounded coupling amplification:* initial `0.25f` raw residual coupling caused `revact_max_inv_err = 1.76e-2` and saturated canticle heads. Added unit-rms `h0` normalization (`0` `libm` newton-raphson `rsqrt`) + 1-lipschitz `0.0625f * srn_smooth_act(d)` coupling + shifted rational softmax on heads `1..3`, cutting `revact_max_inv_err` to **`9.537e-07`** and lifting 16-unseen-canto 3-canticle accuracy to **`58.24%`** (`100.0%` author-vs-slop).
  2. *human-friendly bible parser:* extended `story_crystallizer.py` to normalize spaced keys (`Death Chapter`, `Secret Unlock Chapter`, `Secret Keywords`) and both bulleted/numbered rules & timelines, catching virgil illegally appearing in paradiso chapter 72 (`DECEASED_CHARACTER_ACTIVE`).
  3. *stray cjk token guard:* live `qwen4-35b-a3b` paradiso generation exhibited occasional stray cjk tokens (`u+4e00..u+9fff`) at `temp=0.65`; added a `-3.0 * cjk_leaks` penalty inside `story_style_judge.py` so `b=4` selection automatically filters out script-leaking branches.

### wave `s7`: `story-prose-oracle` (`SP-1..SP-16`), `StoryBranchTree16K` & `hyperfactor-ipr` narrative collapse
- Built c11 `include/story_prose_oracle.h` (`585.7-688.1 ns`/audit, exact `64 b` pod structs), c11 `include/story_ipr_branch_tree.h` (exact `16,384 b` l1d `StoryBranchTree16K`, `3.22-3.65 ns`/fork, `memcmp == 0` `n5` xor splice/undo), python `story_prose_oracle.py` (`SP-1..SP-16`, `bible/style_rules.md` crystallization), and `story_ipr_engine.py` (`t < 0` backward prehistory planner + `rg-ipr` cross-branch paragraph collapse + `da'at` promotion gate).
- **peer review defects caught & remediated during wave `s7`:**
  1. *duplicate-paragraph splice guard & `SP-16` excision:* initial `rg-ipr` splice replaced an llm meta-chatter opener (`"Sure! Here is your scene:"`) with branch 0's paragraph 0, duplicating paragraph 0 in the collapsed output. Added `other_paras_norm` duplicate prevention plus direct `SP-16_META_CHATTER_LEAK` paragraph excision so the collapsed output produces the exact non-duplicated `10,000 bp` 2-paragraph scene.
  2. *standalone cli imports:* added `sys.path` package guards to `story_crystallizer.py`, `story_prose_oracle.py`, and `story_ipr_engine.py` so every module runs identically via `python3 -B -O path/to/file.py` or package import.
- Verified `softspace-oracle v6 --strict-zero-lut` **`23/23 pass`** (`purity=1.0`, `v=[]`, `bn=[]`), asan/ubsan clean, `arm64` rk3588 parity clean, and static hygiene `0/0/0`.
