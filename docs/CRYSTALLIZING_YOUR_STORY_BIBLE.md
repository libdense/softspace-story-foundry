# Crystallizing Your Story Bible

Long novels fail in local AI workflows when models forget who died three chapters ago, reveal a twist too early, or invent magic the setting forbids. `softspace-story-foundry` solves this by compiling your Markdown planning notes into an authenticated binary **Story Bible vault (`story_bible.hwm1`)** checked deterministically by **`sheaf-ipr` (`H^1 == 0`)**.

---

## 1. Formatting `bible/characters.md`

Use one `## Character Name` heading per character, followed by bullet fields:

```markdown
## Mira Vance
- Status: alive
- Voice: clipped maritime phrasing, concrete physical metaphors, skeptical under pressure
- Backstory: Former harbor cartographer whose father died during the seawall collapse in Chapter 1.
- Secret: Keeps the brass depth-gauge recovered from the collapsed outer sluice.
- Secret Unlock Chapter: 5
- Secret Keywords: brass, depth-gauge, sluice

## Lord Caelen
- Status: deceased
- Death Chapter: 1
- Voice: formal court cadence
- Backstory: Harbor magistrate killed when the outer breakwater gave way in Chapter 1.
```

### Supported Character Fields

| Field | Effect in `Sheaf-IPR` Continuity Auditor |
| :--- | :--- |
| `Status` | `alive` or `deceased`. Deceased characters are monitored after `Death Chapter` |
| `Death Chapter` | Integer chapter number. Active dialogue or physical actions after this chapter trigger `DECEASED_CHARACTER_ACTIVE` unless `is_flashback=true` |
| `Voice` | Fed into `story_train_pipeline.py` to seed the character's orthogonal `char_<slug>.mlora.hwm1` specialist |
| `Backstory` | Crystallized into `story_bible.hwm1` for `ContextVaultO1` recall and lore specialist seeding |
| `Secret` | Summarized secret stored in canon |
| `Secret Unlock Chapter` | Integer chapter before which the secret cannot be revealed |
| `Secret Keywords` | Comma-separated keywords checked within a local 2-sentence co-occurrence window alongside reveal verbs (`sabotag`, `confess`, `admitted`, `secret`, `behind the`, `betray`, `revealed`) to prevent premature spoilers without flagging normal setting mentions |

---

## 2. Formatting `bible/world_rules.md`

Organize your setting invariants and chapter chronology under `## Hard Rules` and `## Timeline`:

```markdown
## Hard Rules
- Magic requires physical iron contact; no character can conjure fire from thin air or teleport.
- Crossing the collapsed outer breakwater by foot is impossible after Chapter 1.
- Harbor lanterns burn whale-oil, never electricity.

## Timeline
- Chapter 1: Outer breakwater collapses during the equinox squall; Lord Caelen dies.
- Chapter 2: Mira inspects the inner harbor ledger with Torin Hale.
- Chapter 4: Warden Corvus's sabotage of the outer breakwater sluice gate is uncovered.
```

---

## 3. Formatting `bible/style_rules.md` (`StoryProseOracle` Contract)

Add `bible/style_rules.md` inside your `bible/` folder so `story_crystallizer.py` seals your exact writing-style, typography, and POV laws directly inside `story_bible.hwm1`:

```markdown
# StoryProseOracle Contract

- Min Purity BP: 9400
- Min Style Prob: 0.70
- Forbid Em Dash: true
- Max Em Dashes Per 100w: 0.0
- Forbid Smart Quote Mix: true
- Forbid Double Spaces: true
- Max Ellipses Per 100w: 0.5
- Max Excl Per 100w: 1.0
- Max Ly Adverb Pct: 3.0
- Max Filter Words Per 100w: 4.0
- Max Passive Per 100w: 4.5
- Min Burstiness Std: 2.2
- Forbid CJK Leak: true
- POV Mode: third_limited
- Banned Words: okay, literally, vibe, awesome, basically
- Target Voice: spare maritime noir with crisp dialogue and concrete sensory detail
```

### Large Context Window vs. Crystallized Vault

Use **both** together for long novels and multi-book series:
- **Large Context Window (`Qwen4` 1T 3-tier `O(1)` KV / `DeepSeek` 128K):** Holds full prior chapters so the model feels your living narrative momentum, emotional callbacks, and pacing rhythm organically.
- **Crystallized Vault (`story_bible.hwm1`):** Enforces non-negotiable invariants deterministically (`0` drift across 100+ chapters): character fates, secret locks, world rules, and your 16-class `StoryProseOracle` typography/style contract. Your Antigravity agent is instructed to proactively propose crystallizing new facts right after every approved chapter.

---

## 4. Compiling & Verifying Your Vault

Run the crystallizer whenever you edit any file in `bible/`:

```bash
python3 -B -O story_foundry/story_crystallizer.py \
  --bible-dir my_novel/bible \
  --out-dir my_novel/vault \
  --test-scene my_novel/drafts/chapter_02.txt --chapter 2
```

What happens under the hood:
1. All `.md` files in `bible/` are parsed into a deterministic canonical graph.
2. The payload is packed into `story_bible.hwm1` with an authenticated `HWM1` header and keyed ARX `MAC32` integrity seal (`128/128` 1-bit tamper catch verified automatically on every build).
3. A human-readable mirror `story_bible.json` is written alongside the binary vault so your Antigravity agent can inspect character cards cleanly while all automated audits verify `story_bible.hwm1` before reading.
4. When `--test-scene` is provided, `check_scene_continuity_sheaf()` verifies `H^1 == 0` in under 0.5 ms and reports any detected continuity cocycle with the exact offending sentence.
