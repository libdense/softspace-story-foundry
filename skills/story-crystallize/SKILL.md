---
name: story-crystallize
description: Compile the writer's Markdown story bible (characters, backstories, world rules, timeline) into an authenticated HWM1 binary vault for O(1) recall and Sheaf-IPR continuity verification.
---

# Skill: `story-crystallize`

Use this skill whenever the writer creates or edits character sheets, backstories, world rules, or chapter timelines.

## Procedure

1. Inspect the writer's `bible/` folder (`characters.md`, `world_rules.md`, and any extra `.md` lore files). Confirm structured keys are present for characters (`Status`, `Death Chapter`, `Voice`, `Backstory`, `Secret`, `Secret Unlock Chapter`) and world rules (`Hard Rules`, `Timeline`).
2. Call MCP tool `story_crystallize_bible` with `bible_dir` and `out_dir` (or run `python3 -B -O story_foundry/story_crystallizer.py --bible-dir <dir> --out-dir <vault>`).
3. Verify the returned receipt:
   - `ok == true`
   - `hwm1_tamper_catch == "128/128"`
   - `character_count`, `rule_count`, and `timeline_count` match the writer's notes.
4. Report the sealed `story_bible.hwm1` byte size, entity counts, and compile latency to the writer.
5. Remind the writer that whenever they edit `bible/*.md` (for example, killing a character in Chapter 6 or unlocking a secret in Chapter 9), re-running `story-crystallize` refreshes the sealed vault in ~2 ms so every future scene audit enforces the new canon automatically.
