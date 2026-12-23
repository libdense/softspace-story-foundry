---
name: story-crystallize
description: Compile the writer's Markdown story bible (characters, backstories, world rules, timeline) into an authenticated HWM1 binary vault for O(1) recall and Sheaf-IPR continuity verification.
---

# Skill: `story-crystallize`

Use this skill whenever the writer creates or edits character sheets, backstories, world rules, or chapter timelines.

## Procedure

1. Inspect the writer's `bible/` folder (`characters.md`, `world_rules.md`, `style_rules.md`, and any extra `.md` lore files). Confirm structured keys are present for characters (`Status`, `Death Chapter`, `Voice`, `Backstory`, `Secret`, `Secret Unlock Chapter`), world rules (`Hard Rules`, `Timeline`), and typography/style laws (`Forbid Em Dash`, `POV Mode`, `Banned Words`, `Min Purity BP`).
2. Call MCP tool `story_crystallize_bible` with `bible_dir` and `out_dir` (or run `python3 -B -O story_foundry/story_crystallizer.py --bible-dir <dir> --out-dir <vault>`).
3. Verify the returned receipt:
   - `ok == true`
   - `hwm1_tamper_catch == "128/128"`
   - `character_count`, `rule_count`, and `timeline_count` match the writer's notes.
4. Report the sealed `story_bible.hwm1` byte size, entity counts, and compile latency to the writer.
5. **Post-Chapter Proactive Crystallization Habit:** Even though the large context window (`Qwen4` 1T KV / `DeepSeek` 128K) keeps full prior chapters live for prose flow, proactively propose crystallizing every newly confirmed character death, secret reveal, major injury, or style preference into `bible/*.md` and refreshing `story_bible.hwm1` (~2 ms) right after each approved chapter.
