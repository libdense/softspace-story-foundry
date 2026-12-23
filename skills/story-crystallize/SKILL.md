---
name: story-crystallize
description: Compile the writer's markdown story bible and style_rules.md (characters, backstories, world rules, timeline, typography laws) into an authenticated hwm1 binary vault for o(1) recall, sheaf-ipr continuity, and story-prose-oracle enforcement.
---

# skill: `story-crystallize`

Use this skill whenever the writer creates or edits character sheets, backstories, world rules, timelines, or style/typography rules.

## procedure

1. Inspect the writer's `bible/` folder (`characters.md`, `world_rules.md`, `style_rules.md`, and any extra `.md` lore files). Confirm structured keys are present for characters (`Status`, `Death Chapter`, `Voice`, `Backstory`, `Secret`, `Secret Unlock Chapter`), world rules (`Hard Rules`, `Timeline`), and typography/style laws (`Forbid Em Dash`, `POV Mode`, `Banned Words`, `Min Purity BP`).
2. Call `mcp` tool `story_crystallize_bible` with `bible_dir` and `out_dir` (or run `python3 -B -O story_foundry/story_crystallizer.py --bible-dir <dir> --out-dir <vault>`).
3. Verify the returned receipt:
   - `ok == true`
   - `hwm1_tamper_catch == "128/128"`
   - `character_count`, `rule_count`, and `timeline_count` match the writer's notes.
4. Report the sealed `story_bible.hwm1` byte size, entity counts, and compile latency to the writer.
5. **post-chapter proactive crystallization habit:** Even though the large context window (`qwen4` 1t kv / `deepseek` 128k) keeps full prior chapters live for prose flow, proactively propose crystallizing every newly confirmed character death, secret reveal, major injury, or style preference into `bible/*.md` and refreshing `story_bible.hwm1` (~2 ms) right after each approved chapter.
