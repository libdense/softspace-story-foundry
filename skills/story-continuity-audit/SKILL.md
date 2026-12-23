---
name: story-continuity-audit
description: Run a deterministic sheaf-ipr (h^1 == 0) continuity, 16-class story-prose-oracle typography/pov, and author-voice stylometry audit on any existing chapter or scene.
---

# skill: `story-continuity-audit`

Use this skill to audit an existing chapter, revised draft, or full manuscript against the crystallized story bible, `style_rules.md`, and trained author voice.

## procedure

1. Call `mcp` tool `story_prose_oracle_audit` with `bible_vault`, `scene_text`, `chapter_num`, `pov_character`, `judge_path`, and `is_flashback` (set `true` only when the scene is explicitly framed as a flashback).
2. Optionally call `story_score_neural_judge` when a trained `revact-sp(4)` `.hwm1` vault is present.
3. Present a clear report to the writer:
   - **canon status (`h^1 == 0`):** list every detected cocycle (`DECEASED_CHARACTER_ACTIVE`, `PREMATURE_SECRET_REVEAL`, `WORLD_RULE_VIOLATION`) with exact evidence sentences and chapter references.
   - **typography & style gate (`0..10000 bp`):** report `purity_bp`, `hard_vetoes`, `soft_warnings`, and `brfold_fix_directives` (identifying exact weak paragraphs and `SP-1..SP-16` codes).
4. If contradictions or failing paragraphs exist, offer targeted `story_brfold_rewrite` patches rather than regenerating the entire chapter from scratch, preserving the writer's approved paragraphs bit-for-bit.
