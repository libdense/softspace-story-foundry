---
name: story-continuity-audit
description: Run a deterministic Sheaf-IPR (H^1 == 0) continuity and author-voice stylometry audit on any existing chapter or scene, flagging canon contradictions and AI-slop drift.
---

# Skill: `story-continuity-audit`

Use this skill to audit an existing chapter, revised draft, or full manuscript against the crystallized Story Bible and trained author voice.

## Procedure

1. Call MCP tool `story_check_continuity` with `bible_vault`, `scene_text`, `chapter_num`, and `is_flashback` (set `true` only when the scene is explicitly framed as a flashback).
2. Call MCP tool `story_score_style` with `judge_path` and `text`.
3. Present a clear report to the writer:
   - **Canon Status (`H^1 == 0`):** List every detected cocycle (`DECEASED_CHARACTER_ACTIVE`, `PREMATURE_SECRET_REVEAL`, `WORLD_RULE_VIOLATION`) with exact evidence sentences and chapter references.
   - **Voice Match:** Report overall `style_prob`, `slop_hits`, and the `weakest_paragraph_idx` with its per-paragraph score.
4. If contradictions or weak paragraphs exist, offer targeted `story_brfold_rewrite` patches rather than regenerating the entire chapter from scratch, preserving the writer's approved paragraphs bit-for-bit.
