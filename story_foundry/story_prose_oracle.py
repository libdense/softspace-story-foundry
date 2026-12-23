#!/usr/bin/env python3
"""Wave S7 - `StoryProseOracle v1`: Literary Style, Typography, POV & Canon Promotion Oracle.

The fiction-writing counterpart to `SoftspaceOracle v6`:
  - Evaluates 16 deterministic violation classes (`SP-1..SP-16`) against a writer-defined
    style contract (`bible/style_rules.md`, crystallized directly inside `story_bible.hwm1`).
  - Scores every scene and every individual paragraph on an exact `0..10000 bp` scale.
  - Emits exact per-paragraph defect diagnostics & targeted `BrFold` repair directives.
  - Zero external dependencies. Zero `assert` statements (safe under `python3 -B -O`).
"""

from __future__ import annotations

import hashlib
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _parent = str(Path(__file__).resolve().parent.parent)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)

from story_foundry.story_crystallizer import check_scene_continuity_sheaf
from story_foundry.story_style_judge import AI_SLOP_PHRASES, extract_style_features, score_passage_style

FILTER_WORDS = (
    "felt",
    "saw",
    "heard",
    "noticed",
    "realized",
    "seemed",
    "appeared",
    "wondered",
    "watched",
)

META_CHATTER_PATTERNS = (
    r"(?i)^\s*(?:here is|sure[,!]|certainly[,!]|below is|chapter summary:|beat \d+:)",
    r"(?i)\*\*(?:beat|scene|note|revision)\b",
    r"(?i)\[(?:insert|todo|placeholder)\b",
)

PASSIVE_RE = re.compile(r"\b(?:was|were|is|are|been|be)\s+[a-z]+(?:ed|en|wn|lt|pt)\b", re.IGNORECASE)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
WORD_RE = re.compile(r"[A-Za-z']+")
ECHO_STOPWORDS = frozenset({
    "about", "after", "again", "against", "before", "being", "below", "between", "could",
    "every", "first", "found", "great", "their", "there", "these", "thing", "think",
    "those", "through", "under", "until", "where", "which", "while", "without", "would",
    "should", "still", "never", "other", "right", "asked", "replied", "looked", "turned",
})

DEFAULT_STYLE_RULES: dict[str, Any] = {
    "min_purity_bp": 9200,
    "min_style_prob": 0.65,
    "forbid_em_dash": True,
    "max_em_dashes_per_100w": 0.0,
    "forbid_smart_quote_mix": True,
    "forbid_double_spaces": True,
    "max_ellipses_per_100w": 1.0,
    "max_excl_per_100w": 1.5,
    "max_ly_adverb_pct": 3.5,
    "max_filter_words_per_100w": 4.0,
    "max_passive_per_100w": 4.5,
    "min_burstiness_std": 2.2,
    "max_para_words": 260,
    "forbid_cjk_leak": True,
    "pov_mode": "third_limited",
    "banned_words": [],
    "target_voice_notes": "",
}


def parse_style_rules_md(text: str) -> dict[str, Any]:
    """Parse writer-defined `bible/style_rules.md` into a deterministic StoryProseOracle profile."""
    cfg = dict(DEFAULT_STYLE_RULES)
    cfg["banned_words"] = list(DEFAULT_STYLE_RULES["banned_words"])

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln.startswith("- ") or ":" not in ln:
            continue
        k, v = ln[2:].split(":", 1)
        k = k.strip().lower().replace(" ", "_").replace("-", "_")
        v = v.strip()
        lv = v.lower()
        if k in ("forbid_em_dash", "forbid_smart_quote_mix", "forbid_double_spaces", "forbid_cjk_leak"):
            cfg[k] = lv in ("true", "yes", "1", "strict", "on")
        elif k in ("min_purity_bp", "max_para_words"):
            try:
                cfg[k] = int(v)
            except ValueError:
                pass
        elif k in (
            "min_style_prob",
            "max_em_dashes_per_100w",
            "max_ellipses_per_100w",
            "max_excl_per_100w",
            "max_ly_adverb_pct",
            "max_filter_words_per_100w",
            "max_passive_per_100w",
            "min_burstiness_std",
        ):
            try:
                cfg[k] = float(v)
            except ValueError:
                pass
        elif k == "pov_mode":
            cfg["pov_mode"] = lv
        elif k in ("banned_words", "forbidden_words", "banned_lexicon"):
            cfg["banned_words"] = [w.strip().lower() for w in v.split(",") if w.strip()]
        elif k in ("target_voice", "target_voice_notes", "voice_notes"):
            cfg["target_voice_notes"] = v
    return cfg


def _detect_pov_head_hop(
    text: str,
    pov_character: str,
    canon: dict[str, Any] | None,
) -> list[str]:
    if not pov_character or not canon:
        return []
    pov_low = pov_character.strip().lower()
    interior_verbs = ("thought", "wondered", "silently wished", "felt a surge", "knew secretly", "hoped silently")
    hits: list[str] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    other_names: list[str] = []
    for ch in canon.get("characters", []):
        nm = str(ch.get("name", "")).strip()
        if not nm or nm.lower() == pov_low or pov_low in nm.lower():
            continue
        for tok in nm.split():
            if len(tok) >= 4 and tok.lower() not in ("lord", "lady", "count", "saint", "warden", "captain"):
                other_names.append(tok.lower())
    for sent in sentences:
        sl = sent.lower()
        for nm in other_names:
            for iv in interior_verbs:
                if f"{nm} {iv}" in sl:
                    hits.append(f"{nm} {iv}")
    return hits


def _detect_lexical_echo(words: list[str]) -> list[str]:
    echoes: list[str] = []
    seen_pos: dict[str, list[int]] = {}
    for idx, w in enumerate(words):
        wl = w.lower()
        if len(wl) < 5 or wl in ECHO_STOPWORDS:
            continue
        lst = seen_pos.setdefault(wl, [])
        lst.append(idx)
        if len(lst) >= 3 and (lst[-1] - lst[-3]) <= 40 and wl not in echoes:
            echoes.append(wl)
    return echoes


def _audit_block(
    text: str,
    rules: dict[str, Any],
    *,
    canon: dict[str, Any] | None = None,
    chapter_num: int = 1,
    pov_character: str = "",
    goal_anchors: list[str] | None = None,
    judge: dict[str, Any] | None = None,
    is_flashback: bool = False,
    check_canon_and_goals: bool = True,
) -> dict[str, Any]:
    low = text.lower()
    words = WORD_RE.findall(text)
    wc = max(1, len(words))
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    feat = extract_style_features(text)

    hard_vetoes: list[dict[str, Any]] = []
    soft_warnings: list[dict[str, Any]] = []
    penalty_bp = 0

    # SP-1: AI-slop clichés
    slop_hits = list(feat["slop_hits"])
    if slop_hits:
        soft_warnings.append({"code": "SP-1_AI_SLOP_CLICHE", "hits": slop_hits})
        penalty_bp += min(3200, 900 * len(slop_hits))

    # SP-2: Em-dash typography rule
    em_cnt = int(feat["em_dash_count"])
    em_per_100 = (em_cnt * 100.0) / wc
    forbid_em = bool(rules.get("forbid_em_dash", True))
    max_em = float(rules.get("max_em_dashes_per_100w", 0.0))
    if (forbid_em and em_cnt > 0) or (not forbid_em and em_per_100 > max_em):
        entry = {"code": "SP-2_EM_DASH_SPAM", "count": em_cnt, "per_100w": round(em_per_100, 2)}
        if forbid_em:
            hard_vetoes.append(entry)
        else:
            soft_warnings.append(entry)
        penalty_bp += min(2400, 700 * em_cnt)

    # SP-3: Filter-word overuse
    filter_cnt = sum(1 for w in words if w.lower() in FILTER_WORDS)
    filter_per_100 = (filter_cnt * 100.0) / wc
    if wc >= 25 and filter_per_100 > float(rules.get("max_filter_words_per_100w", 4.0)):
        soft_warnings.append({"code": "SP-3_FILTER_WORD_OVERUSE", "per_100w": round(filter_per_100, 2)})
        penalty_bp += 350

    # SP-4: -ly adverb bloating
    ly_pct = float(feat["adverb_ly_pct"])
    if wc >= 25 and ly_pct > float(rules.get("max_ly_adverb_pct", 3.5)):
        soft_warnings.append({"code": "SP-4_ADVERB_LY_BLOATING", "ly_pct": ly_pct})
        penalty_bp += 400

    # SP-5: Sentence monotony (low burstiness)
    burst = float(feat["burstiness_std"])
    if len(sentences) >= 4 and burst < float(rules.get("min_burstiness_std", 2.2)):
        soft_warnings.append({"code": "SP-5_SENTENCE_MONOTONY", "burstiness_std": burst})
        penalty_bp += 450

    # SP-6: Repetitive sentence starters (3 consecutive identical openers)
    starters = [WORD_RE.findall(s)[0].lower() for s in sentences if WORD_RE.findall(s)]
    rep_starter = ""
    for i in range(len(starters) - 2):
        if starters[i] == starters[i + 1] == starters[i + 2]:
            rep_starter = starters[i]
            break
    if rep_starter:
        soft_warnings.append({"code": "SP-6_REPETITIVE_STARTERS", "word": rep_starter})
        penalty_bp += 350

    # SP-7: Stray CJK / unexpected script leak (HARD VETO)
    cjk_hits = CJK_RE.findall(text)
    if bool(rules.get("forbid_cjk_leak", True)) and cjk_hits:
        hard_vetoes.append({"code": "SP-7_CJK_OR_SCRIPT_LEAK", "count": len(cjk_hits), "samples": cjk_hits[:6]})
        penalty_bp += 4500

    # SP-8: Author-defined banned words / modernisms (HARD VETO)
    banned = list(rules.get("banned_words", []))
    banned_hits = [bw for bw in banned if re.search(rf"\b{re.escape(bw)}\b", low)]
    if banned_hits:
        hard_vetoes.append({"code": "SP-8_BANNED_LEXICON", "hits": banned_hits})
        penalty_bp += 2500

    # SP-10: Unauthorized POV head-hop (HARD VETO in limited POV)
    if pov_character and str(rules.get("pov_mode", "third_limited")) in ("third_limited", "first_person"):
        hop_hits = _detect_pov_head_hop(text, pov_character, canon)
        if hop_hits:
            hard_vetoes.append({"code": "SP-10_POV_HEAD_HOP", "pov": pov_character, "hits": hop_hits})
            penalty_bp += 3000

    # SP-11: Passive voice density
    passive_cnt = len(PASSIVE_RE.findall(text))
    passive_per_100 = (passive_cnt * 100.0) / wc
    if wc >= 30 and passive_per_100 > float(rules.get("max_passive_per_100w", 4.5)):
        soft_warnings.append({"code": "SP-11_PASSIVE_VOICE_BLOATING", "per_100w": round(passive_per_100, 2)})
        penalty_bp += 300

    # SP-14: Typography spacing / smart-quote mix / ellipses / exclamation spam
    has_straight = '"' in text
    has_curly = ("\u201c" in text) or ("\u201d" in text)
    double_spaces = text.count("  ")
    ellipses = text.count("...") + text.count("\u2026")
    excls = text.count("!")
    typo_issues: list[str] = []
    if bool(rules.get("forbid_smart_quote_mix", True)) and has_straight and has_curly:
        typo_issues.append("mixed_straight_and_curly_quotes")
    if bool(rules.get("forbid_double_spaces", True)) and double_spaces > 0:
        typo_issues.append(f"double_spaces:{double_spaces}")
    if (ellipses * 100.0) / wc > float(rules.get("max_ellipses_per_100w", 1.0)):
        typo_issues.append(f"ellipses:{ellipses}")
    if (excls * 100.0) / wc > float(rules.get("max_excl_per_100w", 1.5)):
        typo_issues.append(f"exclamations:{excls}")
    if typo_issues:
        soft_warnings.append({"code": "SP-14_TYPOGRAPHY_SPACING", "issues": typo_issues})
        penalty_bp += 400

    # SP-15: Lexical echo repetition within 40-word sliding window
    echoes = _detect_lexical_echo(words)
    if echoes:
        soft_warnings.append({"code": "SP-15_LEXICAL_ECHO", "words": echoes[:6]})
        penalty_bp += min(700, 250 * len(echoes))

    # SP-16: LLM meta-chatter / markdown leakage (HARD VETO)
    meta_hits = [pat for pat in META_CHATTER_PATTERNS if re.search(pat, text, re.MULTILINE)]
    if meta_hits:
        hard_vetoes.append({"code": "SP-16_META_CHATTER_LEAK", "count": len(meta_hits)})
        penalty_bp += 4500

    # Scene-level checks: Canon Sheaf-IPR (SP-12), t<0 Goal Anchors (SP-9), Style Judge Floor (SP-13)
    sheaf_res: dict[str, Any] | None = None
    style_prob: float | None = None
    goal_hits: list[str] = []
    goal_missing: list[str] = []

    if check_canon_and_goals:
        if canon is not None:
            sheaf_res = check_scene_continuity_sheaf(canon, text, chapter_num, is_flashback=is_flashback)
            if not sheaf_res["h1_zero"]:
                hard_vetoes.append({"code": "SP-12_CANON_SHEAF_H1", "cocycles": sheaf_res["cocycles"]})
                penalty_bp += 5000

        if goal_anchors:
            for anc in goal_anchors:
                al = anc.strip().lower()
                if not al:
                    continue
                if al in low:
                    goal_hits.append(anc)
                else:
                    goal_missing.append(anc)
            if goal_missing:
                soft_warnings.append({"code": "SP-9_MISSING_GOAL_ANCHOR", "missing": goal_missing})
                penalty_bp += min(1800, 600 * len(goal_missing))

        if judge is not None:
            sc = score_passage_style(judge, text)
            style_prob = float(sc.get("style_prob", sc.get("overall_style_prob", 0.5)))
            min_sp = float(rules.get("min_style_prob", 0.65))
            if style_prob < min_sp:
                soft_warnings.append({
                    "code": "SP-13_STYLE_DRIFT_FLOOR",
                    "style_prob": style_prob,
                    "min_style_prob": min_sp,
                })
                penalty_bp += int(round((min_sp - style_prob) * 2500.0))

    purity_bp = max(0, 10000 - penalty_bp)
    min_bp = int(rules.get("min_purity_bp", 9200))
    passed = (len(hard_vetoes) == 0) and (purity_bp >= min_bp)
    return {
        "passed": passed,
        "purity_bp": purity_bp,
        "min_purity_bp": min_bp,
        "hard_vetoes": hard_vetoes,
        "soft_warnings": soft_warnings,
        "word_count": len(words),
        "sentence_count": len(sentences),
        "style_prob": style_prob,
        "h1_zero": True if sheaf_res is None else bool(sheaf_res["h1_zero"]),
        "goal_anchors_hit": goal_hits,
        "goal_anchors_missing": goal_missing,
    }


def audit_scene_prose_oracle(
    scene_text: str,
    *,
    canon: dict[str, Any] | None = None,
    style_rules: dict[str, Any] | None = None,
    judge: dict[str, Any] | None = None,
    chapter_num: int = 1,
    pov_character: str = "",
    goal_anchors: list[str] | None = None,
    is_flashback: bool = False,
) -> dict[str, Any]:
    """Run full 16-class StoryProseOracle audit over a scene and every paragraph."""
    t0 = time.perf_counter()
    rules = dict(DEFAULT_STYLE_RULES)
    if canon and isinstance(canon.get("style_rules"), dict):
        rules.update(canon["style_rules"])
    if style_rules:
        rules.update(style_rules)

    scene_rep = _audit_block(
        scene_text,
        rules,
        canon=canon,
        chapter_num=chapter_num,
        pov_character=pov_character,
        goal_anchors=goal_anchors,
        judge=judge,
        is_flashback=is_flashback,
        check_canon_and_goals=True,
    )

    paras = [p.strip() for p in re.split(r"\n\s*\n+", scene_text.strip()) if p.strip()]
    para_reports: list[dict[str, Any]] = []
    worst_idx = 0
    worst_bp = 10001
    for idx, para in enumerate(paras):
        pr = _audit_block(
            para,
            rules,
            canon=canon,
            chapter_num=chapter_num,
            pov_character=pov_character,
            judge=judge,
            is_flashback=is_flashback,
            check_canon_and_goals=False,
        )
        # Also run canon check per paragraph so BrFold knows which exact paragraph broke canon!
        if canon is not None:
            psheaf = check_scene_continuity_sheaf(canon, para, chapter_num, is_flashback=is_flashback)
            if not psheaf["h1_zero"]:
                pr["hard_vetoes"].append({"code": "SP-12_CANON_SHEAF_H1", "cocycles": psheaf["cocycles"]})
                pr["purity_bp"] = max(0, pr["purity_bp"] - 5000)
                pr["passed"] = False
                pr["h1_zero"] = False
        pr["paragraph_idx"] = idx
        para_reports.append(pr)
        if pr["purity_bp"] < worst_bp:
            worst_bp = pr["purity_bp"]
            worst_idx = idx

    # Build concrete BrFold fix directives for any failing paragraph
    fix_directives: list[dict[str, Any]] = []
    for pr in para_reports:
        if not pr["passed"]:
            codes = [x["code"] for x in pr["hard_vetoes"]] + [x["code"] for x in pr["soft_warnings"]]
            fix_directives.append({
                "paragraph_idx": pr["paragraph_idx"],
                "purity_bp": pr["purity_bp"],
                "codes": codes,
            })

    digest64 = hashlib.blake2b(scene_text.encode("utf-8"), digest_size=8).hexdigest()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema": "story_prose_oracle_v1",
        "passed": scene_rep["passed"],
        "purity_bp": scene_rep["purity_bp"],
        "min_purity_bp": scene_rep["min_purity_bp"],
        "h1_zero": scene_rep["h1_zero"],
        "style_prob": scene_rep["style_prob"],
        "hard_vetoes": scene_rep["hard_vetoes"],
        "soft_warnings": scene_rep["soft_warnings"],
        "goal_anchors_hit": scene_rep["goal_anchors_hit"],
        "goal_anchors_missing": scene_rep["goal_anchors_missing"],
        "paragraph_count": len(paras),
        "worst_paragraph_idx": worst_idx if paras else -1,
        "worst_paragraph_bp": worst_bp if paras else 10000,
        "brfold_fix_directives": fix_directives,
        "paragraphs": para_reports,
        "digest64": digest64,
        "audit_ms": round(dt_ms, 3),
    }
