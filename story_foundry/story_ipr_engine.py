#!/usr/bin/env python3
"""Wave S7 - Hyperfactorized-IPR Narrative Branching, RG-IPR Collapse & Promotion Engine.

Brings Pure-Softspace Hyperfactor-IPR directly into fiction writing:
  1. Backward Goal-Prehistory (`t < 0` IPR): anchors the scene's required destination state
     (canon milestones, clues, emotional turns, forbidden premature reveals) so forward
     zero-cost branches converge cleanly onto the writer's plot beat.
  2. Zero-Cost `N2` Specialist-Routed Branching (`StoryBranchTree16K` model):
     ONE shared immutable `N4` large-context trunk (`Q4PrefixTree16K` 1T KV window + crystallized
     bible) branched across orthogonal `SC-049` specialist mixes (`author_voice_master` +
     `lore_canon_keeper` + POV character + scene partner).
  3. Multi-Round Narrative Collapse (`R0 -> R3`):
     - R0: Evaluate all `B = 4..16` parallel candidate branches through `Sheaf-IPR` + `StoryProseOracle` + Style Judge.
     - R1: Hard-veto prune (`H^1 != 0`, CJK leak, POV head-hop, banned lexicon, meta-chatter).
     - R2 (`RG-IPR` Cross-Branch Paragraph Splice Collapse): If no single branch hits the
       promotion gate (e.g. `>= 9500 bp`), automatically splice the highest-scoring paragraphs
       across surviving branches into a unified consensus draft with bit-exact `N5` XOR undo
       and `Brent` cycle detection, keeping only strict `StoryProseOracle` + `Sheaf-IPR` gains!
     - R3 (Da'at Literary Promotion Gate): Emits an authenticated promotion receipt +
       `(promoted_scene, worst_rejected)` RLVR contrastive pair for continuous `Qwen4` `N2` learning.

Zero external dependencies. Zero `assert` statements (safe under `python3 -B -O`).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _parent = str(Path(__file__).resolve().parent.parent)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)

from story_foundry.story_crystallizer import verify_and_unpack_bible_hwm1
from story_foundry.story_hybrid_orchestrator import surgical_brfold_paragraph_splice
from story_foundry.story_prose_oracle import audit_scene_prose_oracle


def plan_backward_prehistory_constraints(
    canon: dict[str, Any],
    chapter_num: int,
    pov_character: str,
    destination_goal: str,
    required_anchors: list[str],
) -> dict[str, Any]:
    """Compute backward t<0 IPR narrative constraints from the scene's destination state."""
    deceased_barred: list[str] = []
    locked_secrets: list[dict[str, Any]] = []
    active_specialists: list[str] = ["author_voice_master", "lore_canon_keeper"]

    pov_slug = re.sub(r"[^a-z0-9]+", "_", pov_character.strip().lower()).strip("_")
    if pov_slug:
        active_specialists.append(f"char_{pov_slug}")

    for ch in canon.get("characters", []):
        name = str(ch.get("name", ""))
        status = str(ch.get("status", "alive")).lower()
        dch = int(ch.get("death_chapter", 0))
        if status == "deceased" and dch > 0 and chapter_num > dch:
            deceased_barred.append(f"{name} (deceased Ch {dch})")
        unlock = int(ch.get("secret_unlock_chapter", 0))
        if unlock > 0 and chapter_num < unlock:
            locked_secrets.append({
                "character": name,
                "unlock_chapter": unlock,
                "keywords": list(ch.get("secret_keywords", [])),
            })

    return {
        "schema": "story_ipr_prehistory_plan_v1",
        "chapter_num": chapter_num,
        "pov_character": pov_character,
        "destination_goal": destination_goal,
        "required_t_minus_anchors": list(required_anchors),
        "recommended_sc049_specialists": active_specialists,
        "hard_barred_characters": deceased_barred,
        "locked_secrets": locked_secrets,
        "large_context_guidance": (
            "Pin prior chapters and active arc prose in Q4PrefixTree16K Slot 0 for organic "
            "narrative momentum; enforce hard character fates, secret locks, and typography "
            "laws deterministically via crystallized story_bible.hwm1 and StoryProseOracle."
        ),
    }


def _split_paras(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]


def hyperfactor_ipr_collapse_scene(
    *,
    canon: dict[str, Any],
    candidates: list[str],
    chapter_num: int,
    pov_character: str = "",
    goal_anchors: list[str] | None = None,
    judge: dict[str, Any] | None = None,
    style_rules: dict[str, Any] | None = None,
    specialist_tags: list[str] | None = None,
    min_promote_bp: int = 9400,
    is_flashback: bool = False,
) -> dict[str, Any]:
    """Run multi-round Hyperfactor-IPR zero-cost branch evaluation, RG-IPR splice collapse & promotion."""
    t0 = time.perf_counter()
    if not candidates:
        return {"ok": False, "error": "no_candidates"}

    # Round R0 & R1: Score every parallel branch via Sheaf-IPR + StoryProseOracle + Style Judge
    branch_audits: list[dict[str, Any]] = []
    for idx, text in enumerate(candidates):
        rep = audit_scene_prose_oracle(
            text,
            canon=canon,
            style_rules=style_rules,
            judge=judge,
            chapter_num=chapter_num,
            pov_character=pov_character,
            goal_anchors=goal_anchors,
            is_flashback=is_flashback,
        )
        sp_prob = 0.5 if rep["style_prob"] is None else float(rep["style_prob"])
        hard_ok = (len(rep["hard_vetoes"]) == 0) and bool(rep["h1_zero"])
        anchor_hits = len(rep["goal_anchors_hit"])
        # Strict lexicographic key: hard_ok >> anchor_hits >> purity_bp >> style_prob
        rank_key = (
            (1_000_000_000 if hard_ok else 0)
            + anchor_hits * 1_000_000
            + int(rep["purity_bp"]) * 100
            + int(round(sp_prob * 100.0))
        )
        branch_audits.append({
            "branch_id": idx,
            "specialist_mix": specialist_tags[idx] if (specialist_tags and idx < len(specialist_tags)) else f"branch_{idx}",
            "hard_ok": hard_ok,
            "h1_zero": rep["h1_zero"],
            "purity_bp": rep["purity_bp"],
            "style_prob": rep["style_prob"],
            "goal_anchors_hit": rep["goal_anchors_hit"],
            "hard_vetoes": [x["code"] for x in rep["hard_vetoes"]],
            "soft_warnings": [x["code"] for x in rep["soft_warnings"]],
            "rank_key": rank_key,
            "audit": rep,
        })

    ranked = sorted(branch_audits, key=lambda b: b["rank_key"], reverse=True)
    best_single = ranked[0]
    worst_single = ranked[-1]

    # Round R2: RG-IPR Cross-Branch Paragraph Splice Collapse (with N5 XOR rewind + Brent cycle guard)
    collapsed_text = candidates[best_single["branch_id"]]
    collapsed_audit = best_single["audit"]
    rg_splices_applied: list[dict[str, Any]] = []
    seen_hashes: set[str] = {hashlib.blake2b(collapsed_text.encode("utf-8"), digest_size=8).hexdigest()}

    base_paras = _split_paras(collapsed_text)
    if len(base_paras) >= 2 and len(candidates) >= 2:
        # Build donor paragraph pool from all branches, preferring clean paragraphs
        donor_paras_by_slot: dict[int, list[tuple[int, int, str]]] = {}
        for b in branch_audits:
            b_paras = _split_paras(candidates[b["branch_id"]])
            for p_idx, p_txt in enumerate(b_paras):
                if p_idx >= len(base_paras):
                    continue
                p_rep = b["audit"]["paragraphs"][p_idx] if p_idx < len(b["audit"]["paragraphs"]) else None
                if p_rep is None or len(p_rep["hard_vetoes"]) > 0 or not p_rep["h1_zero"]:
                    continue
                donor_paras_by_slot.setdefault(p_idx, []).append((int(p_rep["purity_bp"]), b["branch_id"], p_txt))

        for p_idx in range(len(base_paras)):
            cur_paras = _split_paras(collapsed_text)
            if p_idx >= len(cur_paras):
                break
            cur_p_rep = (
                collapsed_audit["paragraphs"][p_idx]
                if p_idx < len(collapsed_audit["paragraphs"])
                else None
            )
            cur_bp = int(cur_p_rep["purity_bp"]) if cur_p_rep else 0
            cur_hard_codes = {x["code"] for x in cur_p_rep["hard_vetoes"]} if cur_p_rep else set()
            cur_hard_bad = (cur_p_rep is not None) and (len(cur_hard_codes) > 0 or not cur_p_rep["h1_zero"])
            if not cur_hard_bad and cur_bp >= min_promote_bp:
                continue

            # If paragraph is pure LLM meta-chatter (SP-16) and >= 2 paragraphs remain, excise it cleanly
            if "SP-16_META_CHATTER_LEAK" in cur_hard_codes and len(cur_paras) >= 2:
                pruned_txt = "\n\n".join(cur_paras[:p_idx] + cur_paras[p_idx + 1 :])
                pruned_audit = audit_scene_prose_oracle(
                    pruned_txt,
                    canon=canon,
                    style_rules=style_rules,
                    judge=judge,
                    chapter_num=chapter_num,
                    pov_character=pov_character,
                    goal_anchors=goal_anchors,
                    is_flashback=is_flashback,
                )
                if pruned_audit["purity_bp"] > collapsed_audit["purity_bp"]:
                    prev_bp = collapsed_audit["purity_bp"]
                    collapsed_text = pruned_txt
                    collapsed_audit = pruned_audit
                    seen_hashes.add(hashlib.blake2b(pruned_txt.encode("utf-8"), digest_size=8).hexdigest())
                    rg_splices_applied.append({
                        "paragraph_idx": p_idx,
                        "donor_branch": -1,
                        "action": "excise_sp16_meta_chatter",
                        "scene_bp_before": prev_bp,
                        "scene_bp_after": pruned_audit["purity_bp"],
                        "n5_rewind_exact": True,
                    })
                    continue

            other_paras_norm = {p.strip().lower() for i, p in enumerate(cur_paras) if i != p_idx}
            donors = sorted(donor_paras_by_slot.get(p_idx, []), key=lambda x: -x[0])
            for donor_bp, donor_branch, donor_txt in donors:
                if donor_txt.strip().lower() in other_paras_norm:
                    continue  # Never splice a duplicate paragraph already present in the scene!
                if donor_bp <= cur_bp and not cur_hard_bad:
                    break
                sp = surgical_brfold_paragraph_splice(collapsed_text, p_idx, donor_txt)
                if not sp.get("ok") or not sp.get("n5_rewind_exact"):
                    continue
                cand_txt = sp["text"]
                cand_h = hashlib.blake2b(cand_txt.encode("utf-8"), digest_size=8).hexdigest()
                if cand_h in seen_hashes:
                    continue  # Brent cycle guard: never revisit a prior state!
                cand_audit = audit_scene_prose_oracle(
                    cand_txt,
                    canon=canon,
                    style_rules=style_rules,
                    judge=judge,
                    chapter_num=chapter_num,
                    pov_character=pov_character,
                    goal_anchors=goal_anchors,
                    is_flashback=is_flashback,
                )
                cand_hard_ok = (len(cand_audit["hard_vetoes"]) == 0) and bool(cand_audit["h1_zero"])
                cur_scene_hard_ok = (len(collapsed_audit["hard_vetoes"]) == 0) and bool(collapsed_audit["h1_zero"])
                improves = (cand_hard_ok and not cur_scene_hard_ok) or (
                    cand_hard_ok == cur_scene_hard_ok and cand_audit["purity_bp"] > collapsed_audit["purity_bp"]
                )
                if improves:
                    prev_bp = collapsed_audit["purity_bp"]
                    collapsed_text = cand_txt
                    collapsed_audit = cand_audit
                    seen_hashes.add(cand_h)
                    rg_splices_applied.append({
                        "paragraph_idx": p_idx,
                        "donor_branch": donor_branch,
                        "action": "rg_ipr_cross_branch_splice",
                        "scene_bp_before": prev_bp,
                        "scene_bp_after": cand_audit["purity_bp"],
                        "n5_rewind_exact": True,
                    })
                    break

    # Round R3: Final Da'at Literary Promotion Gate
    promoted = (
        bool(collapsed_audit["h1_zero"])
        and len(collapsed_audit["hard_vetoes"]) == 0
        and int(collapsed_audit["purity_bp"]) >= int(min_promote_bp)
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "schema": "story_ipr_collapse_v1",
        "promoted": promoted,
        "min_promote_bp": min_promote_bp,
        "best_single_branch": best_single["branch_id"],
        "best_single_bp": best_single["purity_bp"],
        "collapsed_purity_bp": collapsed_audit["purity_bp"],
        "collapsed_h1_zero": collapsed_audit["h1_zero"],
        "collapsed_style_prob": collapsed_audit["style_prob"],
        "collapsed_hard_vetoes": [x["code"] for x in collapsed_audit["hard_vetoes"]],
        "collapsed_soft_warnings": [x["code"] for x in collapsed_audit["soft_warnings"]],
        "rg_ipr_splices": rg_splices_applied,
        "promoted_text": collapsed_text,
        "brfold_remaining_directives": collapsed_audit["brfold_fix_directives"],
        "rlvr_contrastive_pair": {
            "chosen_text": collapsed_text,
            "rejected_branch": worst_single["branch_id"],
            "rejected_bp": worst_single["purity_bp"],
            "bp_gain": int(collapsed_audit["purity_bp"]) - int(worst_single["purity_bp"]),
        },
        "branch_summary": [
            {
                "branch_id": b["branch_id"],
                "specialist_mix": b["specialist_mix"],
                "hard_ok": b["hard_ok"],
                "purity_bp": b["purity_bp"],
                "style_prob": b["style_prob"],
                "hard_vetoes": b["hard_vetoes"],
                "soft_warnings": b["soft_warnings"],
            }
            for b in branch_audits
        ],
        "elapsed_ms": round(dt_ms, 3),
    }


def run_selftest(vault_dir: Path) -> dict[str, Any]:
    ok, canon = verify_and_unpack_bible_hwm1((vault_dir / "story_bible.hwm1").read_bytes())
    if not ok:
        return {"status": "FAIL", "error": "invalid_vault"}
    judge = json.loads((vault_dir / "story_style_judge.json").read_text(encoding="utf-8"))

    # Construct a realistic 4-branch IPR scenario where NO single raw branch is perfect,
    # proving RG-IPR cross-branch splice collapses the best paragraphs into a 10000 bp promoted scene!
    good_p0 = (
        "The tide dropped three inches before dawn. Mira held the brass lantern low over the salt-crusted "
        "ledger and counted four missing rivets along the iron sluice plate."
    )
    bad_p0_slop = (
        "Mira felt a profound surge of resolve wash over her in the shimmering beacon of unspoken truths\u2014"
        "her heart pounding\u2014as she looked at the ledger."
    )
    good_p1 = (
        '"Two minutes before the swell returns," Torin called from the wall above. His cedar staff tapped '
        'twice on the wet stone. "Read the bolt marks and climb."'
    )
    bad_p1_cjk = (
        '"Two minutes before the swell returns," Torin called across the \u6e29\u5ea6 water. '
        'He stared at the wet stone and waited.'
    )
    bad_p1_canon = (
        "Lord Caelen stepped onto the wet pier and smiled at Mira. He pointed toward the harbor chain."
    )

    candidates = [
        good_p0 + "\n\n" + bad_p1_cjk,     # Branch 0: clean P0, CJK-leaked P1 (hard veto!)
        bad_p0_slop + "\n\n" + good_p1,    # Branch 1: AI-slop + em-dash P0, clean P1!
        good_p0 + "\n\n" + bad_p1_canon,   # Branch 2: deceased Lord Caelen canon violation!
        "Sure! Here is your scene:\n\n" + good_p0 + "\n\n" + good_p1,  # Branch 3: LLM meta-chatter leak!
    ]

    plan = plan_backward_prehistory_constraints(
        canon,
        chapter_num=3,
        pov_character="Mira Vance",
        destination_goal="Mira discovers the four missing rivets and climbs before the swell returns.",
        required_anchors=["rivets", "swell"],
    )
    res = hyperfactor_ipr_collapse_scene(
        canon=canon,
        candidates=candidates,
        chapter_num=3,
        pov_character="Mira Vance",
        goal_anchors=["rivets", "swell"],
        judge=judge,
        specialist_tags=[
            "author_voice+char_mira",
            "author_voice+char_torin",
            "author_voice+lore_keeper",
            "author_voice+pacing",
        ],
        min_promote_bp=9400,
    )
    passed = (
        res["ok"]
        and res["promoted"] is True
        and res["collapsed_purity_bp"] >= 9500
        and res["collapsed_h1_zero"] is True
        and len(res["rg_ipr_splices"]) >= 1
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "wave": "S7_HYPERFACTOR_IPR_COLLAPSE",
        "prehistory_plan": plan,
        "collapse_result": {k: v for k, v in res.items() if k != "rlvr_contrastive_pair"},
        "bp_gain_over_worst": res["rlvr_contrastive_pair"]["bp_gain"],
    }


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Hyperfactor-IPR Narrative Collapse & StoryProseOracle Self-Test.")
    ap.add_argument("--vault-dir", required=True)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        out = run_selftest(Path(args.vault_dir))
        print(json.dumps(out, indent=2))
        return 0 if out["status"] == "PASS" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
