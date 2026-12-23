#!/usr/bin/env python3
"""Wave S5 — JSON-RPC 2.0 MCP Server for Antigravity Story-Writing Harness (`softspace-story-foundry`).

Pure Python 3 standard library only. Zero `assert` statements. Zero hardcoded host paths.
Clean under `python3 -B -O` and `SoftspaceOracle v6 --strict-zero-lut`.

Exposes 7 deterministic local tools over stdio JSON-RPC 2.0:
  1. `story_crystallize_bible`  — compile writer `bible/*.md` into sealed `story_bible.hwm1`
  2. `story_train_specialists`  — train Style Judge + orthogonal SC-049 N2 `.mlora.hwm1` bank
  3. `story_check_continuity`   — Sheaf-IPR H^1 continuity audit against crystallized canon
  4. `story_score_style`        — sub-millisecond stylometry + AI-slop + weak-paragraph detector
  5. `story_select_b4_scene`    — lexicographic ranking over B=4 concurrent scene drafts
  6. `story_brfold_rewrite`     — surgical single-paragraph splice with bit-exact N5 XOR rewind
  7. `story_detect_hardware`    — inspect 8 GB GPU / 32 GB RAM / NVMe profile
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _parent = str(Path(__file__).resolve().parent.parent)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)

from story_foundry.setup_writer_env import detect_hardware
from story_foundry.story_crystallizer import (
    check_scene_continuity_sheaf,
    crystallize_story_bible,
    verify_and_unpack_bible_hwm1,
)
from story_foundry.story_hybrid_orchestrator import (
    select_best_b4_candidate,
    surgical_brfold_paragraph_splice,
)
from story_foundry.story_ipr_engine import (
    hyperfactor_ipr_collapse_scene,
    plan_backward_prehistory_constraints,
)
from story_foundry.story_neural_dataset import score_passages_gpu
from story_foundry.story_prose_oracle import audit_scene_prose_oracle
from story_foundry.story_style_judge import score_passage_style
from story_foundry.story_train_pipeline import train_orthogonal_specialist_bank

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "story_crystallize_bible",
        "description": "Compile writer Markdown notes (characters, backstory, rules, timeline) into an authenticated HWM1 vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_dir": {"type": "string"},
                "out_dir": {"type": "string"},
            },
            "required": ["bible_dir", "out_dir"],
        },
    },
    {
        "name": "story_train_specialists",
        "description": "Train StoryStyle-Judge and Grassmannian-orthogonal (SC-049) N2 style/lore/character mLoRA cartridges.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_vault": {"type": "string"},
                "author_samples": {"type": "string"},
                "slop_samples": {"type": "string"},
                "out_dir": {"type": "string"},
            },
            "required": ["bible_vault", "author_samples", "slop_samples", "out_dir"],
        },
    },
    {
        "name": "story_check_continuity",
        "description": "Audit a drafted scene against the crystallized Story Bible via Sheaf-IPR (H^1 == 0).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_vault": {"type": "string"},
                "scene_text": {"type": "string"},
                "chapter_num": {"type": "integer"},
                "is_flashback": {"type": "boolean"},
            },
            "required": ["bible_vault", "scene_text", "chapter_num"],
        },
    },
    {
        "name": "story_score_style",
        "description": "Score prose against the trained author style judge and flag weak paragraphs for BrFold rewriting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "judge_path": {"type": "string"},
                "text": {"type": "string"},
            },
            "required": ["judge_path", "text"],
        },
    },
    {
        "name": "story_select_b4_scene",
        "description": "Rank B=4 parallel scene drafts lexicographically (Canon H^1 == 0 >> Author Style) and emit RLVR contrastive pair.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_vault": {"type": "string"},
                "judge_path": {"type": "string"},
                "candidates": {"type": "array", "items": {"type": "string"}},
                "chapter_num": {"type": "integer"},
            },
            "required": ["bible_vault", "judge_path", "candidates", "chapter_num"],
        },
    },
    {
        "name": "story_brfold_rewrite",
        "description": "Surgically replace one weak paragraph with an involutory N5 XOR rewind witness.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "draft_text": {"type": "string"},
                "weak_idx": {"type": "integer"},
                "replacement_paragraph": {"type": "string"},
            },
            "required": ["draft_text", "weak_idx", "replacement_paragraph"],
        },
    },
    {
        "name": "story_detect_hardware",
        "description": "Inspect GPU VRAM, system RAM, CPU cores, and recommended pure-softspace local profile.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "story_score_neural_judge",
        "description": "Score one or more passages on GPU (< 1 ms) using a trained 1.12M-param RevAct-Sp(4) .hwm1 neural style/arc vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "revact_vault": {"type": "string"},
                "passages": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["revact_vault", "passages"],
        },
    },
    {
        "name": "story_prose_oracle_audit",
        "description": "Run the 16-class StoryProseOracle (SP-1..SP-16: typography, em-dashes, AI slop, POV head-hop, CJK leak, banned lexicon, Sheaf-IPR canon) returning 0..10000 bp purity and per-paragraph BrFold fix directives.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_vault": {"type": "string"},
                "scene_text": {"type": "string"},
                "chapter_num": {"type": "integer"},
                "pov_character": {"type": "string"},
                "goal_anchors": {"type": "array", "items": {"type": "string"}},
                "judge_path": {"type": "string"},
                "is_flashback": {"type": "boolean"},
            },
            "required": ["bible_vault", "scene_text", "chapter_num"],
        },
    },
    {
        "name": "story_ipr_plan_prehistory",
        "description": "Compute backward t<0 IPR narrative constraints (barred deceased characters, locked secrets, required destination anchors, recommended SC-049 specialist mix) before drafting.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_vault": {"type": "string"},
                "chapter_num": {"type": "integer"},
                "pov_character": {"type": "string"},
                "destination_goal": {"type": "string"},
                "required_anchors": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["bible_vault", "chapter_num", "pov_character", "destination_goal", "required_anchors"],
        },
    },
    {
        "name": "story_ipr_collapse_scene",
        "description": "Run Hyperfactor-IPR zero-cost branch evaluation, RG-IPR cross-branch paragraph splice collapse (with N5 XOR undo & Brent cycle guard), and Da'at literary promotion gate (>= min_promote_bp).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bible_vault": {"type": "string"},
                "candidates": {"type": "array", "items": {"type": "string"}},
                "chapter_num": {"type": "integer"},
                "pov_character": {"type": "string"},
                "goal_anchors": {"type": "array", "items": {"type": "string"}},
                "judge_path": {"type": "string"},
                "specialist_tags": {"type": "array", "items": {"type": "string"}},
                "min_promote_bp": {"type": "integer"},
                "is_flashback": {"type": "boolean"},
            },
            "required": ["bible_vault", "candidates", "chapter_num"],
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "story_crystallize_bible":
        return crystallize_story_bible(Path(args["bible_dir"]), Path(args["out_dir"]))
    if name == "story_train_specialists":
        return train_orthogonal_specialist_bank(
            Path(args["bible_vault"]),
            Path(args["author_samples"]),
            Path(args["slop_samples"]),
            Path(args["out_dir"]),
        )
    if name == "story_check_continuity":
        ok, canon = verify_and_unpack_bible_hwm1(Path(args["bible_vault"]).read_bytes())
        if not ok:
            return {"ok": False, "error": f"invalid_vault:{canon}"}
        return check_scene_continuity_sheaf(
            canon,
            str(args["scene_text"]),
            int(args["chapter_num"]),
            is_flashback=bool(args.get("is_flashback", False)),
        )
    if name == "story_score_style":
        judge = json.loads(Path(args["judge_path"]).read_text(encoding="utf-8"))
        return score_passage_style(judge, str(args["text"]))
    if name == "story_select_b4_scene":
        ok, canon = verify_and_unpack_bible_hwm1(Path(args["bible_vault"]).read_bytes())
        if not ok:
            return {"ok": False, "error": f"invalid_vault:{canon}"}
        judge = json.loads(Path(args["judge_path"]).read_text(encoding="utf-8"))
        return select_best_b4_candidate(canon, judge, list(args["candidates"]), int(args["chapter_num"]))
    if name == "story_brfold_rewrite":
        return surgical_brfold_paragraph_splice(
            str(args["draft_text"]),
            int(args["weak_idx"]),
            str(args["replacement_paragraph"]),
        )
    if name == "story_detect_hardware":
        return detect_hardware()
    if name == "story_score_neural_judge":
        bin_path = Path(__file__).resolve().parent.parent / "bin/story_revact_neural_sm75_sm86"
        if not bin_path.exists():
            return {"ok": False, "error": "missing_binary:run_make_cuda"}
        return score_passages_gpu(bin_path, Path(args["revact_vault"]), list(args["passages"]))
    if name == "story_prose_oracle_audit":
        ok, canon = verify_and_unpack_bible_hwm1(Path(args["bible_vault"]).read_bytes())
        if not ok:
            return {"ok": False, "error": f"invalid_vault:{canon}"}
        j_path = str(args.get("judge_path", "")).strip()
        judge = json.loads(Path(j_path).read_text(encoding="utf-8")) if j_path else None
        return audit_scene_prose_oracle(
            str(args["scene_text"]),
            canon=canon,
            judge=judge,
            chapter_num=int(args["chapter_num"]),
            pov_character=str(args.get("pov_character", "")),
            goal_anchors=list(args.get("goal_anchors") or []),
            is_flashback=bool(args.get("is_flashback", False)),
        )
    if name == "story_ipr_plan_prehistory":
        ok, canon = verify_and_unpack_bible_hwm1(Path(args["bible_vault"]).read_bytes())
        if not ok:
            return {"ok": False, "error": f"invalid_vault:{canon}"}
        return plan_backward_prehistory_constraints(
            canon,
            int(args["chapter_num"]),
            str(args["pov_character"]),
            str(args["destination_goal"]),
            list(args.get("required_anchors") or []),
        )
    if name == "story_ipr_collapse_scene":
        ok, canon = verify_and_unpack_bible_hwm1(Path(args["bible_vault"]).read_bytes())
        if not ok:
            return {"ok": False, "error": f"invalid_vault:{canon}"}
        j_path = str(args.get("judge_path", "")).strip()
        judge = json.loads(Path(j_path).read_text(encoding="utf-8")) if j_path else None
        return hyperfactor_ipr_collapse_scene(
            canon=canon,
            candidates=list(args["candidates"]),
            chapter_num=int(args["chapter_num"]),
            pov_character=str(args.get("pov_character", "")),
            goal_anchors=list(args.get("goal_anchors") or []),
            judge=judge,
            specialist_tags=list(args.get("specialist_tags") or []),
            min_promote_bp=int(args.get("min_promote_bp", 9400)),
            is_flashback=bool(args.get("is_flashback", False)),
        )
    return {"ok": False, "error": f"unknown_tool:{name}"}


def handle_rpc(req: dict[str, Any]) -> dict[str, Any]:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "softspace-story-foundry", "version": "1.0.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFINITIONS}}
    if method == "tools/call":
        tname = str(params.get("name", ""))
        targs = dict(params.get("arguments") or {})
        out = dispatch_tool(tname, targs)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"content": [{"type": "text", "text": json.dumps(out)}]},
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def run_selftest(repo_root: Path) -> dict[str, Any]:
    r_init = handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    r_list = handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    r_hw = handle_rpc({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "story_detect_hardware", "arguments": {}},
    })
    vault_dir = repo_root / "examples/starter_novel/vault"
    r_cont = handle_rpc({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "story_check_continuity",
            "arguments": {
                "bible_vault": str(vault_dir / "story_bible.hwm1"),
                "scene_text": "Lord Caelen walked onto the pier and smiled at Mira.",
                "chapter_num": 3,
            },
        },
    })
    cont_payload = json.loads(r_cont["result"]["content"][0]["text"])
    ok = (
        r_init["result"]["serverInfo"]["name"] == "softspace-story-foundry"
        and len(r_list["result"]["tools"]) == 11
        and "result" in r_hw
        and (cont_payload["h1_zero"] is False)
        and (cont_payload["cocycle_count"] >= 1)
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "wave": "S5_MCP_SERVER",
        "tools_registered": len(r_list["result"]["tools"]),
        "continuity_nc_caught": not cont_payload["h1_zero"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Antigravity JSON-RPC 2.0 MCP Server for softspace-story-foundry.")
    ap.add_argument("--selftest", action="store_true", help="Run JSON-RPC 2.0 tool self-test and exit")
    args = ap.parse_args()
    if args.selftest:
        res = run_selftest(Path(__file__).resolve().parent.parent)
        print(json.dumps(res))
        return 0 if res["status"] == "PASS" else 1

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc(req)
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
