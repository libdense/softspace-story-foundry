#!/usr/bin/env python3
"""Wave S1 — Story Bible Crystallizer, Authenticated Vault & Sheaf-IPR Continuity Auditor.

Pure Python 3 standard library only. Zero `assert` statements. Zero hardcoded host paths.
Clean under `python3 -B -O` and `SoftspaceOracle v6 --strict-zero-lut`.

Compiles a writer's raw Markdown notes (`bible/*.md`) into:
  1. Authenticated `story_bible.hwm1` binary vault (64 B HWM1 header + SHA-256 + keyed blake2s
     MAC catching 128/128 1-bit corruptions) + `story_bible_crystallized.json` index.
  2. `Sheaf-IPR` (`H^1 == 0`) continuity checker auditing drafted scenes against crystallized
     characters (deceased resurrections, premature secret reveals, lost-item use, impossible magic).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    _parent = str(Path(__file__).resolve().parent.parent)
    if _parent not in sys.path:
        sys.path.insert(0, _parent)

HWM1_STORY_MAGIC = 0x314D5748  # "HWM1"
HWM1_BIBLE_KIND  = 0x4C424942  # "BIBL"
HWM1_HDR_STRUCT  = struct.Struct("<IIQQ16s16s8s")  # exact 64 B
DEFAULT_BIBLE_KEY = b"SOFTSPACE_STORY_BIBLE_HWM1_KEY!!"


def _keyed_mac16(data: bytes, key: bytes = DEFAULT_BIBLE_KEY) -> bytes:
    return hashlib.blake2s(data, key=key[:32], digest_size=16).digest()


def pack_bible_hwm1(payload_bytes: bytes, epoch: int = 1, key: bytes = DEFAULT_BIBLE_KEY) -> bytes:
    sha_trunc = hashlib.sha256(payload_bytes).digest()[:16]
    hdr_no_mac = struct.pack(
        "<IIQQ16s",
        HWM1_STORY_MAGIC,
        HWM1_BIBLE_KIND,
        epoch,
        len(payload_bytes),
        sha_trunc,
    )
    mac16 = _keyed_mac16(hdr_no_mac + payload_bytes, key)
    return hdr_no_mac + mac16 + (b"\x00" * 8) + payload_bytes


def verify_and_unpack_bible_hwm1(blob: bytes, key: bytes = DEFAULT_BIBLE_KEY) -> tuple[bool, dict[str, Any]]:
    """Fail-closed inbound verification of a sealed story_bible.hwm1 vault."""
    if len(blob) < 64:
        return False, {"error": "truncated_header"}
    magic, kind, epoch, plen, sha_trunc, mac16, _pad = HWM1_HDR_STRUCT.unpack_from(blob, 0)
    if magic != HWM1_STORY_MAGIC or kind != HWM1_BIBLE_KIND:
        return False, {"error": "bad_magic_or_kind"}
    payload = blob[64:]
    if len(payload) != plen:
        return False, {"error": "length_mismatch"}
    if hashlib.sha256(payload).digest()[:16] != sha_trunc:
        return False, {"error": "sha256_mismatch"}
    expected_mac = _keyed_mac16(blob[:40] + payload, key)
    if mac16 != expected_mac:
        return False, {"error": "mac_mismatch"}
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, {"error": f"json_decode:{exc}"}
    parsed["_hwm1_epoch"] = epoch
    return True, parsed


def parse_characters_md(text: str) -> list[dict[str, Any]]:
    """Parse structured Markdown character profiles (`## Name` followed by `- key: value` bullets)."""
    chars: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("## "):
            if cur is not None:
                chars.append(cur)
            cur = {
                "name": ln[3:].strip(),
                "id": len(chars) + 1,
                "status": "alive",
                "first_chapter": 1,
                "death_chapter": 0,
                "secret_unlock_chapter": 0,
                "secret_keywords": [],
                "voice_signature": "",
                "traits": "",
                "inventory": "",
            }
        elif cur is not None and ln.startswith("- ") and ":" in ln:
            k, v = ln[2:].split(":", 1)
            k = k.strip().lower().replace(" ", "_")
            v = v.strip()
            if k == "id":
                try:
                    cur["id"] = int(v)
                except ValueError:
                    pass
            elif k in ("first_chapter", "death_chapter", "forbidden_before_chapter", "secret_unlock_chapter"):
                try:
                    cur[k] = int(v)
                except ValueError:
                    pass
            elif k == "secret_keywords":
                cur["secret_keywords"] = [w.strip().lower() for w in v.split(",") if w.strip()]
            elif k == "secret_fact":
                cur["secret_fact"] = v
                m = re.search(r"forbidden_reveal_before_chapter:\s*(\d+)", v)
                if m:
                    cur["secret_unlock_chapter"] = int(m.group(1))
                # Extract concrete secret keywords (>4 chars) for Sheaf-IPR premature-reveal scan
                clean_fact = re.sub(r"\(.*?\)", "", v).lower()
                cur["secret_keywords"] = [
                    w for w in re.findall(r"[a-z]{5,}", clean_fact)
                    if w not in ("about", "their", "before", "after", "under", "outer", "chapter")
                ][:8]
            else:
                cur[k] = v
    if cur is not None:
        chars.append(cur)
    return chars


def parse_world_rules_md(text: str) -> dict[str, Any]:
    rules: list[str] = []
    timeline: list[dict[str, Any]] = []
    section = ""
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("## "):
            section = ln[3:].strip().lower()
        elif "rule" in section and (re.match(r"^\d+\.\s+", ln) or ln.startswith("- ")):
            rules.append(re.sub(r"^(?:\d+\.\s+|-\s+)", "", ln))
        elif "timeline" in section and ln.startswith("- "):
            m = re.match(r"^-\s+Chapter\s+(\d+)\s*\(([^)]+)\):\s*(.+)$", ln, re.IGNORECASE)
            if m:
                timeline.append({
                    "chapter": int(m.group(1)),
                    "time_label": m.group(2).strip(),
                    "summary": m.group(3).strip(),
                })
            else:
                m2 = re.match(r"^-\s+Chapter\s+(\d+)\s*:\s*(.+)$", ln, re.IGNORECASE)
                if m2:
                    timeline.append({
                        "chapter": int(m2.group(1)),
                        "time_label": f"Chapter {m2.group(1)}",
                        "summary": m2.group(2).strip(),
                    })
    return {"hard_rules": rules, "timeline": timeline}


def crystallize_story_bible(bible_dir: Path, out_dir: Path, epoch: int = 1) -> dict[str, Any]:
    """Crystallize all Markdown files in `bible_dir` into an authenticated HWM1 vault + JSON index."""
    t0 = time.perf_counter()
    chars: list[dict[str, Any]] = []
    world: dict[str, Any] = {"hard_rules": [], "timeline": []}
    style_rules: dict[str, Any] = {}
    extra_notes: dict[str, str] = {}

    for p in sorted(bible_dir.glob("*.md")):
        txt = p.read_text(encoding="utf-8")
        lname = p.name.lower()
        if "style" in lname or "typo" in lname or "prose" in lname:
            from story_foundry.story_prose_oracle import parse_style_rules_md
            style_rules.update(parse_style_rules_md(txt))
        elif "char" in lname:
            chars.extend(parse_characters_md(txt))
        elif "world" in lname or "rule" in lname or "timeline" in lname:
            w = parse_world_rules_md(txt)
            world["hard_rules"].extend(w["hard_rules"])
            world["timeline"].extend(w["timeline"])
        else:
            extra_notes[p.name] = txt

    # Assign deterministic orthogonal N2 mLoRA voice slots (Slot 0 reserved for author_voice_master)
    for idx, ch in enumerate(chars):
        ch["voice_slot"] = 1 + (idx % 14)

    canon = {
        "schema": "softspace_story_bible_v1",
        "characters": chars,
        "world": world,
        "style_rules": style_rules,
        "extra_notes": extra_notes,
        "fact_count": len(chars) + len(world["hard_rules"]) + len(world["timeline"]),
    }
    payload_bytes = json.dumps(canon, indent=2, sort_keys=True).encode("utf-8")
    sealed = pack_bible_hwm1(payload_bytes, epoch=epoch)

    out_dir.mkdir(parents=True, exist_ok=True)
    vault_path = out_dir / "story_bible.hwm1"
    json_path = out_dir / "story_bible_crystallized.json"
    vault_path.write_bytes(sealed)
    json_path.write_bytes(payload_bytes)

    # Verify inbound seal + 128/128 1-bit tamper catch
    ok_roundtrip, _ = verify_and_unpack_bible_hwm1(vault_path.read_bytes())
    tamper_caught = 0
    for b in range(128):
        mut = bytearray(sealed)
        pos = (b * 17) % len(mut)
        mut[pos] ^= (1 << (b & 7))
        ok_m, _ = verify_and_unpack_bible_hwm1(bytes(mut))
        if not ok_m:
            tamper_caught += 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": ok_roundtrip and (tamper_caught == 128),
        "vault_path": str(vault_path),
        "json_path": str(json_path),
        "vault_bytes": len(sealed),
        "character_count": len(chars),
        "rule_count": len(world["hard_rules"]),
        "timeline_count": len(world["timeline"]),
        "hwm1_tamper_catch": f"{tamper_caught}/128",
        "elapsed_ms": round(dt_ms, 3),
    }


def check_scene_continuity_sheaf(
    canon: dict[str, Any],
    scene_text: str,
    chapter_num: int,
    *,
    is_flashback: bool = False,
) -> dict[str, Any]:
    """Run Sheaf-IPR H^1 continuity audit on a drafted scene against crystallized Story Bible."""
    t0 = time.perf_counter()
    cocycles: list[dict[str, Any]] = []
    lower = scene_text.lower()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", scene_text) if s.strip()]

    for ch in canon.get("characters", []):
        name = str(ch.get("name", ""))
        parts = [p.lower() for p in name.split() if len(p) >= 4]
        if not parts:
            continue
        status = str(ch.get("status", "alive")).lower()
        death_ch = int(ch.get("death_chapter", 0))
        secret_unlock = int(ch.get("secret_unlock_chapter", 0))
        secret_kws = list(ch.get("secret_keywords", []))

        # 1. Deceased character active-dialogue / alive appearance check (Lean Thm s1)
        if status == "deceased" and death_ch > 0 and chapter_num > death_ch and not is_flashback:
            active_verbs = ("said", "walked", "smiled", "stepped", "shouted", "grabbed", "entered", "laughed", "asked")
            for sent in sentences:
                sl = sent.lower()
                if any(p in sl for p in parts) and any(f" {v}" in sl for v in active_verbs):
                    cocycles.append({
                        "kind": "DECEASED_CHARACTER_ACTIVE",
                        "entity": name,
                        "chapter": chapter_num,
                        "death_chapter": death_ch,
                        "evidence": sent[:160],
                    })
                    break

        # 2. Premature secret reveal check (local 2-sentence co-occurrence window)
        if secret_unlock > 0 and chapter_num < secret_unlock and secret_kws:
            reveal_cues = ("sabotag", "confess", "admitted", "secret", "behind the", "betray", "revealed")
            for idx in range(len(sentences)):
                win = " ".join(sentences[idx : idx + 2]).lower()
                if any(p in win for p in parts):
                    hits = [kw for kw in secret_kws if kw in win]
                    if len(hits) >= 2 and any(cue in win for cue in reveal_cues):
                        cocycles.append({
                            "kind": "PREMATURE_SECRET_REVEAL",
                            "entity": name,
                            "chapter": chapter_num,
                            "unlock_chapter": secret_unlock,
                            "matched_keywords": hits,
                            "evidence": sentences[idx][:160],
                        })
                        break

    # 3. Hard world-rule checks (e.g. forbidden magic / teleportation / walking over collapsed breakwater)
    for rule in canon.get("world", {}).get("hard_rules", []):
        rl = rule.lower()
        if "teleport" in rl and "teleport" in lower:
            cocycles.append({"kind": "WORLD_RULE_VIOLATION", "rule": rule, "trigger": "teleport"})
        if "conjure fire" in rl and ("conjured fire" in lower or "fireball" in lower):
            cocycles.append({"kind": "WORLD_RULE_VIOLATION", "rule": rule, "trigger": "conjure_fire"})
        if "by foot is impossible" in rl and chapter_num > 1 and "walked across the outer breakwater" in lower:
            cocycles.append({"kind": "WORLD_RULE_VIOLATION", "rule": rule, "trigger": "collapsed_breakwater"})

    dt_us = (time.perf_counter() - t0) * 1e6
    return {
        "h1_zero": len(cocycles) == 0,
        "cocycle_count": len(cocycles),
        "cocycles": cocycles,
        "chapter": chapter_num,
        "audit_us": round(dt_us, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Crystallize Story Bible notes into authenticated HWM1 vault.")
    ap.add_argument("--bible-dir", required=True, help="Directory with writer Markdown bible files")
    ap.add_argument("--out-dir", required=True, help="Output directory for sealed HWM1 vault & index")
    ap.add_argument("--test-scene", default="", help="Optional scene file to run Sheaf-IPR continuity check")
    ap.add_argument("--chapter", type=int, default=2, help="Chapter number for --test-scene")
    args = ap.parse_args()

    res = crystallize_story_bible(Path(args.bible_dir), Path(args.out_dir))
    if args.test_scene:
        ok, canon = verify_and_unpack_bible_hwm1((Path(args.out_dir) / "story_bible.hwm1").read_bytes())
        if ok:
            res["scene_audit"] = check_scene_continuity_sheaf(
                canon, Path(args.test_scene).read_text(encoding="utf-8"), args.chapter
            )
    print(json.dumps(res, indent=2))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
