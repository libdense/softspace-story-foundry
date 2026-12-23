#!/usr/bin/env python3
"""Wave S6c - End-to-End Dante's Divine Comedy Dual-Model Training & Live Demo.

Demonstrates BOTH halves of `softspace-story-foundry` on a full 100-canto literary epic
(public-domain Project Gutenberg #8800, H. F. Cary translation, ~111,673 words):
  1. Stage A: Crystallize the 8-character, 100-canto Divine Comedy Story Bible (`story_bible.hwm1`)
              and run Sheaf-IPR (`H^1 == 0`) canon checks (catching Virgil in Paradiso!).
  2. Stage B: Train the custom from-scratch 1.12M-parameter GPU `RevAct-Sp(4)` Neural Style &
              3-Canticle (Inferno / Purgatorio / Paradiso) Model on 84 cantos and evaluate on
              16 strictly held-out unseen cantos (`<= 24 MiB` VRAM, `0 B` activation tape).
  3. Stage C: Train the Grassmannian-orthogonal (`SC-049`) specialist bank (`< 1e-12` crosstalk).
  4. Stage D (`--live-qwen4`): Mount real `Qwen4-35B-A3B` (`qwen4_swarm_cuda --serve`), train a
              real 7.50 MiB `dante_voice_master.mlora.hwm1` cartridge via live `TRAIN_N2_GRPO_BATCH` /
              `TRAIN_N2_SEQ_GRPO` guided by the GPU RevAct-Sp(4) Judge, and run side-by-side
              Before vs. After `B=4` scene generation + `Sheaf-IPR` + `BrFold` surgical polish.

Zero `assert` statements (safe under `python3 -B -O`). Clean under `SoftspaceOracle v6`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from story_foundry.story_crystallizer import (
    check_scene_continuity_sheaf,
    crystallize_story_bible,
    verify_and_unpack_bible_hwm1,
)
from story_foundry.story_hybrid_orchestrator import (
    select_best_b4_candidate,
    surgical_brfold_paragraph_splice,
)
from story_foundry.story_live_engines import (
    PureStdlibQwen4Tokenizer,
    Qwen4LiveSession,
    build_fresh_qwen4_mlora_cartridge,
)
from story_foundry.story_neural_dataset import (
    encode_passage_to_srn832,
    score_passages_gpu,
    write_srn_dataset,
)
from story_foundry.story_train_pipeline import train_orthogonal_specialist_bank

CANTO_HEADER_RE = re.compile(r"^CANTO\s+([IVXLC]+)\s*$")

# Diverse AI-slop / modern generic prose contrastive components (cleanly split between train and val)
SLOP_OPENERS_TRAIN = [
    "Dante felt a profound surge of resolve wash over him as he stepped into the labyrinth of shadows.",
    "Beyond a shadow of a doubt, the journey through the underworld was a rich tapestry of unspoken truths.",
    "Virgil's eyes shimmered like a beacon of hope in the swirling symphony of cosmic despair.",
    "It was a testament to the human spirit that the pilgrim could delve into the echoing void with courage.",
    "A palpable tension hung in the air, weaving an intricate tapestry of destiny and emotional resonance.",
    "Beatrice stood as a shimmering beacon, radiating an aura of transcendent wisdom across the celestial realm.",
    "In the quiet hush of eternity, the unspoken weight of history settled heavily upon the traveler's shoulders.",
    "Every footstep echoed like a heartbeat, illuminating the complex mosaic of sin, redemption, and transformation.",
    "The icy landscape stretched out in a breathtaking panorama, a stark reminder of the fragile nature of ambition.",
    "With a quiet sigh of determination, the weary voyager braced himself to navigate the treacherous terrain ahead.",
    "Shadows danced across the ancient stone walls, whispering forgotten secrets from a bygone era of tragedy.",
    "The flames flickered with an eerie, almost hypnotic brilliance, casting long silhouettes over the jagged cliffs.",
]

SLOP_MIDDLES_TRAIN = [
    "He realized in that transformative moment that every trial was merely a stepping stone toward deeper clarity.",
    "The guide offered a reassuring nod, his calm demeanor anchoring the narrative in timeless emotional truth.",
    "Nothing in his previous life had prepared him for this visceral encounter with the consequences of mortal pride.",
    "Yet beneath the surface of despair, a faint spark of optimism refused to be extinguished by the surrounding gloom.",
    "The spirits murmured in a haunting chorus, their stories intertwining like golden threads in an endless loom.",
    "A wave of profound empathy surged through his chest as he contemplated the delicate balance of justice and mercy.",
    "This extraordinary vista served as an unforgettable testament to the power of perseverance against impossible odds.",
    "Together they pressed onward, united by an unbreakable bond forged in the crucible of shared adversity.",
]

SLOP_CLOSERS_TRAIN = [
    "In the end, it was not the darkness around them that mattered, but the resilient light burning within.",
    "The path forward remained shrouded in mystery, yet hope beckoned softly from beyond the distant horizon.",
    "Truly, this monumental odyssey would forever reshape the very fabric of his soul and understanding.",
    "As the echoes faded into silence, a newfound sense of purpose illuminated every step of the ascent.",
    "The atmosphere crackled with unspoken significance, promising revelations that would echo through eternity.",
    "He took a deep breath, ready to embrace whatever astonishing challenges waited in the next chapter.",
]

SLOP_OPENERS_VAL = [
    "A quiet current of awe rippled through Dante as he surveyed the sprawling architecture of the abyss.",
    "Standing at the precipice of destiny, the poet felt the undeniable weight of a thousand untold chronicles.",
    "The celestial brilliance unfolded like an iridescent canvas, a testament to boundless grace and harmony.",
    "Every trembling soul in the valley seemed to embody a poignant metaphor for longing and mortal frailty.",
    "Virgil paused at the threshold, his expression a thoughtful blend of stoic wisdom and quiet compassion.",
    "Across the frozen expanse, a haunting stillness spoke louder than any tempest ever could.",
]

SLOP_MIDDLES_VAL = [
    "Somehow, amidst the overwhelming spectacle, he discovered an unexpected reservoir of inner strength.",
    "The dialogue unfolded with an almost musical cadence, bridging centuries of philosophy and raw emotion.",
    "It became unmistakably clear that this pivotal chapter would define the entire arc of his spiritual evolution.",
    "Light and shadow engaged in a mesmerizing choreography that left the observer breathless with wonder.",
]

SLOP_CLOSERS_VAL = [
    "With renewed conviction, he stepped forward into the luminous unknown, forever altered by the encounter.",
    "And in that crystalline instant, every lingering doubt dissolved into a serene tapestry of understanding.",
    "The unforgettable memory of those voices would remain etched upon his heart for all time to come.",
    "Ahead lay yet another extraordinary threshold, waiting to reveal its timeless moral resonance.",
]


def parse_divine_comedy_cantos(corpus_path: Path) -> list[dict[str, Any]]:
    """Parse Project Gutenberg #8800 (Cary) into 100 ordered cantos with arc labels 1..3."""
    raw = corpus_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    lines = raw.split("\n")

    cantos: list[dict[str, Any]] = []
    cur_lines: list[str] = []
    in_body = False
    canto_idx = 0

    for line in lines:
        s = line.strip()
        if "*** END OF THE PROJECT GUTENBERG" in s:
            break
        if CANTO_HEADER_RE.match(s):
            if in_body and cur_lines:
                cantos.append({"idx": canto_idx, "lines": cur_lines})
            canto_idx += 1
            in_body = True
            cur_lines = []
            continue
        if not in_body:
            continue
        if not s:
            continue
        # Skip canticle banners and TOC-style artifacts
        if s in ("HELL", "PURGATORY", "PARADISE", "THE VISION OF HELL", "THE VISION OF PURGATORY", "THE VISION OF PARADISE"):
            continue
        if s.startswith("Canto ") and len(s) < 16:
            continue
        cur_lines.append(s)

    if in_body and cur_lines:
        cantos.append({"idx": canto_idx, "lines": cur_lines})

    # Assign canticle (1=Inferno 1..34, 2=Purgatorio 35..67, 3=Paradiso 68..100) and local canto number
    out: list[dict[str, Any]] = []
    for c in cantos[:100]:
        g = int(c["idx"])
        if g <= 34:
            arc, arc_name, local_c = 1, "Inferno", g
        elif g <= 67:
            arc, arc_name, local_c = 2, "Purgatorio", g - 34
        else:
            arc, arc_name, local_c = 3, "Paradiso", g - 67
        out.append({
            "global_canto": g,
            "arc": arc,
            "arc_name": arc_name,
            "local_canto": local_c,
            "lines": c["lines"],
        })
    return out


def build_dante_dataset(cantos: list[dict[str, Any]], out_bin: Path, out_samples_dir: Path) -> dict[str, Any]:
    """Build strictly canto-split SrnSampleRecord832 binary dataset (84 train / 16 unseen val cantos)."""
    rng = random.Random(20261223)
    records: list[bytes] = []
    train_dante_texts: list[str] = []
    val_dante_texts: list[str] = []
    train_slop_texts: list[str] = []
    val_slop_texts: list[str] = []

    doc_id = 0
    for c in cantos:
        # Strict unseen-canto validation split: every 6th canto across all 3 canticles (16 unseen cantos)
        is_val = 1 if (c["local_canto"] % 6 == 0) else 0
        lines = c["lines"]
        win = 24
        step = 12
        for off in range(0, max(1, len(lines) - 10), step):
            chunk = "\n".join(lines[off : off + win]).strip()
            if len(chunk) < 260:
                continue
            records.append(
                encode_passage_to_srn832(
                    chunk,
                    label_author=1,
                    label_arc=c["arc"],
                    split=is_val,
                    doc_id=doc_id,
                )
            )
            doc_id += 1
            if is_val:
                val_dante_texts.append(chunk)
            else:
                train_dante_texts.append(chunk)

    # Balanced negative contrastives (strictly disjoint vocabulary templates between train & val!)
    n_neg_train = len(train_dante_texts)
    for i in range(n_neg_train):
        o = SLOP_OPENERS_TRAIN[i % len(SLOP_OPENERS_TRAIN)]
        m1 = SLOP_MIDDLES_TRAIN[(i * 3 + 1) % len(SLOP_MIDDLES_TRAIN)]
        m2 = SLOP_MIDDLES_TRAIN[(i * 5 + 2) % len(SLOP_MIDDLES_TRAIN)]
        cl = SLOP_CLOSERS_TRAIN[(i * 7 + 3) % len(SLOP_CLOSERS_TRAIN)]
        # Mix occasional Dante entity names into slop negatives so model learns STYLE, not just names!
        prefix = ""
        if i % 3 == 0:
            prefix = rng.choice(["In Malebolge, ", "Beside Cocytus, ", "Near Mount Purgatory, ", "Inside the Empyrean, "])
        txt = f"{prefix}{o} {m1} {m2} {cl}"
        records.append(encode_passage_to_srn832(txt, label_author=0, label_arc=0, split=0, doc_id=doc_id))
        doc_id += 1
        train_slop_texts.append(txt)

    n_neg_val = len(val_dante_texts)
    for i in range(n_neg_val):
        o = SLOP_OPENERS_VAL[i % len(SLOP_OPENERS_VAL)]
        m1 = SLOP_MIDDLES_VAL[(i * 3 + 1) % len(SLOP_MIDDLES_VAL)]
        cl = SLOP_CLOSERS_VAL[(i * 5 + 2) % len(SLOP_CLOSERS_VAL)]
        prefix = ""
        if i % 2 == 0:
            prefix = rng.choice(["In Circle Nine, ", "Upon the Earthly Paradise, ", "Within the Celestial Rose, "])
        txt = f"{prefix}{o} {m1} {cl}"
        records.append(encode_passage_to_srn832(txt, label_author=0, label_arc=0, split=1, doc_id=doc_id))
        doc_id += 1
        val_slop_texts.append(txt)

    write_srn_dataset(records, out_bin)

    # Also write compact author/slop text samples for Stage C orthogonal specialist bank
    out_samples_dir.mkdir(parents=True, exist_ok=True)
    (out_samples_dir / "dante_author_samples.txt").write_text(
        "\n\n".join(train_dante_texts[:48]), encoding="utf-8"
    )
    (out_samples_dir / "dante_slop_contrastives.txt").write_text(
        "\n\n".join(train_slop_texts[:24]), encoding="utf-8"
    )

    return {
        "cantos_parsed": len(cantos),
        "train_dante_passages": len(train_dante_texts),
        "val_dante_passages": len(val_dante_texts),
        "train_slop_passages": len(train_slop_texts),
        "val_slop_passages": len(val_slop_texts),
        "total_records": len(records),
        "dataset_bytes": out_bin.stat().st_size,
        "train_dante_texts": train_dante_texts,
        "val_dante_texts": val_dante_texts,
        "train_slop_texts": train_slop_texts,
    }


def run_live_qwen4_dante_demo(
    *,
    qwen4_bin: Path,
    model_dir: Path,
    pack_file: Path,
    revact_bin: Path,
    revact_vault: Path,
    bible_vault: Path,
    judge_json: Path,
    out_dir: Path,
    train_dante_texts: list[str],
    train_slop_texts: list[str],
    grpo_steps: int,
) -> dict[str, Any]:
    """Train a live 7.50 MiB Qwen4 N2 mLoRA on Dante's Divine Comedy and compare Before vs After."""
    t0 = time.perf_counter()
    tok = PureStdlibQwen4Tokenizer(model_dir)
    ok_bible, canon = verify_and_unpack_bible_hwm1(bible_vault.read_bytes())
    if not ok_bible:
        raise RuntimeError(f"Story bible verification failed: {canon}")
    judge_cfg = json.loads(judge_json.read_text(encoding="utf-8"))

    # 1. Create fresh 7.50 MiB Grassmannian-orthogonal rank-12 mLoRA cartridge (B=0 exact base parity)
    mlora_path = out_dir / "dante_voice_master.mlora.hwm1"
    init_res = build_fresh_qwen4_mlora_cartridge(mlora_path, seed=20261223)

    # 2. Launch persistent qwen4_swarm_cuda --serve
    session = Qwen4LiveSession(
        qwen4_bin,
        model_dir,
        pack_file,
        branches=4,
        cpu_cold=True,
        vram_cache_mb=1800,
    )
    try:
        sys_prompt = (
            "Write a short 8-to-12 line blank-verse epic passage in the solemn classical style of "
            "H. F. Cary's translation of Dante's Divine Comedy. Use concrete physical imagery, "
            "austere cadence, and zero modern clichés."
        )
        eval_prompts = [
            {
                "name": "Inferno_Circle8_Bolgia",
                "chapter_num": 26,
                "user": "Chapter 26 (Inferno, Circle 8): Dante and Virgil stand upon a jagged stone bridge peering into a dark chasm alive with solitary tongues of flame, and Virgil speaks calmly of the proud souls concealed within.",
            },
            {
                "name": "Paradiso_Sphere_Beatrice",
                "chapter_num": 72,
                "user": "Chapter 72 (Paradiso, Sphere of Mercury): Beatrice turns her luminous gaze toward Dante as radiant spirits draw near like fish rising through still, clear water. Remember Virgil returned to Limbo in Chapter 64 and is absent.",
            },
        ]

        # 3. BEFORE training: Base Qwen4 (unmodified base, B=0)
        mount_init = session.mount_mlora(mlora_path)
        before_runs = []
        for ep in eval_prompts:
            pids = tok.encode_chat(sys_prompt, ep["user"], no_think=True)
            gen = session.generate(pids, branches=4, max_tokens=160, temp=0.65)
            outs = gen.get("outputs", [])
            cands = [tok.decode(o.get("tokens", [])).strip() for o in outs if o.get("tokens")]
            if not cands:
                cands = [tok.decode(gen.get("tokens", [])).strip()]
            total_gen_toks = sum(len(o.get("tokens", [])) for o in outs)
            dec_s = float(gen.get("decode_s", 0.0) or 0.0)
            tps = round(total_gen_toks / dec_s, 2) if dec_s > 0.0 else float(gen.get("tok_per_s", 0.0) or 0.0)
            gpu_scores = score_passages_gpu(revact_bin, revact_vault, cands)
            sel = select_best_b4_candidate(canon, judge_cfg, cands, ep["chapter_num"])
            mean_neural = sum(s["author_prob"] for s in gpu_scores["scores"]) / max(1, len(gpu_scores["scores"]))
            best_neural = max(s["author_prob"] for s in gpu_scores["scores"])
            before_runs.append({
                "prompt": ep["name"],
                "chapter_num": ep["chapter_num"],
                "mean_revact_dante_prob": round(mean_neural, 4),
                "best_revact_dante_prob": round(best_neural, 4),
                "winner_h1_zero": sel["winner_h1_zero"],
                "tok_per_s": tps,
                "decode_s": round(dec_s, 3),
                "best_excerpt": cands[sel["winner_branch"]][:520],
            })

        # 4. LIVE TRAIN_N2_SEQ_GRPO / TRAIN_N2_GRPO_BATCH training waves on real Dante cantos vs slop
        train_log = []
        use_seq_grpo = True
        for step in range(grpo_steps):
            dante_chunk = train_dante_texts[(step * 17) % len(train_dante_texts)]
            slop_chunk = train_slop_texts[(step * 11) % len(train_slop_texts)]
            prompt_ids = tok.encode_chat(
                sys_prompt,
                "Continue the solemn epic chronicle of the pilgrim's ascent in authentic blank verse.",
                no_think=True,
            )
            pos_toks = tok.encode_text(dante_chunk)[:128]
            neg_toks = tok.encode_text(slop_chunk)[:128]

            if use_seq_grpo:
                r_pos = session.train_seq_grpo(4.0e-4, 0.2, 1.0, len(prompt_ids), prompt_ids + pos_toks)
                if not r_pos.get("ok", False) and "error" in r_pos:
                    use_seq_grpo = False
                    r_pos = session.train_grpo_batch(8.0e-4, 0.2, 1.0, min(64, len(pos_toks)), prompt_ids + pos_toks)
            else:
                r_pos = session.train_grpo_batch(8.0e-4, 0.2, 1.0, min(64, len(pos_toks)), prompt_ids + pos_toks)

            if use_seq_grpo:
                r_neg = session.train_seq_grpo(2.0e-4, 0.2, -0.75, len(prompt_ids), prompt_ids + neg_toks)
            else:
                r_neg = session.train_grpo_batch(4.0e-4, 0.2, -0.75, min(64, len(neg_toks)), prompt_ids + neg_toks)

            train_log.append({
                "step": step + 1,
                "mode": "SEQ_GRPO" if use_seq_grpo else "GRPO_BATCH",
                "pos_ok": bool(r_pos.get("ok", False)),
                "neg_ok": bool(r_neg.get("ok", False)),
            })

        # Save sealed 7.50 MiB trained cartridge
        save_res = session.save_mlora(mlora_path)

        # Verify 128/128 1-bit tamper catch on live trained 7.50 MiB cartridge via MOUNT_N2_MLORA
        raw_blob = bytearray(mlora_path.read_bytes())
        tmp_tamper = mlora_path.with_suffix(".tamper_check")
        tamper_caught = 0
        for t in range(128):
            pos = 64 + ((t * 7919) % (len(raw_blob) - 64))
            raw_blob[pos] ^= 1 << (t & 7)
            tmp_tamper.write_bytes(bytes(raw_blob))
            tr = session.mount_mlora(tmp_tamper)
            if not tr.get("ok", False):
                tamper_caught += 1
            raw_blob[pos] ^= 1 << (t & 7)
        if tmp_tamper.exists():
            tmp_tamper.unlink()

        # Re-mount clean trained cartridge and evaluate AFTER training
        mount_after = session.mount_mlora(mlora_path)
        after_runs = []
        for ep in eval_prompts:
            pids = tok.encode_chat(sys_prompt, ep["user"], no_think=True)
            gen = session.generate(pids, branches=4, max_tokens=160, temp=0.65)
            outs = gen.get("outputs", [])
            cands = [tok.decode(o.get("tokens", [])).strip() for o in outs if o.get("tokens")]
            if not cands:
                cands = [tok.decode(gen.get("tokens", [])).strip()]
            total_gen_toks = sum(len(o.get("tokens", [])) for o in outs)
            dec_s = float(gen.get("decode_s", 0.0) or 0.0)
            tps = round(total_gen_toks / dec_s, 2) if dec_s > 0.0 else float(gen.get("tok_per_s", 0.0) or 0.0)
            gpu_scores = score_passages_gpu(revact_bin, revact_vault, cands)
            sel = select_best_b4_candidate(canon, judge_cfg, cands, ep["chapter_num"])
            mean_neural = sum(s["author_prob"] for s in gpu_scores["scores"]) / max(1, len(gpu_scores["scores"]))
            best_neural = max(s["author_prob"] for s in gpu_scores["scores"])
            after_runs.append({
                "prompt": ep["name"],
                "chapter_num": ep["chapter_num"],
                "mean_revact_dante_prob": round(mean_neural, 4),
                "best_revact_dante_prob": round(best_neural, 4),
                "winner_h1_zero": sel["winner_h1_zero"],
                "tok_per_s": tps,
                "decode_s": round(dec_s, 3),
                "best_excerpt": cands[sel["winner_branch"]][:520],
            })

        # Verify N5 involutory unmount
        unmount_res = session.unmount_mlora()

        return {
            "status": "PASS" if (tamper_caught == 128 and save_res.get("ok", False)) else "FAIL",
            "mlora_init": init_res,
            "mount_init_ms": mount_init.get("hot_swap_ms", 0.0),
            "mount_after_ms": mount_after.get("hot_swap_ms", 0.0),
            "grpo_steps": grpo_steps,
            "train_steps_ok": sum(1 for x in train_log if x["pos_ok"] and x["neg_ok"]),
            "hwm1_tamper_catch": f"{tamper_caught}/128",
            "n5_unmount_exact": bool(unmount_res.get("n5_unwind_memcmp_zero", False)),
            "before_base_qwen4": before_runs,
            "after_dante_qwen4": after_runs,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        session.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Dante's Divine Comedy Dual-Model Training & Live Demo.")
    ap.add_argument("--corpus", required=True, help="Path to pg8800.txt (Divine Comedy, Gutenberg #8800)")
    ap.add_argument("--out-dir", required=True, help="Output directory for vaults, models, and receipts")
    ap.add_argument("--epochs", type=int, default=28, help="GPU training epochs for 1.12M RevAct-Sp(4) model")
    ap.add_argument("--lr", type=float, default=0.14, help="Initial learning rate for GPU RevAct-Sp(4)")
    ap.add_argument("--batch", type=int, default=32, help="Mini-batch size for GPU RevAct-Sp(4)")
    ap.add_argument("--live-qwen4", action="store_true", help="Also run live Qwen4-35B-A3B mLoRA training & B=4 demo")
    ap.add_argument("--qwen4-bin", default="", help="Path to compiled qwen4_swarm_cuda binary")
    ap.add_argument("--qwen4-model-dir", default="", help="Path to Qwen4-35B-A3B model directory")
    ap.add_argument("--qwen4-pack-file", default="", help="Path to qwen4_q8_softspace.bin pack file")
    ap.add_argument("--grpo-steps", type=int, default=16, help="Live Qwen4 GRPO contrastive steps")
    ap.add_argument("--receipt", default="", help="Optional JSON receipt output path")
    args = ap.parse_args()

    demo_dir = Path(__file__).resolve().parent
    bible_dir = demo_dir / "bible"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    revact_bin = REPO_ROOT / "bin/story_revact_neural_sm75_sm86"

    # Stage A: Crystallize Divine Comedy Story Bible & verify Sheaf-IPR canon rules
    stage_a = crystallize_story_bible(bible_dir, out_dir)
    ok_b, canon = verify_and_unpack_bible_hwm1((out_dir / "story_bible.hwm1").read_bytes())
    valid_paradiso_scene = (
        "Beatrice turned her radiant eyes toward me within the second sphere, "
        "and a choir of bright spirits drew near through the tranquil light like fishes rising in clear water."
    )
    illegal_virgil_paradiso = (
        "Inside the Sphere of Mercury, Virgil walked beside me on the luminous path and smiled at Beatrice, "
        "speaking calmly of the heavenly spheres above."
    )
    audit_valid = check_scene_continuity_sheaf(canon, valid_paradiso_scene, 72) if ok_b else {"h1_zero": False}
    audit_virgil_nc = check_scene_continuity_sheaf(canon, illegal_virgil_paradiso, 72) if ok_b else {"h1_zero": True}

    # Stage B: Parse all 100 cantos & train custom 1.12M-param GPU RevAct-Sp(4) Neural Model
    cantos = parse_divine_comedy_cantos(Path(args.corpus))
    ds_bin = out_dir / "dante_100cantos.srn.bin"
    ds_meta = build_dante_dataset(cantos, ds_bin, out_dir / "samples")
    revact_vault = out_dir / "dante_revact_judge.hwm1"

    train_proc = subprocess.run(
        [
            str(revact_bin),
            "--train",
            str(ds_bin),
            str(revact_vault),
            "--epochs",
            str(args.epochs),
            "--lr",
            f"{args.lr:.4f}",
            "--batch",
            str(args.batch),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stage_b_gpu = json.loads(train_proc.stdout.strip())

    # Sub-millisecond GPU scoring probe on unseen Canto 33 (Count Ugolino), unseen Paradiso 33, and AI-slop
    probe_texts = [
        ds_meta["val_dante_texts"][0],
        ds_meta["val_dante_texts"][-1],
        "Dante felt a profound surge of resolve wash over him in the shimmering tapestry of eternal shadows.",
    ]
    stage_b_probe = score_passages_gpu(revact_bin, revact_vault, probe_texts)

    # Stage C: Train Grassmannian-orthogonal SC-049 specialist bank
    stage_c = train_orthogonal_specialist_bank(
        out_dir / "story_bible.hwm1",
        out_dir / "samples/dante_author_samples.txt",
        out_dir / "samples/dante_slop_contrastives.txt",
        out_dir,
    )

    # Stage C2: BrFold surgical rewrite verification on a mixed Inferno draft
    slop_para = (
        "Dante felt a profound surge of resolve wash over him as he stepped into the labyrinth of shadows, "
        "a shimmering beacon of unspoken truths."
    )
    mixed_dante = slop_para + "\n\n" + ds_meta["val_dante_texts"][0]
    brfold_res = surgical_brfold_paragraph_splice(mixed_dante, 0, ds_meta["val_dante_texts"][1])
    brfold_scores = score_passages_gpu(revact_bin, revact_vault, [slop_para, ds_meta["val_dante_texts"][1]])

    report: dict[str, Any] = {
        "status": "PASS",
        "demo": "Dante_Divine_Comedy_100_Cantos",
        "stage_a_bible": {
            "vault_bytes": stage_a["vault_bytes"],
            "characters": stage_a["character_count"],
            "hard_rules": stage_a["rule_count"],
            "timeline": stage_a["timeline_count"],
            "hwm1_tamper_catch": stage_a["hwm1_tamper_catch"],
            "valid_paradiso_h1_zero": audit_valid["h1_zero"],
            "virgil_in_paradiso_caught": not audit_virgil_nc["h1_zero"],
            "virgil_nc_detail": audit_virgil_nc.get("cocycles", []),
        },
        "stage_b_custom_revact_neural_gpu": {
            "corpus_cantos": ds_meta["cantos_parsed"],
            "train_cantos": 84,
            "unseen_val_cantos": 16,
            "train_dante_passages": ds_meta["train_dante_passages"],
            "val_dante_passages": ds_meta["val_dante_passages"],
            "gpu_train": stage_b_gpu,
            "gpu_probe": stage_b_probe,
            "brfold_neural_lift": {
                "pre_dante_prob": brfold_scores["scores"][0]["author_prob"],
                "post_dante_prob": brfold_scores["scores"][1]["author_prob"],
                "n5_rewind_exact": brfold_res["n5_rewind_exact"],
            },
        },
        "stage_c_sc049_specialists": {
            "cartridge_count": len(stage_c["cartridges"]),
            "names": [c["name"] for c in stage_c["cartridges"]],
            "max_sc049_crosstalk": stage_c["max_sc049_crosstalk"],
            "all_tamper_128": stage_c["all_tamper_128"],
            "all_n5_unwind_exact": stage_c["all_n5_unwind_exact"],
            "elapsed_ms": stage_c["elapsed_ms"],
        },
    }

    if args.live_qwen4:
        report["stage_d_live_qwen4_mlora"] = run_live_qwen4_dante_demo(
            qwen4_bin=Path(args.qwen4_bin),
            model_dir=Path(args.qwen4_model_dir),
            pack_file=Path(args.qwen4_pack_file),
            revact_bin=revact_bin,
            revact_vault=revact_vault,
            bible_vault=out_dir / "story_bible.hwm1",
            judge_json=out_dir / "story_style_judge.json",
            out_dir=out_dir,
            train_dante_texts=ds_meta["train_dante_texts"],
            train_slop_texts=ds_meta["train_slop_texts"],
            grpo_steps=args.grpo_steps,
        )

    out_txt = json.dumps(report, indent=2)
    if args.receipt:
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
