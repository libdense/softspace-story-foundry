#!/usr/bin/env python3
"""Wave S6a - Binary `SrnSampleRecord832` Encoder & GPU `RevAct-Sp(4)` Bridge.

Encodes arbitrary prose/verse passages into cache-line-aligned 832 B POD records
for `bin/story_revact_neural_sm75_sm86` (hashed word unigrams, word bigrams,
character 4-grams, plus the 8 normalized stylometric channels).

Zero external dependencies. Zero `assert` statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from story_foundry.story_style_judge import extract_style_features

SRN_VOCAB_BUCKETS = 4096
SRN_MAX_NZ_PER_DOC = 192
SRN_RECORD_BYTES = 832
WORD_RE = re.compile(r"[A-Za-z']+")
CONTENT_STOPWORDS = frozenset({
    "the", "and", "of", "to", "in", "a", "that", "it", "is", "was", "for", "with", "as",
    "his", "her", "this", "from", "not", "but", "by", "on", "at", "or", "be", "are", "my",
    "me", "i", "we", "he", "she", "they", "them", "him", "their", "so", "all", "no", "if",
    "when", "what", "which", "who", "had", "have", "has", "were", "been", "there", "where",
    "into", "upon", "then", "than", "thus", "such", "one", "more", "now", "yet", "from",
})


def _fnv1a32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def encode_passage_to_srn832(
    text: str,
    *,
    label_author: int = 1,
    label_arc: int = 0,
    split: int = 0,
    doc_id: int = 0,
) -> bytes:
    """Pack one text passage into an exact 832 B `SrnSampleRecord832` binary struct."""
    counts: dict[int, float] = {}
    words = [w.lower() for w in WORD_RE.findall(text)]

    # 1. Word unigrams (boost domain/register content words for arc/character sensitivity)
    for w in words:
        w_wt = 0.25 if (w in CONTENT_STOPWORDS or len(w) <= 2) else 2.6
        b = _fnv1a32(b"u:" + w.encode("utf-8")) & (SRN_VOCAB_BUCKETS - 1)
        counts[b] = counts.get(b, 0.0) + w_wt

    # 2. Word bigrams (syntactic cadence & idiomatic phrasing)
    for i in range(len(words) - 1):
        bg = (words[i] + "_" + words[i + 1]).encode("utf-8")
        bg_wt = 0.7 if (words[i] in CONTENT_STOPWORDS and words[i + 1] in CONTENT_STOPWORDS) else 1.8
        b = _fnv1a32(b"b:" + bg) & (SRN_VOCAB_BUCKETS - 1)
        counts[b] = counts.get(b, 0.0) + bg_wt

    # 3. Character 4-grams (punctuation, archaic/modern morphology, meter)
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    step = 2 if len(clean) <= 500 else 3
    for i in range(0, max(0, len(clean) - 3), step):
        cg = clean[i : i + 4].encode("utf-8")
        b = _fnv1a32(b"c:" + cg) & (SRN_VOCAB_BUCKETS - 1)
        counts[b] = counts.get(b, 0.0) + 0.35

    # L2-normalize top-K sparse buckets into Q12 fixed-point
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:SRN_MAX_NZ_PER_DOC]
    norm = math.sqrt(sum(v * v for _, v in ranked)) or 1.0

    feat_idx = [0] * SRN_MAX_NZ_PER_DOC
    feat_q12 = [0] * SRN_MAX_NZ_PER_DOC
    for k, (idx, val) in enumerate(ranked):
        feat_idx[k] = idx
        q = int(round((val / norm) * 4096.0))
        if q < 1:
            q = 1
        elif q > 65535:
            q = 65535
        feat_q12[k] = q

    stylo_vec = extract_style_features(text)["vec"]
    stylo_norm = [max(-2.0, min(2.0, float(v) - 0.5)) for v in stylo_vec[:8]]

    buf = bytearray(SRN_RECORD_BYTES)
    struct.pack_into(f"<{SRN_MAX_NZ_PER_DOC}H", buf, 0, *feat_idx)
    struct.pack_into(f"<{SRN_MAX_NZ_PER_DOC}H", buf, 384, *feat_q12)
    struct.pack_into("<8f", buf, 768, *stylo_norm)
    struct.pack_into(
        "<HBBB3BI5I",
        buf,
        800,
        len(ranked),
        int(label_author) & 0xFF,
        int(label_arc) & 0xFF,
        int(split) & 0xFF,
        0,
        0,
        0,
        int(doc_id) & 0xFFFFFFFF,
        0,
        0,
        0,
        0,
        0,
    )
    return bytes(buf)


def write_srn_dataset(records: list[bytes], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        for rec in records:
            fh.write(rec)
    return len(records)


def score_passages_gpu(binary: Path, vault_path: Path, texts: list[str]) -> dict[str, Any]:
    """Score arbitrary passages in sub-millisecond time using the GPU RevAct-Sp(4) vault."""
    recs = [encode_passage_to_srn832(t, label_author=0, label_arc=0, split=1, doc_id=i) for i, t in enumerate(texts)]
    with tempfile.NamedTemporaryFile(suffix=".srn.bin", delete=False) as tf:
        tmp_path = Path(tf.name)
        for r in recs:
            tf.write(r)
    try:
        proc = subprocess.run(
            [str(binary), "--score", str(vault_path), str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip())
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
