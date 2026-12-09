"""Merge the per-part outputs of caption.py / paraphrase.py into the files the trainer reads.

  captions     {clip: {"short": [...], "medium": [...], "detailed": [...], "segment_captions": [...] | None}}, one entry per
               captioning unit (one for a normal clip, one per window of a long clip). segment_captions = one sentence per
               segment of the clip, only when every unit returned exactly as many sentences as it has segments. When a
               unit was captioned more than once (later files = re-runs), the first result is kept unless a later one is
               aligned with its segments.
  paraphrases  {clip: [[p1, p2] per captioning unit]}

  python scripts/text/merge_captions.py captions --facts "data/text/facts_*.json" --parts "data/text/captions_*.json" --out data/text/captions.json
  python scripts/text/merge_captions.py paraphrases --parts "data/text/para_*.json" --out data/text/paraphrases.json
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caption import units_of  # noqa: E402


def merge_captions(facts: list[str], parts: list[str]) -> dict:
    n_seg = {}  # segments per captioning unit
    for f in facts:
        for u in units_of(json.loads(Path(f).read_text())):
            n_seg[(u["name"], u["unit"])] = len(u["segments"])

    def aligned(r: dict) -> bool:
        s = r["captions"].get("segments")
        return isinstance(s, list) and len(s) == n_seg.get((r["name"], r["unit"]))

    units: dict = {}
    for p in parts:
        for r in json.loads(Path(p).read_text()):
            k = (r["name"], r["unit"])
            if r["captions"] and (k not in units or aligned(r)):
                units[k] = r
    by_clip: dict[str, list] = {}
    for (name, _), r in units.items():
        by_clip.setdefault(name, []).append(r)
    out = {}
    for name, rs in by_clip.items():
        rs.sort(key=lambda r: -1 if r["unit"] is None else r["unit"])
        out[name] = {k: [r["captions"].get(k) for r in rs] for k in ("short", "medium", "detailed")}
        out[name]["segment_captions"] = [s for r in rs for s in r["captions"]["segments"]] if all(aligned(r) for r in rs) else None
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["captions", "paraphrases"])
    ap.add_argument("--parts", required=True)
    ap.add_argument("--facts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    parts = sorted(glob.glob(a.parts))
    if a.kind == "captions":
        res = merge_captions(sorted(glob.glob(a.facts)), parts)
    else:
        res = {}
        for p in parts:
            res.update(json.loads(Path(p).read_text()))
    Path(a.out).write_text(json.dumps(res))
    print(f"{len(res)} clips from {len(parts)} files -> {a.out}")


if __name__ == "__main__":
    main()
