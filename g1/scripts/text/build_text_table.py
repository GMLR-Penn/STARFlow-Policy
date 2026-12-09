"""Text table of the BONES-SEED metadata: every clip's human descriptions (6 clip-level fields) and its timed
segment descriptions.

Writes OUT (texts.pt) with
  texts     list[str]                                unique description strings
  clip_desc dict clip -> list[int]                   clip-level descriptions (indices into texts)
  segments  dict clip -> list[(start_s, end_s, int)] temporal segments

  python scripts/text/build_text_table.py --meta-dir data/raw/bones_seed/metadata --out data/text/texts.pt
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
import tyro

FIELDS = ("content_natural_desc_1", "content_natural_desc_2", "content_natural_desc_3", "content_natural_desc_4",
          "content_technical_description", "content_short_description")


def main(meta_dir: Path, out: Path) -> None:
    df = pd.read_parquet(meta_dir / "seed_metadata_v004.parquet")
    texts: dict[str, int] = {}

    def tid(s) -> int | None:
        s = str(s).strip() if s is not None else ""
        if not s or s.lower() == "nan":
            return None
        return texts.setdefault(s, len(texts))

    clip_desc = {}
    for row in df[["filename", *FIELDS]].itertuples(index=False):
        clip_desc[row.filename] = [i for i in (tid(getattr(row, f)) for f in FIELDS) if i is not None]
    segments = {}
    with open(meta_dir / "seed_metadata_v002_temporal_labels.jsonl") as f:
        for line in f:
            r = json.loads(line)
            segs = [(float(e["start_time"]), float(e["end_time"]), tid(e["description"])) for e in r["events"]]
            segments[r["filename"]] = [s for s in segs if s[2] is not None]
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"texts": list(texts), "clip_desc": clip_desc, "segments": segments}, out)
    print(f"{len(clip_desc)} clips, {len(segments)} with segments, {len(texts)} unique texts -> {out}")


if __name__ == "__main__":
    tyro.cli(main)
