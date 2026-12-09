"""Per-clip segment table for segment-level training of the sequence policy.

For every clip: [(start_s, end_s, human_text, generated_caption_or_None, dynamic)], where dynamic marks short, rare,
text-defined actions (kicks / high knees, jumps, big turns, hands above the head) that can get a larger sampling weight.

  python scripts/text/build_segment_table.py --facts-glob "data/text/facts_*.json" --captions data/text/captions.json --out data/text/segments.pt
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import torch
import tyro


def dynamic(f: dict) -> bool:
    fm = f["foot_max_height_m"]
    hands_up = any(h["above_head_s"] >= 0.1 for h in f["hands"].values())
    jump = f["airborne_phases"] > 0 and f["max_airtime_s"] >= 0.15 and f["mean_speed_mps"] < 1.6
    kick = max(fm.values()) > 0.35 and f["mean_speed_mps"] < 1.6
    return bool(kick or jump or abs(f["heading_change_deg"]) >= 60 or hands_up)


def main(out: Path, facts_glob: str = "data/text/facts_*.json", captions: Path = Path("data/text/captions.json")) -> None:
    cap = json.loads(captions.read_text())
    table, n_seg, n_dyn = {}, 0, 0
    for p in sorted(glob.glob(facts_glob)):
        for c in json.loads(Path(p).read_text()):
            gen = (cap.get(c["name"]) or {}).get("segment_captions")
            rows = []
            for i, s in enumerate(c["segments"]):
                d = dynamic(s)
                rows.append((s["start_s"], s["end_s"], s["text"], gen[i] if gen and i < len(gen) else None, d))
                n_dyn += d
            n_seg += len(rows)
            table[c["name"]] = rows
    torch.save(table, out)
    print(f"{len(table)} clips, {n_seg} segments, {n_dyn} dynamic ({100 * n_dyn / max(1, n_seg):.1f}%) -> {out}")


if __name__ == "__main__":
    tyro.cli(main)
