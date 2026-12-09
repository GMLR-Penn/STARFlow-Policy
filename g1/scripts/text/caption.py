"""Grounded captions for motion clips with a vision-language / language model served by vLLM (1 GPU).

Input: a facts file of motion_facts.py (human clip descriptions + timed segment texts + measured observations).
Output: a JSON list of captioning units {name, unit, window, captions, raw}; captions = {"short", "medium",
"detailed", "segments"}: a short / medium / detailed caption of the whole clip (or of one window of a long clip) and
one sentence per segment. The model may only use the given texts and numbers. Re-running with the same --out
continues with the units that have no caption yet.

  python scripts/text/caption.py --facts data/text/facts_0.json --out data/text/captions_0.json
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import tyro

SYSTEM = """You write captions for a motion-capture dataset used to train a text-to-motion humanoid controller.
You are given (1) several human-written descriptions of the whole clip, (2) human-written descriptions of consecutive
time segments, and (3) for the whole clip and for each segment, OBSERVATIONS measured from the motion (distances,
speeds, turns, jumps, crouching, which foot / hand). Left/right are always the person's own left/right.

Rules:
- Be faithful: use only what the human descriptions and the observations support. Never invent objects, emotions,
  counts or details that are not given. If a human description and an observation disagree about left/right, direction
  or distance, trust the observation.
- You may use the numbers exactly as they appear in the observations (they are already rounded); do not add other numbers.
- Not every observation must be used: keep what matters for reproducing the motion (travel, turns, jumps, crouches,
  kicks, which hand / foot, raising / lowering the arms), and add the style / intent from the human descriptions.
- Keep the temporal order of the segments. Present tense, third person ("The person ...").
- Output ONLY a JSON object, no markdown, with keys:
  "short": <= 12 words, phrased like a command a user would type,
  "medium": 1-2 sentences,
  "detailed": a paragraph (3-6 sentences) covering every segment in order,
  "segments": a list with one detailed sentence per given segment, in order."""


def prompt_for(c: dict) -> str:
    lines = [f"Clip duration: {c['duration_s']} s", "Human descriptions of the whole clip:"]
    lines += [f"- {d}" for d in dict.fromkeys(c["descriptions"])]
    lines.append("Whole-clip observations: " + "; ".join(c["whole"]["observations"]))
    lines.append(f"Segments ({len(c['segments'])}; the \"segments\" list in your answer must have exactly {len(c['segments'])} sentences, one per segment, in this order):")
    for i, s in enumerate(c["segments"]):
        lines.append(f"{i + 1}. [{s['start_s']}-{s['end_s']} s] human: \"{s['text']}\" | observations: " + "; ".join(s["observations"]))
    if c.get("window"):
        a, b, _ = c["window"]
        lines.insert(0, f"NOTE: this is only the part {a}-{b} s of a longer clip. Describe only this part; the whole-clip descriptions are "
                        f"context, and 'Whole-clip observations' below refer to this part.")
    return "\n".join(lines)


def parse(txt: str) -> dict | None:
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def units_of(facts: list[dict], max_segments: int = 12) -> list[dict]:
    """Captioning units: a whole clip, or a window of segments of a long clip (motion_facts.py "windows")."""
    units = []
    for c in facts:
        if "windows" not in c:
            units.append({**c, "segments": c["segments"][:max_segments], "unit": None})
            continue
        for k, w in enumerate(c["windows"]):
            segs = c["segments"][w["first_segment"] : w["first_segment"] + w["n_segments"]]
            units.append({**c, "segments": segs, "whole": {"observations": w["observations"]}, "unit": k,
                          "window": (w["start_s"], w["end_s"], w["first_segment"])})
    return units


def main(facts: Path, out: Path, model: str = "Qwen/Qwen3.8-27B-FP8", max_new_tokens: int = 1500, max_model_len: int = 16384,
         chunk: int = 1000) -> None:
    from vllm import LLM, SamplingParams

    clips = units_of(json.loads(facts.read_text()))
    llm = LLM(model=model, max_model_len=max_model_len, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, max_num_seqs=64)
    sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt_for(c)}] for c in clips]
    done = {}
    if out.exists():  # resume: keep units already captioned successfully
        done = {(r["name"], r["unit"]): r for r in json.loads(out.read_text()) if r["captions"]}
    todo = [i for i, c in enumerate(clips) if (c["name"], c["unit"]) not in done]
    res = list(done.values())
    t0 = time.time()
    for s0 in range(0, len(todo), chunk):
        idx = todo[s0 : s0 + chunk]
        outs = llm.chat([msgs[i] for i in idx], sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        for i, o in zip(idx, outs):
            c, txt = clips[i], o.outputs[0].text
            cap = parse(txt)
            res.append({"name": c["name"], "unit": c["unit"], "window": c.get("window"), "captions": cap, "raw": None if cap else txt})
        out.write_text(json.dumps(res))
        print(f"{s0 + len(idx)}/{len(todo)} units, {time.time() - t0:.0f} s, parse failures {sum(r['captions'] is None for r in res)}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
