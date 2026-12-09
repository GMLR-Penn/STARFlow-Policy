"""Two paraphrases of every detailed caption (text augmentation): same facts, numbers, left/right and order, different
wording. Input: the merged captions (merge_captions.py); this process does clips[part::parts]; output
{clip: [[p1, p2] per captioning unit]}.

  python scripts/text/paraphrase.py --captions data/text/captions.json --part 0 --parts 16 --out data/text/para_0.json
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import tyro

SYSTEM = """You paraphrase descriptions of human motion for data augmentation. Rewrite the given description twice, each time
with clearly different wording and sentence structure. Keep EVERY fact exactly: the order of the actions, all numbers
(distances, speeds, angles, durations, counts), left/right, directions, body parts and style. Do not add or drop
information. Present tense, third person. Output ONLY a JSON object {"p1": "...", "p2": "..."}."""


def parse(txt: str):
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", txt, flags=re.S), flags=re.S)
    try:
        d = json.loads(m.group(0)) if m else None
        return [str(d["p1"]), str(d["p2"])] if d and "p1" in d and "p2" in d else None
    except (json.JSONDecodeError, KeyError, TypeError):
        return None


def main(captions: Path, out: Path, part: int = 0, parts: int = 16, model: str = "Qwen/Qwen3.8-27B-FP8", chunk: int = 2000) -> None:
    from vllm import LLM, SamplingParams

    cap = json.loads(captions.read_text())
    names = sorted(cap)[part::parts]
    units = [(n, w, cap[n]["detailed"][w]) for n in names for w in range(len(cap[n]["detailed"])) if cap[n]["detailed"][w]]
    llm = LLM(model=model, max_model_len=4096, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, max_num_seqs=64)
    sp = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=900, seed=part)
    res: dict = {}
    if out.exists():
        res = json.loads(out.read_text())
    todo = [u for u in units if not (u[0] in res and len(res[u[0]]) > u[1] and res[u[0]][u[1]])]
    t0, bad = time.time(), 0
    for s0 in range(0, len(todo), chunk):
        batch = todo[s0 : s0 + chunk]
        outs = llm.chat([[{"role": "system", "content": SYSTEM}, {"role": "user", "content": t}] for _, _, t in batch], sp,
                        chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        for (n, w, _), o in zip(batch, outs):
            p = parse(o.outputs[0].text)
            bad += p is None
            lst = res.setdefault(n, [None] * len(cap[n]["detailed"]))
            lst[w] = p
        out.write_text(json.dumps(res))
        print(f"{s0 + len(batch)}/{len(todo)} units, {time.time() - t0:.0f} s, parse failures {bad}", flush=True)


if __name__ == "__main__":
    tyro.cli(main)
