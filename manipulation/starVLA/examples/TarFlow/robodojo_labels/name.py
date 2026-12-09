"""Stage 2 of the RoboDojo reasoning labels (1 GPU, Qwen3.8-27B through vLLM): NAMES only.
  1. inventory: from the head camera at frame 0 and the instruction, the task's objects and places, each with one
     distinguishing name ("the green bottle", "the dustbin"). An episode's later answers choose from this list, so one
     object keeps one name.
  2. per gripper event, with the head camera before and after the event and the arm's wrist camera:
     close: which listed object the gripper has grasped ("nothing" if it closed on nothing, e.g. to press)
     open:  where it has put the object it held: a preposition + a listed object or place ("into the dustbin")
The model decides no direction, state or timing: those come from the demonstration (prep.py, label.py).
Output LABEL_DIR/names.json {episode: {"objects": [...], "places": [...], "left": [name per event], "right": [...]}}.

usage: python name.py LABEL_DIR      (reads LABEL_DIR/prep.json and LABEL_DIR/frames)"""
import base64
import json
import re
import sys

import numpy as np

INV_SYS = (
    "You list the objects of a two-armed robot's tabletop task. You get the task instruction and the head camera image "
    "before the robot moves. Answer with one JSON object and nothing else: {\"objects\": [...], \"places\": [...]}.\n"
    "- objects: every object on the table the robot may pick up or touch for this task, each as a short noun phrase "
    "starting with 'the'. Use the instruction's words. When several objects are alike, tell them apart by colour, or by "
    "position as seen in the image (leftmost, middle, rightmost), so that every name is different.\n"
    "- places: every container, support or spot where objects are put for this task (for example 'the dustbin', "
    "'the mug rack', 'the table'), named the same way. Always include 'the table'."
)
EV_SYS = (
    "You identify what a two-armed robot's gripper grasps or where it puts things. You get three images: the head "
    "camera shortly before the gripper event, the head camera shortly after it, and that arm's wrist camera (it looks "
    "along the gripper's fingers). You also get the list of the scene's objects and places. Compare the two head images "
    "to see what the gripper took or where the object went. Answer with one JSON object and nothing else, using the "
    "listed names exactly."
)


def img(path):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(open(path, "rb").read()).decode()}}


def js(txt):
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", txt, flags=re.S), re.S)
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def short(v, n=8):
    v = str(v or "").strip().rstrip(".")
    return v if 0 < len(v.split()) <= n else None


def the(v):
    """An object name with its article ("beige car" -> "the beige car"); "nothing" and None stay."""
    return v if (v is None or v.lower() == "nothing" or v.lower().startswith(("the ", "a ", "an "))) else "the " + v


def main():
    from vllm import LLM, SamplingParams

    out = sys.argv[1]
    prep = json.load(open(f"{out}/prep.json"))
    F = f"{out}/frames"
    llm = LLM(model="Qwen/Qwen3.8-27B-FP8", max_model_len=8192, gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 3, "video": 0}, max_num_seqs=64)
    kw = {"chat_template_kwargs": {"enable_thinking": False}, "use_tqdm": False}
    eps = list(prep)

    convs = [[{"role": "system", "content": INV_SYS},
              {"role": "user", "content": [img(f"{F}/{e}_0_head.jpg"), {"type": "text", "text": f"Instruction: {prep[e]['instruction']}"}]}] for e in eps]
    inv = {}
    for e, r in zip(eps, llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=200), **kw)):
        d = js(r.outputs[0].text)
        objs = [x for x in map(short, d.get("objects", []) if isinstance(d.get("objects"), list) else []) if x]
        places = [x for x in map(short, d.get("places", []) if isinstance(d.get("places"), list) else []) if x]
        inv[e] = {"objects": list(dict.fromkeys(objs)), "places": list(dict.fromkeys(places + ["the table"]))}

    order = {e: sorted((ev["frame"], a, i) for a in ("left", "right") for i, ev in enumerate(p["events"][a])) for e, p in prep.items()}
    names = {e: {"objects": inv[e]["objects"], "places": inv[e]["places"], **{a: [None] * len(p["events"][a]) for a in ("left", "right")}} for e, p in prep.items()}
    held, bad = {e: {} for e in prep}, 0
    for k in range(max((len(o) for o in order.values()), default=0)):  # every episode's k-th event in one batch
        batch = [e for e in eps if k < len(order[e])]
        convs, keys = [], []
        for e in batch:
            frame, a, i = order[e][k]
            kind, T = prep[e]["events"][a][i]["kind"], prep[e]["length"]
            f = lambda off: int(np.clip(frame + off, 0, T - 1))  # noqa: E731
            lists = f"Objects: {'; '.join(inv[e]['objects']) or 'unknown'}\nPlaces: {'; '.join(inv[e]['places'])}"
            if kind == "close":
                ims = [img(f"{F}/{e}_{f(-15)}_head.jpg"), img(f"{F}/{e}_{f(6)}_head.jpg"), img(f"{F}/{e}_{f(-8)}_{a}.jpg")]
                q = (f'The {a} gripper closes between the two head images. Which object has it grasped? {{"object": "<one of the listed objects>"}}; '
                     f'if it grasped an object that is not listed, name it the same way ("the red and white mug"); if the other gripper is '
                     f'handing it an object, name that object. Only if it closed without grasping anything (for example to press or push): {{"object": "nothing"}}.')
                key = "object"
            else:
                ims = [img(f"{F}/{e}_{f(-6)}_head.jpg"), img(f"{F}/{e}_{f(12)}_head.jpg"), img(f"{F}/{e}_{f(6)}_{a}.jpg")]
                h = held[e].get(a) or "the object it held"
                q = (f'The {a} gripper opens between the two head images and releases {h}. Where has it put it? A preposition and one listed '
                     f'object or place: {{"place": "into the dustbin"}}, {{"place": "on the middle bowl"}}, {{"place": "on the table"}}.')
                key = "place"
            text = f"Instruction: {prep[e]['instruction']}\n{lists}\nImages: head camera before, head camera after, {a} wrist camera.\n{q}"
            convs.append([{"role": "system", "content": EV_SYS}, {"role": "user", "content": ims + [{"type": "text", "text": text}]}])
            keys.append((e, a, i, kind, key))
        for (e, a, i, kind, key), r in zip(keys, llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=48), **kw)):
            v = short(js(r.outputs[0].text).get(key))
            v = the(v) if kind == "close" else v
            bad += v is None
            names[e][a][i] = v
            held[e][a] = (v if v and v.lower() != "nothing" else None) if kind == "close" else None
    json.dump(names, open(f"{out}/names.json", "w"), indent=1)
    print(f"{sum(len(o) for o in order.values())} gripper events named, {bad} without a usable answer -> {out}/names.json")


if __name__ == "__main__":
    main()
