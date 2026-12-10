# TarFlow policies for the Unitree G1 (on SuperMimic)

Two exact-likelihood flow policies that output 16-step chunks of 29 joint targets at 50 Hz:

* **3-point tracking**: follow a reference given only as the future poses of a virtual head point and the two wrists.
* **Text → action**: a sentence in, whole-body motion out, with the policy's own state stream as the only feedback.

Both are behaviour-cloned from the SuperMimic tracker, which serves as the data engine: it tracks every reference clip
in simulation with noise and domain randomization, and the student learns its actions from a reduced observation.

```
starflow_g1/
  model.py        flow blocks (layer, affine head, AF block) and the 3-point policy TarFlowVLA
  goal3.py        the 3-point targets (27-d per frame, in the robot's current pelvis heading frame)
  obs.py          the tracker's observation layout (93-d frame; the first 64 dims = proprio state without the last action)
  data.py         GPU-resident BC windows for the 3-point policy
  seq_model.py    SeqTarFlowVLA: text + state stream + many action chunks in one packed sequence
  seq_data.py     clip store, text sampling, sequence packer, online Qwen3 text encoder
scripts/vla/
  gen_bc_data.py  tracker rollouts -> BC shards            make_goal3.py       3-point table per shard
  train_vla.py    train the 3-point policy                 eval_goal3.py       closed-loop 3-point evaluation
  build_seq_store.py  shards -> memory-mapped store        train_seq_vla.py    train the text policy
  seq_rollout.py  closed-loop text -> action + videos      render.py           side-by-side MuJoCo videos
scripts/text/     human descriptions + measured motion facts -> generated captions, paraphrases, segment table
```

## Install

SuperMimic is a git submodule of this repository:
[`thirdparty/SuperMimic-Repro-Sim2Real`](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)
at commit `f8f60d7`. Clone with `git clone --recursive`, or run `git submodule update --init --recursive` in an
existing clone. The policies use its simulator, motion library, tracker and `scripts/render_video.py`; the model files
themselves need only PyTorch.

First set SuperMimic up inside the submodule, following its README: the environment (`uv sync`), the retargeted
BONES-SEED clips under `data/npz/bones_seed`, and a trained tracker. Its commands run from
`thirdparty/SuperMimic-Repro-Sim2Real`; the tracker's checkpoints are written to its `logs/<run>/`, and one of them is
the `--ckpt` of the data step below.

Then add this package to that environment, with Transformers for the frozen Qwen3 encoder of the text policy, and link
SuperMimic's data folder into `g1/`. From the repository root:

```bash
uv pip install --python thirdparty/SuperMimic-Repro-Sim2Real/.venv/bin/python -e g1 'transformers~=4.57.0'
source thirdparty/SuperMimic-Repro-Sim2Real/.venv/bin/activate
cd g1
ln -s ../thirdparty/SuperMimic-Repro-Sim2Real/data data
```

All commands below run from `g1/`. `uv sync` and `uv run` inside the submodule bring its environment back to
SuperMimic's lock file: `uv sync` removes this package and Transformers, and `uv run` restores the pinned
`huggingface-hub`, which is newer than Transformers 4.57 accepts. Repeat the first line after either, or run
SuperMimic's commands with `uv run --no-sync`.

Caption generation and paraphrasing run in a separate vLLM environment, which can use its own CUDA and PyTorch versions.

```bash
uv venv --python 3.12 .venv-caption
uv pip install --python .venv-caption/bin/python vllm tyro
```

## Data: the tracker as the data engine

```bash
# one pass of the tracker over a list of clips (noise + domain randomization on); repeat per clip list / shard
MUJOCO_GL=egl python scripts/vla/gen_bc_data.py --ckpt runs/TRACKER/ckpt.pt --clip-list CLIPS_0.txt --out data/vla_bc --tag shard_0
```

Each step stores the newest 93-d observation frame, the tracker's clean action, and the robot's pelvis pose. Use a
tracker trained with the anchor observation (`--env.anchor-obs`): it does not drift from the reference, and neither
does its student. For the text policy, two more passes with perturbations widen the state coverage:
`--out data/vla_bc_aug1 --reset-noise --push-prob 0.5 --seed 7919` (and `aug2` with `--seed 15838`).

## Shallow scan order

Both trainers default to `RFR` after the forward deep block on fresh runs. Each letter gives the temporal scan
of one shallow block in sampling order. Training visits those same blocks in reverse layer order. The commands
below specify `--shallow-order FRF` for the reported models. Evaluation, resume and `--init-from` use the saved
order, including the original order for checkpoints that predate the option.

## 3-point tracking

The condition is the reference's head / left-wrist / right-wrist targets (position + 6D orientation) for the next 16
frames, expressed in the robot's **current** pelvis heading frame, so it carries where the reference goes relative to
the robot. The observation history is 10 frames **without the previous action** (`obs_action_frames 0`): with past
actions in the input the policy copies them and open-loop execution degrades.

```bash
python scripts/vla/make_goal3.py --shard data/vla_bc/shard_0_pass0.pt          # per shard
torchrun --standalone --nproc_per_node 4 scripts/vla/train_vla.py --data-dir data/vla_bc --out runs/g3_flow --shallow-order FRF
MUJOCO_GL=egl python scripts/vla/eval_goal3.py --ckpt runs/g3_flow/ckpt_0100000.pt --clip-list CLIPS_7.txt --limit 512 --replan 1
```

Reported model: hidden 1024, shallow 3 × 2, deep 8 layers (177M parameters), sigma 0.1, lr 2e-4,
100k steps at 4 GPUs × 512 windows, EMA weights. `eval_goal3.py` reports the fall rate and the 3-point error in the
body's own heading frame and in the world frame; `--replan N` executes N actions per sampled chunk, `--score layerwise`
switches the score computation.

At control step `t`, the policy receives reference frames `t+1` through `t+16`, clamped to the clip end as in
training. After executing the next action, the evaluator compares the robot with frame `t+1` and checks for a fall
against the upright reference at that same frame. Position and yaw errors average the steps strictly before a fall,
then weight each clip with measured steps equally. The JSON records each clip's step count and the frame convention.
The paper reports historical results on the first 512 training clips in its BONES-SEED shard 7. To repeat that
selection, supply the original ordered clip list. The archive does not include that list or scores from a rerun with
the corrected frame alignment.

## Text → action

One packed sequence holds 8 clips: `[8 text slots × 208 tokens | 2048 state tokens | 240 chunks × 16 action tokens]`.
A state token sees its clip's text and the earlier states; a chunk planned at step t sees the text, states `s_0..s_t`
and its own earlier tokens; chunks do not see each other (flex-attention mask). There are no past actions in the
context. Half of the units are whole clips (from frame 0, with a whole-clip description), half are single temporal
segments with their own text. Texts: human descriptions (25 %) and generated short / medium / detailed captions
(15 / 20 / 40 %), a duration hint on half of them, 10 % dropped for guidance. The text encoder is a frozen Qwen3-0.6B.
For a fresh run, the trainer first splits by motion name, then estimates state and action normalization from frames in
the training split. Resuming or initializing from a checkpoint reuses the normalization saved with its weights.

```bash
# texts
python scripts/text/build_text_table.py --meta-dir data/raw/bones_seed/metadata --out data/text/texts.pt
python scripts/text/motion_facts.py --out data/text/facts_0.json --part 0 --parts 16         # CPU, per part
.venv-caption/bin/python scripts/text/caption.py --facts data/text/facts_0.json --out data/text/captions_0.json   # per part
python scripts/text/merge_captions.py captions --facts "data/text/facts_*.json" --parts "data/text/captions_*.json" --out data/text/captions.json
.venv-caption/bin/python scripts/text/paraphrase.py --captions data/text/captions.json --part 0 --parts 16 --out data/text/para_0.json
python scripts/text/merge_captions.py paraphrases --parts "data/text/para_*.json" --out data/text/paraphrases.json
python scripts/text/build_segment_table.py --out data/text/segments.pt
# policy
python scripts/vla/build_seq_store.py --dirs data/vla_bc data/vla_bc_aug1 data/vla_bc_aug2 --out data/seq_store
torchrun --standalone --nproc_per_node 8 scripts/vla/train_seq_vla.py --store-dir data/seq_store --out runs/seq_vla --shallow-order FRF
MUJOCO_GL=egl python scripts/vla/seq_rollout.py --ckpt runs/seq_vla/ckpt_0060000.pt --clips CLIP_A CLIP_B \
    --texts "walk forward and turn left" "jump twice" --out runs/seq_vla/rollouts
```

Reported model: hidden 1536, shallow 3 × 2, deep 12 layers (512M parameters), sigma 0.1, lr 2e-4,
8 GPUs × 4 packed sequences. The captions are grounded: `motion_facts.py` measures travel, turns, jumps, crouches, kicks
and hand motion from the reference, and the language model may only use the human descriptions and these observations.
The reported model was trained in two stages: the first 20k steps of a whole-clip run on the un-augmented pass
(`--shallow-order FRF --steps 100000 --p-segment 0 --max-steps 750 --text-len 96`, stopped at 20k), then 60k steps
with `--init-from` that checkpoint, retaining `FRF` with a fresh optimizer and schedule. In closed loop the policy
replans every step (`--replan 1`).

The paper evaluates guidance scales 2 and 3 at seeds 0 and 1 using the generated short captions for 250 clips
(200 training clips and 50 clips with held-out motion names). Given a file containing those clip names, one per line,
the following Bash commands save the trajectories and fall counts in separate directories for each seed.

```bash
mapfile -t clips < eval_clips.txt
for seed in 0 1; do
    MUJOCO_GL=egl python scripts/vla/seq_rollout.py --ckpt runs/seq_vla/ckpt_0060000.pt \
        --clips "${clips[@]}" --text-source short --cfg-scales 2 3 --replan 1 --seconds 8 \
        --seed "$seed" --no-render-video --out "runs/seq_vla/eval_seed${seed}"
done
```

The exact evaluation manifest, TMR retrieval pipeline and blinded video-judge pipeline are not included here.

## Sampling options

`TarFlowVLA.sample(..., cfg_scale, denoise, score)` and `SeqTarFlowVLA.sample_chunk(..., cfg_scale, denoise, score)`:
temperature 1, optional guidance, one score-denoising step with `score="full"` (default) or `"layerwise"` (see the
top-level README; no guidance in that mode). Run the sampler in float32.
