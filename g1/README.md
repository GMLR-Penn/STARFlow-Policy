# STARFlow Policy: Unitree G1

Two whole-body policies for the Unitree G1 humanoid. Each outputs 16-step chunks of 29 joint targets at 50 Hz:

* **3-point tracking** follows a reference given only as the future poses of the head and the two wrists.
* **Text → action** turns a sentence into whole-body motion.

Both are trained by behaviour cloning from the [SuperMimic](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)
tracker, which also provides the simulator and the motion data. For the method and the results, see the paper; for
the project as a whole, the [top-level README](../README.md).

## Installation

**1. Submodule.** SuperMimic is a git submodule of this repository, under `thirdparty/SuperMimic-Repro-Sim2Real`.
Clone with `git clone --recursive`, or run `git submodule update --init --recursive` in an existing clone.

**2. Environment.** `uv sync` at the repository root ([Installation](../README.md#installation) in the top-level
README) installs SuperMimic, this package (`starflow_g1`) and Transformers into `.venv`.

Run `uv sync` at the repository root only. Inside the submodule it removes the packages SuperMimic does not list,
this one among them, until the next `uv sync` at the root.

**3. SuperMimic data and tracker.** Follow the SuperMimic README from its data step on: the retargeted BONES-SEED
clips under `data/npz/bones_seed`, and a trained tracker. Its commands run from
`thirdparty/SuperMimic-Repro-Sim2Real`, where `uv run` uses the same `.venv`. The tracker's checkpoints are written
to its `logs/<run>/`, and one of them is the `--ckpt` of the [data step](#data).

**4. Data link.** Link SuperMimic's data folder into `g1/`. From the repository root:

```bash
source .venv/bin/activate
cd g1
ln -s ../thirdparty/SuperMimic-Repro-Sim2Real/data data
```

**All commands below run from `g1/`**

**5. Captioning environment** (text policy only). Caption generation and paraphrasing use vLLM in a separate
environment, which can have its own CUDA and PyTorch versions:

```bash
uv venv --python 3.12 .venv-caption
uv pip install --python .venv-caption/bin/python vllm tyro
```

## Data

The tracker generates the training data: it tracks every reference clip in simulation, with noise and domain
randomization on.

```bash
# one pass over a list of clips; repeat per clip list / shard
MUJOCO_GL=egl python scripts/vla/gen_bc_data.py --ckpt runs/TRACKER/ckpt.pt --clip-list CLIPS_0.txt --out data/vla_bc --tag shard_0
```

* Use a tracker trained with the anchor observation (`--env.anchor-obs`).
* The text policy uses two more passes with perturbations:
  `--out data/vla_bc_aug1 --reset-noise --push-prob 0.5 --seed 7919`, and the same with
  `--out data/vla_bc_aug2 --seed 15838`.

## Training

Both trainers take `--shallow-order`. The commands below pass `FRF`, the setting of the models in the paper; the
default for new runs is `RFR`. Evaluation, resuming and `--init-from` read the order saved in the checkpoint.

### 3-point tracking

```bash
python scripts/vla/make_goal3.py --shard data/vla_bc/shard_0_pass0.pt          # per shard
torchrun --standalone --nproc_per_node 4 scripts/vla/train_vla.py --data-dir data/vla_bc --out runs/g3_flow --shallow-order FRF
```

### Text → action

Build the texts first, then the sequence store, then train:

```bash
# texts: human descriptions, generated captions and paraphrases, segments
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
```



## Evaluation

Both evaluations run the policy in closed loop in the SuperMimic simulator.

### 3-point tracking

```bash
MUJOCO_GL=egl python scripts/vla/eval_goal3.py --ckpt runs/g3_flow/ckpt_0100000.pt --clip-list CLIPS_7.txt --limit 512 --replan 1
```

It prints the fall rate and the 3-point error, and saves them with the per-clip numbers as a JSON file next to the
checkpoint. `--replan N` executes N actions per sampled chunk, and `--score full` or `layerwise` selects how the
denoising score is computed.

### Text → action

```bash
MUJOCO_GL=egl python scripts/vla/seq_rollout.py --ckpt runs/seq_vla/ckpt_0060000.pt --clips CLIP_A CLIP_B \
    --texts "walk forward and turn left" "jump twice" --out runs/seq_vla/rollouts
```

It saves the trajectories, the fall counts (`rollouts.json`) and side-by-side videos to `--out`. Without `--texts`,
each clip's generated caption is used (`--text-source short`, `medium` or `detailed`). `--cfg-scales` sets the
guidance scales and `--replan` the number of actions executed per chunk.

The paper evaluates guidance scales 2 and 3 at seeds 0 and 1, with the short captions of 250 clips. Given a file
with those clip names, one per line:

```bash
mapfile -t clips < eval_clips.txt
for seed in 0 1; do
    MUJOCO_GL=egl python scripts/vla/seq_rollout.py --ckpt runs/seq_vla/ckpt_0060000.pt \
        --clips "${clips[@]}" --text-source short --cfg-scales 2 3 --replan 1 --seconds 8 \
        --seed "$seed" --no-render-video --out "runs/seq_vla/eval_seed${seed}"
done
```