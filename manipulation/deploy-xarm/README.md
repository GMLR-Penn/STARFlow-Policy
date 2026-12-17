# xArm7 Deployment

Runs a QwenStarFlow checkpoint on an xArm7. The model stays in its own process, the policy server. The client owns
the cameras and the arm, and talks to the server over a websocket.

```
ZED 2i (left view) ─┐                                   ┌─ 448x448 RGB x 2, instruction ─►  policy server
GoPro (wrist)      ─┴─► cameras.py ─► client.py ◄───────┴─ 50 x [q1..q7, gripper]       ◄─  (GPU, own env)
                                         │ 100 Hz joint targets, gripper open / close
                                         ▼
                              tracker.py ─► robot.py ─► xArm7 + gripper   (xArm Python SDK, no ROS)
```

No xArm7 checkpoint is released. Train one on your own demonstrations first: see
[Training](../README.md#training) in the manipulation README.

## Installation

**Robot side.** The client needs Python 3.12 with the packages of `requirements.txt`:

```bash
conda activate xarm                  # a Python 3.12 environment for the client
pip install -r requirements.txt
export PYTHONNOUSERSITE=1
```

Two things do not come from pip: `pyzed`, the Python API of the ZED SDK, and `ffmpeg` on the `PATH`, which decodes
the GoPro stream. When the ZED SDK has installed `pyzed` into the per-user site-packages, `cameras.py` finds it
there. No ROS is used.

**GPU side.** The policy server runs in the environment that trains this repository. The repository environment
(`uv sync` at the root) has everything; one made from `manipulation/requirements.txt` needs `websockets` and
`msgpack` on top.

```bash
source ../../.venv/bin/activate
export PYTHONNOUSERSITE=1
```

## Quick Start

Bring the system up in this order, from `deploy-xarm/`. Each step checks one more part before the arm moves under
the policy. `DATA` is the directory of your demonstration dataset.

```bash
# 1. Cameras. Fixed things (table edge, arm base, background) must lie under the red outlines.
python check_cameras.py --reference $DATA/<task>/episodes/<episode>

# 2. Arm path without the model. Nothing should move: every target is the pose the arm reports.
#    The mock server does not look at the pictures; --fake-cameras leaves the cameras closed and sends grey ones.
#    With one camera missing, name it: --fake-cameras wrist
python mock_server.py &
python client.py --instruction test --fake-cameras --max-seconds 10

# 3. Arm path with motion: a recorded demonstration replayed through the client. Clear the table or keep
#    --speed low, and check the motion against the episode's video.
python mock_server.py --episode $DATA/<task>/episodes/<episode> &
python client.py --instruction test --fake-cameras --speed 0.5

# 4. The real server and cameras, simulated arm. Check the latency, and that the first target of every chunk is
#    close to where the arm stands ("first target 0.0xx rad from the arm"). Stop mock_server.py first, or give
#    one of the two another --port. The server runs in its own terminal and environment:
python policy_server.py --checkpoint ../runs/<run>/ckpt-<step>
python client.py --instruction "put the blue cube on the cabinet" --dry-run

# 5. The real thing.
python client.py --instruction "put the blue cube on the cabinet"
```

## Policy Server

```bash
python policy_server.py --checkpoint ../runs/<run>/ckpt-<step>                           # serve on ws://127.0.0.1:8330
python policy_server.py --checkpoint <user>/<repo>/<folder>                              # a checkpoint on the Hugging Face Hub
python policy_server.py --checkpoint ... --episode $DATA/<task>/episodes/<episode>       # check on a demonstration, then exit
python policy_server.py --checkpoint ... --selftest                                      # check against the repository's sampler
```

| Flag | Default | |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `8330` |  |
| `--precision` | `bf16` | 9.5 GiB of GPU memory; `fp32` takes 17 GiB |
| `--denoise-strength` | `1` | strength of the score-based denoising step after sampling; `0` turns it off |
| `--temperature` | `1` | standard deviation of the latent; `0` gives the same chunk for every seed |


## Client Options

**Execution.** A chunk is 50 actions, 0.1 s apart.

* `--mode sync` (default): take pictures, wait for the answer with the arm at rest, execute the first
  `--exec-steps` (25) actions, come to rest, and repeat. With a 0.9 s server, a 14 s demonstration takes 23 s.
* `--mode async`: the next query is sent as soon as the last one is answered, and the arm keeps moving. Consecutive
  chunks are independent samples and can disagree where one takes over from the other.
* `--speed 0.5` stretches every step to 0.2 s. `--seed N` fixes the latents of an episode.
* `--robot-ip` sets the address of the arm's control box, and `--dry-run` simulates the arm.

**Live view.** While `client.py` runs, **http://127.0.0.1:8090** shows the run; the address is printed at start.
`--view-port 0` switches it off. `--view-host 0.0.0.0` lets other computers on the network open it. There is no
password, so anyone who can reach the port sees the cameras.

**Logs.** Every episode is written to `logs/episode_<time>/` (`--log-dir`, `--no-log`):

* `episode.npz`: the reference, commanded and measured joint angles per control tick, and the timing and actions
  of every query.
* `obs/<query>_left.jpg`, `_wrist.jpg`: the pictures that were sent.
* `meta.json`: instruction, seed, why the episode ended, the server's metadata, the arguments.

## Repository Structure
```
client.py                 the robot-side loop: cameras, queries, execution, logs 
policy_server.py          websocket policy server (GPU side) 
mock_server.py            a server without a model, for the bring-up steps 
check_cameras.py          camera placement against a reference episode 
{cameras, robot,
  tracker,kinematics}.py  cameras, arm, trajectory tracking and the table keep-out 
policy_client.py          websocket client of the policy server 
viewer.{py, html}         the live view 
```