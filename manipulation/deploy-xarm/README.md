# deploy-xarm: the robot side

Runs a starflow-policy checkpoint on the xArm7. The model stays in its own process (the policy
server); this client owns the cameras and the arm and talks to the server over a websocket.

```
ZED 2i (left view) ─┐                                   ┌─ 448x448 RGB x 2, instruction ─►  policy server
GoPro (wrist)      ─┴─► cameras.py ─► client.py ◄───────┴─ 50 x [q1..q7, gripper]       ◄─  (GPU, own env)
                                         │ 100 Hz joint targets, gripper open / close
                                         ▼
                              tracker.py ─► robot.py ─► xArm7 + gripper   (xArm Python SDK, no ROS)
```

## Setup

```bash
conda activate xarm          # Python 3.12; xarm-python-sdk, numpy, opencv; websockets and msgpack were added for this
export PYTHONNOUSERSITE=1
```

`requirements.txt` lists what the client imports. `pyzed` only exists in `~/.local` (where the ZED
SDK installed it); `cameras.py` appends that directory to the import path when it is not on it.
`ffmpeg` decodes the GoPro stream. No ROS/ROS2 used.

The policy server runs in the environment that trains this repository, with two more packages:

```bash
conda activate nfvla         # Python 3.13; torch, transformers, peft
export PYTHONNOUSERSITE=1
pip install websockets msgpack
```

## Bring-up, in this order

```bash
cd deploy-xarm
DATA=/data/nf_vla/hf_upload/xarm7-teleop-cube-tasks

# 1. Cameras. Fixed things (table edge, arm base, background) must lie under the red outlines.
python check_cameras.py --reference $DATA/task5_cube_to_plate_close_drawer/episodes/traj_20261115_235515

# 2. Arm path without the model, nothing should move: every target is the pose the arm reports.
#    The mock server does not look at the pictures. --fake-cameras leaves the cameras closed and sends grey
#    pictures (which is also all the live view then shows); without it they are opened and shown as usual.
#    With one camera missing, name it: --fake-cameras wrist
python mock_server.py &
python client.py --instruction test --fake-cameras --max-seconds 10

# 3. Arm path with motion: a recorded demonstration replayed through the client (no objects needed;
#    clear the table or keep --speed low). Check the motion against the episode's video.
python mock_server.py --episode $DATA/task4_cube_onto_cabinet/episodes/traj_20261115_203851 &
python client.py --instruction test --fake-cameras --speed 0.5

# 4. The real server and cameras, simulated arm: latency, and whether the first target of every
#    chunk is close to where the arm stands ("first target 0.0xx rad from the arm").
#    The server, in its own terminal and environment (see "The policy server"); stop mock_server.py
#    first, or give one of the two another --port:
python policy_server.py --checkpoint ../runs/<run>/ckpt-<step>
python client.py --instruction "put the blue cube on the cabinet" --dry-run

# 5. The real thing.
python client.py --instruction "put the blue cube on the cabinet"
```


## Live view

While `client.py` runs, **http://127.0.0.1:8090** shows the run (the address is printed at start).

`--view-port 0` switches it off. `--view-host 0.0.0.0` lets other computers on the network open it
(`http://<this computer>:8090`); there is no password, so anyone who can reach the port sees the cameras.

## Execution

A chunk is 50 actions 0.1 s apart. With the pictures taken at `t0`, joint target `i` is due at
`t0 + (i + 1) * 0.1 s` and gripper command `i` is issued at `t0 + i * 0.1 s`: the alignment of
`scripts/prepare_xarm7.py` (`action[k] = [q[k + 1], gripper_desired[k]]`). The gripper command is
binary, as the normaliser returns it: 1 opens fully, 0 closes fully.

* `--mode sync` (default). Pictures, wait for the answer with the arm at rest, follow the chunk up to
  action `--exec-steps` (25), come to rest, wait `--settle` (0.3 s), pictures again. The arm speeds up
  and slows down *along the chunk* over `--ramp` (0.3 s) each, so it neither jumps to full speed nor
  overshoots a target and returns; the slow-down carries it 1.5 steps past `--exec-steps`. With a
  0.9 s server, a 14 s demonstration takes 23 s.
* `--mode async`. The next query is sent when the last one is answered; the arm keeps moving. A chunk
  is placed at the time its left picture arrived, so with 0.9 s latency it takes over at its step 9.
  Consecutive chunks are independent samples and can disagree at the hand-over; the tracker turns the
  jump into a catch-up within the speed and acceleration limits. The pictures show a moving arm, and
  the wrist picture is about 0.15 s older than the left one (camera to computer 0.07 - 0.09 s,
  decoder 0.07 s); in the dataset the two are within 17 ms.

`--speed 0.5` stretches every step to 0.2 s. `--seed N` fixes the latents: query `q` of an episode
sends `seed * 1000 + q`, the next episode `N + 1`.


## The policy server

```bash
python policy_server.py --checkpoint ../runs/<run>/ckpt-<step>                           # serve on ws://127.0.0.1:8330
python policy_server.py --checkpoint <user>/<repo>/<folder>                              # a checkpoint on the Hugging Face Hub
python policy_server.py --checkpoint ... --episode $DATA/<task>/episodes/<episode>       # check on a demonstration, then exit
python policy_server.py --checkpoint ... --selftest                                      # check against the repository's sampler
```

Per query, `policy_server.py`:

1. takes the two pictures through the test-time image path of training. No JPEG round trip as on RoboTwin: the
   demonstrations' frames come from video, and the client sends its frames uncompressed;
2. sample `z ~ N(0, I)` and inverts the flow.
3. Tweedie denoising. `--denoise-strength 0` switches the step off;
4. un-normalises with the checkpoint's `norm_stats.json`.


Measured on RTX PRO 5000, 24 GB (laptop):

| | |
|---|---|
| start | 20 - 45 s; about 18 GB of host memory while the model is put together |
| GPU memory | 9.5 GiB (`--precision bf16`, default), 17 GiB (`fp32`) |
| time | 1.2 s: prompt and pictures 0.05, 50 sampling steps 1.1, score step 0.06 |


## Logs

`logs/episode_<time>/` per episode (`--log-dir`, `--no-log`):

* `episode.npz`: per control tick `t`, `q_reference`, `q_command`, `q_measured`, `gripper_open`,
  `floor_hold`; per query `query_seed`, `query_step`, `query_t_request / _t_left / _t_wrist /
  _t_reply`, `query_t0` (where its chunk was placed) and `query_actions`.
* `obs/<query>_left.jpg`, `_wrist.jpg`: the pictures that were sent.
* `meta.json`: instruction, seed, why it ended, the server's metadata and per-query answers, the arguments.

