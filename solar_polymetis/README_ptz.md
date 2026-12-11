# solar_polymetis PTZ variant: OBSBOT camera on monometis

`collect_data_ptz.py` and `rollout_policy_ptz.py` are the **OBSBOT PTZ camera** versions of `collect_data.py` and `rollout_policy.py`. The OBSBOT Tiny 2 Lite replaces the RealSense. The camera's **pan, tilt and zoom** become **3 extra action dims and 3 extra state dims**, and the arm runs on polymetis exactly as in the non-PTZ scripts.

It's the polymetis counterpart of the deoxys PTZ variant in `~/Project/solar` (see `~/Project/solar/README_ptz.md`). Both share the same PTZ code, data format, training config and checkpoints.

```
solar_polymetis/
  collect_data_ptz.py          teleop data collection with the PTZ camera
  rollout_policy_ptz.py        policy rollout + eval with the PTZ camera
  real_env_polymetis_ptz.py    RealEnvPTZ (polymetis robot + PTZ camera) and the --ptz-* options
  policy.py                    (changed) runner now passes ptz_state etc. to the policy, see below

~/Project/solar/solar/panda_env/real_world/
  ptz_env.py                   PTZ env logic shared by deoxys + polymetis (PTZEnvMixin, keys, policy inputs)
  ptz_camera.py                PTZCamera (OBSBOT video capture/recording) + PTZClient (ZMQ)
~/Project/PTZ-Camera/PTZ-Camera/pyobsbot/
  ptz_server.py                pan/tilt/zoom server (the OBSBOT SDK only runs in Docker on this PC)
```

---

## 1. Processes

| Where | What | Env |
|---|---|---|
| NUC | `launch_robot.sh` (:50051), `launch_gripper.sh` (:50052), as for the non-PTZ scripts | `robo` (cpu) |
| Workstation, Docker | `pyobsbot/ptz_server.py`: commands on :5570, state on :5571 | image `pyobsbot-runtime` |
| Workstation | `collect_data_ptz.py` / `rollout_policy_ptz.py` | `robo` |
| Workstation, optional | `policy_server.py` on **:5580** (only with `--policy-server`) | any, incl. `robo` |

**Port clash:** `policy_server.py` and `rollout_policy.py` default to `tcp://127.0.0.1:5570`, which is the PTZ server's command port. With the PTZ camera, run the policy server on another port, e.g. `--bind tcp://127.0.0.1:5580`.

`robo` reads `solar` through the `.pth` file from the main README, and already has OpenCV 4.9 and pyzmq. The host's `ffmpeg` (with libx264) writes the full-resolution video. For in-process policies, `robo` also needs the policy's model libraries, which were installed on 2026-12-11:

```bash
conda activate robo
pip install diffusers==0.11.1 einops==0.4.1 huggingface_hub==0.10.0   # same versions as the deoxys env
```

Pin `huggingface_hub`: newer versions removed an API that diffusers 0.11.1 uses. This only adds packages. Nothing polymetis depends on is changed. Undo with `pip uninstall diffusers einops huggingface_hub regex`.

---

## 2. Data collection

```bash
# Terminal 1: PTZ server (leave running)
cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py

# Terminal 2: collector
conda activate robo
cd ~/monometis
python solar_polymetis/collect_data_ptz.py --output-dir data/ptz_task --tactile-sensor none
python solar_polymetis/collect_data_ptz.py --output-dir data/ptz_task --tactile-sensor gelsight
python solar_polymetis/collect_data_ptz.py --output-dir data/ptz_task --tactile-sensor none --ptz-init 10,15,1.2
```

Close any `ffplay` window, `pyobsbot/control.py` session or OBSBOT Center first: only one program can stream the camera.

| Key | Action |
|---|---|
| `a` | Start recording. Refused if tactile or PTZ state isn't fresh. |
| `y` / `n` | Save as success / failure. The robot resets and the camera returns to `--ptz-init`. |
| `Backspace` / `c` | Delete the running episode, otherwise the last saved one |
| `z` | Zero GelSight |
| `q` | Quit |
| hold `space` | Stage counter |
| hold `←` / `→` | Pan camera left / right (30°/s) |
| hold `↑` / `↓` | Tilt camera up / down (20°/s) |
| hold `=` / `-` | Zoom in / out (0.5/s) |
| `h` | Camera target back to `--ptz-init` |
| SpaceMouse | Arm. Left button = close gripper. Right button = reset (as in `collect_data.py`). |

A **"PTZ camera"** window shows `camera_0` with the target and measured pan/tilt/zoom. The overlay is green when PTZ state is fresh, red when stale. `--no-windows` and `--meshcat` work as before. Meshcat shows the robot, the PTZ image panel and the GelSight panel, with no point cloud since the PTZ camera has no depth.

All robot options (`--robot-ip`, `--translation-scale`, `--interp-time`, ...) and tactile options are the same as `collect_data.py`. `--no-camera` doesn't apply. PTZ options:

| Option | Default | Meaning |
|---|---|---|
| `--ptz-init` | `0,0,1` | Camera pan,tilt,zoom at start and after each reset |
| `--ptz-no-reset` | off | Leave the camera where it is after an episode |
| `--ptz-pan-speed` / `--ptz-tilt-speed` / `--ptz-zoom-speed` | `30` / `20` / `0.5` | Rates while a key is held |
| `--ptz-zoom-max` | `2.0` | Tiny 2 Lite: 2.0, Tiny 2: 4.0 |
| `--obs-resolution` | `640x360` | `camera_0` size stored in the replay buffer |
| `--ptz-capture` / `--ptz-fps` | `1920x1080` / `30` | Full-res video |
| `--video-crf` | `21` | H.264 quality of the full-res video |
| `--ptz-device` | `auto` | V4L2 index or `/dev/videoN`. `auto` finds the OBSBOT by name. The number changes on replug. |
| `--ptz-cmd-endpoint` / `--ptz-state-endpoint` | `:5570` / `:5571` | PTZ server |
| `--ptz-stale-seconds` | `0.5` | Older PTZ state counts as lost |

### Saved data

```
replay_buffer.zarr/data/
  action               (T, 10)  robot 7 [dx,dy,dz, drx,dry,dyaw, gripper] + ptz target pan, tilt, zoom
  camera_0             (T, 360, 640, 3) uint8 RGB from the OBSBOT
  ptz_state            (T, 3)   measured pan (deg, + left), tilt (deg, + down), zoom
  ptz_timestamp        (T,)     unix time of the PTZ reading
  robot_eef_pose       (T, 16)  robot_joint (T, 7)  robot_joint_vel (T, 7)  robot_gripper_width (T, 1)
  stage, timestamp, tactile_* / dmtac_*
replay_buffer.zarr/meta/episode_success
videos/<ep>/0.mp4                 full-res OBSBOT video (1920x1080, H.264)
videos_timestamps/<ep>/0.npy      capture time of every MP4 frame
videos_tactile/<ep>/gelsight.mp4  if GelSight
```

This is the deoxys PTZ format plus polymetis' `robot_joint_vel` and `robot_gripper_width`. There's no `depth_0`. Use a new `--output-dir`: the collector refuses to append to data with a different action size, image size or tactile setup.

---

## 3. Training

Use the PTZ training config from `~/Project/solar` unchanged. It reads polymetis PTZ data as is:

```bash
conda activate disasm        # numba is broken in deoxys; see ~/Project/solar/README_ptz.md, section 11c
cd ~/Project/solar/third_party/diffusion_policy
python train.py --config-name=train_diffusion_unet_real_ptz_workspace \
    task.dataset_path=/home/zhiyuan/monometis/data/ptz_task
```

Inputs are `camera_0` (180×320), `robot_eef_pos`, `robot_eef_quat` and `ptz_state`. The output is the 10-D action. By default only success episodes are used. To also give the policy the gripper width (polymetis data only), add to `shape_meta.obs` in `task/real_ptz_image.yaml`:

```yaml
    robot_gripper_width: {shape: [1], type: low_dim}
```

The dataset and rollout pass it through like any other low-dim key.

---

## 4. Policy rollout

One process, in the `robo` env (plus the PTZ camera server, which is always needed because the OBSBOT SDK only runs in Docker on this PC):

```bash
# Terminal 1: PTZ server (as above)
# Terminal 2: rollout
conda activate robo
cd ~/monometis
python solar_polymetis/rollout_policy_ptz.py -i path/to/latest.ckpt --output data/eval_ptz_task --auto-record
```

No `deoxys` env and no policy server are needed. `-i` loads the checkpoint in-process with `portable_ckpt.py` (section 5). On the RTX 3080 one 8-action chunk takes about 80 ms (20 DDIM steps), and the first call about 2.5 s (CUDA start-up, done during the warm-up).

`--policy-server` still works if you want the policy in another process or on another machine. Run `policy_server.py` in any env that has diffusion_policy, `robo` included. The PTZ server owns ports 5570/5571, so bind the policy server elsewhere, e.g. `--bind tcp://127.0.0.1:5580`.

| Key | Action |
|---|---|
| `b` | Start / restart the policy (with `--auto-record`, also starts recording). Refused if PTZ state is stale. |
| `h` | Human control: SpaceMouse + camera keys. The camera target continues from where the camera is. |
| `p` | Pause (hold pose and camera) |
| `a` | Start recording |
| `y` / `n` | Save as success / failure, then reset robot + camera |
| `c` | Discard the episode, then reset |
| `r` | Reset robot + camera |
| `v` | Camera target to `--ptz-init` (human / paused mode) |
| arrows, `=` / `-` | Pan/tilt, zoom (human mode) |
| `q` | Quit |

Keys match `rollout_policy.py`. Camera home is `v` because `p` is pause there. (In the deoxys `panda_inference_dp_ptz.py` it's `p`, since that script has no pause.)

At startup the script:
- prints the policy's action size (10, or 7 for a policy trained without camera actions; the camera is then held at `--ptz-init`),
- checks that every input the policy needs exists (it exits with the missing keys otherwise),
- runs one warm-up prediction.

`--ptz-mode fixed` ignores the policy's camera outputs and holds `--ptz-init`, for ablations. `--action-horizon`, `--max-steps` and `--auto-record` work as in `rollout_policy.py`. Eval episodes are saved in the training format with success labels.

---

## 5. Changes to shared code

- **`solar_polymetis/portable_ckpt.py` (new), used by `policy.py` and both rollout scripts.** Checkpoints are written by the training env (omegaconf 2.3). `robo` pins omegaconf 2.0 / hydra 1.0 for polymetis, which can't use the pickled config (`TypeError: issubclass() arg 1 must be a class`) or resolve DP's nested `${eval:'${a}+${b}'}`. That's why in-process `-i` didn't work and rollouts needed `policy_server.py` in `deoxys`. `portable_ckpt` unpickles the config into plain dicts, resolves the interpolations itself, builds the policy from `cfg.policy` (no hydra, no training workspace, so no wandb / numba / datasets), and loads the EMA (or model) weights.
  - Checked against diffusion_policy's own workspace loader on the same checkpoint: all 241 weights identical (max difference 0.0), and the same input and seed give the same actions up to 1.9e-6 (torch 2.0 vs 2.5 rounding).
  - The non-PTZ `rollout_policy.py -i` uses the same loader now.

- **`solar_polymetis/policy.py`:** `DiffusionPolicyRunner.predict` now builds the policy inputs with `ptz_env.build_policy_obs` instead of `get_real_obs_dict`. Previously, low-dim keys other than `robot_eef_pose` (e.g. `ptz_state`, `robot_gripper_width`) were silently dropped, so a PTZ policy would fail on its first prediction. Images and `robot_eef_pose` are handled by `get_real_obs_dict` as before. For a shape_meta without extra keys the inputs are identical, so existing policies and `rollout_policy.py` behave the same. This also applies to `policy_server.py`, which uses the same runner.
- **`~/Project/solar`:** the PTZ env logic moved from `real_env_ptz.py` into `ptz_env.py` (no deoxys import), so this variant can use it in `robo`. The deoxys scripts import it from there and work as before.
- **Steps without an action:** when recording runs while nothing commands the robot (`a` pressed before `b`, paused policy, SpaceMouse reset button), the solar action recorder stores zeros (or copies of old rows) for those steps. For the camera that would record pan 0 / tilt 0 / **zoom 0**. The PTZ env now fills the camera part of such steps with the target actually in force (the held target before the first action, the last command after). The robot part keeps the existing behaviour. This applies to both variants.

---

## 6. Tested

Without the real arm, using the PyBullet polymetis sim (`launch_sim.py`, `--robot-ip 127.0.0.1 --robot-port 50061 --no-gripper`), the real OBSBOT camera and PTZ server, and scripted keys / SpaceMouse:

- **Collection:** 3 episodes (success, failure, discarded). The zarr had `action (T,10)`, `camera_0 (T,360,640,3)`, `ptz_state`, plus `robot_joint_vel` / `robot_gripper_width`. The sim arm moved (eef x 0.533 → 0.650 m). Holding ← for 2 s moved the pan target 0 → 60° (measured 59.8°), holding `=` for 1.5 s took zoom 1.0 → 1.75, and holding ↑ for 1 s gave tilt −20°. The discarded episode's videos were removed.
- **Training** on that data with `train_diffusion_unet_real_ptz_workspace` (3 epochs, `disasm`).
- **Rollout, single process:** `rollout_policy_ptz.py -i <ckpt>` in `robo`, with no policy server and no `deoxys` process. The checkpoint was trained in `disasm`. It checked inputs, predicted `(8, 10)` chunks, drove the camera and sim arm, and saved the labelled episode.
- **Rollout via** `policy_server.py` (`deoxys`, port 5580) → `rollout_policy_ptz.py` (`robo`): inputs `camera_0, ptz_state, robot_eef_pos, robot_eef_quat`, warm-up prediction `(8, 10)`. The policy's pan targets drove the real camera and its arm actions drove the sim arm, and the episode was saved with its label. Steps recorded before `b` hold the start pose (0, 0, 1).
- **The deoxys PTZ inference test** still passes after the refactor.

Not tested: the real Franka and gripper, a real SpaceMouse / keyboard, and a policy trained on real demonstrations. Start with a short teleop session.
