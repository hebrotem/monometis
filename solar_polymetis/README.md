# solar_polymetis: your solar data collection and rollout on monometis

This is a port of `~/Project/solar/panda_data_collect_mini.py` (and of
`panda_inference_dp_mini.py` for rollout) from **deoxys** to **polymetis/monometis**.
Only the robot backend is new. The cameras, GelSight/DM-Tac, keyboard controls,
zarr replay buffer, success labels and video layout are reused from `solar`
unchanged, so new data loads with your existing training code.

```
solar_polymetis/
  collect_data.py       teleop data collection   (was panda_data_collect_mini.py)
  rollout_policy.py     policy rollout + eval    (was panda_inference_dp_mini.py)
  policy_server.py      serves a diffusion_policy checkpoint over ZeroMQ
  policy.py             in-process / remote policy wrappers
  polymetis_panda.py    LowLevelPanda drop-in on polymetis (replaces the deoxys one)
  real_env_polymetis.py RealEnv (copy of real_env_mini.py, robot swapped)
  common.py             shared CLI args + TactileRealEnv (with DM-Tac)
  spacemouse.py         SpaceMouse + input2action vendored from deoxys (same scaling)
  dmtac.py              DM-Tac receiver (unchanged)
  launch_sim.py         local PyBullet robot server for dry runs
  meshcat_viewer.py     browser 3D viewer (--meshcat)
  collect_data_ptz.py   / rollout_policy_ptz.py / real_env_polymetis_ptz.py
                        OBSBOT PTZ camera variant (pan/tilt/zoom as extra action + state), see README_ptz.md
```

## Machines

| Machine | Runs | Env |
|---|---|---|
| NUC `192.168.50.129` (RT kernel, connected to the Franka `172.16.1.2`) | polymetis robot + gripper servers | `robo` (cpu), built with `-DBUILD_FRANKA=ON` |
| Workstation (this PC, RTX 3080) | cameras, GelSight, SpaceMouse, the scripts here | `robo` (gpu) |
| Workstation, optional | `policy_server.py` | any env where your policy loads, e.g. `deoxys` |

## 1. Install

### Workstation (already done on this PC)

```bash
cd ~/monometis
mamba env create -f polymetis/environment.yml -n robo
conda activate robo

# torch's cmake needs a CUDA toolkit that matches pytorch-cuda=11.8
export CUDA_HOME=/usr/local/cuda-11.8 CUDACXX=/usr/local/cuda-11.8/bin/nvcc PATH=/usr/local/cuda-11.8/bin:$PATH
mkdir -p polymetis/build && cd polymetis/build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
make -j8
cd ../..
pip install -e ./polymetis

# solar runtime deps (pinned to the versions in your deoxys env)
pip install numpy==1.26.4 zarr==2.18.2 numcodecs==0.12.1 pynput==1.7.6 hidapi==0.14.0.post4 \
    opencv-python==4.9.0.80 pyrealsense2==2.51.1.4348 pyzmq==26.2.1 threadpoolctl==3.5.0 \
    atomics==1.0.2 imagecodecs==2022.9.26 dill==0.3.5.1
# PyAV: do NOT use the prebuilt wheels (11+). Their bundled FFmpeg/X libraries clash with
# opencv-python and make cv2.imshow hang at 100% CPU (the main loop freezes, SpaceMouse
# appears dead). Build 10.0.0 against the system FFmpeg 4.2 instead:
sudo apt install libavformat-dev libavcodec-dev libavdevice-dev libavfilter-dev libswscale-dev libswresample-dev patchelf
pip install "cython<3" wheel
SYS=/usr/lib/x86_64-linux-gnu
PKG_CONFIG_PATH=$SYS/pkgconfig PKG_CONFIG_LIBDIR=$SYS/pkgconfig \
  pip install --no-cache-dir --no-binary av --no-build-isolation av==10.0.0
# the conda python puts $CONDA_PREFIX/lib first in RPATH, where the env's ffmpeg 4.3 lives;
# it is broken (needs libopenh264.so.5), so point av at the system libraries:
for f in $(find $(python -c 'import av,os;print(os.path.dirname(av.__file__))') -name '*.so'); do
  patchelf --set-rpath $SYS $f; done
python -c "import av; print(av.__version__, av.library_versions['libavformat'])"   # 10.0.0 (58, 29, 100)

# make `solar` and `solar_polymetis` importable (solar is a namespace package,
# so `pip install -e` of it installs nothing)
SP=$(python -c 'import site; print(site.getsitepackages()[0])')
echo ~/Project/solar  > $SP/solar_project.pth
echo ~/monometis      > $SP/monometis_solar_polymetis.pth
```

Note: the `polymetis/build` directory that was in this checkout came from the NUC
(`/home/marslab/...` paths) and could not be used here. It was moved to
`polymetis/build_nuc_copy`, not deleted.

### NUC

Follow the "On NUC" section of the top-level README (cpu env, `build_libfranka.sh`,
`cmake -DBUILD_FRANKA=ON`). Your local launcher config already points at your
robot and network:

- `launcher/conf/robot_client/franka_oncorr_hardware.yaml`: `robot_ip: 172.16.1.2` (must match the arm; `172.18.1.2` was wrong)
- `launcher/conf/robot_launch.yaml`, `gripper_launch.yaml`: `ip: 192.168.50.129`

## 2. Every session

On the NUC (two terminals):

```bash
cd ~/monometis/launcher; conda activate robo; ./launch_robot.sh     # :50051
cd ~/monometis/launcher; conda activate robo; ./launch_gripper.sh   # :50052
```

On the workstation:

```bash
conda activate robo
cd ~/monometis
```

If the Franka has a reflex error, unlock and clear it in Desk, then restart `launch_robot.sh`.
The robot process restarts its impedance controller by itself once the server is back.

## 3. Data collection

```bash
python solar_polymetis/collect_data.py --output-dir data/my_task            # GelSight (default)
python solar_polymetis/collect_data.py --output-dir data/my_task --tactile-sensor dmtac
python solar_polymetis/collect_data.py --output-dir data/my_task --tactile-sensor none
```

### Without any sensors (robot state only)

```bash
python solar_polymetis/collect_data.py --output-dir data/my_task_state --no-camera --tactile-sensor none
```

`--no-camera` skips the RealSense entirely (none needs to be plugged in), and observations
are timed from the robot clock. The zarr then holds only `action`, `stage`, `timestamp`,
`robot_eef_pose`, `robot_joint`, `robot_joint_vel` and `robot_gripper_width`. The
`--no-camera` and `--tactile-sensor` flags work the same way in `rollout_policy.py`. For
a state-only policy, the policy's `shape_meta` should list only low-dim keys
(e.g. `robot_eef_pose`).

The keys are the same as before:

| key | action |
|---|---|
| `a` | start recording |
| `y` / `n` | save as success / failure (robot then resets) |
| `Backspace` / `c` | delete the running episode, otherwise the last saved one |
| `z` | zero GelSight (do not touch the gel) |
| `q` | quit |
| hold `space` | stage counter, saved as `stage` |
| SpaceMouse | move. Left button = close gripper. Right button = reset robot (while recording: pauses teleop until you end the episode) |

The old deoxys flags `--interface-cfg` and `--controller-type` are replaced by:

| flag | default | meaning |
|---|---|---|
| `--robot-ip / --robot-port` | `192.168.50.129 / 50051` | polymetis robot server |
| `--gripper-ip / --gripper-port` | same IP `/ 50052` | gripper server (`--no-gripper` to skip) |
| `--translation-scale` | `0.05` | m per unit action (deoxys `action_scale.translation`) |
| `--rotation-scale` | `3.5` | rad per unit yaw action (your `osc-yaw-controller.yml`) |
| `--max-pos-step / --max-yaw-step` | `0.05 / 0.2` | safety clamp per action |
| `--interp-time` | `0.05` | s to interpolate to each new goal |
| `--control-hz` | `100` | robot process rate (state + target updates) |
| `--reset-joints` | deoxys reset pose | 7 joint angles for the reset |

### Output format

The output has the same `replay_buffer.zarr`, `videos/<ep>/0.mp4`,
`videos_tactile/<ep>/gelsight.mp4` and `meta/episode_success` as before.

| key | shape | note |
|---|---|---|
| `action` | (T, 7) | same as deoxys: `[dx,dy,dz, drx,dry,dyaw, gripper]` |
| `robot_eef_pose` | (T, 16) | Franka `O_T_EE`, column-major, Franka Hand TCP |
| `robot_joint` | (T, 7) | |
| `camera_0`, `depth_0`, `tactile_*`, `dmtac_*`, `stage`, `timestamp` | | unchanged |
| `robot_joint_vel` | (T, 7) | **new** |
| `robot_gripper_width` | (T, 1) | **new**, metres |

Use a new `--output-dir` for polymetis data. Don't append to a deoxys-recorded zarr,
because the key sets differ.

## 4. Policy rollout

Recommended setup: run the policy in its own env (your `deoxys` env already has
`diffusion_policy`, hydra 1.2 and torch 2.5) and the robot in `robo`:

```bash
# terminal 1 (policy env)
conda activate deoxys
cd ~/Project/solar
python ~/monometis/solar_polymetis/policy_server.py -i path/to/latest.ckpt --bind tcp://127.0.0.1:5570

# terminal 2 (robot env)
conda activate robo
cd ~/monometis
python solar_polymetis/rollout_policy.py --policy-server tcp://127.0.0.1:5570 \
    --output data/eval_my_task --tactile-sensor gelsight --auto-record
```

You can also load the checkpoint in-process with `-i path/to/latest.ckpt` instead of
`--policy-server`. This works in `robo`: `portable_ckpt.py` loads checkpoints without
hydra/omegaconf version coupling. It needs `pip install diffusers==0.11.1 einops==0.4.1
huggingface_hub==0.10.0` in `robo` once (see README_ptz.md, section 1).

| key | action |
|---|---|
| `b` | start / restart policy (with `--auto-record`, also starts recording) |
| `h` | hand control to the SpaceMouse (policy paused) |
| `p` | pause (hold pose) |
| `a` | start recording |
| `y` / `n` | label episode success / failure, then reset |
| `c` | discard episode, then reset |
| `r` | reset robot |
| `q` | quit |

Useful options:

- `--action-horizon N`: execute N actions per inference. The default is the whole chunk.
- `--max-steps N`: auto-pause after N policy steps.
- `--frequency 10`: must match the data frequency.

`n_obs_steps` and the image resolution are read from the checkpoint's config.
Eval episodes are saved in the training format with success labels. To get the
success rate, read `zarr.open('data/eval_my_task/replay_buffer.zarr')['meta/episode_success'][:].mean()`.

The policy must output 7-D actions with the same meaning as the training data.
Policies trained on your old deoxys data work as they are (see below).

## 5. How the deoxys behaviour is reproduced

- **Arm:** this is a port of deoxys' `OSC_YAW` delta goal (`osc_yaw_impedance.cpp`):
  - goal position = current EE position + `0.05 * a[0:3]`, with the same 5 mm hold deadband
  - orientation kept pointing down, yaw = current yaw + `3.5 * a[5]`, with the same yaw limits [-1.6, 2.7]
  - `a[3:5]` are ignored, as in deoxys

  The goal is interpolated over `--interp-time`, solved with IK on the flange, and
  tracked by polymetis' 1 kHz Cartesian/joint impedance controller on the NUC.
  IK solutions that fail, or that would jump a joint by more than `--max-joint-jump`,
  are not sent; the robot holds its last target.
- **Gripper:** same mapping as deoxys. `a[6] < 0` → `goto(width=0.08*|a|)`, `a[6] >= 0` → `grasp()`.
  The SpaceMouse gives -1.0 (open, 8 cm) or -0.04 (3 mm).
- **EE frame:** polymetis' model ends at `panda_link8`, so `F_T_EE = Rz(-45°) · (0, 0, 0.1034)` is
  applied (the Franka Hand setting in Desk). I checked this against
  `data/Sep09_gear_temi_clean`: recomputing `robot_eef_pose` from the recorded joints matches
  deoxys to < 1e-4 m / rad. If you change the TCP in Desk, change `--ee-offset-z / --ee-yaw-offset`.
- **Not identical:** deoxys used mass-weighted OSC with `Kp = 100 / 50`, while polymetis uses
  impedance gains from `launcher/conf/robot_client/franka_oncorr_hardware.yaml` (`default_Kx`, `default_Kq`).
  Motion will feel similar but not the same. Before running a deoxys-trained policy at full speed,
  check teleop feel and tune those gains or `--interp-time`.

## 6. Dry run without hardware

```bash
conda activate robo
python solar_polymetis/launch_sim.py        # PyBullet robot server on 127.0.0.1:50061
python solar_polymetis/collect_data.py --robot-ip 127.0.0.1 --robot-port 50061 \
    --no-gripper --tactile-sensor none --output-dir /tmp/sim_test
```

The sim server has no gripper. The sim arm tracks more loosely than the real robot.

## 7. 3D viewer in the browser (meshcat)

Add `--meshcat` to `collect_data.py` or `rollout_policy.py`, then open the URL it prints
(default http://127.0.0.1:7000/static/). It shows:

- the Panda model, driven by the live joint angles, with the fingers at the measured gripper width
- the TCP frame and a fading trail of the last ~15 s of end-effector motion
- the RealSense RGB-D point cloud, coloured
- the RGB image and the GelSight image (with the same marker-arrow overlay as the cv2 window) as panels

The viewer runs in its own process and drops frames it can't keep up with, so it never
slows the control loop. In testing, the worst 10 Hz step was 23 ms with it on.

```bash
python solar_polymetis/collect_data.py --output-dir data/my_task --meshcat
python solar_polymetis/collect_data.py --output-dir data/my_task --meshcat --no-windows   # browser only, no cv2 windows
```

| flag | default | meaning |
|---|---|---|
| `--meshcat-hz` | `10` | robot / cloud update rate (image panels are capped at 3 Hz) |
| `--cam-pose-file` | none | JSON with the camera pose in the robot base frame, see below |
| `--meshcat-cloud-stride` | `4` | depth pixel stride; 4 gives about 19k points, 2 gives about 77k (heavier) |
| `--meshcat-max-depth` | `1.5` | drop points farther than this, in metres |
| `--meshcat-no-cloud`, `--meshcat-no-panels` | | turn parts off |
| `--meshcat-zmq-url` | | use an already-running `meshcat-server` instead of starting one |
| `--no-windows` | | skip the cv2 RealSense/GelSight windows |

**Viewing from another computer.** The server listens on this PC's localhost. From a laptop, run
`ssh -L 7000:127.0.0.1:7000 zhiyuan@<this-pc>` and open http://127.0.0.1:7000/static/ there.

**Lining the point cloud up with the robot.** Until you give the camera pose, the cloud is
drawn in an arbitrary spot in front of the robot. Write the camera's pose in the robot base
frame (optical frame: z forward, x right, y down) to a JSON file:

```json
{"xyz": [1.1, 0.0, 0.55], "rpy_deg": [-125, 0, 90]}
```

or `{"matrix": [[...4x4 base_T_camera...]]}`, and pass `--cam-pose-file cam_pose.json`. The
viewer re-reads the file whenever you save it, so you can tune the numbers by eye while it runs.
Edit and save until the table and objects in the cloud sit where the robot touches them. For
an exact pose, use a hand-eye calibration and paste the resulting 4x4 matrix in. The viewer
only uses this pose for display; it never affects control or the recorded data.

**What meshcat is not good for.** It re-uploads each image as a texture, so the panels are
low-rate previews, not video. Keep the cv2 windows (the default) when you need smooth,
full-rate camera or tactile video.

## Troubleshooting

- `process exited during startup ... Is the polymetis robot/gripper server running`:
  start the NUC servers, and check `ping 192.168.50.129` and ports 50051/50052.
- `IK failed / jump too large ... holding previous target`: the goal is out of reach or near a
  singularity or joint limit. Move back, or press `r` to reset.
- `Warning: Failed to load 'libtorchscript_pinocchio.so' from CONDA_PREFIX`: harmless. The library
  is loaded from `polymetis/build/torch_isolation`, so do not delete that build dir.
- `[warning] IK did not converge!` from the C++ side: harmless. It is float32 precision against a
  1e-4 tolerance. Solutions are still checked against `--ik-tol` (2 mm) before they are used.
- Ctrl-C prints "Shutting down...". If shutdown takes more than 15 s, the script prints every
  thread's stack and force-quits; paste that output when reporting a hang. All subprocesses
  (camera, robot, viewer) exit with the main script, even after a hard kill, so the RealSense
  and SpaceMouse are free for the next run.
- The main loop freezes (high CPU, Ctrl-C ignored, SpaceMouse "does nothing"): `kill -USR1 <pid>`
  prints all stacks. If the main thread is inside `cv2.imshow`, PyAV was installed from a wheel;
  reinstall it as in section 1, or run with `--no-windows`.
- SpaceMouse does not move the robot: make sure only **one** `collect_data.py` / `rollout_policy.py`
  is running (`pgrep -af "collect_data|rollout_policy"`). A second session takes over the robot
  controller and fights over the SpaceMouse. Then run `python solar_polymetis/check_spacemouse.py`:
  if the numbers change when you push the puck, the SpaceMouse is fine and the problem is on the robot side.
- SpaceMouse permission denied: add a udev rule for `hidraw` (vendor 256f), or run
  `sudo chmod 666 /dev/hidraw*`.
