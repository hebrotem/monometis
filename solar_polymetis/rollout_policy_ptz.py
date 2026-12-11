"""Policy rollout with the OBSBOT PTZ camera on the polymetis (monometis) backend.

PTZ version of rollout_policy.py. The policy sees camera_0 (PTZ image), robot state,
ptz_state (measured pan, tilt, zoom) and any tactile keys in its shape_meta, and outputs
10-D actions [robot 7 | PTZ target pan, tilt, zoom]: the arm gets [:7], the camera [7:10].
A 7-D policy also runs; the camera is then held at --ptz-init.

Start the PTZ server first, then run everything else in the `robo` env:
  cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py
  python solar_polymetis/rollout_policy_ptz.py -i path/to/latest.ckpt
(optional: --policy-server to run the policy in another process / machine; the PTZ server
 owns ports 5570/5571, so bind policy_server.py elsewhere, e.g. tcp://127.0.0.1:5580)

Keys:
  b  start / restart the policy           h  human control (SpaceMouse + camera keys)
  p  pause (hold current pose)            r  reset robot + camera
  a  start recording an eval episode      y / n  save episode as success / failure
  c  discard episode and reset            v  camera target to --ptz-init (human mode)
  arrows / = -  pan, tilt / zoom (human mode)      q  quit
"""
import argparse
import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import numpy as np

from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.real_world.keystroke_counter import KeyCode
from solar.panda_env.real_world.ptz_env import (ACTION_DIM, ROBOT_ACTION_DIM, HeldKeyCounter,
                                                check_policy_obs_keys, policy_action_dim,
                                                ptz_key_delta, ptz_limits)

from solar_polymetis.common import add_robot_args, add_tactile_args, finalize_args, gelsight_kwargs
from solar_polymetis.meshcat_viewer import MeshcatViewer, add_meshcat_args
from solar_polymetis.real_env_polymetis_ptz import PTZTactileRealEnv, add_ptz_args, ptz_env_kwargs
from solar_polymetis.rollout_policy import _arm_shutdown_watchdog
from solar_polymetis.spacemouse import SpaceMouse, input2action


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy-server", type=str, help="ZeroMQ endpoint of policy_server.py")
    src.add_argument("--input", "-i", type=str, help="diffusion_policy checkpoint, loaded in-process")
    parser.add_argument("--output", "-o", default="data/rollout_polymetis_ptz", help="eval recording dir")
    parser.add_argument("--frequency", "-f", type=float, default=10.0)
    parser.add_argument("--action-horizon", type=int, default=None,
                        help="actions executed per inference (default: the whole predicted chunk)")
    parser.add_argument("--max-steps", type=int, default=0, help="auto-pause the policy after N steps (0 = off)")
    parser.add_argument("--auto-record", action="store_true", help="start recording whenever [b] is pressed")
    parser.add_argument("--policy-timeout", type=float, default=10.0)
    parser.add_argument("--no-spacemouse", action="store_true")
    parser.add_argument("--ptz-mode", choices=("policy", "fixed"), default="policy",
                        help="'fixed' ignores the policy's camera outputs and holds --ptz-init (ablation)")
    add_robot_args(parser)
    add_tactile_args(parser)
    add_meshcat_args(parser)
    add_ptz_args(parser)
    parser.set_defaults(tactile_sensor="none")
    args = finalize_args(parser.parse_args(), parser)
    if args.no_camera:
        parser.error("--no-camera does not apply to the PTZ rollout")
    dt = 1.0 / args.frequency

    policy = None
    if args.policy_server:
        from solar_polymetis.policy import RemotePolicy
        policy = RemotePolicy(args.policy_server, timeout_s=args.policy_timeout)
        meta = policy.meta
    else:
        # read meta without touching CUDA; the model is loaded after the child processes fork
        from solar_polymetis.portable_ckpt import read_meta
        meta = read_meta(args.input)
    shape_meta = meta["shape_meta"]
    act_dim = policy_action_dim(shape_meta)
    n_obs_steps = int(meta["n_obs_steps"])

    lo, hi = ptz_limits(args.ptz_zoom_max)
    ptz_init = np.clip(args.ptz_init, lo, hi)
    ptz_step = np.array([args.ptz_pan_speed, args.ptz_tilt_speed, args.ptz_zoom_speed]) * dt
    print(f"[rollout] policy action dim {act_dim}, n_obs_steps {n_obs_steps}, obs {list(shape_meta['obs'])}", flush=True)
    if act_dim == ROBOT_ACTION_DIM or args.ptz_mode == "fixed":
        print(f"[rollout] camera held at --ptz-init {ptz_init.tolist()}", flush=True)

    gk = gelsight_kwargs(args)
    gk.pop("enable_camera")
    with SharedMemoryManager() as shm_manager:
        with HeldKeyCounter() as key_counter, PTZTactileRealEnv(
            output_dir=args.output,
            frequency=args.frequency,
            n_obs_steps=n_obs_steps,
            shm_manager=shm_manager,
            args=args,
            **ptz_env_kwargs(args),
            **gk,
        ) as env:
            cv2.setNumThreads(1)
            show = not args.no_windows
            viewer = MeshcatViewer(args, intrinsics=None).start() if args.meshcat else None

            ptz_target = ptz_init.copy()
            env.ptz.send_target(*ptz_target)

            if policy is None:
                from solar_polymetis.policy import DiffusionPolicyRunner
                policy = DiffusionPolicyRunner(args.input)

            mouse = None
            if not args.no_spacemouse:
                try:
                    mouse = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id, pos_sensitivity=0.8)
                    mouse.start_control()
                except Exception as exc:
                    print(f"[rollout] SpaceMouse unavailable ({exc}); human control disabled", flush=True)

            # check the policy's inputs, then warm up so the first real step isn't slow
            obs = env.get_obs()
            print(f"[rollout] policy inputs: {check_policy_obs_keys(obs, shape_meta)}", flush=True)
            policy.reset()
            t0 = time.time()
            warm = np.asarray(policy.predict(obs))
            print(f"[rollout] warm-up prediction {warm.shape} in {1000 * (time.time() - t0):.0f} ms", flush=True)
            policy.reset()

            mode = "human" if mouse is not None else "idle"
            action_seq = []
            policy_steps = 0
            print(__doc__.split("Keys:")[1], flush=True)
            print(f"Ready. mode={mode}", flush=True)

            def reset_all():
                nonlocal ptz_target
                env.reset_pose()
                ptz_target = ptz_init.copy()
                env.ptz.send_target(*ptz_target)
                end = time.time() + 60
                while not env.is_reset_pose():
                    if time.time() > end:
                        raise RuntimeError("robot reset did not finish in 60 s")
                    time.sleep(0.1)
                key_counter.clear()
                print("Reset done.", flush=True)

            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            try:
                while not stop:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_command_target = t_cycle_end + dt
                    obs = env.get_obs()
                    ptz_meas = np.asarray(obs["ptz_state"])[-1]

                    tac = None
                    if env.uses_gelsight and obs.get("tactile_image") is not None:
                        tac = draw_quiver(np.asarray(obs["tactile_image"][-1]),
                                          np.asarray(obs["tactile_markers"][-1]),
                                          np.asarray(obs["tactile_shear3d"][-1]))
                    if show:
                        img = cv2.cvtColor(np.asarray(obs["camera_0"][-1]), cv2.COLOR_RGB2BGR)
                        color = (0, 200, 0) if mode == "policy" else (200, 200, 0) if mode == "human" else (160, 160, 160)
                        cv2.putText(img, mode.upper() + ("  REC" if env.is_recording else ""), (8, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        cv2.putText(img, f"target {ptz_target[0]:6.1f} {ptz_target[1]:6.1f} {ptz_target[2]:4.2f}  "
                                         f"meas {ptz_meas[0]:6.1f} {ptz_meas[1]:6.1f} {ptz_meas[2]:4.2f}",
                                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                    (0, 255, 0) if env.ptz_ok else (0, 0, 255), 1)
                        cv2.imshow("PTZ camera", img)
                        if tac is not None:
                            cv2.imshow("GelSight Mini", tac)
                        cv2.waitKey(1)
                    if viewer is not None:
                        viewer.update(obs, tactile_vis=None if tac is None else cv2.cvtColor(tac, cv2.COLOR_BGR2RGB))

                    needs_reset = False
                    for key in key_counter.get_press_events():
                        if key == KeyCode(char="q"):
                            stop = True
                        elif key == KeyCode(char="b"):
                            if not env.ptz_ok:
                                print("No fresh PTZ state (is ptz_server.py running?); not starting.", flush=True)
                                continue
                            policy.reset()
                            action_seq, policy_steps = [], 0
                            if args.auto_record and not env.is_recording:
                                env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                            mode = "policy"
                            print("Policy running.", flush=True)
                        elif key == KeyCode(char="h"):
                            if mouse is None:
                                print("No SpaceMouse.", flush=True)
                            else:
                                mode, action_seq = "human", []
                                ptz_target = np.clip(ptz_meas.astype(np.float64), lo, hi)  # take over from here
                                print("Human control.", flush=True)
                        elif key == KeyCode(char="p"):
                            mode, action_seq = "idle", []
                            print("Paused.", flush=True)
                        elif key == KeyCode(char="a"):
                            if env.is_recording:
                                print("Already recording.", flush=True)
                            else:
                                env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                        elif key in (KeyCode(char="y"), KeyCode(char="n")):
                            if env.is_recording:
                                env.end_episode(success=(key == KeyCode(char="y")))
                            mode, action_seq, needs_reset = "idle", [], True
                        elif key == KeyCode(char="c"):
                            if env.is_recording:
                                env.end_episode(success=None)
                            mode, action_seq, needs_reset = "idle", [], True
                        elif key == KeyCode(char="r"):
                            mode, action_seq, needs_reset = "idle", [], True
                        elif key == KeyCode(char="v") and mode != "policy":
                            ptz_target = ptz_init.copy()
                    if stop:
                        break
                    if needs_reset:
                        reset_all()
                        if mouse is not None:
                            mouse.start_control()
                            mode = "human"
                        t_start, iter_idx = time.monotonic(), 0
                        continue

                    robot_action = None
                    if mode == "human":
                        ptz_target = np.clip(ptz_target + ptz_key_delta(key_counter, ptz_step), lo, hi)
                        robot_action, _ = input2action(device=mouse, controller_type=args.controller_type,
                                                       gripper_open_val=-1.0, gripper_close_val=-0.04)
                    elif mode == "policy":
                        if not action_seq:
                            pred = np.asarray(policy.predict(obs), dtype=np.float64)
                            if pred.ndim != 2 or pred.shape[1] != act_dim:
                                raise ValueError(f"policy returned actions of shape {pred.shape}; expected (T, {act_dim})")
                            action_seq = list(pred[:args.action_horizon or len(pred)])
                            # inference took time: re-anchor the clock so we don't fire a burst
                            t_start, iter_idx = time.monotonic() - dt, 0
                            t_cycle_end = t_start + (iter_idx + 1) * dt
                            t_command_target = t_cycle_end + dt
                        a = action_seq.pop(0)
                        robot_action = a[:ROBOT_ACTION_DIM]
                        if act_dim == ACTION_DIM and args.ptz_mode == "policy":
                            ptz_target = np.clip(a[ROBOT_ACTION_DIM:ACTION_DIM], lo, hi)
                        else:
                            ptz_target = ptz_init.copy()
                        policy_steps += 1
                        if args.max_steps and policy_steps >= args.max_steps:
                            mode, action_seq = "idle", []
                            print(f"Reached --max-steps {args.max_steps}; paused. Label with [y]/[n].", flush=True)

                    if robot_action is not None:
                        env.exec_actions(
                            actions=[np.concatenate([np.asarray(robot_action, dtype=np.float64), ptz_target])],
                            timestamps=[t_command_target - time.monotonic() + time.time()])
                    else:
                        env.ptz.send_target(*ptz_target)   # idle / SpaceMouse reset button: camera still held
                    precise_wait(t_cycle_end)
                    iter_idx += 1
            except KeyboardInterrupt:
                pass
            finally:
                _arm_shutdown_watchdog()
                if mouse is not None:
                    mouse.stop()
                if viewer is not None:
                    viewer.stop()
                cv2.destroyAllWindows()


if __name__ == "__main__":
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    main()
