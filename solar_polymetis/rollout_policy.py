"""Policy rollout on the polymetis (monometis) backend.

Port of solar/panda_inference_dp_mini.py. The policy predicts the same 7-D
OSC_YAW delta actions you recorded with collect_data.py (or with deoxys), and
they are executed one per control step at --frequency.

Policy source (pick one):
  --policy-server tcp://127.0.0.1:5570   policy runs in policy_server.py, in any env
  --input path/to/latest.ckpt            policy loaded in this process (needs
                                         diffusion_policy + its deps in the robo env)

Keys:
  b  start / restart the policy           h  SpaceMouse control (policy paused)
  p  pause (hold current pose)            r  reset robot to home joints
  a  start recording an eval episode      y / n  save episode as success / failure
  c  discard episode and reset            q  quit
Each rollout is recorded in the same zarr format as training data, with a
success label, so you can compute success rate from meta/episode_success.
"""
import argparse
import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import numpy as np

from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.real_world.keystroke_counter import KeystrokeCounter, KeyCode

from solar_polymetis.common import (TactileRealEnv, add_robot_args, add_tactile_args,
                                    finalize_args, gelsight_kwargs)
from solar_polymetis.spacemouse import SpaceMouse, input2action
from solar_polymetis.meshcat_viewer import MeshcatViewer, add_meshcat_args


def _arm_shutdown_watchdog(seconds=15):
    """After Ctrl-C/quit: if shutdown hangs, print every thread's stack and force-exit."""
    import faulthandler
    print(f"Shutting down... (force-quit with a stack dump if this takes more than {seconds} s)", flush=True)
    faulthandler.dump_traceback_later(seconds, exit=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--policy-server", type=str, help="ZeroMQ endpoint of policy_server.py")
    src.add_argument("--input", "-i", type=str, help="diffusion_policy checkpoint, loaded in-process")
    parser.add_argument("--output", "-o", default="data/rollout_polymetis", help="eval recording dir")
    parser.add_argument("--frequency", "-f", type=float, default=10.0)
    parser.add_argument("--action-horizon", type=int, default=None,
                        help="actions executed per inference (default: the whole predicted chunk)")
    parser.add_argument("--max-steps", type=int, default=0, help="auto-pause the policy after N steps (0 = off)")
    parser.add_argument("--auto-record", action="store_true", help="start recording whenever [b] is pressed")
    parser.add_argument("--policy-timeout", type=float, default=10.0)
    parser.add_argument("--no-spacemouse", action="store_true")
    add_robot_args(parser)
    add_tactile_args(parser)
    add_meshcat_args(parser)
    parser.set_defaults(tactile_sensor="none")
    args = finalize_args(parser.parse_args(), parser)
    dt = 1.0 / args.frequency

    # Remote policy can be connected before the robot process starts (no CUDA in this process).
    policy = None
    if args.policy_server:
        from solar_polymetis.policy import RemotePolicy
        policy = RemotePolicy(args.policy_server, timeout_s=args.policy_timeout)
        meta = policy.meta
    else:
        # Read meta without touching CUDA, load the model after the child processes are forked.
        from solar_polymetis.portable_ckpt import read_meta
        meta = read_meta(args.input)

    obs_res = tuple(meta["obs_resolution"]) if meta.get("obs_resolution") else (320, 240)
    n_obs_steps = int(meta["n_obs_steps"])

    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, TactileRealEnv(
            output_dir=args.output,
            obs_image_resolution=obs_res,
            n_obs_steps=n_obs_steps,
            enable_multi_cam_vis=not args.no_windows,
            record_raw_video=True,
            thread_per_video=3,
            video_crf=21,
            shm_manager=shm_manager,
            args=args,
            frequency=args.frequency,
            **gelsight_kwargs(args),
        ) as env:
            cv2.setNumThreads(1)
            env.realsense.set_exposure(exposure=120, gain=0)
            env.realsense.set_white_balance(white_balance=5900)

            viewer = None
            if args.meshcat:
                cams = env.realsense.n_cameras
                viewer = MeshcatViewer(
                    args,
                    intrinsics=env.realsense.get_intrinsics()[0] if cams else None,
                    depth_scale=float(env.realsense.get_depth_scale()[0]) if cams else 0.001,
                ).start()
            show = not args.no_windows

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

            # warm-up inference so the first real step is not slow
            policy.reset()
            _ = policy.predict(env.get_obs())
            policy.reset()

            mode = "human" if mouse is not None else "idle"
            action_seq = []
            policy_steps = 0
            print(__doc__.split("Keys:")[1], flush=True)
            print(f"Ready. mode={mode}", flush=True)

            def reset_robot():
                env.reset_pose()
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

                    camera_rgb = next((v for k, v in obs.items()
                                       if k.startswith("camera_") and np.asarray(v).ndim == 4), None)
                    if camera_rgb is not None and show:
                        img = cv2.cvtColor(np.asarray(camera_rgb[-1]), cv2.COLOR_RGB2BGR)
                        color = (0, 200, 0) if mode == "policy" else (200, 200, 0) if mode == "human" else (160, 160, 160)
                        cv2.putText(img, mode.upper() + ("  REC" if env.is_recording else ""), (8, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        cv2.imshow("RealSense", img)
                    tac = None
                    if env.uses_gelsight and obs.get("tactile_image") is not None:
                        tac = draw_quiver(np.asarray(obs["tactile_image"][-1]),
                                          np.asarray(obs["tactile_markers"][-1]),
                                          np.asarray(obs["tactile_shear3d"][-1]))
                        if show:
                            cv2.imshow("GelSight Mini", tac)
                    if show:
                        cv2.waitKey(1)
                    if viewer is not None:
                        viewer.update(obs, tactile_vis=None if tac is None else cv2.cvtColor(tac, cv2.COLOR_BGR2RGB))

                    needs_reset = False
                    for key in key_counter.get_press_events():
                        if key == KeyCode(char="q"):
                            stop = True
                        elif key == KeyCode(char="b"):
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
                    if stop:
                        break
                    if needs_reset:
                        reset_robot()
                        if mouse is not None:
                            mouse.start_control()  # re-enable after a right-button press
                            mode = "human"
                        t_start, iter_idx = time.monotonic(), 0
                        continue

                    action = None
                    if mode == "human":
                        action, _ = input2action(device=mouse, controller_type=args.controller_type,
                                                 gripper_open_val=-1.0, gripper_close_val=-0.04)
                    elif mode == "policy":
                        if not action_seq:
                            pred = np.asarray(policy.predict(obs), dtype=np.float64)
                            if pred.ndim != 2 or pred.shape[1] != 7:
                                raise ValueError(f"policy returned actions of shape {pred.shape}; expected (T, 7)")
                            horizon = args.action_horizon or len(pred)
                            action_seq = list(pred[:horizon])
                            # inference took time: re-anchor the clock so we do not fire a burst
                            t_start, iter_idx = time.monotonic() - dt, 0
                            t_cycle_end = t_start + (iter_idx + 1) * dt
                            t_command_target = t_cycle_end + dt
                        action = action_seq.pop(0)
                        policy_steps += 1
                        if args.max_steps and policy_steps >= args.max_steps:
                            mode, action_seq = "idle", []
                            print(f"Reached --max-steps {args.max_steps}; paused. Label with [y]/[n].", flush=True)

                    if action is not None:
                        env.exec_actions(actions=[action],
                                         timestamps=[t_command_target - time.monotonic() + time.time()])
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
    # `kill -USR1 <pid>` prints every thread's stack (debug a hung session without killing it)
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    main()
