"""Data collection with GelSight Mini / DM-Tac and success/failure labels,
on the polymetis (monometis) backend.

Port of solar/panda_data_collect_mini.py. Same keys, same zarr layout, same
7-D action space; only the robot backend (deoxys -> polymetis) changed.

Keys:
  a            start recording
  y            save as success
  n            save as failure
  Backspace/c  delete (running episode, else last saved one)
  z            zero GelSight
  q            quit
  space        (held) stage counter, stored in `stage`

One success/failure label is stored in replay_buffer.zarr/meta/episode_success.
"""
import argparse
import os
import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import numpy as np

from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.real_world.keystroke_counter import KeystrokeCounter, Key, KeyCode

from solar_polymetis.common import (TactileRealEnv, add_robot_args, add_tactile_args,
                                    finalize_args, gelsight_kwargs)
from solar_polymetis.spacemouse import SpaceMouse, input2action
from solar_polymetis.meshcat_viewer import MeshcatViewer, add_meshcat_args


def _preflight_gelsight(args, parser):
    if args.tactile_sensor not in ("gelsight", "both"):
        return
    supplied_sdk = os.path.expanduser(args.gsrobotics)
    if not os.path.isfile(os.path.join(supplied_sdk, "utilities", "gelsightmini.py")):
        fallback_sdk = next((p for p in (
            "/home/zhiyuan/Project/solar/gsrobotics",
            "/home/zhiyuan/Project/third_party/gsrobotics",
        ) if os.path.isfile(os.path.join(p, "utilities", "gelsightmini.py"))), None)
        if fallback_sdk is None:
            parser.error("GelSight SDK not found; pass a directory containing utilities/gelsightmini.py")
        print(f"[GelSight] SDK path {supplied_sdk} is invalid; using {fallback_sdk}", flush=True)
        args.gsrobotics = fallback_sdk
    if args.gelsight_device is None:
        import glob
        if not [p for p in glob.glob('/dev/v4l/by-id/*video-index0') if 'gelsight' in p.lower()]:
            parser.error("GelSight Mini is not detected. Reseat/replace the USB cable, pass "
                         "--gelsight-device, or use --tactile-sensor none/dmtac.")


def _arm_shutdown_watchdog(seconds=15):
    """After Ctrl-C/quit: if shutdown hangs, print every thread's stack and force-exit."""
    import faulthandler
    print(f"Shutting down... (force-quit with a stack dump if this takes more than {seconds} s)", flush=True)
    faulthandler.dump_traceback_later(seconds, exit=True)


def main(frequency=10):
    dt = 1 / frequency

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--disable-gelsight", action="store_true", help="record without the GelSight")
    parser.add_argument("--save-combined-video", action="store_true",
                        help="save side-by-side RealSense + GelSight preview")
    add_robot_args(parser)
    add_tactile_args(parser)
    add_meshcat_args(parser)
    args = finalize_args(parser.parse_args(), parser)
    _preflight_gelsight(args, parser)

    with SharedMemoryManager() as shm_manager:
        with KeystrokeCounter() as key_counter, TactileRealEnv(
            output_dir=args.output_dir,
            obs_image_resolution=(640, 480),
            enable_multi_cam_vis=not args.no_windows,
            record_raw_video=True,
            thread_per_video=3,
            video_crf=21,
            shm_manager=shm_manager,
            args=args,
            frequency=frequency,
            save_combined_video=args.save_combined_video,
            **gelsight_kwargs(args),
        ) as env:
            cv2.setNumThreads(1)

            GELSIGHT_WIN = "gelsight_image"
            show = not args.no_windows
            if env.uses_gelsight and show:
                cv2.namedWindow(GELSIGHT_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(GELSIGHT_WIN, 640, 480)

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

            time.sleep(1.0)
            print('Ready!', flush=True)
            print(f"Robot: polymetis @ {args.robot_ip}:{args.robot_port}, "
                  f"gripper @ {'none' if args.no_gripper else f'{args.gripper_ip}:{args.gripper_port}'}", flush=True)
            print(f"Sensors: RealSense={len(env.realsense.cameras)}, tactile={args.tactile_sensor}", flush=True)
            print("Controls: [a] start  [y] success  [n] failure  [Backspace/c] delete  "
                  "[z] zero tactile  [q] quit", flush=True)

            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            tactile_ok = not env.uses_gelsight
            tactile_lost = False

            def reset_robot():
                env.reset_pose()
                end = time.time() + 60
                while not env.is_reset_pose():
                    if time.time() > end:
                        raise RuntimeError('robot reset did not finish in 60 s')
                    time.sleep(0.1)
                key_counter.clear()
                print('Reset done.', flush=True)

            try:
                device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id, pos_sensitivity=0.8)
            except Exception as exc:
                raise RuntimeError(f"SpaceMouse not found, cannot teleoperate: {exc}")
            device.start_control()

            try:
                while not stop:
                    t_cycle_end = t_start + (iter_idx + 1) * dt
                    t_command_target = t_cycle_end + dt
                    obs = env.get_obs()

                    if obs is not None:
                        gs_ok = True
                        dmtac_ok = True
                        if env.uses_gelsight:
                            frame = obs.get("tactile_image")
                            gs_ok = frame is not None and np.asarray(frame[-1]).size > 0 \
                                and bool(np.asarray(frame[-1]).any())
                            if gs_ok:
                                disp = draw_quiver(frame[-1], obs["tactile_markers"][-1], obs["tactile_shear3d"][-1])
                            else:
                                tactile_lost = tactile_lost or env.is_recording
                                disp = np.zeros((240, 320, 3), dtype=np.uint8)
                                cv2.putText(disp, "NO GELSIGHT SIGNAL", (40, 120),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
                            if env.is_recording:
                                cv2.circle(disp, (304, 16), 7, (0, 0, 220), -1)
                            if show:
                                cv2.imshow(GELSIGHT_WIN, disp)
                                cv2.waitKey(1)

                        if env.uses_dmtac:
                            stamp_arr = np.asarray(obs.get("dmtac_timestamp", np.array(np.nan)))
                            stamp = float(stamp_arr[-1]) if stamp_arr.size else np.nan
                            dmtac_ok = np.isfinite(stamp) and abs(time.time() - stamp) <= args.dmtac_stale_seconds

                        tactile_ok = gs_ok and dmtac_ok

                        if viewer is not None:
                            viewer.update(obs, tactile_vis=cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
                                          if env.uses_gelsight else None)

                        camera_rgb = next((v for k, v in obs.items()
                                           if k.startswith("camera_") and np.asarray(v).ndim == 4), None)
                        if camera_rgb is not None and show:
                            cv2.imshow("RealSense", cv2.cvtColor(np.asarray(camera_rgb[-1]), cv2.COLOR_RGB2BGR))
                            cv2.waitKey(1)

                    needs_reset = False
                    for key_stroke in key_counter.get_press_events():
                        if key_stroke == KeyCode(char='q'):
                            stop = True
                        elif key_stroke == KeyCode(char='a'):
                            if env.is_recording:
                                print('Already recording.', flush=True)
                            elif not tactile_ok:
                                print('Required tactile stream(s) have no fresh signal; not recording.', flush=True)
                            else:
                                tactile_lost = False
                                env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                                key_counter.clear()
                                print('Recording! End with [y] success or [n] failure.', flush=True)
                        elif key_stroke in (KeyCode(char='y'), KeyCode(char='n')):
                            if not env.is_recording:
                                print('Not recording.', flush=True)
                                continue
                            env.end_episode(success=(key_stroke == KeyCode(char='y')))
                            if tactile_lost:
                                print('[WARN] GelSight signal was lost in this episode. '
                                      'Press Backspace to delete it.', flush=True)
                            needs_reset = True
                        elif key_stroke in (Key.backspace, KeyCode(char='c')):
                            needs_reset = env.is_recording
                            env.drop_episode()
                        elif key_stroke == KeyCode(char='z'):
                            if env.is_recording:
                                print('Cannot zero during recording.', flush=True)
                            elif not env.uses_gelsight:
                                print('GelSight is not enabled in this tactile mode.', flush=True)
                            else:
                                env.zero_gelsight()
                                print('Zeroing GelSight: do not touch the gel.', flush=True)

                    if stop:
                        break
                    if needs_reset:
                        reset_robot()
                        device.start_control()  # re-enable teleop if the right button disabled it
                        t_start, iter_idx = time.monotonic(), 0
                        continue

                    stage = key_counter[Key.space]
                    action, _grasp = input2action(
                        device=device,
                        controller_type=args.controller_type,
                        gripper_open_val=-1.0,
                        gripper_close_val=-0.04,
                    )
                    if action is None:  # SpaceMouse right button = reset (teleop disabled until then)
                        if not env.is_recording:
                            print('SpaceMouse right button: resetting robot.', flush=True)
                            reset_robot()
                            device.start_control()
                            t_start, iter_idx = time.monotonic(), 0
                            continue
                        if not getattr(device, "_warned_disabled", False):
                            device._warned_disabled = True
                            print('SpaceMouse right button pressed while recording: teleop paused. '
                                  'End the episode with [y]/[n] or Backspace to reset and resume.', flush=True)
                    else:
                        device._warned_disabled = False
                        env.exec_actions(
                            actions=[action],
                            timestamps=[t_command_target - time.monotonic() + time.time()],
                            stages=[stage],
                        )
                    try:
                        precise_wait(t_cycle_end)
                    except KeyboardInterrupt:
                        stop = True
                    iter_idx += 1
            except KeyboardInterrupt:
                stop = True
            finally:
                _arm_shutdown_watchdog()
                device.stop()
                if viewer is not None:
                    viewer.stop()
                cv2.destroyAllWindows()


if __name__ == '__main__':
    import faulthandler, signal
    # `kill -USR1 <pid>` prints every thread's stack (debug a hung session without killing it)
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    main()
