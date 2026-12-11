"""Data collection with the OBSBOT PTZ camera on the polymetis (monometis) backend.

PTZ version of collect_data.py: the OBSBOT replaces the RealSense, and the camera's
pan / tilt / zoom are teleoperated from the keyboard and saved as 3 extra action
and 3 extra state dims:

  action     (10,) = [robot 7 (SpaceMouse, OSC_YAW port) | ptz target pan, tilt, zoom]
  ptz_state  (3,)  = measured pan, tilt, zoom      camera_0 = RGB 640x360 (default)

Start the PTZ server first (the OBSBOT SDK runs in Docker on this PC):
  cd ~/Project/PTZ-Camera/PTZ-Camera/pyobsbot && ./docker-run.sh python3 ptz_server.py

Keys:
  a            start recording            y / n   save as success / failure
  Backspace/c  delete (running episode, else last saved one)
  z            zero GelSight              q       quit
  space        (held) stage counter
  arrows       pan / tilt camera (hold)   = / -   zoom in / out (hold)
  h            camera target back to --ptz-init
  SpaceMouse   arm; left button = close gripper; right button = reset

The dataset format is the PTZ format of ~/Project/solar/README_ptz.md plus the
polymetis keys robot_joint_vel and robot_gripper_width.
"""
import argparse
import time
from multiprocessing.managers import SharedMemoryManager

import cv2
import numpy as np

from solar.panda_env.common.precise_sleep import precise_wait
from solar.panda_env.real_world.gelsight_mini_recorder import draw_quiver
from solar.panda_env.real_world.keystroke_counter import Key, KeyCode
from solar.panda_env.real_world.ptz_env import HeldKeyCounter, ptz_key_delta, ptz_limits

from solar_polymetis.common import add_robot_args, add_tactile_args, finalize_args, gelsight_kwargs
from solar_polymetis.collect_data import _arm_shutdown_watchdog, _preflight_gelsight
from solar_polymetis.meshcat_viewer import MeshcatViewer, add_meshcat_args
from solar_polymetis.real_env_polymetis_ptz import PTZTactileRealEnv, add_ptz_args, ptz_env_kwargs
from solar_polymetis.spacemouse import SpaceMouse, input2action


def main(frequency=10):
    dt = 1 / frequency

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--disable-gelsight", action="store_true", help="record without the GelSight")
    parser.add_argument("--save-combined-video", action="store_true",
                        help="save side-by-side PTZ + GelSight preview")
    parser.add_argument("--ptz-no-reset", action="store_true",
                        help="keep the camera where it is after an episode instead of going to --ptz-init")
    add_robot_args(parser)
    add_tactile_args(parser)
    add_meshcat_args(parser)
    add_ptz_args(parser)
    args = finalize_args(parser.parse_args(), parser)
    if args.no_camera:
        parser.error("--no-camera does not apply to the PTZ collector (use collect_data.py)")
    if args.ptz_fps < frequency:
        parser.error(f"--ptz-fps must be >= {frequency}")
    _preflight_gelsight(args, parser)

    lo, hi = ptz_limits(args.ptz_zoom_max)
    ptz_init = np.clip(args.ptz_init, lo, hi)
    ptz_step = np.array([args.ptz_pan_speed, args.ptz_tilt_speed, args.ptz_zoom_speed]) * dt

    gk = gelsight_kwargs(args)
    gk.pop("enable_camera")
    with SharedMemoryManager() as shm_manager:
        with HeldKeyCounter() as key_counter, PTZTactileRealEnv(
            output_dir=args.output_dir,
            frequency=frequency,
            shm_manager=shm_manager,
            args=args,
            save_combined_video=args.save_combined_video,
            **ptz_env_kwargs(args),
            **gk,
        ) as env:
            cv2.setNumThreads(1)
            show = not args.no_windows
            GELSIGHT_WIN, PTZ_WIN = "gelsight_image", "PTZ camera"
            if show:
                if env.uses_gelsight:
                    cv2.namedWindow(GELSIGHT_WIN, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(GELSIGHT_WIN, 640, 480)
                cv2.namedWindow(PTZ_WIN, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(PTZ_WIN, *args.obs_resolution)

            viewer = MeshcatViewer(args, intrinsics=None).start() if args.meshcat else None  # no depth: no cloud

            ptz_target = ptz_init.copy()
            env.ptz.send_target(*ptz_target)

            time.sleep(1.0)
            print('Ready!', flush=True)
            print(f"Robot: polymetis @ {args.robot_ip}:{args.robot_port}, "
                  f"gripper @ {'none' if args.no_gripper else f'{args.gripper_ip}:{args.gripper_port}'}", flush=True)
            print(f"Sensors: PTZ camera /dev/video{env.camera.device} {args.ptz_capture[0]}x{args.ptz_capture[1]}"
                  f"@{args.ptz_fps}, tactile={args.tactile_sensor}", flush=True)
            print("Controls: [a] start  [y] success  [n] failure  [Backspace/c] delete  [z] zero tactile  [q] quit\n"
                  "Camera:   [arrows] pan/tilt  [= / -] zoom  [h] camera to start pose", flush=True)

            t_start = time.monotonic()
            iter_idx = 0
            stop = False
            tactile_ok = not env.uses_gelsight
            tactile_lost = ptz_lost = False

            def reset_robot():
                nonlocal ptz_target
                env.reset_pose()
                if not args.ptz_no_reset:
                    ptz_target = ptz_init.copy()
                    env.ptz.send_target(*ptz_target)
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

                    # ── sensors + display ──
                    gs_ok = dmtac_ok = True
                    disp = None
                    if env.uses_gelsight:
                        frame = obs.get("tactile_image")
                        gs_ok = frame is not None and np.asarray(frame[-1]).size > 0 and bool(np.asarray(frame[-1]).any())
                        if gs_ok:
                            disp = draw_quiver(frame[-1], obs["tactile_markers"][-1], obs["tactile_shear3d"][-1])
                        else:
                            tactile_lost = tactile_lost or env.is_recording
                            disp = np.zeros((240, 320, 3), dtype=np.uint8)
                            cv2.putText(disp, "NO GELSIGHT SIGNAL", (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
                        if env.is_recording:
                            cv2.circle(disp, (304, 16), 7, (0, 0, 220), -1)
                        if show:
                            cv2.imshow(GELSIGHT_WIN, disp)
                    if env.uses_dmtac:
                        stamp_arr = np.asarray(obs.get("dmtac_timestamp", np.array(np.nan)))
                        stamp = float(stamp_arr[-1]) if stamp_arr.size else np.nan
                        dmtac_ok = np.isfinite(stamp) and abs(time.time() - stamp) <= args.dmtac_stale_seconds
                    tactile_ok = gs_ok and dmtac_ok

                    ptz_ok = env.ptz_ok
                    ptz_lost = ptz_lost or (env.is_recording and not ptz_ok)
                    ptz_meas = np.asarray(obs["ptz_state"])[-1]
                    if show:
                        bgr = cv2.cvtColor(np.asarray(obs["camera_0"][-1]), cv2.COLOR_RGB2BGR)
                        cv2.putText(bgr, f"target {ptz_target[0]:6.1f} {ptz_target[1]:6.1f} {ptz_target[2]:4.2f}   "
                                         f"meas {ptz_meas[0]:6.1f} {ptz_meas[1]:6.1f} {ptz_meas[2]:4.2f}",
                                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0) if ptz_ok else (0, 0, 255), 1)
                        if env.is_recording:
                            cv2.circle(bgr, (bgr.shape[1] - 16, 16), 7, (0, 0, 220), -1)
                        cv2.imshow(PTZ_WIN, bgr)
                        cv2.waitKey(1)
                    if viewer is not None:
                        viewer.update(obs, tactile_vis=None if disp is None else cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))

                    # ── episode keys ──
                    needs_reset = False
                    for key_stroke in key_counter.get_press_events():
                        if key_stroke == KeyCode(char='q'):
                            stop = True
                        elif key_stroke == KeyCode(char='a'):
                            if env.is_recording:
                                print('Already recording.', flush=True)
                            elif not tactile_ok:
                                print('Required tactile stream(s) have no fresh signal; not recording.', flush=True)
                            elif not ptz_ok:
                                print('No fresh PTZ state (is ptz_server.py running?); not recording.', flush=True)
                            else:
                                tactile_lost = ptz_lost = False
                                env.start_episode(t_start + (iter_idx + 2) * dt - time.monotonic() + time.time())
                                key_counter.clear()
                                print('Recording! End with [y] success or [n] failure.', flush=True)
                        elif key_stroke in (KeyCode(char='y'), KeyCode(char='n')):
                            if not env.is_recording:
                                print('Not recording.', flush=True)
                                continue
                            env.end_episode(success=(key_stroke == KeyCode(char='y')))
                            if tactile_lost:
                                print('[WARN] GelSight signal was lost in this episode. Press Backspace to delete it.', flush=True)
                            if ptz_lost:
                                print('[WARN] PTZ state was stale during this episode. Press Backspace to delete it.', flush=True)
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
                        elif key_stroke == KeyCode(char='h'):
                            ptz_target = ptz_init.copy()

                    if stop:
                        break
                    if needs_reset:
                        reset_robot()
                        device.start_control()
                        t_start, iter_idx = time.monotonic(), 0
                        continue

                    # ── camera + arm action ──
                    ptz_target = np.clip(ptz_target + ptz_key_delta(key_counter, ptz_step), lo, hi)
                    stage = key_counter[Key.space]
                    action, _grasp = input2action(device=device, controller_type=args.controller_type,
                                                  gripper_open_val=-1.0, gripper_close_val=-0.04)
                    if action is None:  # SpaceMouse right button = reset (teleop disabled until then)
                        env.ptz.send_target(*ptz_target)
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
                            actions=[np.concatenate([np.asarray(action, dtype=np.float64), ptz_target])],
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
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    main()
