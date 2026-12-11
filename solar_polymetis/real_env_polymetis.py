"""RealEnv for the polymetis backend.

Copy of solar/panda_env/real_world/real_env_mini.py with the deoxys
LowLevelPanda swapped for solar_polymetis.polymetis_panda.LowLevelPanda.
Cameras, GelSight, timestamp alignment, zarr replay buffer, success labels
and video layout are unchanged, so datasets stay loadable by your training code.
"""
from typing import Optional
import pathlib
import numpy as np
import time
import shutil
import math
import subprocess
from multiprocessing.managers import SharedMemoryManager

from solar.panda_env.real_world.gelsight_mini_recorder import obs_example
from solar.panda_env.real_world.multi_realsense import MultiRealsense, SingleRealsense
from solar.panda_env.real_world.video_recorder import VideoRecorder
from solar.panda_env.common.timestamp_accumulator import (
    TimestampObsAccumulator,
    TimestampActionAccumulator,
)
from solar.panda_env.real_world.multi_camera_visualizer import MultiCameraVisualizer
from solar.panda_env.common.replay_buffer import ReplayBuffer
from solar.panda_env.common.cv2_util import get_image_transform, optimal_row_cols

from solar_polymetis.polymetis_panda import LowLevelPanda


class NoCamera:
    """Stand-in for MultiRealsense when running without cameras."""
    cameras = {}
    n_cameras = 0
    is_ready = True

    def start(self, wait=True): pass
    def stop(self, wait=True): pass
    def start_wait(self): pass
    def stop_wait(self): pass
    def get(self, k=None, out=None): return {}
    def restart_put(self, start_time): pass
    def start_recording(self, video_path, start_time): pass
    def stop_recording(self): pass
    def set_exposure(self, *args, **kwargs): pass
    def set_white_balance(self, *args, **kwargs): pass


DEFAULT_OBS_KEY_MAP = {
    # robot
    'ee_states': 'robot_eef_pose',
    #'ee_states': 'low_dim',
    'ee_states_d': 'robot_eef_pose_vel',
    'joint_states': 'robot_joint',
    'joint_states_d': 'robot_joint_vel',
    'tactile_right_image':"tactile_image",
    'tactile_right_shear3d':"tactile_shear3d",
    # Marker pixel positions — lets live-display code draw quiver overlays
    # (draw_quiver_on_image_3d) without recomputing marker detection.
    'tactile_right_markers':"tactile_markers",
    'tactile_right_depth': 'tactile_depth',
    # timestamps
    'step_idx': 'step_idx',
    'timestamp': 'timestamp',
    # new with polymetis (not produced by the deoxys backend)
    'gripper_states': 'robot_gripper_width',
}

class RealEnv:
    def __init__(self, 
            # required params
            output_dir = 'data/default',
            # env params
            frequency=10,
            n_obs_steps=2,
            # obs
            obs_image_resolution=(240,180),
            max_obs_buffer_size=30,
            camera_serial_numbers=None,
            enable_camera: bool = True,
            obs_key_map=DEFAULT_OBS_KEY_MAP,
            obs_float32=False,
            # robot
            # video capture params
            video_capture_fps=30,
            video_capture_resolution=(640,480),
            # saving params
            record_raw_video=True,
            thread_per_video=5,
            video_crf=21,
            # vis params
            enable_multi_cam_vis=True,
            multi_cam_vis_resolution=(640,480),
            # shared memory
            shm_manager=None,
            args = None,
            # ── Gelsight / tactile params ────────────────────────────────
            # These are forwarded to LowLevelPanda, which owns the
            # GelSightMiniRecorder. RealEnv keeps a copy of the
            # config so it can call robot.start/stop_gelsight_recording()
            # per episode (mirrors how RealEnv holds photac_* config).
            enable_gelsight: bool = True,
            gelsight_cfg: Optional[dict] = None,  # GelSightMiniRecorder arguments
            gelsight_fps: float = 30.0,
            gelsight_video_ext: str = "mp4",
            gelsight_codec: Optional[str] = None,
            save_combined_video: bool = False,
            ):
        assert frequency <= video_capture_fps
        output_dir = pathlib.Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        video_dir = output_dir.joinpath('videos')
        video_dir.mkdir(parents=True, exist_ok=True)
        zarr_path = str(output_dir.joinpath('replay_buffer.zarr').absolute())
        replay_buffer = ReplayBuffer.create_from_path(
            zarr_path=zarr_path, mode='a')

        # Every saved episode needs one success label.
        n_eps = replay_buffer.n_episodes
        n_labels = len(replay_buffer.meta['episode_success']) \
            if 'episode_success' in replay_buffer.meta else 0
        if n_labels != n_eps:
            raise RuntimeError(f"{zarr_path} has {n_eps} episodes but {n_labels} success labels. "
                               "Use a new --output-dir, or fix it with label_episodes.py.")
        tactile = {f'tactile_{k}': v.shape for k, v in obs_example(
            (gelsight_cfg or {}).get('enable_depth', True)).items()} if enable_gelsight else {}
        if n_eps > 0:
            old = {k: v.shape[1:] for k, v in replay_buffer.data.items() if k.startswith('tactile_')}
            if old != tactile:
                raise RuntimeError(f"{zarr_path} holds different tactile data {old}, this run "
                                   f"records {tactile}. Use a new --output-dir.")

        # ── Gelsight state ───────────────────────────────────────────────
        # GelSightMiniRecorder lives inside LowLevelPanda (separate process).
        # RealEnv holds the config so it can call
        # robot.start/stop_gelsight_recording per episode.
        self.enable_gelsight = enable_gelsight
        self.gelsight_fps = float(gelsight_fps)
        self.gelsight_video_ext = gelsight_video_ext
        self.gelsight_codec = gelsight_codec

        if shm_manager is None:
            shm_manager = SharedMemoryManager()
            shm_manager.start()
        if not enable_camera:
            camera_serial_numbers = []
        elif camera_serial_numbers is None:
            camera_serial_numbers = SingleRealsense.get_connected_devices_serial()
        if enable_camera and not camera_serial_numbers:
            raise RuntimeError(
                "No RealSense cameras found. Check USB connections, power, "
                "and permissions (udev/librealsense)."
            )

        color_tf = get_image_transform(
            input_res=video_capture_resolution,
            output_res=obs_image_resolution, 
            # obs output rgb
            bgr_to_rgb=True)
        color_transform = color_tf
        if obs_float32:
            color_transform = lambda x: color_tf(x).astype(np.float32) / 255

        def transform(data):
            data['color'] = color_transform(data['color'])
            return data
        
        rw, rh, col, row = optimal_row_cols(
            n_cameras=max(len(camera_serial_numbers), 1),
            in_wh_ratio=obs_image_resolution[0]/obs_image_resolution[1],
            max_resolution=multi_cam_vis_resolution
        )
        vis_color_transform = get_image_transform(
            input_res=video_capture_resolution,
            output_res=(rw,rh),
            bgr_to_rgb=False
        )
        def vis_transform(data):
            data['color'] = vis_color_transform(data['color'])
            return data

        recording_transfrom = None
        recording_fps = video_capture_fps
        recording_pix_fmt = 'bgr24'
        if not record_raw_video:
            recording_transfrom = transform
            recording_fps = frequency
            recording_pix_fmt = 'rgb24'

        video_recorder = VideoRecorder.create_h264(
                fps=recording_fps,
                input_pix_fmt=recording_pix_fmt,
                thread_type='FRAME',
                thread_count=thread_per_video)
        depth_recorder = VideoRecorder.create_gray16_ffv1(
                fps=recording_fps,
                input_pix_fmt='gray16le',
                thread_type='FRAME',
                thread_count=thread_per_video)
        realsense = NoCamera() if not enable_camera else MultiRealsense(
            serial_numbers=camera_serial_numbers,
            shm_manager=shm_manager,
            resolution=video_capture_resolution,
            capture_fps=video_capture_fps,
            put_fps=video_capture_fps,
            # send every frame immediately after arrival
            # ignores put_fps
            put_downsample=False,
            record_fps=recording_fps,
            enable_color=True,
            enable_depth=True,
            enable_infrared=False,
            get_max_k=max_obs_buffer_size,
            transform=transform,
            vis_transform=vis_transform,
            recording_transform=recording_transfrom,
            video_recorder=video_recorder,
            depth_recorder=depth_recorder,
            verbose=False
            )
        
        multi_cam_vis = None
        if enable_multi_cam_vis and enable_camera:
            multi_cam_vis = MultiCameraVisualizer(
                realsense=realsense,
                row=row,
                col=col,
                rgb_to_bgr=False
            )

        robot = LowLevelPanda(
            shm_manager=shm_manager,
            frequency=getattr(args, 'control_hz', 100),
            launch_timeout=getattr(args, 'robot_launch_timeout', 15),
            soft_real_time=False,
            verbose=False,
            get_max_k=max_obs_buffer_size,
            args=args,
            enable_gelsight=enable_gelsight,
            gelsight_cfg=gelsight_cfg,
            gelsight_codec=gelsight_codec,
            )
        self.realsense = realsense
        self.robot = robot
        self.multi_cam_vis = multi_cam_vis
        self.video_capture_fps = video_capture_fps
        self.frequency = frequency
        self.n_obs_steps = n_obs_steps
        self.max_obs_buffer_size = max_obs_buffer_size
        self.obs_key_map = obs_key_map
        # recording
        self.output_dir = output_dir
        self.video_dir = video_dir
        self.replay_buffer = replay_buffer
        # temp memory buffers
        self.last_realsense_data = None
        # recording buffers
        self.obs_accumulator = None
        self.action_accumulator = None
        self.stage_accumulator = None

        self.start_time = None
        self.save_combined_video = bool(save_combined_video)
    
    # ======== start-stop API =============
    @property
    def is_ready(self):
        # This previously only checked realsense, so get_obs() could (and
        # did) start calling self.robot.get_all_state() before LowLevelPanda
        # had completed even one control cycle — every robot-derived field
        # (ee_states, joint_states, tactile_*) would come back as a
        # zero-length array until the robot process's first ring_buffer.put()
        # landed, and callers that block on a specific obs key appearing
        # (e.g. the 'robot_eef_pose' warm-up loop in the inference script)
        # would spin indefinitely if the robot subprocess was slow to start.
        return self.realsense.is_ready and self.robot.is_ready
    
    def start(self, wait=True):
        self.realsense.start(wait=False)
        self.robot.start(wait=False)
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.start(wait=False)
        if wait:
            self.start_wait()

    def stop(self, wait=True):
        self.end_episode()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.stop(wait=False)
        self.robot.stop(wait=False)
        self.realsense.stop(wait=False)
        if wait:
            self.stop_wait()

    def start_wait(self):
        self.realsense.start_wait()
        self.robot.start_wait()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.start_wait()
    
    def stop_wait(self):
        self.robot.stop_wait()
        self.realsense.stop_wait()
        if self.multi_cam_vis is not None:
            self.multi_cam_vis.stop_wait()

    # ========= context manager ===========
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # ========= async env API ===========
    def reset_pose(self):
        self.robot.reset_pose()
    def zero_gelsight(self):
        self.robot.zero_gelsight()
    @property
    def is_recording(self):
        return self.obs_accumulator is not None
    def is_reset_pose(self):
        return self.robot.is_reset_pose()
    def get_extra_obs(self) -> dict:
        """Optional external observations (for example DM-Tac over ZeroMQ)."""
        return {}

    def get_obs(self) -> dict:
        "observation dict"
        while not self.is_ready:
            time.sleep(0.01)

        # get data
        # 30 Hz, camera_receive_timestamp
        k = math.ceil(self.n_obs_steps * (self.video_capture_fps / self.frequency))
        self.last_realsense_data = self.realsense.get(k=k, out=self.last_realsense_data)

        # 125 hz, robot_receive_timestamp

        last_robot_data = self.robot.get_all_state()


        # both have more than n_obs_steps data

        # align camera obs timestamps
        dt = 1 / self.frequency
        if self.last_realsense_data:
            last_timestamp = np.max([x['timestamp'][-1] for x in self.last_realsense_data.values()])
        else:  # no cameras: align on the robot clock
            last_timestamp = last_robot_data['robot_receive_timestamp'][-1]
        obs_align_timestamps = last_timestamp - (np.arange(self.n_obs_steps)[::-1] * dt)

        camera_obs = dict()
        for camera_idx, value in self.last_realsense_data.items():
            this_timestamps = value['timestamp']
            this_idxs = list()
            for t in obs_align_timestamps:
                is_before_idxs = np.nonzero(this_timestamps < t)[0]
                this_idx = 0
                if len(is_before_idxs) > 0:
                    this_idx = is_before_idxs[-1]
                this_idxs.append(this_idx)
            # remap key
            camera_obs[f'camera_{camera_idx}'] = value['color'][this_idxs]
            camera_obs[f'depth_{camera_idx}'] = value['depth'][this_idxs]

        # align robot obs
        robot_timestamps = last_robot_data['robot_receive_timestamp']
        this_timestamps = robot_timestamps
        this_idxs = list()
        for t in obs_align_timestamps:
            is_before_idxs = np.nonzero(this_timestamps < t)[0]
            this_idx = 0
            if len(is_before_idxs) > 0:
                this_idx = is_before_idxs[-1]
            this_idxs.append(this_idx)

        robot_obs_raw = dict()

        # No need to remap key so far
        for k, v in last_robot_data.items():
            if k in self.obs_key_map:
                robot_obs_raw[self.obs_key_map[k]] = v
        
        robot_obs = dict()

        # NOTE: this used to be `try: for k,v in ...: ... except: pass` —
        # a single indexing failure on ANY one key (e.g. a transient
        # length mismatch for ee_states) silently aborted the whole loop,
        # dropping every key that would have come after it in iteration
        # order — including tactile_image/tactile_shear3d/tactile_markers.
        # Isolate failures per-key so one bad field can't blank out the rest.
        for k, v in robot_obs_raw.items():
            try:
                robot_obs[k] = v[this_idxs]
            except Exception as e:
                print(f"[RealEnv.get_obs] WARNING: failed to index obs key "
                      f"'{k}' (shape={getattr(v, 'shape', None)}, "
                      f"this_idxs len={len(this_idxs)}): {e}")

        extra_obs = self.get_extra_obs()

        obs_data = dict(camera_obs)
        obs_data.update(robot_obs)
        for key, value in extra_obs.items():
            arr = np.asarray(value)
            if arr.size == 1:
                obs_data[key] = np.full(
                    (self.n_obs_steps,), arr.item(), dtype=arr.dtype)
            else:
                obs_data[key] = np.repeat(
                    arr[np.newaxis, ...], self.n_obs_steps, axis=0)

        if self.obs_accumulator is not None:
            accum_data = dict(robot_obs_raw)

            # Zarr stores one frame at each 10 Hz episode timestep.
            for key, value in camera_obs.items():
                arr = np.asarray(value)
                latest = arr[-1]
                accum_data[key] = np.repeat(
                    latest[np.newaxis, ...], len(robot_timestamps), axis=0)

            for key, value in extra_obs.items():
                arr = np.asarray(value)
                if arr.size == 1:
                    accum_data[key] = np.full(
                        (len(robot_timestamps),) + arr.shape,
                        arr.item(), dtype=arr.dtype)
                else:
                    accum_data[key] = np.repeat(
                        arr[np.newaxis, ...], len(robot_timestamps), axis=0)

            self.obs_accumulator.put(accum_data, robot_timestamps)

        obs_data['timestamp'] = obs_align_timestamps
        return obs_data
    
    def exec_actions(self, 
            actions: np.ndarray, 
            timestamps: np.ndarray, 
            stages: Optional[np.ndarray]=None):
        assert self.is_ready
        if not isinstance(actions, np.ndarray):
            actions = np.array(actions)
        if not isinstance(timestamps, np.ndarray):
            timestamps = np.array(timestamps)
        if stages is None:
            stages = np.zeros_like(timestamps, dtype=np.int64)
        elif not isinstance(stages, np.ndarray):
            stages = np.array(stages, dtype=np.int64)

        # convert action to pose
        receive_time = time.time()
        is_new = timestamps > receive_time
        new_actions = actions[is_new]
        new_timestamps = timestamps[is_new]
        new_stages = stages[is_new]

        # schedule waypoints
        for i in range(len(new_actions)):
            self.robot.schedule_waypoint(
                pose=new_actions[i][:7],
                target_time=new_timestamps[i]
            )

        # record actions
        if self.action_accumulator is not None:
            self.action_accumulator.put(
                new_actions,
                new_timestamps
            )
        if self.stage_accumulator is not None:
            self.stage_accumulator.put(
                new_stages,
                new_timestamps
            )
    
    def get_robot_state(self):
        return self.robot.get_state()

    # recording API
    def start_episode(self, start_time=None):
        "Start recording and return first obs"
        if start_time is None:
            start_time = time.time()
        self.start_time = start_time

        assert self.is_ready

        # prepare recording stuff
        episode_id = self.replay_buffer.n_episodes
        this_video_dir = self.video_dir.joinpath(str(episode_id))
        this_video_dir.mkdir(parents=True, exist_ok=True)
        n_cameras = self.realsense.n_cameras
        video_paths = list()
        for i in range(n_cameras):
            video_paths.append(
                str(this_video_dir.joinpath(f'{i}.mp4').absolute()))
        
        # start recording on realsense
        # Delay comes from
        self.realsense.restart_put(start_time=start_time)
        self.realsense.start_recording(video_path=video_paths, start_time=start_time)

        # ── Gelsight video ────────────────────────────────────────────────
        # GelSightMiniRecorder lives in the LowLevelPanda process (self.robot).
        # We reach across via a proxy command on the robot process handle to
        # avoid pickling the recorder itself (same approach as photac).
        if self.enable_gelsight:
            # not in videos/: the training loader expects only numbered mp4 files there
            gelsight_dir = self.output_dir.joinpath('videos_tactile', str(episode_id))
            gelsight_dir.mkdir(parents=True, exist_ok=True)
            gelsight_path = gelsight_dir.joinpath(f"gelsight.{self.gelsight_video_ext}")
            try:
                self.robot.start_gelsight_recording(
                    output_path=str(gelsight_path.absolute()),
                    fps=self.gelsight_fps,
                )
                print(f"[RealEnv] Gelsight recording -> {gelsight_path}")
            except Exception as e:
                print(f"[WARN] Could not start gelsight recording: {e}")

        # create accumulators
        self.obs_accumulator = TimestampObsAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        self.action_accumulator = TimestampActionAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        self.stage_accumulator = TimestampActionAccumulator(
            start_time=start_time,
            dt=1/self.frequency
        )
        print(f'Episode {episode_id} started!')
    
    def end_episode(self, success: Optional[bool] = None):
        """Stop recording. success=True/False saves the episode with that label,
        None throws it away."""
        assert self.is_ready
        
        # stop video recorder
        self.realsense.stop_recording()

        # ── Gelsight video ────────────────────────────────────────────────
        if self.enable_gelsight:
            try:
                self.robot.stop_gelsight_recording()
            except Exception as e:
                print(f"[WARN] Could not stop gelsight recording: {e}")

        if self.obs_accumulator is not None:
            # recording
            assert self.action_accumulator is not None
            assert self.stage_accumulator is not None

            # Since the only way to accumulate obs and action is by calling
            # get_obs and exec_actions, which will be in the same thread.
            # We don't need to worry new data come in here.
            obs_data = self.obs_accumulator.data
            obs_timestamps = self.obs_accumulator.timestamps

            actions = self.action_accumulator.actions
            action_timestamps = self.action_accumulator.timestamps
            stages = self.stage_accumulator.actions
            n_steps = min(len(obs_timestamps), len(action_timestamps))
            if n_steps > 0 and success is not None:
                episode = dict()
                episode['timestamp'] = obs_timestamps[:n_steps]
                episode['action'] = actions[:n_steps]
                episode['stage'] = stages[:n_steps]
                for key, value in obs_data.items():
                    episode[key] = value[:n_steps]
                labels = self._labels()
                self.replay_buffer.add_episode(episode, compressors='disk')
                self._set_labels(labels + [bool(success)])
                episode_id = self.replay_buffer.n_episodes - 1
                if self.save_combined_video:
                    self._make_combined_preview(episode_id)
                print(f"Episode {episode_id} saved as {'SUCCESS' if success else 'FAILURE'}! "
                      f"Total: {sum(self._labels())} successes, "
                      f"{len(self._labels()) - sum(self._labels())} failures")
            else:
                print('Episode NOT saved.')
                self._remove_videos(self.replay_buffer.n_episodes)
            
            self.obs_accumulator = None
            self.action_accumulator = None
            self.stage_accumulator = None

    def drop_episode(self):
        "Throw away the running recording, or else the last saved episode."
        if self.is_recording:
            self.end_episode(success=None)
            return
        if self.replay_buffer.n_episodes == 0:
            print('Nothing to delete.')
            return
        labels = self._labels()
        self.replay_buffer.drop_episode()
        self._set_labels(labels[:-1])
        episode_id = self.replay_buffer.n_episodes
        self._remove_videos(episode_id)
        print(f'Episode {episode_id} dropped!')

    # ======== success labels =============
    def _labels(self):
        meta = self.replay_buffer.meta
        if 'episode_success' not in meta:
            return []
        return [bool(x) for x in meta['episode_success'][:]]

    def _set_labels(self, labels):
        assert len(labels) == self.replay_buffer.n_episodes
        if labels:
            self.replay_buffer.update_meta({'episode_success': np.array(labels, dtype=bool)})
        elif 'episode_success' in self.replay_buffer.meta:
            del self.replay_buffer.meta['episode_success']

    def _remove_videos(self, episode_id):
        for root in (
            self.video_dir,
            self.output_dir.joinpath('videos_tactile'),
            self.output_dir.joinpath('videos_combined'),
        ):
            path = root.joinpath(str(episode_id))
            if path.exists():
                shutil.rmtree(str(path))
    
    def _make_combined_preview(self, episode_id: int):
        if not self.save_combined_video or not self.enable_gelsight:
            return

        vision_path = self.video_dir.joinpath(str(episode_id), "0.mp4")
        tactile_path = self.output_dir.joinpath(
            "videos_tactile", str(episode_id), f"gelsight.{self.gelsight_video_ext}"
        )

        end = time.monotonic() + 8.0
        while time.monotonic() < end:
            if vision_path.is_file() and tactile_path.is_file():
                break
            time.sleep(0.1)
        if not vision_path.is_file() or not tactile_path.is_file():
            print("[RealEnv] Combined preview skipped: source video not ready")
            return

        combined_dir = self.output_dir.joinpath("videos_combined", str(episode_id))
        combined_dir.mkdir(parents=True, exist_ok=True)
        output_path = combined_dir.joinpath("combined.mp4")

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(vision_path), "-i", str(tactile_path),
            "-filter_complex",
            "[0:v]scale=640:480[a];[1:v]scale=640:480[b];[a][b]hstack=inputs=2[v]",
            "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "ultrafast",
            "-crf", "23", "-pix_fmt", "yuv420p", "-shortest", str(output_path),
        ]
        try:
            subprocess.run(cmd, check=True, timeout=120)
            print(f"[RealEnv] Combined vision+tactile preview -> {output_path}")
        except Exception as exc:
            print(f"[WARN] Could not create combined preview: {exc}")
