"""PTZ-camera RealEnv on the polymetis backend.

Same as solar's RealEnvPTZ (solar/panda_env/real_world/real_env_ptz.py) but with the
polymetis LowLevelPanda: the OBSBOT camera replaces the RealSense, and the camera's
pan / tilt / zoom are 3 extra action dims and 3 extra state dims.

  action     (10,) = [robot 7 (OSC_YAW deltas + gripper) | ptz target pan, tilt, zoom]
  ptz_state  (3,)  = measured pan, tilt, zoom        camera_0 = RGB 640x360 (default)

The PTZ logic itself is solar.panda_env.real_world.ptz_env.PTZEnvMixin (shared with
the deoxys variant). Polymetis extras (robot_joint_vel, robot_gripper_width) are kept.
"""
from typing import Optional

from solar.panda_env.real_world.ptz_env import PTZEnvMixin
from solar_polymetis.dmtac import _DMTacReceiver
from solar_polymetis.polymetis_panda import LowLevelPanda
from solar_polymetis.real_env_polymetis import DEFAULT_OBS_KEY_MAP, RealEnv


class RealEnvPTZ(PTZEnvMixin, RealEnv):
    def __init__(self,
                 output_dir='data/default',
                 frequency=10,
                 n_obs_steps=2,
                 obs_image_resolution=(640, 360),
                 max_obs_buffer_size=30,
                 obs_key_map=DEFAULT_OBS_KEY_MAP,
                 ptz_device=None,
                 video_capture_fps=30,
                 video_capture_resolution=(1920, 1080),
                 video_crf=21,
                 ptz_cmd_endpoint="tcp://127.0.0.1:5570",
                 ptz_state_endpoint="tcp://127.0.0.1:5571",
                 ptz_stale_seconds=0.5,
                 ptz_zoom_max=2.0,
                 shm_manager=None,
                 args=None,
                 enable_gelsight: bool = True,
                 gelsight_cfg: Optional[dict] = None,
                 gelsight_fps: float = 30.0,
                 gelsight_video_ext: str = "mp4",
                 gelsight_codec: Optional[str] = None,
                 save_combined_video: bool = False,
                 **_unused):
        # RealEnv.__init__ is not called: it opens RealSense cameras.
        self._init_ptz(
            output_dir=output_dir, frequency=frequency, n_obs_steps=n_obs_steps,
            obs_image_resolution=obs_image_resolution, max_obs_buffer_size=max_obs_buffer_size,
            obs_key_map=obs_key_map, ptz_device=ptz_device, video_capture_fps=video_capture_fps,
            video_capture_resolution=video_capture_resolution, video_crf=video_crf,
            ptz_cmd_endpoint=ptz_cmd_endpoint, ptz_state_endpoint=ptz_state_endpoint,
            ptz_stale_seconds=ptz_stale_seconds, ptz_zoom_max=ptz_zoom_max,
            enable_gelsight=enable_gelsight, gelsight_cfg=gelsight_cfg, gelsight_fps=gelsight_fps,
            gelsight_video_ext=gelsight_video_ext, gelsight_codec=gelsight_codec,
            save_combined_video=save_combined_video)
        self.robot = LowLevelPanda(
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


class PTZTactileRealEnv(RealEnvPTZ):
    """RealEnvPTZ + optional DM-Tac stream (like common.TactileRealEnv)."""

    def __init__(self, *args, **kwargs):
        collector_args = kwargs["args"]
        self.tactile_sensor = collector_args.tactile_sensor
        self.args = collector_args
        self.dmtac_receiver = None
        super().__init__(*args, **kwargs)

    @property
    def uses_gelsight(self):
        return self.tactile_sensor in ("gelsight", "both")

    @property
    def uses_dmtac(self):
        return self.tactile_sensor in ("dmtac", "both")

    def start(self, wait=True):
        super().start(wait=wait)
        if self.uses_dmtac:
            self.dmtac_receiver = _DMTacReceiver(endpoint=self.args.dmtac_endpoint,
                                                 stale_seconds=self.args.dmtac_stale_seconds)

    def stop(self, wait=True):
        if self.dmtac_receiver is not None:
            self.dmtac_receiver.close()
            self.dmtac_receiver = None
        super().stop(wait=wait)

    def get_extra_obs(self):
        obs = super().get_extra_obs()          # ptz_state, ptz_timestamp
        if self.uses_dmtac:
            obs.update(self.dmtac_receiver.get_observation())
        return obs


# ---------------------------------------------------------------------------- CLI

def _parse_wh(text):
    w, h = text.lower().split("x")
    return int(w), int(h)


def _parse_ptz(text):
    import argparse
    import numpy as np
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("expected pan,tilt,zoom")
    return np.array(vals, dtype=np.float64)


def add_ptz_args(parser):
    g = parser.add_argument_group("OBSBOT PTZ camera (start pyobsbot/ptz_server.py first)")
    g.add_argument("--ptz-device", default="auto", help="V4L2 index, /dev/videoN, or 'auto' (find by name)")
    g.add_argument("--ptz-capture", type=_parse_wh, default=(1920, 1080), help="capture / full-res video WxH")
    g.add_argument("--ptz-fps", type=int, default=30)
    g.add_argument("--obs-resolution", type=_parse_wh, default=(640, 360),
                   help="camera_0 size in the replay buffer / env obs")
    g.add_argument("--video-crf", type=int, default=21, help="H.264 quality of the full-res video")
    g.add_argument("--ptz-cmd-endpoint", default="tcp://127.0.0.1:5570")
    g.add_argument("--ptz-state-endpoint", default="tcp://127.0.0.1:5571")
    g.add_argument("--ptz-stale-seconds", type=float, default=0.5)
    g.add_argument("--ptz-init", type=_parse_ptz, default=_parse_ptz("0,0,1"),
                   help="camera pose pan,tilt,zoom at start and after every reset")
    g.add_argument("--ptz-pan-speed", type=float, default=30.0, help="deg/s while an arrow is held")
    g.add_argument("--ptz-tilt-speed", type=float, default=20.0, help="deg/s while an arrow is held")
    g.add_argument("--ptz-zoom-speed", type=float, default=0.5, help="ratio/s while = or - is held")
    g.add_argument("--ptz-zoom-max", type=float, default=2.0, help="Tiny 2 Lite: 2.0, Tiny 2: 4.0")
    return parser


def ptz_env_kwargs(args):
    return dict(
        obs_image_resolution=args.obs_resolution,
        ptz_device=args.ptz_device,
        video_capture_fps=args.ptz_fps,
        video_capture_resolution=args.ptz_capture,
        video_crf=args.video_crf,
        ptz_cmd_endpoint=args.ptz_cmd_endpoint,
        ptz_state_endpoint=args.ptz_state_endpoint,
        ptz_stale_seconds=args.ptz_stale_seconds,
        ptz_zoom_max=args.ptz_zoom_max,
    )
