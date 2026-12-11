"""Pieces shared by collect_data.py and rollout_policy.py."""
import os
import signal


def _die_with_parent():
    """Runs in every forked child: get SIGTERM when the parent dies (Linux
    PR_SET_PDEATHSIG), so a hard-killed or force-quit session never leaves the
    camera, robot or viewer processes running."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG
    except Exception:
        pass


os.register_at_fork(after_in_child=_die_with_parent)

from solar_polymetis.dmtac import _DMTacReceiver
from solar_polymetis.real_env_polymetis import RealEnv


def add_robot_args(parser):
    g = parser.add_argument_group("polymetis robot (replaces --interface-cfg / --controller-type)")
    g.add_argument("--robot-ip", default="192.168.50.129", help="NUC running launch_robot.sh")
    g.add_argument("--robot-port", type=int, default=50051)
    g.add_argument("--gripper-ip", default=None, help="default: same as --robot-ip")
    g.add_argument("--gripper-port", type=int, default=50052)
    g.add_argument("--no-gripper", action="store_true")
    g.add_argument("--control-hz", type=float, default=100.0,
                   help="rate of the robot process (state publishing + interpolated pose updates)")
    g.add_argument("--controller-type", default="OSC_YAW", choices=["OSC_YAW", "OSC_POSITION"],
                   help="only changes the SpaceMouse mapping; the robot always runs the OSC_YAW port")
    g.add_argument("--translation-scale", type=float, default=0.05, help="deoxys action_scale.translation")
    g.add_argument("--rotation-scale", type=float, default=3.5, help="deoxys action_scale.rotation")
    g.add_argument("--max-pos-step", type=float, default=0.05, help="safety clamp per action [m]")
    g.add_argument("--max-yaw-step", type=float, default=0.2, help="safety clamp per action [rad]")
    g.add_argument("--interp-time", type=float, default=0.05,
                   help="seconds to interpolate from the last target to a new goal")
    g.add_argument("--ik-tol", type=float, default=2e-3, help="max pose error of an accepted IK solution")
    g.add_argument("--max-joint-jump", type=float, default=0.3,
                   help="reject IK solutions moving any joint more than this [rad] in one update")
    g.add_argument("--ee-offset-z", type=float, default=0.1034, help="flange -> TCP (Franka Hand)")
    g.add_argument("--ee-yaw-offset", type=float, default=-0.7853981633974483, help="flange -> TCP yaw")
    g.add_argument("--reset-joints", type=float, nargs=7, default=None)
    g.add_argument("--gripper-speed", type=float, default=0.1)
    g.add_argument("--gripper-force", type=float, default=30.0)
    g.add_argument("--gripper-grasp-speed", type=float, default=0.05)
    g.add_argument("--gripper-grasp-width", type=float, default=0.06)
    g.add_argument("--robot-launch-timeout", type=float, default=15.0)
    g.add_argument("--vendor-id", type=int, default=9583, help="SpaceMouse USB vendor id")
    g.add_argument("--product-id", type=int, default=50741, help="SpaceMouse USB product id")
    return parser


def add_tactile_args(parser):
    g = parser.add_argument_group("sensors")
    g.add_argument("--no-camera", action="store_true",
                   help="run without RealSense (robot state only); combine with --tactile-sensor none "
                        "for a sensor-free run")
    g.add_argument("--tactile-sensor", default="gelsight", choices=["gelsight", "dmtac", "both", "none"])
    g.add_argument("--gsrobotics", type=str,
                   default=os.environ.get("GSROBOTICS", "/home/zhiyuan/Project/solar/gsrobotics"),
                   help="path of the GelSight SDK")
    g.add_argument("--gelsight-device", type=str, default=None)
    g.add_argument("--gelsight-no-depth", action="store_true")
    g.add_argument("--gelsight-depth-sign", type=float, default=-1.0)
    g.add_argument("--gelsight-fps", type=float, default=20.0)
    g.add_argument("--gelsight-video-ext", type=str, default="mp4", choices=["mp4", "mkv"])
    g.add_argument("--gelsight-codec", type=str, default=None)
    g.add_argument("--dmtac-endpoint", type=str, default="tcp://127.0.0.1:5562")
    g.add_argument("--dmtac-stale-seconds", type=float, default=0.5)
    return parser


def finalize_args(args, parser):
    if args.gripper_ip is None:
        args.gripper_ip = args.robot_ip
    if getattr(args, "disable_gelsight", False):
        args.tactile_sensor = "dmtac"
    if args.dmtac_stale_seconds <= 0:
        parser.error("--dmtac-stale-seconds must be positive")
    if args.robot_launch_timeout <= 0:
        parser.error("--robot-launch-timeout must be positive")
    return args


def gelsight_kwargs(args):
    return dict(
        enable_camera=not args.no_camera,
        enable_gelsight=args.tactile_sensor in ("gelsight", "both"),
        gelsight_cfg=dict(
            sdk=args.gsrobotics,
            device=args.gelsight_device,
            enable_depth=not args.gelsight_no_depth,
            depth_sign=args.gelsight_depth_sign,
        ),
        gelsight_fps=args.gelsight_fps,
        gelsight_video_ext=args.gelsight_video_ext,
        gelsight_codec=args.gelsight_codec,
    )


class TactileRealEnv(RealEnv):
    """RealEnv + optional DM-Tac stream (was _MiniTactileRealEnv)."""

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
            self.dmtac_receiver = _DMTacReceiver(
                endpoint=self.args.dmtac_endpoint,
                stale_seconds=self.args.dmtac_stale_seconds,
            )

    def stop(self, wait=True):
        if self.dmtac_receiver is not None:
            self.dmtac_receiver.close()
            self.dmtac_receiver = None
        super().stop(wait=wait)

    def get_extra_obs(self):
        if not self.uses_dmtac:
            return {}
        return self.dmtac_receiver.get_observation()
