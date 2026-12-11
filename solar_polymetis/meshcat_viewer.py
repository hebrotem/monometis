"""Browser 3D viewer (meshcat) for collect_data.py / rollout_policy.py.

Shows, in one browser tab you can rotate and zoom:
  * the Panda (URDF meshes) driven by the live joint angles, fingers at the
    measured gripper width
  * a fading end-effector trail and the TCP frame
  * the RealSense RGB-D point cloud, placed with --cam-pose-file
  * the RGB image and GelSight image (with the marker-shear quiver) as panels

It runs in its own process and gets at most one frame at a time (older frames
are dropped), so it can never slow the control loop.

Use:  --meshcat  (then open the URL it prints, default http://127.0.0.1:7000/static/)

Camera placement: the cloud is in the camera's optical frame until you give
the camera pose in the robot base frame. Put it in a JSON file and pass
--cam-pose-file; the viewer re-reads the file whenever it changes, so you can
nudge the numbers until the cloud lines up with the robot model:
    {"xyz": [1.2, 0.0, 0.6], "rpy_deg": [-120, 0, 90]}
or {"matrix": [[...4x4...]]}   (base_T_camera, camera = optical frame, z forward)
"""
import json
import multiprocessing as mp
import os
import queue
import time
import xml.etree.ElementTree as ET

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_URDF = os.path.join(os.path.dirname(_HERE), "polymetis", "data", "franka_panda", "panda_arm_hand.urdf")


# ---------------------------------------------------------------- kinematics
def _rpy_to_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = _rpy_to_mat(*rpy)
    T[:3, 3] = xyz
    return T


def _axis_angle(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return T


class UrdfChain:
    """Minimal URDF forward kinematics (revolute / prismatic / fixed) + visual meshes."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        base = os.path.dirname(path)
        f = lambda s: [float(x) for x in s.split()]
        self.visuals = {}
        for link in root.findall("link"):
            mesh = link.find("visual/geometry/mesh")
            if mesh is None:
                continue
            o = link.find("visual/origin")
            xyz = f(o.get("xyz", "0 0 0")) if o is not None else [0, 0, 0]
            rpy = f(o.get("rpy", "0 0 0")) if o is not None else [0, 0, 0]
            name = link.get("name")
            if name == "panda_rightfinger":  # upstream typo: rotation written into xyz
                xyz, rpy = [0, 0, 0], [0, 0, np.pi]
            self.visuals[name] = (os.path.join(base, mesh.get("filename")), _tf(xyz, rpy))
        self.joints = []  # (name, type, parent, child, origin, axis) in file order
        for j in root.findall("joint"):
            o = j.find("origin")
            origin = _tf(f(o.get("xyz", "0 0 0")), f(o.get("rpy", "0 0 0"))) if o is not None else np.eye(4)
            ax = j.find("axis")
            axis = f(ax.get("xyz")) if ax is not None else [0, 0, 1]
            self.joints.append((j.get("name"), j.get("type"), j.find("parent").get("link"),
                                j.find("child").get("link"), origin, axis))
        self.root = self.joints[0][2]

    def link_poses(self, q_arm, finger_width=0.08):
        """q_arm: 7 arm joints; fingers each open by finger_width/2."""
        T = {self.root: np.eye(4)}
        qi = iter(q_arm)
        for name, jtype, parent, child, origin, axis in self.joints:
            M = T[parent] @ origin
            if jtype in ("revolute", "continuous"):
                M = M @ _axis_angle(axis, next(qi))
            elif jtype == "prismatic":
                M = M.copy()
                M[:3, 3] += M[:3, :3] @ (np.asarray(axis) * finger_width / 2.0)
            T[child] = M
        return T


# ---------------------------------------------------------------- camera pose
def load_cam_pose(path):
    if not path or not os.path.isfile(path):
        return None
    with open(path) as fh:
        d = json.load(fh)
    if "matrix" in d:
        return np.asarray(d["matrix"], float).reshape(4, 4)
    return _tf(d.get("xyz", [0, 0, 0]), np.deg2rad(d.get("rpy_deg", [0, 0, 0])))


def depth_to_cloud(depth, color, K, depth_scale, stride=4, max_depth=2.0):
    """Aligned depth (H,W uint16) + color (any size RGB) -> (3,N) xyz in camera frame, (3,N) rgb 0..1."""
    import cv2
    H, W = depth.shape
    if color.shape[:2] != (H, W):
        color = cv2.resize(color, (W, H), interpolation=cv2.INTER_AREA)
    d = depth[::stride, ::stride].astype(np.float32) * depth_scale
    c = color[::stride, ::stride].reshape(-1, 3).astype(np.float32) / 255.0
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    ok = (d > 0.05) & (d < max_depth)
    z = d[ok]
    x = (u[ok] - K[0, 2]) * z / K[0, 0]
    y = (v[ok] - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z]), c[ok.reshape(-1)].T


# ---------------------------------------------------------------- viewer process
def _viewer_main(q, cfg, url_out):
    import signal
    import sys
    # Ctrl-C is handled by the parent (it sends None); SIGTERM -> clean exit so
    # the meshcat server subprocess is shut down too and does not keep port 7000.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(0))  # terminal closed
    _viewer_loop(q, cfg, url_out)


def _viewer_loop(q, cfg, url_out):
    import meshcat

    vis = meshcat.Visualizer(zmq_url=cfg["zmq_url"]) if cfg["zmq_url"] else meshcat.Visualizer()
    server = getattr(vis.window, "server_proc", None)
    try:
        _run_viewer(vis, q, cfg, url_out)
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=3)
            except Exception:
                server.kill()


def _run_viewer(vis, q, cfg, url_out):
    import cv2
    import meshcat.geometry as g
    import meshcat.transformations as mtf

    url_out.put(vis.url())
    vis.delete()
    vis["/Background"].set_property("top_color", [0.95, 0.95, 0.97])
    vis["/Background"].set_property("bottom_color", [0.80, 0.82, 0.86])

    # start the orbit camera in front-right of the robot, looking at the workspace
    # (the camera node origin is the orbit target; <object> position is in three.js Y-up axes)
    vis["/Cameras/default"].set_transform(mtf.translation_matrix([0.45, 0.0, 0.35]))
    vis["/Cameras/default/rotated/<object>"].set_property("position", [1.6, 0.9, 1.3])

    chain = UrdfChain(cfg["urdf"])
    for link, (mesh, _) in chain.visuals.items():
        vis["robot"][link].set_object(g.DaeMeshGeometry.from_file(mesh))
    vis["tcp"].set_object(g.triad(0.08))

    f_T_ee = _tf([0, 0, cfg["ee_offset_z"]], [0, 0, cfg["ee_yaw_offset"]])
    trail = []
    cam_path, cam_mtime, cam_T = cfg["cam_pose_file"], None, None
    last_img_t = 0.0
    panel_x = cfg["panel_offset"]

    def image_panel(name, img_rgb, width_m, pose):
        ok, png = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            return
        h, w = img_rgb.shape[:2]
        mat = g.MeshBasicMaterial(map=g.ImageTexture(image=g.PngImage(png.tobytes())))
        # meshcat 0.3.x has no Plane geometry: a 2 mm thick textured box does the job
        vis["panels"][name].set_object(g.Box([width_m, width_m * h / w, 0.002]), mat)
        vis["panels"][name].set_transform(pose)

    # panels stand upright behind the robot, facing +x (towards a viewer in front)
    rgb_pose = mtf.translation_matrix([panel_x, 0.45, 0.9]) @ _tf(rpy=(np.pi / 2, 0, np.pi / 2))
    tac_pose = mtf.translation_matrix([panel_x, -0.35, 0.9]) @ _tf(rpy=(np.pi / 2, 0, np.pi / 2))

    parent = os.getppid()
    while True:
        try:
            msg = q.get(timeout=1.0)
        except queue.Empty:
            if os.getppid() != parent:  # main script died without telling us
                break
            continue
        if msg is None:
            break
        try:
            if "q" in msg:
                Ts = chain.link_poses(msg["q"], msg.get("gripper_width", 0.08))
                for link, (_, T_vis) in chain.visuals.items():
                    vis["robot"][link].set_transform(Ts[link] @ T_vis)
                T_ee = Ts["panda_link8"] @ f_T_ee
                vis["tcp"].set_transform(T_ee)
                trail.append(T_ee[:3, 3].copy())
                del trail[:-cfg["trail_len"]]
                if len(trail) > 1:
                    pts = np.asarray(trail).T
                    n = pts.shape[1]
                    col = np.stack([np.linspace(0.9, 0.1, n), np.linspace(0.9, 0.4, n), np.linspace(0.9, 1.0, n)])
                    vis["trail"].set_object(g.Line(g.PointsGeometry(pts, color=col),
                                                   g.LineBasicMaterial(vertexColors=True, linewidth=2)))

            # camera pose (hot-reloaded)
            if cam_path and os.path.isfile(cam_path):
                mt = os.path.getmtime(cam_path)
                if mt != cam_mtime:
                    cam_mtime = mt
                    try:
                        cam_T = load_cam_pose(cam_path)
                        vis["camera"].set_transform(cam_T)
                        vis["camera"]["frame"].set_object(g.triad(0.1))
                        print(f"[meshcat] camera pose loaded from {cam_path}", flush=True)
                    except Exception as e:
                        print(f"[meshcat] bad camera pose file: {e}", flush=True)

            if "depth" in msg and cfg["cloud"]:
                xyz, rgb = depth_to_cloud(msg["depth"], msg["rgb"], cfg["K"], cfg["depth_scale"],
                                          stride=cfg["cloud_stride"], max_depth=cfg["max_depth"])
                vis["camera"]["cloud"].set_object(g.PointCloud(xyz, rgb, size=cfg["point_size"]))
                if cam_T is None:
                    # no calibration yet: park the cloud in front of the robot so it is visible
                    vis["camera"].set_transform(_tf([1.3, 0, 0.6], [-np.pi / 2 - 0.5, 0, np.pi / 2]))

            now = time.monotonic()
            if cfg["panels"] and now - last_img_t >= 1.0 / cfg["image_hz"]:
                last_img_t = now
                if "rgb" in msg:
                    img = cv2.resize(msg["rgb"], (320, int(320 * msg["rgb"].shape[0] / msg["rgb"].shape[1])))
                    image_panel("rgb", img, 0.6, rgb_pose)
                if "tactile" in msg:
                    image_panel("tactile", msg["tactile"], 0.5, tac_pose)
        except Exception as e:  # never die on a bad frame
            print(f"[meshcat] frame skipped: {e}", flush=True)


class MeshcatViewer:
    """Main-process handle. update(obs) is non-blocking; frames are throttled to `hz`."""

    def __init__(self, args, intrinsics=None, depth_scale=0.001):
        self.hz = float(args.meshcat_hz)
        self.cfg = dict(
            zmq_url=args.meshcat_zmq_url,
            urdf=DEFAULT_URDF,
            ee_offset_z=args.ee_offset_z,
            ee_yaw_offset=args.ee_yaw_offset,
            cam_pose_file=args.cam_pose_file,
            K=None if intrinsics is None else np.asarray(intrinsics, float),
            depth_scale=float(depth_scale),
            cloud=intrinsics is not None and not args.meshcat_no_cloud,
            cloud_stride=args.meshcat_cloud_stride,
            max_depth=args.meshcat_max_depth,
            point_size=0.006,
            panels=not args.meshcat_no_panels,
            image_hz=min(3.0, self.hz),
            trail_len=150,
            panel_offset=-0.6,
        )
        # fork: works from any script (spawn re-imports __main__). Start the viewer
        # before loading a policy onto the GPU so no CUDA state is inherited.
        ctx = mp.get_context("fork")
        self.q = ctx.Queue(maxsize=1)
        self._url = ctx.Queue()
        self.proc = ctx.Process(target=_viewer_main, args=(self.q, self.cfg, self._url),
                                name="MeshcatViewer", daemon=True)
        self.last = 0.0
        self.url = None

    def start(self, timeout=20.0):
        self.proc.start()
        try:
            self.url = self._url.get(timeout=timeout)
            print(f"[meshcat] open {self.url}", flush=True)
        except queue.Empty:
            print("[meshcat] viewer did not start", flush=True)
        return self

    def update(self, obs, tactile_vis=None):
        now = time.monotonic()
        if now - self.last < 1.0 / self.hz or not self.proc.is_alive():
            return
        self.last = now
        msg = {}
        if "robot_joint" in obs:
            msg["q"] = np.asarray(obs["robot_joint"][-1], float)
        if "robot_gripper_width" in obs:
            msg["gripper_width"] = float(np.asarray(obs["robot_gripper_width"][-1]).reshape(-1)[0])
        if "camera_0" in obs:
            msg["rgb"] = np.asarray(obs["camera_0"][-1])
        if "depth_0" in obs and self.cfg["cloud"]:
            msg["depth"] = np.asarray(obs["depth_0"][-1])
        if tactile_vis is not None:
            msg["tactile"] = np.ascontiguousarray(tactile_vis)
        try:
            self.q.put_nowait(msg)
        except queue.Full:
            pass  # viewer busy: drop this frame

    def stop(self):
        try:
            self.q.put_nowait(None)
        except Exception:
            pass
        self.proc.join(timeout=2.0)
        if self.proc.is_alive():
            self.proc.terminate()


def add_meshcat_args(parser):
    g = parser.add_argument_group("meshcat viewer")
    g.add_argument("--meshcat", action="store_true", help="open a browser 3D viewer (robot, point cloud, images)")
    g.add_argument("--meshcat-hz", type=float, default=10.0, help="robot/cloud update rate")
    g.add_argument("--meshcat-zmq-url", default=None,
                   help="connect to an existing `meshcat-server` (e.g. tcp://127.0.0.1:6000) instead of starting one")
    g.add_argument("--cam-pose-file", default=None,
                   help="JSON with the camera pose in the robot base frame (hot-reloaded), see meshcat_viewer.py")
    g.add_argument("--meshcat-no-cloud", action="store_true")
    g.add_argument("--meshcat-no-panels", action="store_true", help="no RGB / tactile image panels")
    g.add_argument("--meshcat-cloud-stride", type=int, default=4, help="depth pixel stride (4 -> ~19k points)")
    g.add_argument("--meshcat-max-depth", type=float, default=1.5, help="drop points farther than this [m]")
    g.add_argument("--no-windows", action="store_true", help="do not open the cv2 RealSense/GelSight windows")
    return parser
