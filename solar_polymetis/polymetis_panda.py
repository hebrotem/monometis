"""Polymetis drop-in for solar's LowLevelPanda (low_level_panda_controller_mini.py).

Same public API as the deoxys version, so RealEnv does not need to know which
backend is underneath:
    start/stop/start_wait/stop_wait, is_ready, schedule_waypoint(pose, t),
    reset_pose(), is_reset_pose(), get_state(), get_all_state(),
    start/stop_gelsight_recording(), zero_gelsight()

Action semantics are a port of deoxys' OSC_YAW delta controller
(franka-interface/src/controllers/osc_yaw_impedance.cpp + your
osc-yaw-controller.yml), so data and policies keep the same 7-D action:

    action[0:3]  delta EE position in the base frame, scaled by
                 translation_scale (0.05 m)        -> goal = current + delta
    action[3:5]  ignored (OSC_YAW keeps the gripper pointing down)
    action[5]    delta yaw, scaled by rotation_scale (3.5 rad)
    action[6]    gripper: a < 0 -> move to width 0.08*|a|, a >= 0 -> grasp

The goal is tracked with polymetis' Cartesian impedance controller
(IK -> HybridJointImpedanceControl running at 1 kHz on the NUC).

`ee_states` is published as Franka's O_T_EE (16 floats, column-major 4x4) of
the Franka Hand TCP, like libfranka/deoxys did. Polymetis' robot model ends at
panda_link8 (the flange), so we apply F_T_EE = Rz(ee_yaw_offset) +
(0, 0, ee_offset_z) on top of it. Defaults match Desk's "Franka Hand" setting.
"""
import enum
import multiprocessing as mp
import time
import traceback
from multiprocessing.managers import SharedMemoryManager
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

from solar.panda_env.shared_memory.shared_memory_queue import SharedMemoryQueue, Empty
from solar.panda_env.shared_memory.shared_memory_ring_buffer import SharedMemoryRingBuffer
from solar.panda_env.real_world.gelsight_mini_recorder import GelSightMiniRecorder, obs_example


# Same reset pose as the deoxys LowLevelPanda.
DEFAULT_RESET_JOINTS = [0.101, 0.387, -0.058, -1.919, 0.053, 2.327, 0.833]
# gripper pointing straight down, as in deoxys' OSC_YAW (Eigen quat w=0, x=1)
_DOWN = R.from_quat([1.0, 0.0, 0.0, 0.0])  # scipy is xyzw


class Command(enum.Enum):
    STOP = 0
    RUN = 1
    MANIFEEL_START_RECORDING = 2
    MANIFEEL_STOP_RECORDING = 3
    ZERO_GELSIGHT = 4


def pose_to_mat(pos, rot: R):
    T = np.eye(4)
    T[:3, :3] = rot.as_matrix()
    T[:3, 3] = pos
    return T


class OscYawGoal:
    """Port of OSCYawImpedanceController::ComputeGoal (is_delta=true)."""

    def __init__(self, translation_scale=0.05, rotation_scale=3.5,
                 max_pos_step=0.05, max_yaw_step=0.3, deadband=5e-3):
        self.translation_scale = translation_scale
        self.rotation_scale = rotation_scale
        self.max_pos_step = max_pos_step
        self.max_yaw_step = max_yaw_step
        self.deadband = deadband
        self.prev_goal_pos = None

    def reset(self):
        self.prev_goal_pos = None

    def __call__(self, cur_pos, cur_rot: R, action):
        a = np.clip(np.asarray(action[:6], dtype=np.float64), -1.0, 1.0)
        dpos = np.clip(a[:3] * self.translation_scale, -self.max_pos_step, self.max_pos_step)
        goal_pos = cur_pos + dpos
        if self.prev_goal_pos is not None and \
                np.max(np.abs(goal_pos - self.prev_goal_pos)) < self.deadband:
            goal_pos = self.prev_goal_pos.copy()
        self.prev_goal_pos = goal_pos.copy()

        current_z = (cur_rot * _DOWN.inv()).as_rotvec()[2]
        az = float(np.clip(a[5] * self.rotation_scale, -self.max_yaw_step, self.max_yaw_step))
        if (current_z < -1.6 and az < 0.0) or (current_z > 2.7 and az > 0.0):
            az = 0.0
        goal_rot = R.from_rotvec([0, 0, az]) * R.from_rotvec([0, 0, current_z]) * _DOWN
        return goal_pos, goal_rot


def _connect_robot(RobotInterface, a, deadline):
    """Connect to the polymetis server, waiting while its robot client starts up."""
    import grpc
    while True:
        try:
            return RobotInterface(ip_address=a.robot_ip, port=a.robot_port, enforce_version=False)
        except grpc.RpcError as e:
            details = e.details() if hasattr(e, "details") else str(e)
            if time.monotonic() < deadline:
                time.sleep(1.0)
                continue
            if "Robot context not valid" in (details or ""):
                raise RuntimeError(
                    f"polymetis server at {a.robot_ip}:{a.robot_port} is up, but its robot client never "
                    "connected to the Franka. Check the launch_robot.sh terminal on the NUC for a libfranka "
                    "error. Usual causes: wrong robot_ip in launcher/conf/robot_client/franka_oncorr_hardware.yaml "
                    "(deoxys used 172.16.1.2), joints locked / FCI not activated / robot in error in Desk, "
                    "or another program (e.g. deoxys) still controlling the arm. Restart launch_robot.sh after fixing."
                ) from None
            raise RuntimeError(
                f"cannot reach the polymetis server at {a.robot_ip}:{a.robot_port} ({details}). "
                "Is launch_robot.sh running on the NUC and is the IP/port right?") from None


class LowLevelPanda(mp.Process):
    def __init__(self,
                 shm_manager: SharedMemoryManager,
                 frequency=100,
                 launch_timeout=15,
                 soft_real_time=False,
                 verbose=False,
                 get_max_k=128,
                 args=None,
                 enable_gelsight: bool = True,
                 gelsight_cfg: Optional[dict] = None,
                 gelsight_codec: Optional[str] = None,
                 **_unused):
        super().__init__(name="LowLevelPanda")
        assert 0 < frequency <= 500
        self.frequency = frequency
        self.launch_timeout = launch_timeout
        self.soft_real_time = soft_real_time
        self.verbose = verbose
        self.args = args

        self.enable_gelsight = enable_gelsight
        self.gelsight_cfg = dict(gelsight_cfg or {})
        self.gelsight_codec = gelsight_codec
        self.tactile_example = {
            f'tactile_right_{k}': v for k, v in
            obs_example(self.gelsight_cfg.get('enable_depth', True)).items()
        } if enable_gelsight else {}

        MAX_PATH_LEN = 4096
        self.input_queue = SharedMemoryQueue.create_from_examples(
            shm_manager=shm_manager,
            examples={
                'cmd': Command.RUN.value,
                'action': np.zeros((7,), dtype=np.float64),
                'target_time': 0.0,
                'gelsight_path': np.array("a" * MAX_PATH_LEN),
                'gelsight_fps': 30.0,
            },
            buffer_size=256)

        example = {
            'ee_states': np.zeros((16,)),
            'joint_states': np.zeros((7,)),
            'joint_states_d': np.zeros((7,)),
            'gripper_states': np.zeros((1,)),
            'action': np.zeros((7,)),
            **self.tactile_example,
            'robot_receive_timestamp': time.time(),
        }
        self.ring_buffer = SharedMemoryRingBuffer.create_from_examples(
            shm_manager=shm_manager, examples=example, get_max_k=get_max_k,
            get_time_budget=0.2, put_desired_frequency=frequency)

        self.ready_event = mp.Event()
        self.reset_request = mp.Event()
        self.reset_event = mp.Event()

    # ========= launch ===========
    def start(self, wait=True):
        super().start()
        if wait:
            self.start_wait()

    def stop(self, wait=True):
        for _ in range(30):
            try:
                self.input_queue.put({'cmd': Command.STOP.value})
                break
            except Exception:
                try:
                    self.input_queue.get()
                except Exception:
                    pass
                time.sleep(0.01)
        if wait:
            self.stop_wait()

    def start_wait(self):
        ready = self.ready_event.wait(self.launch_timeout)
        if not self.is_alive():
            raise RuntimeError(f"[LowLevelPanda] process exited during startup (exitcode={self.exitcode}). "
                               "See the error printed above.")
        if not ready:
            raise TimeoutError(f"[LowLevelPanda] not ready within {self.launch_timeout}s")

    def stop_wait(self):
        self.join()

    @property
    def is_ready(self):
        return self.ready_event.is_set()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # ========= commands ===========
    def schedule_waypoint(self, pose, target_time):
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (7,):
            raise ValueError(f"[LowLevelPanda] action must have shape (7,) (6 + gripper), got {pose.shape}")
        try:
            self.input_queue.put({'cmd': Command.RUN.value, 'action': pose, 'target_time': target_time})
        except Exception as e:
            if self.verbose:
                print(f"[LowLevelPanda] input_queue full: {e}")

    def start_gelsight_recording(self, output_path: str, fps: float = 30.0):
        self.input_queue.put({'cmd': Command.MANIFEEL_START_RECORDING.value,
                              'gelsight_path': str(output_path), 'gelsight_fps': float(fps)})

    def stop_gelsight_recording(self):
        self.input_queue.put({'cmd': Command.MANIFEEL_STOP_RECORDING.value,
                              'gelsight_path': '', 'gelsight_fps': 0.0})

    def zero_gelsight(self):
        self.input_queue.put({'cmd': Command.ZERO_GELSIGHT.value})

    def reset_pose(self):
        self.reset_event.clear()
        self.reset_request.set()

    def is_reset_pose(self):
        return self.reset_event.is_set()

    # ========= state ===========
    def get_state(self, k=None, out=None):
        if k is None:
            return self.ring_buffer.get(out=out)
        return self.ring_buffer.get_last_k(k=k, out=out)

    def get_all_state(self):
        return self.ring_buffer.get_all()

    # ========= process main ===========
    def run(self):
        import os
        import signal
        import torch

        # Ctrl-C goes to the whole process group; let the parent stop us via
        # Command.STOP so the controller is shut down cleanly.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        from polymetis import RobotInterface, GripperInterface

        torch.set_num_threads(1)
        if self.soft_real_time:
            os.sched_setscheduler(0, os.SCHED_RR, os.sched_param(20))

        a = self.args
        f_T_ee = pose_to_mat([0.0, 0.0, a.ee_offset_z], R.from_rotvec([0, 0, a.ee_yaw_offset]))
        ee_T_f = np.linalg.inv(f_T_ee)
        goal_fn = OscYawGoal(a.translation_scale, a.rotation_scale, a.max_pos_step, a.max_yaw_step)
        reset_joints = np.asarray(a.reset_joints if a.reset_joints else DEFAULT_RESET_JOINTS, dtype=np.float64)
        dt = 1.0 / self.frequency

        recorder = None
        robot = gripper = None
        try:
            robot = _connect_robot(RobotInterface, a, deadline=time.monotonic() + max(self.launch_timeout - 2.0, 1.0))
            model = robot.robot_model
            if not a.no_gripper:
                gripper = GripperInterface(ip_address=a.gripper_ip, port=a.gripper_port)

            if self.enable_gelsight:
                try:
                    recorder = GelSightMiniRecorder(**self.gelsight_cfg)
                    recorder.start(wait=False)
                except Exception as e:  # tactile problems must never stop robot control
                    print(f"[LowLevelPanda] GelSight Mini failed to start: {e}", flush=True)
                    recorder = None

            # ---------- helpers ----------
            def read_state():
                s = robot.get_robot_state()
                q = torch.tensor(list(s.joint_positions), dtype=torch.float32)
                pos, quat = model.forward_kinematics(q)
                O_T_f = pose_to_mat(pos.numpy(), R.from_quat(quat.numpy()))
                O_T_ee = O_T_f @ f_T_ee
                return q, np.array(s.joint_velocities), O_T_ee

            q_lo, q_hi = model.get_joint_angle_limits()
            q_lo, q_hi = q_lo.float() + 0.02, q_hi.float() - 0.02
            last_ik_warn = [0.0]

            def command_ee(T_ee, q_now):
                """IK to a joint target. A failed IK solution is never sent: the
                controller keeps its previous target instead."""
                O_T_f = T_ee @ ee_T_f
                pos = torch.tensor(O_T_f[:3, 3], dtype=torch.float32)
                quat = torch.tensor(R.from_matrix(O_T_f[:3, :3]).as_quat(), dtype=torch.float32)
                q_des, ok = robot.solve_inverse_kinematics(pos, quat, q_now, tol=a.ik_tol)
                if not ok or (q_des - q_now).abs().max() > a.max_joint_jump:
                    if time.monotonic() - last_ik_warn[0] > 1.0:
                        last_ik_warn[0] = time.monotonic()
                        print("[LowLevelPanda] IK failed / jump too large for target "
                              f"{O_T_f[:3, 3].round(3)}; holding previous target", flush=True)
                    return False
                robot.update_desired_joint_positions(torch.max(torch.min(q_des, q_hi), q_lo))
                return True

            def start_impedance():
                robot.start_cartesian_impedance()
                goal_fn.reset()

            last_gripper_cmd = [None]

            def command_gripper(g):
                if gripper is None:
                    return
                g = float(g)
                if last_gripper_cmd[0] is not None and abs(g - last_gripper_cmd[0]) < 1e-6:
                    return
                last_gripper_cmd[0] = g
                if g < 0.0:
                    gripper.goto(width=0.08 * abs(g), speed=a.gripper_speed,
                                 force=a.gripper_force, blocking=False)
                else:
                    gripper.grasp(speed=a.gripper_grasp_speed, force=a.gripper_force,
                                  grasp_width=a.gripper_grasp_width,
                                  epsilon_inner=0.01, epsilon_outer=0.01, blocking=False)

            gripper_width = [0.0]

            def publish(q, dq, T_ee, curr_action):
                state = {
                    'ee_states': T_ee.flatten(order='F'),  # column-major like O_T_EE
                    'joint_states': q.numpy().astype(np.float64),
                    'joint_states_d': dq,
                    'gripper_states': np.array([gripper_width[0]]),
                    'action': np.array(curr_action),
                    'robot_receive_timestamp': time.time(),
                    **self.tactile_example,
                }
                if recorder is not None:
                    for k, v in recorder.get_obs().items():
                        state[f'tactile_right_{k}'] = v
                self.ring_buffer.put(state)

            # ---------- start ----------
            start_impedance()
            q, dq, T_ee = read_state()
            curr_action = np.zeros(7)
            interp = None  # (t0, t1, p0, p1, slerp)
            last_T_cmd = T_ee.copy()
            last_health = time.monotonic()
            iter_idx = 0
            keep_running = True
            parent_pid = os.getppid()

            while keep_running:
                t_end = time.monotonic() + dt
                if os.getppid() != parent_pid:
                    print("[LowLevelPanda] main script is gone; stopping the robot process", flush=True)
                    break

                # ---- reset to home joints (non-blocking so state keeps publishing) ----
                if self.reset_request.is_set():
                    self.reset_request.clear()
                    target = reset_joints + np.clip(np.random.randn(7) * 0.005, -0.005, 0.005)
                    command_gripper(-1.0)
                    robot.move_to_joint_positions(torch.tensor(target, dtype=torch.float32), blocking=False)
                    deadline = time.monotonic() + 30.0
                    while robot.is_running_policy():
                        if time.monotonic() > deadline:
                            raise RuntimeError("[LowLevelPanda] robot reset timed out after 30 s")
                        q, dq, T_ee = read_state()
                        publish(q, dq, T_ee, curr_action)
                        time.sleep(dt)
                    start_impedance()
                    q, dq, T_ee = read_state()
                    last_T_cmd = T_ee.copy()
                    interp = None
                    # drop actions that queued up during the reset
                    try:
                        self.input_queue.get_all()
                    except Empty:
                        pass
                    self.reset_event.set()

                # ---- commands, in order ----
                new_action = None
                try:
                    commands = self.input_queue.get_all()
                except Empty:
                    commands = {'cmd': []}
                for i, cmd in enumerate(commands['cmd']):
                    if cmd == Command.STOP.value:
                        keep_running = False
                        break
                    elif cmd == Command.RUN.value:
                        new_action = np.array(commands['action'][i]).reshape(7)
                    elif cmd == Command.MANIFEEL_START_RECORDING.value:
                        if recorder is not None:
                            recorder.start_recording(str(commands['gelsight_path'][i]),
                                                     fps=float(commands['gelsight_fps'][i]),
                                                     codec=self.gelsight_codec)
                    elif cmd == Command.MANIFEEL_STOP_RECORDING.value:
                        if recorder is not None:
                            recorder.stop_recording()
                    elif cmd == Command.ZERO_GELSIGHT.value:
                        if recorder is not None:
                            recorder.zero()
                if not keep_running:
                    break

                q, dq, T_ee = read_state()

                # ---- new action -> new goal, interpolated from the last command ----
                if new_action is not None:
                    curr_action = new_action
                    goal_pos, goal_rot = goal_fn(T_ee[:3, 3], R.from_matrix(T_ee[:3, :3]), new_action)
                    now = time.monotonic()
                    rots = R.from_matrix(np.stack([last_T_cmd[:3, :3], goal_rot.as_matrix()]))
                    interp = (now, now + max(a.interp_time, 1e-3), last_T_cmd[:3, 3].copy(), goal_pos,
                              Slerp([0.0, 1.0], rots))
                    command_gripper(new_action[6])

                if interp is not None:
                    t0, t1, p0, p1, slerp = interp
                    s = float(np.clip((time.monotonic() - t0) / (t1 - t0), 0.0, 1.0))
                    T_cmd = pose_to_mat(p0 + s * (p1 - p0), slerp([s])[0])
                    try:
                        if command_ee(T_cmd, q):
                            last_T_cmd = T_cmd
                        else:
                            interp = None
                            goal_fn.reset()
                    except Exception as e:
                        print(f"[LowLevelPanda] update failed ({e}); restarting impedance controller", flush=True)
                        start_impedance()
                        last_T_cmd = T_ee.copy()
                        interp = None
                    if interp is not None and s >= 1.0:
                        interp = None

                # ---- low-rate health check + gripper width ----
                if time.monotonic() - last_health > 0.25:
                    last_health = time.monotonic()
                    if gripper is not None:
                        try:
                            gripper_width[0] = float(gripper.get_state().width)
                        except Exception:
                            pass
                    if not robot.is_running_policy():
                        print("[LowLevelPanda] controller not running (reflex/error?) -> restarting", flush=True)
                        start_impedance()
                        q, dq, T_ee = read_state()
                        last_T_cmd = T_ee.copy()
                        interp = None

                publish(q, dq, T_ee, curr_action)
                if iter_idx == 0:
                    self.ready_event.set()
                iter_idx += 1
                sleep = t_end - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            if recorder is not None:
                recorder.stop()
            if robot is not None:
                try:
                    robot.terminate_current_policy()
                except Exception:
                    pass
