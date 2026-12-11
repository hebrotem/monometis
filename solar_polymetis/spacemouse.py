"""SpaceMouse driver + input2action, vendored from deoxys so the polymetis
stack has no deoxys dependency.

The numbers (0.005 per tick, x200 for position, x75 for rotation, the axis
remap and the gripper mapping) are identical to
deoxys.utils.io_devices.spacemouse / deoxys.utils.input_utils, so actions
recorded here have the same scale as the ones you recorded with deoxys.
"""
import threading
import time

import numpy as np

try:
    import hid
except ModuleNotFoundError as exc:  # pragma: no cover
    raise ImportError("SpaceMouse needs the `hidapi` package: pip install hidapi") from exc


def _to_int16(y1, y2):
    x = y1 | (y2 << 8)
    if x >= 32768:
        x = -(65536 - x)
    return x


def _convert(b1, b2, axis_scale=350.0):
    return float(np.clip(_to_int16(b1, b2) / axis_scale, -1.0, 1.0))


class SpaceMouse:
    def __init__(self, vendor_id=9583, product_id=50741,
                 pos_sensitivity=1.0, rot_sensitivity=1.0):
        self.device = hid.device()
        self.device.open(vendor_id, product_id)
        print(f"[SpaceMouse] {self.device.get_manufacturer_string()} "
              f"{self.device.get_product_string()}", flush=True)
        self.pos_sensitivity = pos_sensitivity
        self.rot_sensitivity = rot_sensitivity
        self.x = self.y = self.z = 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self._control = np.zeros(6)
        self._reset_state = 0
        self._enabled = False
        self.single_click_and_hold = False
        self._running = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def _reset_internal_state(self):
        self.x = self.y = self.z = 0.0
        self.roll = self.pitch = self.yaw = 0.0
        self._control = np.zeros(6)
        self.single_click_and_hold = False

    def start_control(self):
        self._reset_internal_state()
        self._reset_state = 0
        self._enabled = True

    def stop(self):
        """Stop the reader thread first, then close: closing a hid device while
        another thread is blocked in read() can deadlock with the libusb backend."""
        self._running = False
        self.thread.join(timeout=1.0)
        try:
            self.device.close()
        except Exception:
            pass

    def get_controller_state(self):
        control = np.array(self._control)
        dpos = control[:3] * 0.005 * self.pos_sensitivity
        roll, pitch, yaw = control[3:] * 0.005 * self.rot_sensitivity
        return dict(
            dpos=dpos,
            raw_drotation=np.array([roll, pitch, yaw]),
            grasp=1.0 if self.single_click_and_hold else -1.0,
            reset=self._reset_state,
        )

    def run(self):
        while self._running:
            try:
                d = self.device.read(13, timeout_ms=100)  # timed, so stop() never waits on a blocked read
            except Exception:
                if not self._running:
                    return
                time.sleep(0.01)
                continue
            if not d or not self._enabled:
                continue
            if d[0] == 1:  # translation
                self.y = _convert(d[1], d[2])
                self.x = _convert(d[3], d[4])
                self.z = _convert(d[5], d[6]) * -1.0
            if d[0] == 2:  # rotation
                self.roll = _convert(d[1], d[2])
                self.pitch = _convert(d[3], d[4])
                self.yaw = _convert(d[5], d[6])
                self._control = [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]
            elif d[0] == 3:  # buttons
                if d[1] == 1:
                    self.single_click_and_hold = True
                if d[1] == 0:
                    self.single_click_and_hold = False
                if d[1] == 2:
                    self._reset_state = 1
                    self._enabled = False
                    self._reset_internal_state()


def input2action(device, controller_type="OSC_YAW", gripper_dof=1,
                 gripper_open_val=-1.0, gripper_close_val=-0.04):
    """Same output as deoxys input2action: 7-D [dpos(3), drot(3), gripper]."""
    state = device.get_controller_state()
    dpos = state["dpos"].copy()
    grasp = float(np.clip(state["grasp"], -1.0, 1.0))
    grasp_mapped = float(np.interp(grasp, [-1.0, 1.0], [gripper_open_val, gripper_close_val]))
    drotation = state["raw_drotation"][[1, 0, 2]]
    if state["reset"]:
        return None, grasp_mapped
    if controller_type in ("OSC_POSE", "OSC_YAW"):
        drotation[2] = -drotation[2]
        drotation = drotation * 75
        dpos = dpos * 200
    elif controller_type == "OSC_POSITION":
        drotation[:] = 0
        dpos = dpos * 200
    else:
        raise ValueError(f"unsupported controller_type {controller_type}")
    return np.concatenate([dpos, drotation, [grasp_mapped] * gripper_dof]), grasp_mapped
