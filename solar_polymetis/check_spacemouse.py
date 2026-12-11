"""Print the SpaceMouse actions that collect_data.py would send (no robot needed).

    python solar_polymetis/check_spacemouse.py

Push / twist the puck: the numbers should change (|a| up to ~0.8). Left button
holds the gripper value at -0.04 (close). The RIGHT button means "reset": in
collect_data.py it resets the robot and re-enables teleop (while recording it
pauses teleop until you end the episode).
Stop any running collect_data.py first: only one program can hold the SpaceMouse.
"""
import argparse
import time

import numpy as np

from solar_polymetis.spacemouse import SpaceMouse, input2action


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vendor-id", type=int, default=9583)
    p.add_argument("--product-id", type=int, default=50741)
    args = p.parse_args()
    try:
        dev = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id, pos_sensitivity=0.8)
    except OSError as e:
        raise SystemExit(f"cannot open SpaceMouse ({e}). Is another collect_data.py / rollout still running? "
                         "Also check permissions: ls -l /dev/hidraw* and the 3Dconnexion udev rule.")
    dev.start_control()
    print("Move the SpaceMouse. Ctrl-C to stop.")
    try:
        while True:
            a, _ = input2action(dev, controller_type="OSC_YAW", gripper_open_val=-1.0, gripper_close_val=-0.04)
            if a is None:
                print("teleop DISABLED (right button pressed) -- restart this script", flush=True)
            else:
                print("dpos %s  dyaw %+.3f  gripper %+.2f" % (np.round(a[:3], 3), a[5], a[6]), flush=True)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        dev.stop()


if __name__ == "__main__":
    main()
