"""Start a local polymetis PyBullet robot server for dry runs (no hardware).

    conda activate robo
    python solar_polymetis/launch_sim.py            # serves 127.0.0.1:50061
    python solar_polymetis/collect_data.py --robot-ip 127.0.0.1 --robot-port 50061 \
        --no-gripper --tactile-sensor none --output-dir data/sim_test

polysim imports the Habitat env unconditionally, which needs `magnum`; we stub
that module out since only the PyBullet sim is used. Extra hydra overrides are
passed through (e.g. `gui=true`, `port=50051`).
"""
import os
import runpy
import sys
import types

stub = types.ModuleType("polysim.envs.habitat_manipulator")
stub.HabitatManipulatorEnv = None
sys.modules["polysim.envs.habitat_manipulator"] = stub

conf = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "polymetis", "conf")
os.environ["LD_LIBRARY_PATH"] = os.path.join(sys.prefix, "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
launcher = os.path.join(sys.prefix, "bin", "launch_robot.py")
sys.argv = [launcher, "--config-path", conf, "--config-name", "launch_robot",
            "robot_client=franka_sim", "use_real_time=false", "gui=false",
            "ip=127.0.0.1", "port=50061"] + sys.argv[1:]
runpy.run_path(launcher, run_name="__main__")
