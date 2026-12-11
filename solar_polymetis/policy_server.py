"""Serve a diffusion_policy checkpoint to rollout_policy.py over ZeroMQ.

Run this in the env where your policy already works (e.g. `conda activate deoxys`),
so the robot side (polymetis `robo` env, torch 2.0 / hydra 1.0) and the policy
side (torch 2.5 / hydra 1.2) never share a Python process:

    python solar_polymetis/policy_server.py -i path/to/latest.ckpt --bind tcp://127.0.0.1:5570

Messages are pickles; bind to 127.0.0.1 or a trusted LAN only.
"""
import argparse
import os
import pickle
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import zmq  # noqa: E402

from solar_polymetis.policy import DiffusionPolicyRunner  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", required=True, help="diffusion_policy checkpoint (.ckpt)")
    p.add_argument("--bind", default="tcp://127.0.0.1:5570")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-inference-steps", type=int, default=None)
    args = p.parse_args()

    runner = DiffusionPolicyRunner(args.input, device=args.device,
                                   num_inference_steps=args.num_inference_steps)
    print(f"[policy_server] loaded {args.input}; meta={runner.meta}", flush=True)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.bind(args.bind)
    print(f"[policy_server] listening on {args.bind}", flush=True)
    try:
        while True:
            msg = pickle.loads(sock.recv())
            try:
                kind = msg.get("type")
                if kind == "meta":
                    reply = runner.meta
                elif kind == "reset":
                    runner.reset()
                    reply = {"ok": True}
                elif kind == "infer":
                    t0 = time.monotonic()
                    action = runner.predict(msg["obs"])
                    reply = {"action": action, "latency": time.monotonic() - t0}
                else:
                    reply = {"error": f"unknown message type {kind!r}"}
            except Exception as exc:
                traceback.print_exc()
                reply = {"error": repr(exc)}
            sock.send(pickle.dumps(reply, protocol=pickle.HIGHEST_PROTOCOL))
    except KeyboardInterrupt:
        pass
    finally:
        sock.close(linger=0)
        ctx.term()


if __name__ == "__main__":
    main()
