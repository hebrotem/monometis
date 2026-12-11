"""Policy wrappers for rollout_policy.py.

Two interchangeable classes, both exposing
    .meta    -> dict(shape_meta=..., n_obs_steps=int, obs_resolution=(w, h) or None)
    .reset()
    .predict(env_obs: dict[str, np.ndarray]) -> np.ndarray (T, action_dim)

* DiffusionPolicyRunner: loads a diffusion_policy checkpoint in-process with
  portable_ckpt (no hydra/omegaconf version coupling; works in the `robo` env).
* RemotePolicy: talks to policy_server.py over ZeroMQ, so the policy can live
  in a different conda env (e.g. your `deoxys` env with hydra 1.2 / torch 2.5)
  or on another machine, while the robot side runs in the polymetis `robo` env.

The wire format is pickle over a REQ/REP socket. Only connect to a server you
run yourself on a trusted network.
"""
import pickle
import time

import numpy as np


class DiffusionPolicyRunner:
    """In-process policy. Loads the checkpoint with portable_ckpt, which works in the polymetis
    `robo` env (omegaconf 2.0 / hydra 1.0) as well as in the training env, so a rollout needs
    no second Python env and no policy server."""

    def __init__(self, ckpt_path, device="cuda:0", num_inference_steps=None):
        import torch
        from solar_polymetis.portable_ckpt import load_policy

        self.torch = torch
        self.device = device
        self.policy, meta = load_policy(ckpt_path, device=device, num_inference_steps=num_inference_steps)
        self.shape_meta = meta["shape_meta"]
        self.meta = dict(shape_meta=meta["shape_meta"], n_obs_steps=meta["n_obs_steps"],
                         obs_resolution=meta["obs_resolution"])

    def reset(self):
        self.policy.reset()

    def predict(self, env_obs):
        # build_policy_obs = get_real_obs_dict + other low_dim keys in shape_meta (e.g. ptz_state,
        # robot_gripper_width) + robot_eef_pos/quat derived from robot_eef_pose. Identical to
        # get_real_obs_dict for shape_metas without such keys.
        from solar.panda_env.real_world.ptz_env import build_policy_obs
        from solar.panda_env.common.pytorch_util import dict_apply
        torch = self.torch
        obs_np = build_policy_obs(env_obs, self.shape_meta)
        obs = dict_apply(obs_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
        with torch.no_grad():
            result = self.policy.predict_action(obs)
        return result["action"][0].detach().cpu().numpy()


class RemotePolicy:
    def __init__(self, endpoint, timeout_s=10.0):
        import zmq
        self.zmq = zmq
        self.endpoint = endpoint
        self.timeout_ms = int(timeout_s * 1000)
        self.ctx = zmq.Context()
        self._connect()
        self.meta = self._call({"type": "meta"})
        print(f"[RemotePolicy] {endpoint}: n_obs_steps={self.meta['n_obs_steps']} "
              f"obs keys={list(self.meta['shape_meta']['obs'].keys())}", flush=True)

    def _connect(self):
        zmq = self.zmq
        self.sock = self.ctx.socket(zmq.REQ)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.sock.connect(self.endpoint)

    def _call(self, msg):
        try:
            self.sock.send(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))
            reply = pickle.loads(self.sock.recv())
        except self.zmq.Again:
            self.sock.close(linger=0)
            self._connect()  # REQ socket is stuck after a timeout; rebuild it
            raise TimeoutError(f"policy server {self.endpoint} did not answer in {self.timeout_ms} ms")
        if isinstance(reply, dict) and "error" in reply:
            raise RuntimeError(f"policy server error: {reply['error']}")
        return reply

    def _needed_keys(self):
        keys = set(self.meta["shape_meta"]["obs"].keys())
        if "robot_eef_pos" in keys or "robot_eef_quat" in keys:
            keys.add("robot_eef_pose")
        return keys

    def reset(self):
        self._call({"type": "reset"})

    def predict(self, env_obs):
        keys = self._needed_keys()
        obs = {k: np.asarray(v) for k, v in env_obs.items() if k in keys}
        t0 = time.monotonic()
        reply = self._call({"type": "infer", "obs": obs})
        self.last_latency = time.monotonic() - t0
        return np.asarray(reply["action"])

    def close(self):
        self.sock.close(linger=0)
        self.ctx.term()
