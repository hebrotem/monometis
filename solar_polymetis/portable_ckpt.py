"""Load a diffusion_policy checkpoint without hydra / omegaconf version coupling.

Why: checkpoints are written by the training env (omegaconf 2.3, hydra 1.2). The polymetis
`robo` env pins omegaconf 2.0 / hydra 1.0, which can't use the pickled config object
(`TypeError: issubclass() arg 1 must be a class`) and can't resolve the nested
`${eval:'${a}+${b}'}` interpolations diffusion_policy configs use. So `robo` couldn't load
a policy in-process, and rollouts needed policy_server.py running in another env.

How: the checkpoint is unpickled with every omegaconf class mapped to a stand-in, and the
config is rebuilt as plain dicts / lists. `${...}` and `${eval:...}` are resolved here,
the policy is built from cfg.policy by a small `_target_` instantiator (no hydra), and the
model / EMA weights are loaded. The training workspace (wandb, datasets, numba) is never
imported. Only the policy's own modules are: diffusion_policy, diffusers, einops, torch.

    policy, meta = load_policy(ckpt, device="cuda:0")
    meta = read_meta(ckpt)        # shape_meta, n_obs_steps; CPU only, no model built
"""
import importlib
import os
import re
import sys

DP_ROOT_DEFAULT = os.path.expanduser("~/Project/solar/third_party/diffusion_policy")


def _ensure_diffusion_policy_importable():
    try:
        import diffusion_policy  # noqa: F401
        if getattr(diffusion_policy, "__path__", None):
            return
    except ImportError:
        pass
    root = os.environ.get("DIFFUSION_POLICY_ROOT", DP_ROOT_DEFAULT)
    if root not in sys.path:
        sys.path.insert(0, root)


# ---------------------------------------------------------------------------- unpickling

class _Stub:
    """Stand-in for any omegaconf class; keeps the pickled state."""

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self._state = state


_STUBS = {}


def _stub_class(module, name):
    key = (module, name)
    if key not in _STUBS:
        _STUBS[key] = type(name, (_Stub,), {"__module__": "portable_ckpt_stub"})
    return _STUBS[key]


def _make_pickle_module():
    import dill

    class Unpickler(dill.Unpickler):
        def find_class(self, module, name):
            if module == "omegaconf" or module.startswith("omegaconf."):
                return _stub_class(module, name)
            return super().find_class(module, name)

    mod = type(sys)("portable_ckpt_pickle")
    mod.Unpickler = Unpickler
    mod.load = lambda f, **kw: Unpickler(f, **kw).load()
    mod.__name__ = "portable_ckpt_pickle"
    return mod


def _to_plain(x):
    if isinstance(x, _Stub):
        name = type(x).__name__
        state = getattr(x, "_state", None)
        if isinstance(state, tuple):          # (dict_state, slot_state)
            state = state[0] or state[1]
        state = state or {}
        if name in ("DictConfig", "ListConfig"):
            return _to_plain(state.get("_content"))
        if name.endswith("Node"):
            return _to_plain(state.get("_val"))
        return None                           # Metadata etc.
    if isinstance(x, dict):
        return {k: _to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_plain(v) for v in x]
    return x


def _torch_load(path):
    import torch
    with open(path, "rb") as f:
        return torch.load(f, map_location="cpu", pickle_module=_make_pickle_module())


# ---------------------------------------------------------------------------- interpolation

_INNER = re.compile(r"\$\{([^${}]*)\}")


def _lookup(root, dotted):
    node = root
    for part in dotted.strip().split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def _resolve_str(s, root, depth):
    if depth > 50:
        raise RecursionError(f"interpolation too deep: {s}")
    while True:
        m = _INNER.search(s)
        if m is None:
            return s
        expr = m.group(1)
        if expr.startswith("eval:"):
            val = eval(expr[5:].strip().strip("'\""), {}, {})   # same as the training config's resolver
        elif expr.startswith("now:"):
            val = ""                                            # only used in output-dir names
        else:
            val = resolve(_lookup(root, expr), root, depth + 1)
        if m.span() == (0, len(s)):
            return val
        s = s[:m.start()] + str(val) + s[m.end():]


def resolve(node, root, depth=0):
    if isinstance(node, dict):
        return {k: resolve(v, root, depth) for k, v in node.items()}
    if isinstance(node, list):
        return [resolve(v, root, depth) for v in node]
    if isinstance(node, str) and "${" in node:
        return _resolve_str(node, root, depth)
    return node


# ---------------------------------------------------------------------------- instantiate

def _locate(path):
    module, _, attr = path.replace("TVB", "diffusion_policy").rpartition(".")
    return getattr(importlib.import_module(module), attr)


def instantiate(node):
    """Recursive `_target_` instantiation (what hydra.utils.instantiate does for DP configs)."""
    if isinstance(node, dict):
        if "_target_" in node:
            kwargs = {k: instantiate(v) for k, v in node.items() if not k.startswith("_")}
            return _locate(node["_target_"])(**kwargs)
        return {k: instantiate(v) for k, v in node.items()}
    if isinstance(node, list):
        return [instantiate(v) for v in node]
    return node


# ---------------------------------------------------------------------------- public API

def read_checkpoint(path):
    """-> (cfg as plain dict with interpolations left in, state_dicts)."""
    _ensure_diffusion_policy_importable()
    payload = _torch_load(path)
    return _to_plain(payload["cfg"]), payload["state_dicts"]


def meta_from_cfg(cfg):
    shape_meta = resolve(cfg.get("shape_meta", cfg["task"]["shape_meta"]), cfg)
    obs_res = None
    for attr in shape_meta["obs"].values():
        if attr.get("type", "low_dim") == "rgb":
            _, h, w = attr["shape"]
            obs_res = (w, h)
            break
    return dict(shape_meta=shape_meta,
                n_obs_steps=int(resolve(cfg.get("n_obs_steps", 2), cfg)),
                obs_resolution=obs_res)


def read_meta(path):
    """shape_meta / n_obs_steps / obs_resolution from a checkpoint, without building the model."""
    cfg, _ = read_checkpoint(path)
    return meta_from_cfg(cfg)


def load_policy(path, device="cuda:0", num_inference_steps=None):
    """-> (policy in eval mode on device, meta dict)."""
    cfg, state_dicts = read_checkpoint(path)
    policy = instantiate(resolve(cfg["policy"], cfg))
    use_ema = bool(resolve(cfg.get("training", {}).get("use_ema", False), cfg))
    key = "ema_model" if use_ema and "ema_model" in state_dicts else "model"
    policy.load_state_dict(state_dicts[key])
    policy.eval().to(device)
    policy.num_inference_steps = num_inference_steps or int(resolve(cfg.get("num_inference_steps", 20), cfg))
    meta = meta_from_cfg(cfg)
    meta["weights"] = key
    return policy, meta
