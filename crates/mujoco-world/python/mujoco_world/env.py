"""A Gymnasium-style environment over any compiled task.

`TaskEnv` wraps a `Task` (from `CompiledWorld.task`) with observation and action
spaces, action repeat (a control period of several MuJoCo steps), a default
`mujoco.Renderer` for image observations, and three action modes:

* ``"absolute"``: the task's native controls (for OSC arms, absolute grip-site pose
  xyz + quaternion wxyz and gripper closure per arm; mobile bases add absolute base
  targets);
* ``"delta"``: per arm, a translation delta (m), an axis-angle rotation delta (rad)
  and the gripper closure, applied to the current commanded pose;
* ``"joint"``: per arm, absolute arm joint positions plus gripper closure, converted to
  pose commands through forward kinematics.

Gymnasium is optional: when installed, `TaskEnv` subclasses `gymnasium.Env` and
exposes `gymnasium.spaces`; otherwise it offers the same methods with small `Box`
stand-ins.
"""

from __future__ import annotations

import os
from typing import Any, Literal

import mujoco
import numpy as np

from .task import Task

try:  # pragma: no cover - exercised when gymnasium is installed
    import gymnasium as _gym
    from gymnasium import spaces as _spaces

    _Base = _gym.Env
except ImportError:  # pragma: no cover
    _gym = None
    _spaces = None
    _Base = object

ActionMode = Literal["absolute", "delta", "joint"]
ObservationMode = Literal["state", "image", "both"]


class Box:
    """Minimal stand-in for `gymnasium.spaces.Box` when Gymnasium is absent."""

    def __init__(self, low, high, shape=None, dtype=np.float32):
        self.dtype = np.dtype(dtype)
        self.shape = tuple(shape) if shape is not None else np.shape(low)
        self.low = np.broadcast_to(np.asarray(low, dtype=self.dtype), self.shape).copy()
        self.high = np.broadcast_to(np.asarray(high, dtype=self.dtype), self.shape).copy()

    def sample(self, rng: np.random.Generator | None = None):
        rng = rng or np.random.default_rng()
        low = np.where(np.isfinite(self.low), self.low, -1.0)
        high = np.where(np.isfinite(self.high), self.high, 1.0)
        return rng.uniform(low, high).astype(self.dtype)

    def contains(self, x) -> bool:
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))


def _box(low, high, shape=None, dtype=np.float32):
    if _spaces is not None:
        return _spaces.Box(low=low, high=high, shape=shape, dtype=dtype)
    return Box(low, high, shape, dtype)


def _dict(spaces: dict):
    if _spaces is not None:
        return _spaces.Dict(spaces)
    return spaces


def load_plugins(path: str | os.PathLike[str] | None = None) -> None:
    """Load the controller plugin library from `path` or $MUJOCO_WORLD_PLUGIN_LIBRARY."""
    path = path or os.environ.get("MUJOCO_WORLD_PLUGIN_LIBRARY")
    if path and str(path) not in _loaded:
        mujoco.mj_loadPluginLibrary(str(path))
        _loaded.add(str(path))


_loaded: set[str] = set()


class MujocoRenderer:
    """A `Rendering` callback backed by `mujoco.Renderer` (one per image size)."""

    def __init__(self) -> None:
        self._renderers: dict[tuple[int, int, int], mujoco.Renderer] = {}
        self._option = mujoco.MjvOption()

    def __call__(self, model, data, *, camera, width, height, groups):
        key = (id(model), width, height)
        renderer = self._renderers.get(key)
        if renderer is None:
            renderer = self._renderers[key] = mujoco.Renderer(model, height, width)
        option = self._option
        if groups is not None:
            option.geomgroup[:] = [i in groups for i in range(len(option.geomgroup))]
        renderer.update_scene(data, camera=camera if camera is not None else -1, scene_option=option)
        return renderer.render()

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()


def _flatten(observation) -> np.ndarray:
    if isinstance(observation, dict):
        return np.concatenate([np.ravel(observation[k]).astype(np.float32) for k in sorted(observation)])
    return np.ravel(observation).astype(np.float32)


class TaskEnv(_Base):
    """Gymnasium-style episodes over a compiled `Task`."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        task: Task,
        *,
        action_mode: ActionMode = "absolute",
        observation: ObservationMode = "state",
        control_period: int = 25,
        renderer=None,
        delta_scale: tuple[float, float] = (0.05, 0.2),
        flatten: bool = False,
        render_mode: str | None = "rgb_array",
    ) -> None:
        if control_period < 1:
            raise ValueError("control_period must be at least one MuJoCo step")
        if action_mode not in ("absolute", "delta", "joint"):
            raise ValueError(f"Unknown action mode {action_mode!r}")
        self.task = task
        self.model = task.model
        self.action_mode = action_mode
        self.observation_mode = observation
        self.control_period = control_period
        self.delta_scale = delta_scale
        self.flatten = flatten
        self.render_mode = render_mode
        self.renderer = renderer if renderer is not None else (MujocoRenderer() if observation != "state" or render_mode else None)
        self.data: mujoco.MjData | None = None
        self._arms = self._find_arms()
        self._seed = 0
        self.action_space = self._action_space()
        self.observation_space = None
        self._command = np.zeros(task.action_size)

    # ---------------------------------------------------------------- arms

    def _find_arms(self) -> list[dict]:
        """Per OSC control group: action slice, joints and grip site."""
        arms = []
        start = 0
        for group in self.task._spec.get("controls", ()):
            n = len(group["names"])
            osc = group.get("osc")
            if osc and n == 8:
                plugin = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_PLUGIN, self.task._exports.get(osc["instance"], osc["instance"]))
                site_name = None
                # The OSC site is the plugin's `site` config; recover it from the initial control expression.
                for node in group["initial"][:1]:
                    site_name = node["args"][0]["name"] if node.get("op") == "index" else None
                joints = [self.task._joint_slots(j)[0] for j in osc["joints"]]
                arms.append({"slice": slice(start, start + n), "joints": joints, "site": site_name, "plugin": plugin})
            start += n
        return arms

    def _action_space(self):
        n = self.task.action_size
        if self.action_mode == "absolute" or not self._arms:
            low = np.full(n, -np.inf, dtype=np.float32)
            high = np.full(n, np.inf, dtype=np.float32)
            for arm in self._arms:
                low[arm["slice"].stop - 1], high[arm["slice"].stop - 1] = -1, 1
            return _box(low, high, (n,))
        sizes = []
        for arm in self._arms:
            sizes.append(7 if self.action_mode == "delta" else len(arm["joints"]) + 1)
        rest = n - sum(a["slice"].stop - a["slice"].start for a in self._arms)
        dim = sum(sizes) + rest
        if self.action_mode == "delta":
            return _box(-1.0, 1.0, (dim,))
        return _box(-np.pi * 2, np.pi * 2, (dim,))

    def _convert(self, action: np.ndarray) -> np.ndarray:
        """Map an action in the configured mode to native controls."""
        if self.action_mode == "absolute" or not self._arms:
            return action
        native = self._command.copy()
        cursor = 0
        covered = set()
        for arm in self._arms:
            s = arm["slice"]
            covered.update(range(s.start, s.stop))
            if self.action_mode == "delta":
                dpos, drot, grip = action[cursor:cursor + 3], action[cursor + 3:cursor + 6], action[cursor + 6]
                cursor += 7
                pos = native[s.start:s.start + 3] + np.clip(dpos, -1, 1) * self.delta_scale[0]
                quat = native[s.start + 3:s.start + 7].copy()
                angle = float(np.linalg.norm(drot))
                if angle > 1e-9:
                    rot = np.empty(4)
                    mujoco.mju_axisAngle2Quat(rot, drot / angle, min(angle, 1.0) * self.delta_scale[1])
                    out = np.empty(4)
                    mujoco.mju_mulQuat(out, rot, quat)
                    quat = out
                native[s.start:s.start + 3] = pos
                native[s.start + 3:s.start + 7] = quat / np.linalg.norm(quat)
                native[s.stop - 1] = np.clip(grip, -1, 1)
            else:
                k = len(arm["joints"])
                q = action[cursor:cursor + k]
                grip = action[cursor + k]
                cursor += k + 1
                pose = self._fk(arm, q)
                native[s.start:s.start + 7] = pose
                native[s.stop - 1] = np.clip(grip, -1, 1)
        rest = [i for i in range(len(native)) if i not in covered]
        native[rest] = action[cursor:cursor + len(rest)]
        return native

    def _fk(self, arm: dict, q: np.ndarray) -> np.ndarray:
        scratch = self._scratch
        scratch.qpos[:] = self.data.qpos
        scratch.qpos[arm["joints"]] = q
        mujoco.mj_kinematics(self.model, scratch)
        site = scratch.site(self.task._exports.get(arm["site"], arm["site"]))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, site.xmat)
        return np.concatenate([site.xpos, quat])

    # ---------------------------------------------------------------- episodes

    def _observe(self):
        obs = self.task.observe(self.data, mode=self.observation_mode, renderer=self.renderer)
        if self.flatten and self.observation_mode == "state":
            return _flatten(obs)
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self._seed = int(seed)
        else:
            self._seed += 1
        self.data = self.task.reset(seed=self._seed)
        self._scratch = mujoco.MjData(self.model)
        self._command = self.data.ctrl[self.task._action_indices].copy()
        self._steps = 0
        observation = self._observe()
        if self.observation_space is None:
            self.observation_space = self._space_for(observation)
        info = {"instruction": self.task.instructions[0] if self.task.instructions else "", "seed": self._seed}
        return observation, info

    def _space_for(self, observation):
        if isinstance(observation, dict):
            return _dict({k: self._space_for(v) for k, v in observation.items()})
        arr = np.asarray(observation)
        if arr.dtype == np.uint8:
            return _box(0, 255, arr.shape, np.uint8)
        return _box(-np.inf, np.inf, arr.shape, np.float32)

    def step(self, action):
        if self.data is None:
            raise RuntimeError("Call reset() before step()")
        native = self._convert(np.asarray(action, dtype=np.float64))
        self._command = native.copy()
        reward = 0.0
        for _ in range(self.control_period):
            _, r, terminated, truncated, info = self.task.step(self.data, native)
            reward = r
            if terminated or truncated or info["success"]:
                break
        observation = self._observe()
        info = dict(info)
        return observation, float(reward), bool(terminated or info["success"]), bool(truncated), info

    def render(self):
        if self.data is None:
            return None
        renderer = self.renderer or MujocoRenderer()
        width, height = self.task.image_size
        return renderer(self.model, self.data, camera=self.task.camera, width=width, height=height, groups=self.task.groups)

    def close(self):
        if isinstance(self.renderer, MujocoRenderer):
            self.renderer.close()


def make(source: str = "@indoor/indoor", *, seed: int = 0, parameters: dict[str, Any] | None = None,
         repository=None, cache=None, plugins: str | None = None, **kwargs) -> TaskEnv:
    """Compile (or load from `cache`) a world and wrap its task.

    `cache` is a `WorldCache` or a directory path; `plugins` the controller library
    (default: $MUJOCO_WORLD_PLUGIN_LIBRARY).
    """
    from . import AssetRepository
    from .cache import WorldCache

    load_plugins(plugins)
    if cache is not None and not isinstance(cache, WorldCache):
        cache = WorldCache(cache)
    repository = repository or AssetRepository.discover()
    if cache is not None:
        world = cache.get(repository, source, seed=seed, parameters=parameters or {})
    else:
        world = repository.load(source).compile(seed=seed, parameters=parameters or {})
    if world.task is None:
        raise ValueError(f"{source} declares no task")
    return TaskEnv(world.task, **kwargs)
