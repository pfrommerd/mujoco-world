"""Evaluate declarative TSX tasks against upstream MuJoCo data."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from typing import Literal, Protocol
from weakref import WeakKeyDictionary

import mujoco
import numpy as np

from ._task_geometry import bottom, coverage, sampled_contact, qmul, rotate

ObservationMode = Literal["state", "image", "both"]


class Rendering(Protocol):
    """Produce an image observation from the current MuJoCo state."""

    def __call__(
        self, model: mujoco.MjModel, data: mujoco.MjData, *,
        camera: str | None, width: int, height: int, groups: tuple[int, ...] | None,
    ) -> np.ndarray: ...


_UNARY = {
    "abs": np.abs, "all": np.all, "arccos": np.arccos, "cos": np.cos,
    "neg": np.negative, "norm": np.linalg.norm, "not": np.logical_not,
    "sin": np.sin, "tanh": np.tanh, "float": np.float64, "any": np.any,
    "sqrt": lambda v: np.sqrt(np.maximum(v, 0)), "exp": np.exp, "sum": np.sum,
    "amax": np.max, "amin": np.min,
    "unit": lambda v: v / max(np.linalg.norm(v), 1e-12),
    "qinv": lambda q: q * np.array([1, -1, -1, -1]) / np.dot(q, q),
}
_BINARY = {
    "add": np.add, "and": np.logical_and, "cross": np.cross, "div": np.divide,
    "dot": np.dot, "ge": np.greater_equal, "gt": np.greater, "le": np.less_equal,
    "lt": np.less, "minimum": np.minimum, "maximum": np.maximum, "or": np.logical_or,
    "mul": np.multiply, "qmul": qmul,
    "rotate": rotate, "sub": np.subtract,
}
_OBJECTS = {
    "actuator": mujoco.mjtObj.mjOBJ_ACTUATOR, "body": mujoco.mjtObj.mjOBJ_BODY,
    "camera": mujoco.mjtObj.mjOBJ_CAMERA, "geom": mujoco.mjtObj.mjOBJ_GEOM,
    "joint": mujoco.mjtObj.mjOBJ_JOINT, "plugin": mujoco.mjtObj.mjOBJ_PLUGIN,
    "site": mujoco.mjtObj.mjOBJ_SITE,
}
_WIDTHS = {
    mujoco.mjtJoint.mjJNT_FREE: (7, 6), mujoco.mjtJoint.mjJNT_BALL: (4, 3),
    mujoco.mjtJoint.mjJNT_SLIDE: (1, 1), mujoco.mjtJoint.mjJNT_HINGE: (1, 1),
}


@dataclass
class _Run:
    steps: int
    values: dict
    reset_valid: bool


class Task:
    """A compiled task bound to a shared MuJoCo model."""

    def __init__(self, model: mujoco.MjModel, spec: dict, exports):
        for key in ("substeps", "damping"):
            if key in spec:
                raise ValueError(f"Task {key} is unsupported. Define physics in MJCF.")
        self.model = model
        self._spec = spec
        self._exports = exports
        self._ids = {}
        self._geometry = {}
        self._runs = WeakKeyDictionary()
        self.camera = spec.get("camera")
        if self.camera is not None:
            self._id("camera", self.camera)
            self.camera = exports.get(self.camera, self.camera)
        self.groups = tuple(spec["groups"]) if "groups" in spec else None
        self.image_size = tuple(spec.get("image", (128, 128)))
        self.controller = spec.get("controller")
        for key, default, minimum in (("settle", 0, 0), ("horizon", 1, 1)):
            value = spec.get(key, default)
            # JavaScript numbers computed at build time arrive as integral floats.
            if type(value) is float and value.is_integer():
                value = spec[key] = int(value)
            if type(value) is not int or value < minimum:
                raise ValueError(f"Task {key} must be an integer greater than or equal to {minimum}")
        self.horizon = spec.get("horizon")
        self.instructions = tuple(spec.get("instructions", ()))
        self.metadata = deepcopy(spec.get("meta", {}))
        self.subgoal_names = tuple(name for name, _ in spec.get("subgoals", ()))
        self._contacts = {}
        self._controls = spec.get("controls", ())
        self.action_names = tuple(exports.get(name, name) for group in self._controls for name in group["names"])
        self._action_indices = [self._actuator(name) for name in self.action_names]
        if len(set(self._action_indices)) != len(self._action_indices):
            raise ValueError("Task declares duplicate action controls")
        self._initial = tuple(self._assignment(write) for write in spec.get("initial", ()))
        self._targets = tuple(self._assignment(write) for write in spec.get("targets", ()))
        for separation in spec.get("separations", ()):
            attempts = separation["attempts"]
            if type(attempts) is not int or attempts < 1:
                raise ValueError("Task separation attempts must be a positive integer")
        for group in self._controls:
            if len(group["names"]) != len(group["initial"]):
                raise ValueError("Task controls require one initial value per action")
            if osc := group.get("osc"):
                self._id("plugin", osc["instance"])
                for joint in osc["joints"]:
                    self._id("joint", joint)
        self._bind(spec)

    @property
    def action_size(self) -> int:
        return len(self.action_names)

    @property
    def keyboard(self) -> tuple[dict, ...]:
        """Authored keyboard bindings for clients that provide interactive input."""
        return deepcopy(tuple(self._spec.get("keyboard", ())))

    def _id(self, kind, name):
        key = (kind, name)
        if key not in self._ids:
            index = mujoco.mj_name2id(self.model, _OBJECTS[kind], self._exports.get(name, name))
            if index < 0:
                raise ValueError(f"Task references unknown MuJoCo {kind} {name!r}")
            self._ids[key] = index
        return self._ids[key]

    def _actuator(self, name):
        address = int(self.model.actuator_ctrladr[self._id("actuator", name)])
        if address < 0:
            raise ValueError(f"Task actuator {name!r} has no control slot")
        return address

    def _bind(self, value):
        if isinstance(value, list):
            for child in value:
                self._bind(child)
        elif isinstance(value, dict):
            op = value.get("op")
            if op in ("qpos", "qvel"):
                self._id("joint", value["name"])
            elif op in ("pos", "quat"):
                self._id(value["kind"], value["name"])
            elif op == "bottom":
                self._id("body", value["name"])
            elif op == "sampled_contact":
                for name in [*value["a"], *value["b"]]:
                    self._id("geom", name)
            elif op == "contact":
                self._contact_sets(value)
            for child in value.values():
                self._bind(child)

    def _geoms(self, entries):
        """Geom ids named directly or through a body (`{"body": name}`, its subtree)."""
        ids = set()
        for entry in entries:
            if isinstance(entry, dict):
                root = self._id("body", entry["body"])
                for geom in range(self.model.ngeom):
                    body = int(self.model.geom_bodyid[geom])
                    while body > 0 and body != root:
                        body = int(self.model.body_parentid[body])
                    if body == root:
                        ids.add(geom)
            else:
                ids.add(self._id("geom", entry))
        return frozenset(ids)

    def _contact_sets(self, node):
        key = id(node)
        if key not in self._contacts:
            self._contacts[key] = (self._geoms(node["a"]), self._geoms(node["b"]))
        return self._contacts[key]

    def _contact(self, node, data):
        a, b = self._contact_sets(node)
        for i in range(data.ncon):
            g1, g2 = int(data.contact.geom1[i]), int(data.contact.geom2[i])
            if data.contact.exclude[i] or data.contact.dist[i] > 0:
                continue
            if (g1 in a and (g2 in b or not b)) or (g2 in a and (g1 in b or not b)):
                return np.bool_(True)
        return np.bool_(False)

    def _joint_slots(self, name, velocity=False):
        joint = self._id("joint", name)
        width = _WIDTHS[mujoco.mjtJoint(int(self.model.jnt_type[joint]))][velocity]
        start = (self.model.jnt_dofadr if velocity else self.model.jnt_qposadr)[joint]
        return np.arange(start, start + width)

    def _assignment(self, write):
        slots = self._joint_slots(write["name"], write["velocity"])
        if write["index"] is not None:
            index = np.atleast_1d(write["index"])
            if index.dtype.kind not in "iu" or np.any(index < 0) or np.any(index >= len(slots)):
                raise ValueError(f"Invalid task coordinate for joint {write['name']!r}")
            slots = slots[index]
        return write["velocity"], slots, write["value"]

    def _evaluate(self, node, data, values, random=None):
        op = node["op"]
        args = [self._evaluate(arg, data, values, random) for arg in node.get("args", ())]
        if op in _UNARY:
            return _UNARY[op](*args)
        if op in _BINARY:
            return _BINARY[op](*args)
        if op == "const":
            return np.asarray(node["value"])
        if op == "cat":
            return np.concatenate([np.atleast_1d(arg) for arg in args])
        if op == "index":
            return args[0][node["at"]]
        if op == "select":
            return np.where(*args)
        if op == "clip":
            return np.clip(*args)
        if op in ("qpos", "qvel"):
            result = getattr(data, op)[self._joint_slots(node["name"], op == "qvel")]
            return result[0] if len(result) == 1 else result
        if op in ("pos", "quat"):
            kind = node["kind"]
            index = self._id(kind, node["name"])
            prefix = "" if kind == "body" else kind + "_"
            if op == "pos":
                return getattr(data, prefix + "xpos")[index].copy()
            if kind == "body":
                return data.xquat[index].copy()
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, getattr(data, prefix + "xmat")[index])
            return quat
        if op == "state":
            return values[node["name"]]
        if op in ("uniform", "normal", "choice"):
            if random is None:
                raise ValueError("Task random expressions require a reset context")
            seed, cache = random
            draw = node["draw"]
            if draw not in cache:
                rng = np.random.default_rng([seed, draw])
                if op == "choice":
                    cache[draw] = np.asarray(node["values"][rng.integers(len(node["values"]))])
                elif op == "uniform":
                    cache[draw] = rng.uniform(node["low"], node["high"])
                else:
                    cache[draw] = rng.normal(node["mean"], node["deviation"])
            return cache[draw]
        if op == "coverage":
            return coverage(*args, node["a"], node["b"])
        if op == "bottom":
            return bottom(self.model, self._id("body", node["name"]), node["quat"], self._geometry)
        if op == "contact":
            return self._contact(node, data)
        if op == "sampled_contact":
            a, b = ([self._id("geom", name) for name in node[key]] for key in ("a", "b"))
            return sampled_contact(self.model, data, a, b, node["slack"], self._geometry)
        raise ValueError(f"Unknown task expression {op!r}")

    def _write(self, data, assignment, random=None):
        velocity, slots, expression = assignment
        value = self._evaluate(expression, data, {}, random)
        (data.qvel if velocity else data.qpos)[slots] = np.asarray(value).reshape(len(slots))

    def reset(self, seed: int = 0) -> mujoco.MjData:
        """Create and initialize an independent rollout state."""
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**64:
            raise ValueError("Task seed must be an unsigned 64-bit integer")
        data = mujoco.MjData(self.model)
        random = (int(seed), {})
        for assignment in self._initial:
            self._write(data, assignment, random)
        valid = True
        for i, separation in enumerate(self._spec.get("separations", ())):
            moving = np.concatenate([self._joint_slots(n) for n in separation["moving"]])
            fixed = np.concatenate([self._joint_slots(n) for n in separation["fixed"]])
            draws = [a for a in self._initial if not a[0] and np.intersect1d(a[1], moving).size]
            for attempt in range(separation["attempts"]):
                separated = np.linalg.norm(data.qpos[moving] - data.qpos[fixed]) >= separation["distance"]
                if separated:
                    break
                if attempt + 1 < separation["attempts"]:
                    retry_seed = int(np.random.SeedSequence([int(seed), i, attempt]).generate_state(1, dtype=np.uint64)[0])
                    retry = (retry_seed, {})
                    for write in draws:
                        self._write(data, write, retry)
            valid &= bool(separated)
        mujoco.mj_normalizeQuat(self.model, data.qpos)
        mujoco.mj_forward(self.model, data)
        start = 0
        for group in self._controls:
            if osc := group.get("osc"):
                instance = self._id("plugin", osc["instance"])
                address = self.model.plugin_stateadr[instance]
                joints = [self._joint_slots(name)[0] for name in osc["joints"]]
                data.plugin_state[address:address + len(joints)] = data.qpos[joints]
            end = start + len(group["names"])
            data.ctrl[self._action_indices[start:end]] = [
                self._evaluate(node, data, {}) for node in group["initial"]
            ]
            start = end
        for _ in range(self._spec.get("settle", 0)):
            self._advance(data)
        states = {name: self._evaluate(initial, data, {}, random)
                  for name, initial, _ in self._spec.get("states", ())}
        self._runs[data] = _Run(0, states, valid)
        return data

    def _advance(self, data):
        mujoco.mj_step(self.model, data)
        mujoco.mj_forward(self.model, data)

    def _run(self, data):
        if data.model is not self.model:
            raise ValueError("MjData belongs to a different MuJoCo model")
        try:
            return self._runs[data]
        except KeyError:
            raise ValueError("MjData must come from this task's reset()") from None

    @staticmethod
    def _check_observation(mode, renderer):
        if mode not in ("state", "image", "both"):
            raise ValueError(f"Unknown task observation mode {mode!r}")
        if mode != "state" and renderer is None:
            raise ValueError("An image observation requires a renderer callback")

    def observe(self, data: mujoco.MjData, *, mode: ObservationMode = "state", renderer: Rendering | None = None):
        """Read state, image, or both from a rollout."""
        self._check_observation(mode, renderer)
        run = self._run(data)
        state = None
        if mode != "image":
            observed = {
                name: self._evaluate(node, data, run.values).astype(np.float32)
                for name, node in self._spec.get("observations", ())
            }
            state = observed.get("", observed) if observed else {
                "qpos": data.qpos.copy(), "qvel": data.qvel.copy(),
            }
        if mode == "state":
            return state
        width, height = self.image_size
        image = renderer(self.model, data, camera=self.camera, width=width, height=height, groups=self.groups)
        return image if mode == "image" else {"state": state, "image": image}

    def step(self, data: mujoco.MjData, action, *, mode: ObservationMode = "state", renderer: Rendering | None = None):
        """Apply an action over one model timestep and evaluate the task."""
        self._check_observation(mode, renderer)
        self._run(data)
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_size,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Expected {self.action_size} finite action controls")
        data.ctrl[self._action_indices] = action
        self._advance(data)
        return self.record_tick(data, mode=mode, renderer=renderer)

    def record_tick(self, data: mujoco.MjData, *, mode: ObservationMode = "state", renderer: Rendering | None = None):
        """Advance task bookkeeping after the caller advances MuJoCo."""
        self._check_observation(mode, renderer)
        run = self._run(data)
        run.values = {name: self._evaluate(update, data, run.values)
                      for name, _, update in self._spec.get("states", ())}
        run.steps += 1
        return self.evaluate(data, mode=mode, renderer=renderer)

    def evaluate(self, data: mujoco.MjData, *, mode: ObservationMode = "state", renderer: Rendering | None = None):
        """Read observation, reward, flags, and info without advancing the episode."""
        self._check_observation(mode, renderer)
        run = self._run(data)
        goals = self._spec.get("success", ())
        success = bool(goals) and all(bool(self._evaluate(node, data, run.values)) for node in goals)
        reward = self._spec.get("reward")
        terminated = any(bool(self._evaluate(node, data, run.values)) for node in self._spec.get("terminate", ()))
        truncated = self.horizon is not None and run.steps >= self.horizon
        info = {"success": success, "reset_valid": run.reset_valid}
        if self.subgoal_names:
            info["subgoals"] = {name: bool(self._evaluate(node, data, run.values))
                                for name, node in self._spec["subgoals"]}
        return (
            self.observe(data, mode=mode, renderer=renderer),
            float(success if reward is None else self._evaluate(reward, data, run.values)),
            terminated, truncated, info,
        )

    def target_qpos(self, current_qpos) -> np.ndarray:
        """Return planning joint coordinates derived from a copy of current_qpos."""
        current = np.asarray(current_qpos, dtype=np.float64)
        if current.shape != (self.model.nq,):
            raise ValueError(f"Expected {self.model.nq} joint position coordinates")
        if not self._targets:
            return current.copy()
        data = mujoco.MjData(self.model)
        data.qpos[:] = current
        for write in self._targets:
            mujoco.mj_forward(self.model, data)
            self._write(data, write)
        mujoco.mj_normalizeQuat(self.model, data.qpos)
        return data.qpos.copy()
