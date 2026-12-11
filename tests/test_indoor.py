"""The indoor benchmark: catalog, generation, tasks, robots, environment and cache.

These tests use procedural assets and the procedural robot only, so they need no
fetched content; they need the controller plugin library
($MUJOCO_WORLD_PLUGIN_LIBRARY), like the plugin tests.
"""

import json
import os
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np
import pytest

from mujoco_world import AssetRepository

ROOT = Path(__file__).resolve().parents[1]
PLUGINS = os.environ.get("MUJOCO_WORLD_PLUGIN_LIBRARY")
pytestmark = pytest.mark.skipif(not PLUGINS, reason="set MUJOCO_WORLD_PLUGIN_LIBRARY to the CMake-built library")
FAST = {"assets": "procedural", "robot": "procedural_arm", "clutter": 1}


@pytest.fixture(scope="module")
def repo():
    mujoco.mj_loadPluginLibrary(PLUGINS)
    return AssetRepository.discover(ROOT)


@pytest.fixture(scope="module")
def bundle(repo):
    return repo.load("@indoor/indoor")


def text(model, name):
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXT, name)
    assert i >= 0
    adr, size = int(model.text_adr[i]), int(model.text_size[i])
    return json.loads(bytes(model.text_data[adr:adr + size - 1]).decode())


def test_catalog_has_300_tasks_in_the_planned_split(repo):
    catalog = text(repo.load("@indoor/catalog").compile().model, "indoor.catalog")
    tasks = catalog["tasks"]
    assert len(tasks) == 300
    assert len({t["id"] for t in tasks}) == 300 and len({t["name"] for t in tasks}) == 300
    areas = Counter(t["family"].split("/")[0] for t in tasks)
    assert areas == {"kitchen": 150, "office": 40, "living": 30, "bedroom": 25, "bathroom": 20, "laundry": 20, "house": 15}
    assert all(t["instructions"] and t["provenance"] for t in tasks)
    assert {"panda", "ur5e", "mobile_panda", "tiago", "baxter", "gr1", "procedural_arm"} <= set(catalog["robots"])


def goal_state(task):
    data = task.reset(seed=0)
    data.qpos[:] = task.target_qpos(data.qpos)
    data.qvel[:] = 0
    mujoco.mj_forward(task.model, data)
    action = data.ctrl[task._action_indices].copy()
    info = None
    for _ in range(250):
        info = task.step(data, action)[4]
    return info


@pytest.mark.parametrize("task_id", ["K005", "K030", "K055", "K081", "O153", "L203", "B239", "H249", "U266"])
def test_tasks_start_unsolved_and_their_goal_state_succeeds(bundle, task_id):
    # Room-scale tasks (open a window, laundry to the hamper) need a mobile base.
    robot = "procedural_mobile" if task_id in ("L203", "B239") else "procedural_arm"
    world = bundle.compile(seed=2, parameters={"task": task_id, **{**FAST, "robot": robot}})
    task = world.task
    assert task.metadata["id"] == task_id
    assert task.instructions and all(isinstance(s, str) for s in task.instructions)
    info = task.evaluate(task.reset(seed=0))[4]
    assert info["reset_valid"] and not info["success"]
    assert set(info["subgoals"]) == set(task.subgoal_names)
    if task.metadata["teleportable"]:
        assert goal_state(task)["success"]


def test_generation_is_deterministic_and_seeds_differ(bundle):
    a = bundle.compile(seed=5, parameters={"task": "K005", **FAST})
    b = bundle.compile(seed=5, parameters={"task": "K005", **FAST})
    c = bundle.compile(seed=6, parameters={"task": "K005", **FAST})
    assert a.xml == b.xml
    assert a.xml != c.xml
    scene = text(a.model, "indoor.scene")
    assert scene["rooms"] and scene["fixtures"] and scene["objects"]
    assert any(f["kind"] == "door" for f in scene["fixtures"]) or len(scene["rooms"]) == 1


def test_scene_parameters_select_house_and_style(bundle):
    world = bundle.compile(seed=1, parameters={"task": "K005", "house": "room:kitchen", "style": "industrial", **FAST})
    scene = text(world.model, "indoor.scene")
    assert [r["type"] for r in scene["rooms"]] == ["kitchen"]
    assert scene["style"]["style"] == "industrial"
    kinds = {f["kind"] for f in scene["fixtures"]}
    assert {"sink", "fridge"} <= kinds and kinds & {"range", "cooktop"}


def test_incompatible_pairs_are_refused(bundle):
    # Two-arm tasks need two arms; room- and house-scale tasks need a base that moves.
    with pytest.raises(ValueError, match="is incompatible with procedural_arm: needs 2 arms"):
        bundle.compile(seed=0, parameters={"task": "K119", **FAST})
    with pytest.raises(ValueError, match="is incompatible with procedural_bimanual: it needs house-scale reach"):
        bundle.compile(seed=0, parameters={"task": "K119", **{**FAST, "robot": "procedural_bimanual"}})
    with pytest.raises(ValueError, match="is incompatible with procedural_arm: it needs room-scale reach"):
        bundle.compile(seed=0, parameters={"task": "B239", **FAST})


def test_two_arm_station_task_on_a_bench(bundle):
    world = bundle.compile(seed=0, parameters={"task": "K105", **{**FAST, "robot": "procedural_bimanual"}})
    assert world.task.action_size == 16


@pytest.mark.parametrize("robot", ["procedural_arm", "procedural_mobile"])
def test_robot_holds_its_pose(bundle, robot):
    task = bundle.compile(seed=3, parameters={"task": "K001", **{**FAST, "robot": robot}}).task
    data = task.reset(seed=1)
    site = task.metadata["robot"] and [s for s in (task.model.site(i).name for i in range(task.model.nsite)) if s.endswith("grip_site")][0]
    start = data.site(site).xpos.copy()
    action = data.ctrl[task._action_indices].copy()
    for _ in range(300):
        task.step(data, action)
    assert np.linalg.norm(data.site(site).xpos - start) < 0.02


def test_environment_wrapper_and_cache(repo, tmp_path):
    from mujoco_world.cache import WorldCache
    from mujoco_world.env import make

    cache = WorldCache(tmp_path / "cache")
    env = make("@indoor/indoor", seed=4, parameters={"task": "K005", **FAST}, repository=repo, cache=cache,
               action_mode="delta", observation="state", render_mode=None, control_period=10)
    obs, info = env.reset(seed=0)
    assert info["instruction"] and "robot_arm0_eef_pos" in obs
    assert env.action_space.shape == (7,)
    start = obs["robot_arm0_eef_pos"].copy()
    action = np.zeros(7)
    action[2] = 1.0  # up
    for _ in range(15):
        obs, reward, terminated, truncated, info = env.step(action)
    assert obs["robot_arm0_eef_pos"][2] > start[2] + 0.02
    assert "subgoals" in info
    again = make("@indoor/indoor", seed=4, parameters={"task": "K005", **FAST}, repository=repo, cache=cache, render_mode=None)
    assert cache.misses == 1 and cache.hits == 1
    assert again.task.metadata["id"] == "K005"
