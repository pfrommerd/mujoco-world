"""Evaluate a policy on the benchmark manifest.

    uv run --package mujoco-world python content/indoor/tools/evaluate.py \\
        --manifest build/indoor/benchmark.json --policy noop --split test_unseen_style --limit 50
    uv run --package mujoco-world python content/indoor/tools/evaluate.py --policy my_module:make_policy

A policy is ``module:factory``; ``factory(env)`` returns a callable
``policy(observation, info) -> action`` in the environment's action mode (``--action-mode``
absolute, delta or joint). Built-in baselines: ``noop`` (hold the reset pose) and
``random`` (random delta actions).

Metrics (per episode, then aggregated by tier, family, split and robot class):
success rate, sub-goal completion fraction (mean fraction of a task's sub-goals achieved
at the end of the episode), and steps to success (control steps, successful episodes
only). Episodes run for the task's horizon or until success.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import ROOT, _plugins  # noqa: E402


def baseline(name: str, env):
    if name == "noop":
        hold = env._command.copy() if env.action_mode == "absolute" else np.zeros(env.action_space.shape)
        return lambda observation, info: hold
    if name == "random":
        rng = np.random.default_rng(0)
        return lambda observation, info: rng.uniform(-1, 1, env.action_space.shape)
    module, _, factory = name.partition(":")
    return getattr(importlib.import_module(module), factory or "make_policy")(env)


def run_episode(env, policy, max_steps: int | None) -> dict:
    observation, info = env.reset(seed=0)
    policy_info = dict(info)
    horizon = env.task.horizon or 10_000
    steps = min(max_steps or horizon, -(-horizon // env.control_period))
    success_at = None
    info = {"subgoals": {}}
    for step in range(steps):
        action = policy(observation, policy_info)
        observation, reward, terminated, truncated, info = env.step(action)
        policy_info.update(info)
        if info.get("success"):
            success_at = step + 1
            break
        if truncated:
            break
    subgoals = info.get("subgoals") or {}
    return {
        "success": success_at is not None,
        "steps": success_at,
        "subgoal_fraction": float(np.mean(list(subgoals.values()))) if subgoals else float(bool(success_at)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default=str(ROOT / "build/indoor/benchmark.json"))
    parser.add_argument("--policy", default="noop")
    parser.add_argument("--split", default=None, help="evaluate one split only")
    parser.add_argument("--robot", default=None, help="evaluate one robot only")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="cap control steps per episode")
    parser.add_argument("--action-mode", default="delta", choices=["absolute", "delta", "joint"])
    parser.add_argument("--control-period", type=int, default=25, help="MuJoCo steps per control step")
    parser.add_argument("--cache", default=str(ROOT / "build/indoor/cache"))
    parser.add_argument("--out", default=str(ROOT / "build/indoor/evaluation.json"))
    args = parser.parse_args()
    _plugins()
    from mujoco_world import AssetRepository
    from mujoco_world.cache import WorldCache
    from mujoco_world.env import TaskEnv

    manifest = json.loads(Path(args.manifest).read_text())
    entries = [e for e in manifest["entries"] if (not args.split or e["split"] == args.split) and (not args.robot or e["robot"] == args.robot)]
    entries = entries[: args.limit] if args.limit else entries
    repo = AssetRepository.discover(ROOT)
    cache = WorldCache(args.cache)
    episodes = []
    t0 = time.time()
    for i, entry in enumerate(entries):
        world = cache.get(repo, manifest["entry"], seed=entry["seed"], parameters={"task": entry["task"], "robot": entry["robot"], **entry.get("params", {})})
        env = TaskEnv(world.task, action_mode=args.action_mode, control_period=args.control_period, render_mode=None)
        env.reset(seed=0)
        policy = baseline(args.policy, env)
        result = run_episode(env, policy, args.max_steps)
        result.update({k: entry[k] for k in ("task", "robot", "seed", "split", "tier", "family")})
        result["robot_class"] = world.task.metadata.get("robot_class")
        episodes.append(result)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(entries)} episodes, {time.time() - t0:.0f}s", file=sys.stderr)

    def summary(group):
        n = len(group)
        steps = [e["steps"] for e in group if e["success"]]
        return {"episodes": n, "success": round(sum(e["success"] for e in group) / max(1, n), 3),
                "subgoal_fraction": round(float(np.mean([e["subgoal_fraction"] for e in group])) if n else 0.0, 3),
                "steps_to_success": round(float(np.mean(steps)), 1) if steps else None}

    report = {"policy": args.policy, "overall": summary(episodes)}
    for key in ("tier", "family", "split", "robot_class"):
        groups = defaultdict(list)
        for e in episodes:
            groups[e[key]].append(e)
        report[key] = {k: summary(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    report["episodes"] = episodes
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("policy", "overall", "tier", "split")}, indent=1))


if __name__ == "__main__":
    main()
