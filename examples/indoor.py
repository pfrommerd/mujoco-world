"""Generate an indoor benchmark world and roll out a few random steps.

    uv run --package mujoco-world python examples/indoor.py --task K055 --robot mobile_panda --seed 3
    uv run --package mujoco-world python examples/indoor.py --task O153 --image out.png

Needs the controller plugin library ($MUJOCO_WORLD_PLUGIN_LIBRARY or --plugins). Use
--assets procedural with a procedural robot to run without fetched content.
"""

import argparse
import os
from pathlib import Path

import numpy as np

from mujoco_world.env import make

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="K005")
    parser.add_argument("--robot", default="panda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--assets", default="full", choices=["full", "procedural"])
    parser.add_argument("--plugins", default=os.environ.get("MUJOCO_WORLD_PLUGIN_LIBRARY", str(ROOT / "build/plugins/libmujoco_world_plugins.so")))
    parser.add_argument("--cache", default=str(ROOT / "build/indoor/cache"))
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--image", type=Path, help="save the robot camera view after the rollout")
    args = parser.parse_args()

    env = make("@indoor/indoor", seed=args.seed, parameters={"task": args.task, "robot": args.robot, "assets": args.assets},
               repository=None, cache=args.cache, plugins=args.plugins, action_mode="delta",
               observation="state", render_mode="rgb_array" if args.image else None)
    observation, info = env.reset(seed=0)
    meta = env.task.metadata
    print(f"{meta['id']} {meta['name']} ({meta['family']}, {meta['tier']}) in a {meta['archetype']} [{meta['style']}]")
    print(f"robot {meta['robot']} ({meta['robot_class']}); instruction: {info['instruction']}")
    rng = np.random.default_rng(0)
    for step in range(args.steps):
        action = rng.uniform(-0.3, 0.3, env.action_space.shape)
        observation, reward, terminated, truncated, info = env.step(action)
    print(f"after {args.steps} steps: reward={reward:.2f} success={info['success']} subgoals={info.get('subgoals')}")
    if args.image:
        from PIL import Image

        Image.fromarray(env.render()).save(args.image)
        print(f"saved {args.image}")


if __name__ == "__main__":
    main()
