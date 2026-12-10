"""Run a stock or plugin-enabled world using official MuJoCo."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from mujoco_world import AssetRepository
from mujoco_world.obstore import LocalStore

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugins", type=Path, help="Path to the CMake-built controller library")
    args = parser.parse_args()
    repo = AssetRepository()
    if args.plugins is not None:
        mujoco.mj_loadPluginLibrary(str(args.plugins.resolve()))
        world = repo.load(HERE / "controllers.jsx").compile()
        model = world.model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        site = data.site(world.exports["demo/tool"])
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, site.xmat.reshape(-1))
        position = site.xpos + [0.12, 0.04, 0]
        pose_controls = ("px", "py", "pz", "qw", "qx", "qy", "qz")
        for component, value in zip(pose_controls, [*position, *quaternion]):
            data.actuator(world.exports[f"demo/arm_{component}"]).ctrl[0] = value
        data.actuator(world.exports["demo/closure"]).ctrl[0] = 1
        data.actuator(world.exports["demo/cart_target"]).ctrl[0] = 0.2
    else:
        repo["robots"] = LocalStore(HERE.parent)
        world = repo.load("asset://robots/examples/world.jsx").compile(seed=7)
        model = world.model
        data = mujoco.MjData(model)
        data.actuator(world.exports["left/drive"]).ctrl[0] = 0.2
        data.actuator(world.exports["right/drive"]).ctrl[0] = -0.2

    for _ in range(500):
        mujoco.mj_step(model, data)
    print(f"time={data.time:.2f}, joint positions={data.qpos}")


if __name__ == "__main__":
    main()
