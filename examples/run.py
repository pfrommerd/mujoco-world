"""Run a stock or plugin-enabled world using official MuJoCo."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from obstore.store import LocalStore

from mujoco_world import AssetRepository, load_model

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugins", type=Path, help="Path to the CMake-built controller library")
    args = parser.parse_args()
    if args.plugins is not None:
        mujoco.mj_loadPluginLibrary(str(args.plugins.resolve()))
        model = load_model(HERE / "controllers.jsx")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        site = data.site("demo_tool")
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion, site.xmat.reshape(-1))
        position = site.xpos + [0.12, 0.04, 0]
        pose_controls = ("px", "py", "pz", "qw", "qx", "qy", "qz")
        for component, value in zip(pose_controls, [*position, *quaternion]):
            data.actuator(f"demo_arm_{component}").ctrl[0] = value
        data.actuator("demo_closure").ctrl[0] = 1
        data.actuator("demo_cart_target").ctrl[0] = 0.2
    else:
        mounts = {"robots": AssetRepository(LocalStore(HERE / "assets"))}
        model = load_model(HERE / "world.jsx", repositories=mounts, seed=7)
        data = mujoco.MjData(model)
        data.actuator("left_drive").ctrl[0] = 0.2
        data.actuator("right_drive").ctrl[0] = -0.2

    for _ in range(500):
        mujoco.mj_step(model, data)
    print(f"time={data.time:.2f}, joint positions={data.qpos}")


if __name__ == "__main__":
    main()
