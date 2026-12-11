"""Compile the default repository worlds for the core MuJoCo parity audit."""

from pathlib import Path
from sys import argv

from mujoco_world import AssetRepository


def main(output: Path):
    repo = AssetRepository.discover()
    output.mkdir(parents=True, exist_ok=True)
    for name, entry in (
        ("stock", "@examples/world"),
        ("controllers", "@examples/controllers"),
        ("pusht", "@pusht/pusht"),
        ("panda", "@examples/panda"),
        ("indoor-catalog", "@indoor/catalog"),
        ("indoor-robot-smoke", "@indoor/robot_smoke"),
        ("indoor-smoke", "@indoor/smoke"),
        ("indoor", "@indoor/indoor"),
        ("kitchen", "@frankakitchen/kitchen"),
        ("robocasa", "@robocasa/robocasa"),
        ("robomimic-can", "@robomimic/can"),
        ("robomimic-lift", "@robomimic/lift"),
        ("robomimic-tool-hang", "@robomimic/tool_hang"),
        ("robomimic-transport", "@robomimic/transport"),
    ):
        repo.load(entry).compile(seed=0).write(output / name)


if __name__ == "__main__":
    main(Path(argv[1]))
