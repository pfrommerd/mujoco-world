"""Command-line tools for mujoco-world projects."""

import argparse
from pathlib import Path

from . import AssetRepository


def main() -> None:
    parser = argparse.ArgumentParser(prog="mujoco-world", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mirror = commands.add_parser("mirror", help="Prepare an editable TypeScript project")
    mirror.add_argument("roots", nargs="+", help="World paths such as @robot/foo")
    mirror.add_argument("--sources", type=Path, help="Use an explicit sources.toml file")
    mirror.add_argument("--output", type=Path, help="Override the .mujoco-types directory")
    args = parser.parse_args()

    try:
        repo = (
            AssetRepository.from_sources(args.sources)
            if args.sources is not None
            else AssetRepository.discover()
        )
        project_root = repo.project_root
        assert project_root is not None
        output = args.output if args.output is not None else project_root / ".mujoco-types"
        print(repo.mirror_typescript(args.roots, output))
    except (OSError, ValueError) as error:
        mirror.exit(1, f"mujoco-world mirror: {error}\n")


if __name__ == "__main__":
    main()
