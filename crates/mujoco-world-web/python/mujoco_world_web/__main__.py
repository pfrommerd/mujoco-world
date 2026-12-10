"""Load source worlds locally or export a built world for static HTTPS hosting."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import export
from ._server import serve


def main() -> None:
    parser = argparse.ArgumentParser(prog="mujoco-world-web", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("serve", help="Start the local source world viewer")
    local.add_argument("--root", type=Path, default=Path("."), help="Start looking for sources.toml in this directory")
    local.add_argument("--ip", default="127.0.0.1", help="IP address to bind (default: 127.0.0.1)")
    local.add_argument("--host", action="append", default=[], metavar="HOSTNAME", help="Allow requests for this hostname (repeatable)")
    local.add_argument("--port", type=int, default=8000, help="Use an available port when set to 0")
    static = commands.add_parser("export", help="Write a self-contained static site")
    static.add_argument("world_dir", type=Path)
    static.add_argument("output_dir", type=Path)
    static.add_argument("--format", choices=("mjb", "mjz"), default="mjb")
    for command in (local, static):
        command.add_argument("--task-seed", type=int, default=0)
    args = parser.parse_args()

    try:
        if args.command == "export":
            print(export(args.world_dir, args.output_dir, task_seed=args.task_seed, format=args.format))
        else:
            serve(args.root, args.port, args.task_seed, ip=args.ip, hosts=args.host)
    except (OSError, ValueError) as error:
        parser.exit(1, f"mujoco-world-web {args.command}: {error}\n")


if __name__ == "__main__":
    main()
