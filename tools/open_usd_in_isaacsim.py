# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Open a specified USD stage in Isaac Sim.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/tools/open_usd_in_isaacsim.py /path/to/scene.usd

For a quick headless validity check:

    ./isaaclab.sh -p my_projects/tools/open_usd_in_isaacsim.py /path/to/scene.usd --headless
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

from isaaclab.app import AppLauncher


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open a USD file in Isaac Sim.")
    parser.add_argument("usd_path", type=str, nargs="?", help="Path to a .usd, .usda, or .usdc file.")
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Number of app frames to update after opening. Default: unlimited in GUI, 5 in headless.",
    )
    parser.add_argument(
        "--eye",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional viewport camera eye position.",
    )
    parser.add_argument(
        "--target",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Optional viewport camera target position.",
    )
    return parser


parser = _build_parser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.kit.app  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402


def _resolve_usd_path(path_value: str) -> str:
    if "://" in path_value:
        return path_value

    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"USD file does not exist: {path}")
    if path.suffix.lower() not in {".usd", ".usda", ".usdc"}:
        raise ValueError(f"Expected a .usd, .usda, or .usdc file, got: {path}")
    return str(path)


def main() -> None:
    if args_cli.usd_path is None:
        raise ValueError("Missing usd_path. Example: ./isaaclab.sh -p my_projects/tools/open_usd_in_isaacsim.py scene.usd")

    usd_path = _resolve_usd_path(args_cli.usd_path)
    print(f"[INFO]: Opening USD stage: {usd_path}", flush=True)

    if not sim_utils.open_stage(usd_path):
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    if args_cli.eye is not None or args_cli.target is not None:
        if args_cli.eye is None or args_cli.target is None:
            raise ValueError("Use --eye and --target together.")
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(args_cli.eye, args_cli.target)

    app = omni.kit.app.get_app_interface()
    frame_limit = args_cli.frames
    if frame_limit is None:
        frame_limit = 5 if getattr(args_cli, "headless", False) else 0

    print(
        "[INFO]: USD stage opened. "
        + ("Close the Isaac Sim window to exit." if frame_limit <= 0 else f"Updating {frame_limit} frame(s)."),
        flush=True,
    )

    frame = 0
    with contextlib.suppress(KeyboardInterrupt):
        while app.is_running():
            if frame_limit > 0 and frame >= frame_limit:
                break
            app.update()
            frame += 1


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
