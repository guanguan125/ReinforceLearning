# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Load one Franka Panda arm and move it with smooth random joint motion.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/random_franka_arm_demo.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Minimal random arm motion demo.")
parser.add_argument("--resample_time", type=float, default=2.0, help="Seconds between new random arm targets.")
parser.add_argument("--motion_rate", type=float, default=1.8, help="Higher values move faster toward each target.")
parser.add_argument("--seed", type=int, default=7, help="Random seed for repeatable motion.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many simulation steps. 0 means run forever.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

ISAACLAB_ROOT = Path(__file__).resolve().parents[1]
ISAACLAB_ASSETS_SOURCE = ISAACLAB_ROOT / "source" / "isaaclab_assets"
if str(ISAACLAB_ASSETS_SOURCE) not in sys.path:
    sys.path.insert(0, str(ISAACLAB_ASSETS_SOURCE))

from isaaclab_assets import FRANKA_PANDA_HIGH_PD_CFG  # noqa: E402


def design_scene() -> Articulation:
    """Create a small scene with one robot arm."""
    floor_cfg = sim_utils.CuboidCfg(
        size=(5.0, 5.0, 0.04),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.19, 0.2), roughness=0.8),
    )
    floor_cfg.func("/World/Floor", floor_cfg, translation=(0.0, 0.0, -0.02))

    light_cfg = sim_utils.DomeLightCfg(intensity=2800.0, color=(0.78, 0.82, 0.9))
    light_cfg.func("/World/Light", light_cfg)

    robot_cfg = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="/World/Robot")
    robot_cfg.init_state.pos = (0.0, 0.0, 0.0)
    return Articulation(robot_cfg)


def _sample_arm_target(robot: Articulation, arm_joint_ids: list[int], generator: torch.Generator) -> torch.Tensor:
    """Sample a safe-looking arm target around the default Panda pose."""
    target = robot.data.default_joint_pos.clone()
    default_arm_pos = robot.data.default_joint_pos[:, arm_joint_ids]
    amplitudes = torch.tensor([[0.75, 0.55, 0.75, 0.45, 0.95, 0.55, 0.95]], device=robot.device)
    random_unit = torch.rand(default_arm_pos.shape, generator=generator, device=robot.device) * 2.0 - 1.0
    target[:, arm_joint_ids] = default_arm_pos + random_unit * amplitudes

    limits = robot.data.soft_joint_pos_limits[:, arm_joint_ids]
    target[:, arm_joint_ids] = target[:, arm_joint_ids].clamp(limits[..., 0], limits[..., 1])

    finger_ids, _ = robot.find_joints("panda_finger_joint.*")
    if finger_ids:
        target[:, finger_ids] = 0.04
    return target


def run_simulator(sim: sim_utils.SimulationContext, robot: Articulation) -> None:
    """Move the arm through smooth random joint targets."""
    sim_dt = sim.get_physics_dt()
    count = 0
    time_since_resample = args_cli.resample_time
    generator = torch.Generator(device=robot.device)
    generator.manual_seed(args_cli.seed)

    arm_joint_ids, arm_joint_names = robot.find_joints("panda_joint[1-7]", preserve_order=True)
    if len(arm_joint_ids) != 7:
        raise RuntimeError(f"Expected 7 Panda arm joints, got {arm_joint_names}.")

    joint_pos = robot.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(joint_pos)
    target_joint_pos = joint_pos.clone()

    robot.write_root_pose_to_sim(robot.data.default_root_state[:, :7])
    robot.write_root_velocity_to_sim(robot.data.default_root_state[:, 7:])
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.reset()

    print(f"[INFO]: Randomly moving joints: {arm_joint_names}")

    while simulation_app.is_running():
        if args_cli.max_steps > 0 and count >= args_cli.max_steps:
            break

        if time_since_resample >= args_cli.resample_time:
            target_joint_pos = _sample_arm_target(robot, arm_joint_ids, generator)
            time_since_resample = 0.0

        blend = min(args_cli.motion_rate * sim_dt, 1.0)
        joint_pos = joint_pos + (target_joint_pos - joint_pos) * blend
        joint_vel.zero_()

        # Write the interpolated state directly so the arm visibly moves even
        # when a local PD setup is slow or heavily damped.
        robot.write_joint_state_to_sim(joint_pos, joint_vel)
        robot.set_joint_position_target(joint_pos)
        robot.write_data_to_sim()

        sim.step()
        robot.update(sim_dt)

        count += 1
        time_since_resample += sim_dt

        if count % 240 == 0:
            arm_pos = robot.data.joint_pos[:, arm_joint_ids][0].cpu().numpy()
            print(f"[INFO]: step={count} arm_joint_pos={arm_pos}")


def main() -> None:
    """Entry point."""
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[2.0, -2.0, 1.6], target=[0.0, 0.0, 0.55])

    robot = design_scene()
    sim.reset()

    print("[INFO]: Random Franka arm demo is ready.")
    run_simulator(sim, robot)


if __name__ == "__main__":
    main()
    simulation_app.close()
