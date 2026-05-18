# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Load the local Piper arm and follow a draggable target sphere with IK.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/piper_follow_target_ik_demo.py

In the Isaac Sim viewport, select and move ``/World/IKTarget``. The Piper
end-effector will follow the sphere with a top-down pose IK command.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Piper arm IK follower for a draggable target sphere.")
parser.add_argument("--robot_pos", type=float, nargs=3, default=(0.0, 0.0, 0.02), metavar=("X", "Y", "Z"))
parser.add_argument("--robot_yaw", type=float, default=0.0, help="Robot base yaw in radians.")
parser.add_argument("--target_pos", type=float, nargs=3, default=(0.38, 0.0, 0.36), metavar=("X", "Y", "Z"))
parser.add_argument("--target_radius", type=float, default=0.035, help="Radius of the draggable target sphere.")
parser.add_argument("--ee_body_name", type=str, default="auto", help="End-effector body name/regex, or 'auto'.")
parser.add_argument("--tool_forward_axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="z")
parser.add_argument("--tool_up_axis", choices=("x", "y", "z", "-x", "-y", "-z"), default="y")
parser.add_argument("--open_gripper", type=float, default=0.035, help="Open gripper joint value.")
parser.add_argument("--max_joint_step", type=float, default=0.035, help="Per-step IK joint target delta clamp.")
parser.add_argument("--ik_damping", type=float, default=0.05, help="Damped least-squares IK lambda.")
parser.add_argument("--arm_stiffness", type=float, default=260.0, help="Arm actuator stiffness.")
parser.add_argument("--arm_damping", type=float, default=18.0, help="Arm actuator damping.")
parser.add_argument("--arm_effort_limit", type=float, default=180.0, help="Arm actuator effort limit.")
parser.add_argument("--enable_robot_gravity", action="store_true", help="Enable gravity on the Piper links.")
parser.add_argument("--list_joints", action="store_true", help="Print joint names after reset.")
parser.add_argument("--list_bodies", action="store_true", help="Print body names after reset.")
parser.add_argument("--max_steps", type=int, default=0, help="Stop after this many simulation steps. 0 means forever.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import subtract_frame_transforms  # noqa: E402

from piper_common import (  # noqa: E402
    ARM_JOINT_PATTERN,
    GRIPPER_JOINT_PATTERN,
    make_piper_cfg,
    reset_piper,
    resolve_ee_body,
    set_gripper_targets,
    top_down_orientation,
    yaw_quat,
)


TARGET_PRIM_PATH = "/World/IKTarget"


def _spawn_target_sphere() -> None:
    """Create the draggable visual target sphere."""
    target_cfg = sim_utils.SphereCfg(
        radius=args_cli.target_radius,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 0.05, 0.85),
            emissive_color=(1.0, 0.05, 0.85),
            roughness=0.25,
        ),
    )
    target_cfg.func(TARGET_PRIM_PATH, target_cfg, translation=tuple(args_cli.target_pos))


def _read_target_position(device: str) -> torch.Tensor:
    """Read the target sphere translation directly from USD."""
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(TARGET_PRIM_PATH)
    if not prim.IsValid():
        raise RuntimeError(f"Target prim does not exist: {TARGET_PRIM_PATH}")
    value = prim.GetAttribute("xformOp:translate").Get()
    if value is None:
        raise RuntimeError(f"Target prim has no xformOp:translate: {TARGET_PRIM_PATH}")
    return torch.tensor([[float(value[0]), float(value[1]), float(value[2])]], dtype=torch.float32, device=device)


def design_scene() -> Articulation:
    """Create light, ground, target sphere, and Piper robot."""
    light_cfg = sim_utils.DomeLightCfg(intensity=2800.0, color=(0.8, 0.84, 0.9))
    light_cfg.func("/World/Light", light_cfg)

    ground_cfg = sim_utils.CuboidCfg(
        size=(2.0, 2.0, 0.04),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.19, 0.20), roughness=0.8),
    )
    ground_cfg.func("/World/Ground", ground_cfg, translation=(0.0, 0.0, -0.02))
    _spawn_target_sphere()

    robot_cfg = make_piper_cfg(
        "/World/Piper",
        pos=tuple(args_cli.robot_pos),
        rot=yaw_quat(args_cli.robot_yaw),
        disable_gravity=not args_cli.enable_robot_gravity,
        arm_stiffness=args_cli.arm_stiffness,
        arm_damping=args_cli.arm_damping,
        arm_effort_limit=args_cli.arm_effort_limit,
    )
    return Articulation(robot_cfg)


def _target_orientation(device: str, robot_root_pos_w: torch.Tensor, target_pos_w: torch.Tensor) -> torch.Tensor:
    """Build a top-down target orientation with stable yaw toward the target."""
    approach_dir = target_pos_w - robot_root_pos_w[:, 0:3]
    approach_dir[:, 2] = 0.0
    if torch.linalg.norm(approach_dir, dim=1).item() < 1.0e-4:
        approach_dir = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32, device=device)
    return top_down_orientation(device, approach_dir, args_cli.tool_forward_axis, args_cli.tool_up_axis)


def run_simulator(sim: sim_utils.SimulationContext, robot: Articulation) -> None:
    """Run the live IK follower."""
    sim_dt = sim.get_physics_dt()
    count = 0
    reset_piper(robot, args_cli.open_gripper)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim_dt)

    arm_ids, arm_names = robot.find_joints(ARM_JOINT_PATTERN, preserve_order=True)
    gripper_ids, gripper_names = robot.find_joints(GRIPPER_JOINT_PATTERN, preserve_order=True)
    ee_body_id, ee_body_name = resolve_ee_body(robot, args_cli.ee_body_name)

    if len(arm_ids) != 6:
        raise RuntimeError(f"Expected 6 Piper arm joints, got {arm_names}.")
    if len(gripper_ids) != 2:
        raise RuntimeError(f"Expected 2 Piper gripper joints, got {gripper_names}.")

    if args_cli.list_joints:
        print("[INFO]: Piper joint names:")
        for joint_name in robot.joint_names:
            print(f"  - {joint_name}")
    if args_cli.list_bodies:
        print("[INFO]: Piper body names:")
        for body_name in robot.body_names:
            print(f"  - {body_name}")

    print(f"[INFO]: Piper arm joints: {arm_names}")
    print(f"[INFO]: Piper gripper joints: {gripper_names}")
    print(f"[INFO]: IK end-effector body: {ee_body_name} (id={ee_body_id})")
    print(f"[INFO]: Drag target prim: {TARGET_PRIM_PATH}")

    ee_jacobi_idx = ee_body_id - 1 if robot.is_fixed_base else ee_body_id
    if ee_jacobi_idx < 0:
        raise RuntimeError(f"Invalid Jacobian index for end-effector body {ee_body_name!r}.")

    diff_ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": args_cli.ik_damping},
    )
    diff_ik_controller = DifferentialIKController(diff_ik_cfg, num_envs=1, device=sim.device)

    while simulation_app.is_running():
        if args_cli.max_steps > 0 and count >= args_cli.max_steps:
            break

        target_pos_w = _read_target_position(sim.device)
        root_pose_w = robot.data.root_pose_w
        target_quat_w = _target_orientation(sim.device, root_pose_w, target_pos_w)

        ee_pos_w = robot.data.body_pos_w[:, ee_body_id]
        ee_quat_w = robot.data.body_quat_w[:, ee_body_id]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pos_w, ee_quat_w
        )
        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], target_pos_w, target_quat_w
        )

        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids]
        current_arm_pos = robot.data.joint_pos[:, arm_ids]
        diff_ik_controller.set_command(torch.cat((target_pos_b, target_quat_b), dim=1))
        arm_pos_des = diff_ik_controller.compute(ee_pos_b, ee_quat_b, jacobian, current_arm_pos)
        arm_delta = (arm_pos_des - current_arm_pos).clamp(-args_cli.max_joint_step, args_cli.max_joint_step)

        joint_pos_target = robot.data.joint_pos.clone()
        joint_pos_target[:, arm_ids] = current_arm_pos + arm_delta
        set_gripper_targets(robot, joint_pos_target, args_cli.open_gripper)
        joint_pos_target = joint_pos_target.clamp(
            robot.data.soft_joint_pos_limits[..., 0], robot.data.soft_joint_pos_limits[..., 1]
        )

        robot.set_joint_position_target(joint_pos_target)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

        count += 1
        if count % 120 == 0:
            ee_error = torch.linalg.norm(target_pos_w - robot.data.body_pos_w[:, ee_body_id], dim=1)
            print(f"[INFO]: step={count} target={target_pos_w[0].detach().cpu().numpy()} ee_error={ee_error.item():0.4f}")


def main() -> None:
    """Entry point."""
    sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 120.0, device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[1.05, -1.15, 0.85], target=[0.35, 0.0, 0.3])

    robot = design_scene()
    sim.reset()
    print("[INFO]: Piper draggable-target IK demo is ready.")
    run_simulator(sim, robot)


if __name__ == "__main__":
    main()
    simulation_app.close()
