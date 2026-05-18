# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Load the local Piper arm and follow a draggable TCP target sphere with IK.

Run from the IsaacLab repository root:

    ./isaaclab.sh -p my_projects/piper_follow.py

In the Isaac Sim viewport, select and move ``/World/IKTarget``.

Visualization logic:

    /World/IKTarget
        Pink sphere.
        Desired TCP / desired grasp point target.

    /World/CurrentTCP
        Blue sphere.
        Current TCP point computed from the current gripper_base pose:

            CurrentTCP = CurrentGripperBase + R_current * tcp_offset

Planning logic:

    IK controls gripper_base, but the pink sphere is the desired TCP target.

    DesiredTCP = DesiredGripperBase + R_target * tcp_offset

    Therefore:

    DesiredGripperBase = DesiredTCP - R_target * tcp_offset

Target orientation logic:

    DifferentialIKController still runs in pose mode, so the command needs a
    quaternion. This demo does not impose a special tool orientation.

    Each frame reuses the current IK-body quaternion as the target quaternion.
    This keeps orientation error close to zero and lets IK focus on making the
    planned TCP position match the draggable target point as closely as possible.

When IK succeeds, the blue sphere should overlap with the pink sphere.
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Piper arm IK follower with TCP offset visualization.")

# =========================================================
# Robot / target parameters
# =========================================================

parser.add_argument(
    "--robot_pos",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.02),
    metavar=("X", "Y", "Z"),
    help="Robot base position in world frame.",
)
parser.add_argument(
    "--robot_yaw",
    type=float,
    default=0.0,
    help="Robot base yaw in radians.",
)
parser.add_argument(
    "--target_pos",
    type=float,
    nargs=3,
    default=(0.38, 0.0, 0.36),
    metavar=("X", "Y", "Z"),
    help="Initial desired TCP target position in world frame.",
)
parser.add_argument(
    "--target_radius",
    type=float,
    default=0.035,
    help="Radius of the draggable pink TCP target sphere.",
)

# =========================================================
# IK / TCP parameters
# =========================================================

parser.add_argument(
    "--ee_body_name",
    type=str,
    default="auto",
    help="End-effector body name/regex, or 'auto'. For Piper, auto usually resolves to gripper_base.",
)
parser.add_argument(
    "--tcp_offset",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.10),
    metavar=("X", "Y", "Z"),
    help=(
        "TCP offset from IK body frame to actual grasp point. "
        "Example: if TCP is 10cm along +Z of gripper_base, use: 0 0 0.10."
    ),
)
parser.add_argument(
    "--tool_forward_axis",
    choices=("x", "y", "z", "-x", "-y", "-z"),
    default="z",
    help=(
        "Compatibility option from the old top-down mode. "
        "Ignored by the current position-focused IK mode."
    ),
)
parser.add_argument(
    "--tool_up_axis",
    choices=("x", "y", "z", "-x", "-y", "-z"),
    default="y",
    help=(
        "Compatibility option from the old yaw-constrained mode. "
        "Ignored by the current position-focused IK mode."
    ),
)
parser.add_argument(
    "--open_gripper",
    type=float,
    default=0.035,
    help="Open gripper joint value.",
)
parser.add_argument(
    "--max_joint_step",
    type=float,
    default=0.035,
    help="Per-step IK joint target delta clamp.",
)
parser.add_argument(
    "--ik_damping",
    type=float,
    default=0.05,
    help="Damped least-squares IK lambda.",
)

# =========================================================
# Actuator parameters
# =========================================================

parser.add_argument(
    "--arm_stiffness",
    type=float,
    default=260.0,
    help="Arm actuator stiffness.",
)
parser.add_argument(
    "--arm_damping",
    type=float,
    default=18.0,
    help="Arm actuator damping.",
)
parser.add_argument(
    "--arm_effort_limit",
    type=float,
    default=180.0,
    help="Arm actuator effort limit.",
)
parser.add_argument(
    "--enable_robot_gravity",
    action="store_true",
    help="Enable gravity on the Piper links.",
)

# =========================================================
# Debug parameters
# =========================================================

parser.add_argument(
    "--list_joints",
    action="store_true",
    help="Print joint names after reset.",
)
parser.add_argument(
    "--list_bodies",
    action="store_true",
    help="Print body names after reset.",
)
parser.add_argument(
    "--max_steps",
    type=int,
    default=0,
    help="Stop after this many simulation steps. 0 means forever.",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app


import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg  # noqa: E402
from isaaclab.utils.math import quat_apply, subtract_frame_transforms  # noqa: E402

from piper_common import (  # noqa: E402
    ARM_JOINT_PATTERN,
    GRIPPER_JOINT_PATTERN,
    make_piper_cfg,
    reset_piper,
    resolve_ee_body,
    set_gripper_targets,
    yaw_quat,
)


TCP_TARGET_PRIM_PATH = "/World/IKTarget"
CURRENT_TCP_PRIM_PATH = "/World/CurrentTCP"


# =========================================================
# Basic math helpers
# =========================================================

def _make_tcp_offset_tensor(device: str) -> torch.Tensor:
    """Create TCP offset tensor with shape [1, 3]."""
    return torch.tensor(
        [args_cli.tcp_offset],
        dtype=torch.float32,
        device=device,
    )


def _normalize(v: torch.Tensor, eps: float = 1.0e-8) -> torch.Tensor:
    """Normalize vectors along the last dimension."""
    return v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=eps)


# =========================================================
# Visualization prim helpers
# =========================================================

def _spawn_tcp_target_sphere() -> None:
    """Create the draggable visual desired TCP target sphere.

    Pink sphere:
        Desired TCP / desired grasp point.
        User drags this sphere.
    """
    target_cfg = sim_utils.SphereCfg(
        radius=args_cli.target_radius,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(1.0, 0.05, 0.85),
            emissive_color=(1.0, 0.05, 0.85),
            roughness=0.25,
        ),
    )
    target_cfg.func(
        TCP_TARGET_PRIM_PATH,
        target_cfg,
        translation=tuple(args_cli.target_pos),
    )


def _spawn_current_tcp_sphere() -> None:
    """Create the visual sphere for the current TCP point.

    Blue sphere:
        Current TCP = current gripper_base + R_current * tcp_offset.
        This should be rigidly attached to the current end-effector pose.
    """
    current_tcp_cfg = sim_utils.SphereCfg(
        radius=args_cli.target_radius * 0.65,
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.05, 0.55, 1.0),
            emissive_color=(0.05, 0.55, 1.0),
            roughness=0.25,
        ),
    )
    current_tcp_cfg.func(
        CURRENT_TCP_PRIM_PATH,
        current_tcp_cfg,
        translation=tuple(args_cli.target_pos),
    )


def _set_prim_translation(prim_path: str, pos_w: torch.Tensor) -> None:
    """Set USD prim translation from a world position tensor with shape [3]."""
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(prim_path)

    if not prim.IsValid():
        raise RuntimeError(f"Prim does not exist: {prim_path}")

    attr = prim.GetAttribute("xformOp:translate")
    if not attr.IsValid():
        raise RuntimeError(f"Prim has no xformOp:translate: {prim_path}")

    pos = pos_w.detach().cpu().numpy()
    attr.Set((float(pos[0]), float(pos[1]), float(pos[2])))


def _read_tcp_target_position(device: str) -> torch.Tensor:
    """Read desired TCP target sphere translation directly from USD."""
    stage = sim_utils.get_current_stage()
    prim = stage.GetPrimAtPath(TCP_TARGET_PRIM_PATH)

    if not prim.IsValid():
        raise RuntimeError(f"TCP target prim does not exist: {TCP_TARGET_PRIM_PATH}")

    value = prim.GetAttribute("xformOp:translate").Get()

    if value is None:
        raise RuntimeError(f"TCP target prim has no xformOp:translate: {TCP_TARGET_PRIM_PATH}")

    return torch.tensor(
        [[float(value[0]), float(value[1]), float(value[2])]],
        dtype=torch.float32,
        device=device,
    )


# =========================================================
# Scene and target pose helpers
# =========================================================

def design_scene() -> Articulation:
    """Create light, ground, desired TCP target sphere, current TCP sphere, and Piper robot."""
    light_cfg = sim_utils.DomeLightCfg(
        intensity=2800.0,
        color=(0.8, 0.84, 0.9),
    )
    light_cfg.func("/World/Light", light_cfg)

    ground_cfg = sim_utils.CuboidCfg(
        size=(2.0, 2.0, 0.04),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.18, 0.19, 0.20),
            roughness=0.8,
        ),
    )
    ground_cfg.func(
        "/World/Ground",
        ground_cfg,
        translation=(0.0, 0.0, -0.02),
    )

    # Pink sphere: desired TCP / desired grasp point.
    _spawn_tcp_target_sphere()

    # Blue sphere: current end-effector + offset.
    _spawn_current_tcp_sphere()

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


def _target_orientation(current_ik_body_quat_w: torch.Tensor) -> torch.Tensor:
    """Use the current IK-body orientation as the target orientation.

    Differential IK is configured in pose mode, so it still needs a quaternion.
    Reusing the current end-effector quaternion removes the old top-down/yaw
    constraint and makes the solve prioritize target position tracking.
    """
    return _normalize(current_ik_body_quat_w)


def _compute_ik_body_target_from_tcp_target(
    target_tcp_pos_w: torch.Tensor,
    target_ik_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Compute desired IK body position from desired TCP target.

    Pink sphere is desired TCP target.
    IK controls the selected body, usually gripper_base.

    Relationship:
        DesiredTCP = DesiredIKBody + R_target * tcp_offset

    Therefore:
        DesiredIKBody = DesiredTCP - R_target * tcp_offset
    """
    tcp_offset_ik_body = _make_tcp_offset_tensor(device)
    tcp_offset_w = quat_apply(target_ik_quat_w, tcp_offset_ik_body)
    target_ik_body_pos_w = target_tcp_pos_w - tcp_offset_w

    return target_ik_body_pos_w


def _compute_current_tcp_from_current_ik_body(
    current_ik_body_pos_w: torch.Tensor,
    current_ik_body_quat_w: torch.Tensor,
    device: str,
) -> torch.Tensor:
    """Compute current TCP from current IK body pose.

    Blue sphere position:
        CurrentTCP = CurrentIKBody + R_current * tcp_offset

    This makes the blue sphere rigidly follow the actual end-effector body.
    """
    tcp_offset_ik_body = _make_tcp_offset_tensor(device)
    tcp_offset_w = quat_apply(current_ik_body_quat_w, tcp_offset_ik_body)
    current_tcp_pos_w = current_ik_body_pos_w + tcp_offset_w

    return current_tcp_pos_w


# =========================================================
# Main simulation loop
# =========================================================

def run_simulator(sim: sim_utils.SimulationContext, robot: Articulation) -> None:
    """Run the live IK follower."""
    sim_dt = sim.get_physics_dt()
    count = 0

    reset_piper(robot, args_cli.open_gripper)
    robot.write_data_to_sim()
    sim.step()
    robot.update(sim_dt)

    arm_ids, arm_names = robot.find_joints(
        ARM_JOINT_PATTERN,
        preserve_order=True,
    )
    gripper_ids, gripper_names = robot.find_joints(
        GRIPPER_JOINT_PATTERN,
        preserve_order=True,
    )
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
    print(f"[INFO]: TCP offset from {ee_body_name} to TCP/grasp point: {args_cli.tcp_offset}")
    print(f"[INFO]: Pink desired TCP target prim: {TCP_TARGET_PRIM_PATH}")
    print(f"[INFO]: Blue current TCP prim: {CURRENT_TCP_PRIM_PATH}")
    print("[INFO]: IK target body position is computed as: desired_tcp - R_target * tcp_offset")
    print("[INFO]: Blue current TCP is computed as: current_ee + R_current * tcp_offset")
    print("[INFO]: Target quaternion reuses the current IK-body orientation; no special pose constraint is imposed.")

    # For fixed-base robots, PhysX Jacobian body index is usually body_id - 1,
    # because the root body is not included in the Jacobian body dimension.
    ee_jacobi_idx = ee_body_id - 1 if robot.is_fixed_base else ee_body_id

    if ee_jacobi_idx < 0:
        raise RuntimeError(f"Invalid Jacobian index for end-effector body {ee_body_name!r}.")

    diff_ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": args_cli.ik_damping},
    )
    diff_ik_controller = DifferentialIKController(
        diff_ik_cfg,
        num_envs=1,
        device=sim.device,
    )

    while simulation_app.is_running():
        if args_cli.max_steps > 0 and count >= args_cli.max_steps:
            break

        # ---------------------------------------------------------
        # 1. Read pink sphere as desired TCP / desired grasp point
        # ---------------------------------------------------------
        target_tcp_pos_w = _read_tcp_target_position(sim.device)
        root_pose_w = robot.data.root_pose_w

        # ---------------------------------------------------------
        # 2. Read current IK body pose, usually current gripper_base pose
        # ---------------------------------------------------------
        ee_pos_w = robot.data.body_pos_w[:, ee_body_id]
        ee_quat_w = robot.data.body_quat_w[:, ee_body_id]

        # ---------------------------------------------------------
        # 3. Keep the current orientation so IK focuses on position tracking
        # ---------------------------------------------------------
        target_ik_quat_w = _target_orientation(ee_quat_w)

        # ---------------------------------------------------------
        # 4. Convert desired TCP target into desired IK body target
        # ---------------------------------------------------------
        target_ik_body_pos_w = _compute_ik_body_target_from_tcp_target(
            target_tcp_pos_w,
            target_ik_quat_w,
            sim.device,
        )

        # ---------------------------------------------------------
        # 5. Compute and draw current TCP from current end-effector pose
        # ---------------------------------------------------------
        current_tcp_pos_w = _compute_current_tcp_from_current_ik_body(
            ee_pos_w,
            ee_quat_w,
            sim.device,
        )

        # Blue sphere rigidly follows current gripper_base + offset.
        _set_prim_translation(
            CURRENT_TCP_PRIM_PATH,
            current_tcp_pos_w[0],
        )

        # ---------------------------------------------------------
        # 6. Convert current and desired IK body poses to robot base frame
        # ---------------------------------------------------------
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            ee_pos_w,
            ee_quat_w,
        )

        target_pos_b, target_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3],
            root_pose_w[:, 3:7],
            target_ik_body_pos_w,
            target_ik_quat_w,
        )

        # ---------------------------------------------------------
        # 7. Differential IK solve for arm joints
        # ---------------------------------------------------------
        jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_ids]
        current_arm_pos = robot.data.joint_pos[:, arm_ids]

        diff_ik_controller.set_command(
            torch.cat((target_pos_b, target_quat_b), dim=1)
        )

        arm_pos_des = diff_ik_controller.compute(
            ee_pos_b,
            ee_quat_b,
            jacobian,
            current_arm_pos,
        )

        # Limit per-step joint changes to avoid jitter or sudden jumps.
        arm_delta = (arm_pos_des - current_arm_pos).clamp(
            -args_cli.max_joint_step,
            args_cli.max_joint_step,
        )

        # ---------------------------------------------------------
        # 8. Build full joint target
        # ---------------------------------------------------------
        joint_pos_target = robot.data.joint_pos.clone()
        joint_pos_target[:, arm_ids] = current_arm_pos + arm_delta

        # Keep gripper open in this demo.
        set_gripper_targets(
            robot,
            joint_pos_target,
            args_cli.open_gripper,
        )

        # Clamp by soft joint limits.
        joint_pos_target = joint_pos_target.clamp(
            robot.data.soft_joint_pos_limits[..., 0],
            robot.data.soft_joint_pos_limits[..., 1],
        )

        # ---------------------------------------------------------
        # 9. Step simulation
        # ---------------------------------------------------------
        robot.set_joint_position_target(joint_pos_target)
        robot.write_data_to_sim()

        sim.step()
        robot.update(sim_dt)

        count += 1

        if count % 120 == 0:
            # Re-read the updated end-effector pose after simulation update for more accurate logging.
            ee_pos_w_log = robot.data.body_pos_w[:, ee_body_id]
            ee_quat_w_log = robot.data.body_quat_w[:, ee_body_id]
            current_tcp_pos_w_log = _compute_current_tcp_from_current_ik_body(
                ee_pos_w_log,
                ee_quat_w_log,
                sim.device,
            )

            ik_body_error = torch.linalg.norm(
                target_ik_body_pos_w - ee_pos_w_log,
                dim=1,
            )

            tcp_error = torch.linalg.norm(
                target_tcp_pos_w - current_tcp_pos_w_log,
                dim=1,
            )

            print(
                "[INFO]: "
                f"step={count} "
                f"target_tcp={target_tcp_pos_w[0].detach().cpu().numpy()} "
                f"target_ik_body={target_ik_body_pos_w[0].detach().cpu().numpy()} "
                f"current_tcp={current_tcp_pos_w_log[0].detach().cpu().numpy()} "
                f"target_quat={target_ik_quat_w[0].detach().cpu().numpy()} "
                f"ik_body_error={ik_body_error.item():0.4f} "
                f"tcp_error={tcp_error.item():0.4f}"
            )


def main() -> None:
    """Entry point."""
    sim_cfg = sim_utils.SimulationCfg(
        dt=1.0 / 120.0,
        device=args_cli.device,
    )
    sim = sim_utils.SimulationContext(sim_cfg)

    sim.set_camera_view(
        eye=[1.05, -1.15, 0.85],
        target=[0.35, 0.0, 0.3],
    )

    robot = design_scene()

    sim.reset()

    print("[INFO]: Piper IK demo with position-focused quaternion handling is ready.")

    run_simulator(sim, robot)


if __name__ == "__main__":
    main()
    simulation_app.close()
