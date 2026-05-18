# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared helpers for local Piper robot demos."""

from __future__ import annotations

import math
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.math import normalize, quat_from_matrix


ISAACLAB_ROOT = Path(__file__).resolve().parents[1]
PIPER_USD = (
    ISAACLAB_ROOT
    / "my_projects"
    / "assets"
    / "robots"
    / "piper_description"
    / "urdf"
    / "piper_description"
    / "piper_description.usd"
)

ARM_JOINT_PATTERN = "joint[1-6]"
GRIPPER_JOINT_PATTERN = "joint[7-8]"
DEFAULT_EE_BODY_PATTERNS = (
    "gripper_base",
    "link6",
    "link7",
    "link8",
    ".*gripper.*",
    ".*ee.*",
    ".*tool.*",
)


def yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    """Return a quaternion in Isaac/USD (w, x, y, z) order."""
    half_yaw = 0.5 * yaw
    return (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))


def make_piper_cfg(
    prim_path: str,
    *,
    pos: tuple[float, float, float],
    rot: tuple[float, float, float, float],
    disable_gravity: bool = True,
    arm_stiffness: float = 260.0,
    arm_damping: float = 18.0,
    arm_effort_limit: float = 180.0,
    gripper_stiffness: float = 600.0,
    gripper_damping: float = 35.0,
    gripper_effort_limit: float = 60.0,
) -> ArticulationCfg:
    """Create an Isaac Lab articulation config for the local Piper USD."""
    if not PIPER_USD.exists():
        raise FileNotFoundError(f"Piper USD not found: {PIPER_USD}")

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(PIPER_USD),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=disable_gravity,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                fix_root_link=True,
            ),
            activate_contact_sensors=True,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=pos,
            rot=rot,
            joint_pos={
                "joint1": 0.0,
                "joint2": 1.25,
                "joint3": -1.35,
                "joint4": 0.0,
                "joint5": 0.85,
                "joint6": 0.0,
                "joint7": 0.035,
                "joint8": 0.035,
            },
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=[ARM_JOINT_PATTERN],
                effort_limit_sim=arm_effort_limit,
                stiffness=arm_stiffness,
                damping=arm_damping,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=[GRIPPER_JOINT_PATTERN],
                effort_limit_sim=gripper_effort_limit,
                stiffness=gripper_stiffness,
                damping=gripper_damping,
            ),
        },
    )


def set_named_joint_targets(robot: Articulation, joint_targets: torch.Tensor, values: dict[str, float]) -> None:
    """Set selected joints in a full joint target tensor."""
    for joint_name, value in values.items():
        joint_id = robot.joint_names.index(joint_name)
        joint_targets[:, joint_id] = value


def set_gripper_targets(robot: Articulation, joint_targets: torch.Tensor, value: float) -> None:
    """Set both Piper gripper slider joints to the same value."""
    set_named_joint_targets(robot, joint_targets, {"joint7": value, "joint8": value})


def build_piper_seed_pose(robot: Articulation, open_gripper: float) -> torch.Tensor:
    """Build a stable seed pose for IK demos."""
    pose = robot.data.default_joint_pos.clone()
    set_named_joint_targets(
        robot,
        pose,
        {
            "joint1": 0.0,
            "joint2": 1.25,
            "joint3": -1.35,
            "joint4": 0.0,
            "joint5": 0.85,
            "joint6": 0.0,
        },
    )
    set_gripper_targets(robot, pose, open_gripper)
    return pose.clamp(robot.data.soft_joint_pos_limits[..., 0], robot.data.soft_joint_pos_limits[..., 1])


def reset_piper(robot: Articulation, open_gripper: float) -> torch.Tensor:
    """Reset root and joints, returning the starting joint position."""
    root_state = robot.data.default_root_state.clone()
    robot.write_root_pose_to_sim(root_state[:, :7])
    robot.write_root_velocity_to_sim(root_state[:, 7:])

    joint_pos = build_piper_seed_pose(robot, open_gripper)
    joint_vel = torch.zeros_like(joint_pos)
    robot.write_joint_state_to_sim(joint_pos, joint_vel)
    robot.set_joint_position_target(joint_pos)
    robot.reset()
    return joint_pos


def resolve_ee_body(robot: Articulation, ee_body_name: str) -> tuple[int, str]:
    """Resolve Piper end-effector body name, with useful fallbacks."""
    if ee_body_name != "auto":
        body_ids, body_names = robot.find_bodies(ee_body_name, preserve_order=True)
        if body_ids:
            return body_ids[0], body_names[0]
        raise RuntimeError(f"Could not find ee_body_name={ee_body_name!r}. Bodies: {robot.body_names}")

    for pattern in DEFAULT_EE_BODY_PATTERNS:
        body_ids, body_names = robot.find_bodies(pattern, preserve_order=True)
        if body_ids:
            return body_ids[0], body_names[0]
    raise RuntimeError(f"Could not auto-resolve Piper end-effector body. Bodies: {robot.body_names}")


def axis_spec_to_index_sign(axis_spec: str) -> tuple[int, float]:
    """Convert an axis string like 'z' or '-x' into index/sign."""
    sign = -1.0 if axis_spec.startswith("-") else 1.0
    axis_name = axis_spec[-1]
    return {"x": 0, "y": 1, "z": 2}[axis_name], sign


def make_tool_orientation(
    device: str,
    forward_w: torch.Tensor,
    up_reference_w: torch.Tensor,
    tool_forward_axis: str,
    tool_up_axis: str,
) -> torch.Tensor:
    """Build a world-frame tool orientation from approach and roll-reference directions."""
    forward_idx, forward_sign = axis_spec_to_index_sign(tool_forward_axis)
    up_idx, up_sign = axis_spec_to_index_sign(tool_up_axis)
    if forward_idx == up_idx:
        raise ValueError("--tool_forward_axis and --tool_up_axis must use different axes.")

    forward_w = normalize(forward_w)
    up_w = up_reference_w - torch.sum(up_reference_w * forward_w, dim=1, keepdim=True) * forward_w
    up_w = normalize(up_w)

    rot = torch.zeros((1, 3, 3), dtype=torch.float32, device=device)
    rot[:, :, forward_idx] = forward_sign * forward_w
    rot[:, :, up_idx] = up_sign * up_w

    missing_idx = ({0, 1, 2} - {forward_idx, up_idx}).pop()
    if missing_idx == 0:
        rot[:, :, 0] = torch.cross(rot[:, :, 1], rot[:, :, 2], dim=1)
    elif missing_idx == 1:
        rot[:, :, 1] = torch.cross(rot[:, :, 2], rot[:, :, 0], dim=1)
    else:
        rot[:, :, 2] = torch.cross(rot[:, :, 0], rot[:, :, 1], dim=1)

    if up_idx == 0:
        rot[:, :, 0] = torch.cross(rot[:, :, 1], rot[:, :, 2], dim=1)
    elif up_idx == 1:
        rot[:, :, 1] = torch.cross(rot[:, :, 2], rot[:, :, 0], dim=1)
    else:
        rot[:, :, 2] = torch.cross(rot[:, :, 0], rot[:, :, 1], dim=1)

    return quat_from_matrix(rot)


def top_down_orientation(device: str, approach_dir_w: torch.Tensor, tool_forward_axis: str, tool_up_axis: str) -> torch.Tensor:
    """Return a top-down gripper orientation with stable yaw from approach_dir_w."""
    forward_w = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device)
    return make_tool_orientation(device, forward_w, approach_dir_w, tool_forward_axis, tool_up_axis)
