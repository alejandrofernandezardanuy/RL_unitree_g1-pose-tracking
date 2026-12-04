# UNIT 13 - END OF PART 3 (= V20: capped speed reward, pitch_l1, progressive braking 0.15 -> 0.03, Gaussian smooth stop)
"""Pose tracking task configuration.

This module provides a factory function to create a base pose tracking task config.
Robot-specific configurations call the factory and customize as needed.
"""

import math
import torch
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import ROUGH_TERRAINS_CFG
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig


import src.tasks.pose_tracking.mdp as mdp
from src.tasks.pose_tracking.mdp import UniformPose2dCommandCfg

def track_position(env, command_name: str, std: float):
  """Reward being close to the goal: 1 on top of it, decays with distance."""
  dist = mdp.position_error(env, command_name=command_name)
  return torch.exp(-torch.square(dist) / std**2)

def track_heading_deadband(env, command_name: str, std: float, deadband: float):
  """Like track_heading, but heading errors smaller than deadband are ignored.
  The robot does not correct its heading for small deviations (avoids zigzag)."""
  err = torch.abs(mdp.heading_error(env, command_name=command_name))
  err = torch.clamp(err - deadband, min=0.0)
  return torch.exp(-torch.square(err) / std**2)

def speed_above_limit(env, command_name: str, max_speed: float, min_speed: float, slow_radius: float):
  """Penalize moving faster than a distance-dependent speed limit.
  Limit = max_speed far from the goal, decreasing linearly to min_speed at the goal
  (within slow_radius meters). Avoids arriving with inertia and overshooting."""
  dist = mdp.position_error(env, command_name=command_name)
  limit = min_speed + (max_speed - min_speed) * torch.clamp(dist / slow_radius, 0.0, 1.0)
  v = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  speed = torch.norm(v, dim=1)
  return torch.square(torch.clamp(speed - limit, min=0.0))

def hip_yaw_deviation(env, asset_cfg: SceneEntityCfg):
  """Penalize leg rotation around the vertical axis (hip_yaw != 0): feet straight, not pointing inwards."""
  asset = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(q), dim=1)

def _speed_limit_at(dist, max_speed: float, min_speed: float, slow_radius: float):
  """Allowed speed at a given distance to the goal (same profile as speed_above_limit)."""
  return min_speed + (max_speed - min_speed) * torch.clamp(dist / slow_radius, 0.0, 1.0)

def _goal_proximity(env, command_name: str, sigma: float, deadband: float, heading_sigma: float):
  """Smooth 'at goal' factor in [0, 1] (replaces the hard 0.1 threshold).
  1 on the goal, decays with position error (sigma, m) and with heading error beyond the deadband."""
  err = env.command_manager.get_term(command_name).error
  dist = torch.norm(err[:, :2], dim=1)
  h = torch.clamp(torch.abs(err[:, 2]) - deadband, min=0.0)
  return torch.exp(-torch.square(dist / sigma) - torch.square(h / heading_sigma))

def velocity_toward_goal_capped(env, command_name: str, max_speed: float, min_speed: float,
                                slow_radius: float, distance_threshold: float):
  """Reward moving toward the goal, but only up to the allowed (distance-dependent) speed.
  Normalized: 1 when moving toward the goal exactly at the allowed speed, never more.
  Going faster than the limit gives no extra reward (V19 got paid for speed -> arrived too fast)."""
  err = env.command_manager.get_term(command_name).error
  dist = torch.norm(err[:, :2], dim=1).clamp(min=0.01)
  direction = err[:, :2] / dist.unsqueeze(1)
  v = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  v_toward = torch.sum(v * direction, dim=1)
  limit = _speed_limit_at(dist, max_speed, min_speed, slow_radius)
  r = torch.clamp(v_toward / limit, min=-1.0, max=1.0)
  scale = torch.clamp(dist / distance_threshold, 0.0, 1.0)
  return r * scale

def stand_still_near_goal(env, command_name: str, std: float, sigma: float, deadband: float,
                          heading_sigma: float, asset_cfg: SceneEntityCfg):
  """Like stand_still_at_goal, but fades in smoothly as the robot approaches the goal
  instead of switching on abruptly at 0.1 (abrupt switch -> robot froze and fell forward)."""
  asset = env.scene[asset_cfg.name]
  diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  pose_rew = torch.exp(-torch.sum(torch.square(diff), dim=1) / std**2)
  return pose_rew * _goal_proximity(env, command_name, sigma, deadband, heading_sigma)

def base_velocity_near_goal(env, command_name: str, sigma: float, deadband: float, heading_sigma: float):
  """Like base_velocity_at_goal, but fades in smoothly near the goal (no hard threshold)."""
  asset = env.scene["robot"]
  lin = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
  ang = torch.square(asset.data.root_link_ang_vel_b[:, 2])
  return (lin + ang) * _goal_proximity(env, command_name, sigma, deadband, heading_sigma)

def pitch_l1(env):
  """Penalize forward/backward tilt of the pelvis (torso is rigidly attached in the 23dof G1, waist only yaws).
  Linear (abs) instead of squared: small tilts already cost something (V19 leaned back to brake)."""
  g = mdp.projected_gravity(env)
  return torch.abs(g[:, 0])

def yaw_rate_l2(env):
  """Penalize turning speed (yaw rate): smoother, less abrupt turns."""
  yaw_rate = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
  return torch.square(yaw_rate)

def make_pose_tracking_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create base pose_tracking tracking task configuration."""

  ##
  # Sensors
  ##

  terrain_scan = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="", entity="robot"),  # Set per-robot.
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
    max_distance=5.0,
    exclude_parent_body=True,
    debug_vis=True,
    viz=RayCastSensorCfg.VizCfg(show_normals=True),
  )

  ##
  # Observations
  ##

  actor_terms = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_ang_vel"},
      noise=Unoise(n_min=-0.2, n_max=0.2),
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
      noise=Unoise(n_min=-0.05, n_max=0.05),
    ),
    "command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "pose_2d"},
      noise=Unoise(n_min=-0.05, n_max=0.05),  # goal noise: ~5 cm / ~3 degrees
    ),
    "phase": ObservationTermCfg(
      func=mdp.phase,
      params={"period": 0.6, "command_name": "pose_2d"},
    ),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
    ),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel,
      noise=Unoise(n_min=-1.5, n_max=1.5),
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      noise=Unoise(n_min=-0.1, n_max=0.1),
      scale=1 / terrain_scan.max_distance,
    ),
  }

  critic_terms = {
    **actor_terms,
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
      noise=Unoise(n_min=-0.5, n_max=0.5),
    ),
    "height_scan": ObservationTermCfg(
      func=envs_mdp.height_scan,
      params={"sensor_name": "terrain_scan"},
      scale=1 / terrain_scan.max_distance,
    ),
    "foot_height": ObservationTermCfg(
      func=mdp.foot_height,
      params={"asset_cfg": SceneEntityCfg("robot", site_names=())},  # Set per-robot.
    ),
    "foot_air_time": ObservationTermCfg(
      func=mdp.foot_air_time,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_contact": ObservationTermCfg(
      func=mdp.foot_contact,
      params={"sensor_name": "feet_ground_contact"},
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=mdp.foot_contact_forces,
      params={"sensor_name": "feet_ground_contact"},
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=5,  # was 1: policy sees the last 5 steps (V17)
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=5,  # critic: last 5 steps (was 1)
    ),
  }

  ##
  # Metrics
  ##

  metrics = {
    "mean_action_acc": MetricsTermCfg(
      func=mdp.mean_action_acc,
    ),
    "position_error": MetricsTermCfg(
      func=mdp.position_error,
      params={"command_name": "pose_2d"},
    ),
    "heading_error": MetricsTermCfg(
      func=mdp.heading_error,
      params={"command_name": "pose_2d"},
    ),
    "pose_total_error": MetricsTermCfg(
      func=mdp.pose_total_error,
      params={"command_name": "pose_2d"},
    ),
    "base_lin_vel": MetricsTermCfg(
      func=mdp.base_lin_vel,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "base_ang_vel": MetricsTermCfg(
      func=mdp.base_ang_vel,
      params={"sensor_name": "robot/imu_ang_vel"},
    ),
    "joint_deviation_from_stand": MetricsTermCfg(
      func=mdp.joint_deviation_from_stand,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    ),
  }

  ##
  # Actions
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=0.25,  # Override per-robot.
      use_default_offset=True,
    )
  }

  ##
  # Commands
  ##

  commands: dict[str, CommandTermCfg] = {
    "pose_2d": UniformPose2dCommandCfg(
      entity_name="robot",
      resampling_time_range=(30.0, 40.0),  # V19: was (20, 25) in V18; ~1 goal change per 50 s episode, time to arrive and stand still
      rel_standing_envs=0.25,  # 25% of goals = (0, 0, 0): practice standing still
      debug_vis=True,
      ranges=UniformPose2dCommandCfg.Ranges(
        pos_x=(-0.5, 1.5),   # V19: was (-0.5, 2.5); closer goals so it reaches them and practices stopping
        pos_y=(-0.75, 0.75), # V19: was (-1.0, 1.0)
        heading=(-math.pi / 4, math.pi / 4),
      ),
    )
  }

  ##
  # Events
  ##

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.3, 0.3),
          "y": (-0.3, 0.3),
          "z": (0.0, 0.0),
          "yaw": (-3.14, 3.14),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.0, 0.0),
        "velocity_range": (-0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
    "resample_commands": EventTermCfg(
      func=mdp.resample_commands,
      mode="reset",
      params={
        "command_name": "pose_2d",
      },
    ),
    "push_robot": EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=(5.0, 6.0),
      params={
        "velocity_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (-0.4, 0.4),
          "roll": (-0.52, 0.52),
          "pitch": (-0.52, 0.52),
          "yaw": (-0.78, 0.78),
        },
      },
    ),
    "foot_friction": EventTermCfg(
      mode="startup",
      func=dr.geom_friction,
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=()),  # Set per-robot.
        "operation": "abs",
        "ranges": (0.3, 1.6),
        "shared_random": False,  # was True: each foot gets its own friction
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.035, 0.035),  # was (-0.015, 0.015)
      },
    ),
    "base_com": EventTermCfg(
      mode="startup",
      func=dr.body_com_offset,
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=()),  # Set per-robot.
        "operation": "add",
        "ranges": {
          0: (-0.05, 0.05),
          1: (-0.05, 0.05),
          2: (-0.05, 0.05),
        },
      },
    ),
  }

  ##
  # Rewards
  ##

  rewards = {
    "track_heading": RewardTermCfg(
      func=track_heading_deadband,  # was mdp.track_angular_pose2d
      weight=2.5,  # was 5.0: do not prioritize facing the QR so much
      params={"command_name": "pose_2d", "std": 0.8, "deadband": 0.26},  # was std 0.5; deadband ~15 degrees
    ),
    "track_position": RewardTermCfg(
      func=track_position,
      weight=0.75,
      params={"command_name": "pose_2d", "std": 0.375},
    ),
    "speed_limit": RewardTermCfg(
      func=speed_above_limit,
      weight=-25.0,  # V19: was -10, exceeding the limit was too cheap
      # 0.15 m/s far away, linearly down to 0.03 m/s at the goal. V19: braking starts at 1.5 m (was 0.8)
      params={"command_name": "pose_2d", "max_speed": 0.15, "min_speed": 0.03, "slow_radius": 1.5},
    ),
    "yaw_rate": RewardTermCfg(  # V17: smoother, less abrupt turns
      func=yaw_rate_l2,
      weight=-0.3,
    ),
    "velocity_toward_goal": RewardTermCfg(  # V20: capped at the allowed speed (was mdp.velocity_toward_goal, unbounded)
      func=velocity_toward_goal_capped,
      weight=1.75,  # course: 2.0
      params={"command_name": "pose_2d", "max_speed": 0.15, "min_speed": 0.03,
              "slow_radius": 1.5, "distance_threshold": 0.2},
    ),
    "base_velocity_at_goal": RewardTermCfg(  # V20: smooth fade-in near the goal (was hard 0.1 threshold)
      func=base_velocity_near_goal,
      weight=-8.0,  # V20: was -2 (moving at the goal was too cheap); course: -3
      params={"command_name": "pose_2d", "sigma": 0.15, "deadband": 0.26, "heading_sigma": 0.3},
    ),
    "stand_still_at_goal": RewardTermCfg(  # V20: smooth fade-in near the goal (was hard 0.1 threshold)
      func=stand_still_near_goal,
      weight=8,  # course: 5.0
      params={"command_name": "pose_2d", "std": 0.75, "sigma": 0.15, "deadband": 0.26,
              "heading_sigma": 0.3, "asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    ),
    "body_orientation_l2": RewardTermCfg(
      func=mdp.body_orientation_l2,
      weight=-2,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},
    ),
    "pitch_l1": RewardTermCfg(  # V20: replaces torso_orientation_l2 (duplicate of body_orientation_l2, ~0 effect)
      func=pitch_l1,
      weight=-10.0,
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-1,  # was -0.25: less body sway
      params={"asset_cfg": SceneEntityCfg("robot", body_names=())},
    ),
    # torso angular velocity penalty: keeps the camera (head) steady while looking at the QR
    "torso_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty,
      weight=-1.0,
      params={"asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",))},
    ),
    "angular_momentum": RewardTermCfg(
      func=mdp.angular_momentum_penalty,
      weight=-0.025,
      params={"sensor_name": "robot/root_angmom"},
    ),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-100.0),
    "joint_acc_l2": RewardTermCfg(func=mdp.joint_acc_l2, weight=-2.5e-7),
    "joint_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-10.0),
    "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),  # was -0.01: smoother actions for the real robot
    "foot_gait": RewardTermCfg(
      func=mdp.feet_gait,
      weight=3.0,
      params={
        "period": 0.6,
        "offset": [0.0, 0.5],
        "threshold": 0.50,
        "command_threshold": 0.15,
        "command_name": "pose_2d",
        "sensor_name": "feet_ground_contact",
      }
    ),
    "foot_clearance": RewardTermCfg(
      func=mdp.feet_clearance,
      weight=-5.0,
      params={
        "target_height": 0.10,
        "command_name": "pose_2d",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
      },
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-1.0,
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "pose_2d",
        "command_threshold": 0.1,
        "asset_cfg": SceneEntityCfg("robot", site_names=()),  # Set per-robot.
      },
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing,
      weight=-1.875e-2,  # course: -1e-3; V12 -5e-3 had no visible effect; V14 +25% over V13 (-1.5e-2)
      params={
        "sensor_name": "feet_ground_contact",
        "command_name": "pose_2d",
        "command_threshold": 0.1,
      },
    ),
    "arm_joint_deviation": RewardTermCfg(
      func=mdp.arm_joint_deviation,
      weight=-1.0,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(
          ".*shoulder_pitch.*",
          ".*shoulder_roll.*",
          ".*shoulder_yaw.*",
          ".*elbow.*",
          ".*wrist.*",
        )),
      },
    ),
    "waist_joint_deviation": RewardTermCfg(
      func=mdp.waist_joint_deviation,
      weight=-4.0,  # was -2.0: keep the waist from rotating
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=(
          ".*waist_yaw.*",
        )),
      },
    ),
    "hip_yaw_straight": RewardTermCfg(  # V14: straight feet (V13 walked with toes pointing inwards)
      func=hip_yaw_deviation,
      weight=-3.0,
      params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*hip_yaw.*",))},
    ),
    "base_height_deviation": RewardTermCfg(
      func=mdp.base_height_deviation,
      weight=-5.0,
      params={
        "target_height": 0.75,
        "asset_cfg": SceneEntityCfg("robot", body_names=()),
      },
    ),
  }

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    #"goal_reached": TerminationTermCfg(
    #  func=mdp.goal_reached,
    #  params={
    #    "command_name": "pose_2d",
    #    "position_tolerance": 0.05,
    #    "heading_tolerance": 0.05,
    #    "max_base_velocity": 0.05,
    #  },
    #),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": math.radians(40.0)},
    ),
    "too_low": TerminationTermCfg(
      func=mdp.root_height_below_minimum,
      params={"minimum_height": 0.4},
    ),
  }

  ##
  # Curriculum
  ##

  curriculum = {
    # "action_smoothness": CurriculumTermCfg(
    #   func=mdp.reward_weight,
    #   params={
    #     "reward_name": "action_rate_l2",
    #     "weight_stages": [
    #       {"step": 0, "weight": -0.01},
    #       {"step": 200, "weight": -0.02},
    #       {"step": 400, "weight": -0.04},
    #     ],
    #   },
    # ),
  }

  ##
  # Assemble and return
  ##

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=replace(ROUGH_TERRAINS_CFG),
        max_init_terrain_level=5,
      ),
      sensors=(terrain_scan,),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    metrics=metrics,
    
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=3.0,
      elevation=-5.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      nconmax=35,
      njmax=1500,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=4,
    episode_length_s=50.0,  # was 10.0 (course); 50 s since V18
  )