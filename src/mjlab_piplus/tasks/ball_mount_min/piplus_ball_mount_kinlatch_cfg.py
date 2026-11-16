"""`-KinLatch` task: the on-ball latch reads a signal the robot has (docs/mount_kin_latch).

Base: `piplus_ball_mount_robotfit_env_cfg` (the `-RobotFit` task). The observation terms, the
actions, the rewards, the robot model and the network are the same, so the `rf1-robotfit` actor
and critic load. The change is the condition of the on-ball latch of the actor input `ball_pos`.

Every earlier task latches when the base is more than 0.42 m above the floor. The robot has no
floor reference: from the IMU and the leg kinematics it gets the base height above its lowest sole
corner, and that peaks at about 0.405 m during the mount (`rf1`: the latch then fires in 0 to 1%
of the episodes and the success falls from 83% to 9%; docs/deploy_mount log). This task latches
on the vertical gap between the lowest corners of the two soles (`sole_clearance`), which the
robot computes from the same signals: about 0 standing, the ball top height (0.166 m or more) with
one foot on the ball and the other on the floor. The gap carries a per-episode error.

Side effect: the latch now fires when the first foot is up on the ball, before the weight is
on it. `free_foot_contact` reads the same latch, so it already acts on the last floor contacts of
the mount.
"""

import math

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_piplus.common.ball_stance import sole_clearance
from mjlab_piplus.common.observations import ball_pos_until_on_ball
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_robotfit_cfg import (
    piplus_ball_mount_robotfit_env_cfg,
)

SOLE_GAP_LATCH = 0.12  # m. Ball top is 0.166 m or more (size 3); standing gives about 0
SOLE_GAP_ERROR = (
    0.015  # m, per episode, uniform +-: about the leg kinematics error of the encoder bias
)
LATCH_DISABLED = 1e8  # a height_threshold at or above this (stage curriculum: NO_LATCH) disables it


def sole_gap(env, feet: SceneEntityCfg) -> torch.Tensor:
    """[B] vertical gap (m) between the lowest corners of the two soles."""
    clearance = sole_clearance(env, feet)
    return clearance.max(dim=-1).values - clearance.min(dim=-1).values


def ball_pos_sole_gap_latch(
    env,
    asset_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    height_threshold: float,
    bias: tuple[float, float, float],
    max_tilt: float,
    kinematic: SceneEntityCfg,
    kin_bias: float,
    gap: float,
    gap_error: float,
    step_noise: float = 0.0,
) -> torch.Tensor:
    """`ball_pos_until_on_ball` with the latch on the sole gap: latched once `sole_gap` plus the
    per-episode error (+- `gap_error`, m) is above `gap` (m) while the torso is upright (tilt below
    `max_tilt`). `height_threshold` only switches the latch on (below LATCH_DISABLED) or off, as
    the stage curriculum sets it. The base term then never latches by the height."""
    if not hasattr(env, "_gap_error"):
        env._gap_error = torch.zeros(env.num_envs, device=env.device)
    fresh = env.episode_length_buf == 0
    if fresh.any():
        n = int(fresh.sum())
        env._gap_error[fresh] = (torch.rand(n, device=env.device) * 2 - 1) * gap_error
    if hasattr(env, "_on_ball_latch") and height_threshold < LATCH_DISABLED:
        robot = env.scene[asset_cfg.name]
        upright = -robot.data.projected_gravity_b[:, 2] > math.cos(max_tilt)
        fire = (sole_gap(env, kinematic) + env._gap_error > gap) & upright & ~fresh
        env._on_ball_latch |= fire
    return ball_pos_until_on_ball(
        env,
        asset_cfg,
        ball_cfg,
        math.inf,
        bias,
        max_tilt=max_tilt,
        step_noise=step_noise,
        kinematic=kinematic,
        kin_bias=kin_bias,
    )


def piplus_ball_mount_kinlatch_env_cfg(play: bool = False, **kwargs) -> ManagerBasedRlEnvCfg:
    """`-RobotFit` task with the on-ball latch on the sole gap (`ball_pos_sole_gap_latch`).
    `kwargs` go to `piplus_ball_mount_robotfit_env_cfg`."""
    cfg = piplus_ball_mount_robotfit_env_cfg(play=play, **kwargs)
    term = cfg.observations["actor"].terms["ball_pos"]
    term.func = ball_pos_sole_gap_latch
    term.params = {**term.params, "gap": SOLE_GAP_LATCH, "gap_error": SOLE_GAP_ERROR}
    return cfg
