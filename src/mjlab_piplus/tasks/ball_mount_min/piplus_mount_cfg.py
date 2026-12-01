"""`Mjlab-Piplus-Mount-Rebase` family: the mount task in one flat factory (docs/mount_contact_info).

Base: `piplus_ball_mountmin_env_cfg` with the flags of the staged curriculum (the family of the
first mount, `mm1-min-clip`). The factory applies, in one place and in the order of the chain,
every change from there to the `-CGate` task: the staged curriculum (`-FullThigh-Ramp-Excess`),
`-NoTap`, `-LegGap`, `-ActFit`, `-ComCenter`, `-RobotFit`, `-KinLatch`, `-Contact`, `-Camera`,
`-CGate`. It imports their functions; it does not call their factories. With the default flags
the config equals the config of
`Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate`
(`tests/test_mount_rebase.py`).

Flags:
- `contact_critic`: critic term `ball_contact` (stiffness, damping, torsional and rolling
  friction of the ball contact of each env), appended after `curriculum_stage`.
- `actor_history`: history of the actor group in control steps (S8 gives 5; the family may use
  more, decision of Nov 21 2026).
- `contact_curriculum` (docs/mount_contact_curriculum): a separate ball-floor contact (explicit
  pair, the dynamic ball-floor contact excluded; play: the values of the simulation) and, in
  training, the curriculum function `contact_levels` instead of `contact_gate`: the foot-ball
  contact of the `ci3` recipe plus CONTACT_LEVELS (foot-ball sliding friction, ball-floor damping
  and sliding friction) on a stance gate; each reset env draws its own level. Critic term
  `ball_floor` after `ball_contact`.
- `imu_accel` (docs/mount_imu_accel): actor term `base_lin_acc` (accelerometer of the IMU,
  mean over the control step, base frame, m/s², with gravity), appended after `ball_pos`.
- `load_latch` (docs/mount_load_latch): the on-ball latch of `ball_pos` also needs load on the
  higher foot: the static foot force of its leg (`static_foot_force`, from the motor torques with
  a reading error) above LOAD_LATCH_MIN of the robot weight for LOAD_LATCH_STEPS steps.
- `slow_mount` (docs/mount_slow_swing; needs `load_latch`): before the latch, reward `swing_speed`
  penalizes the speed of the higher foot above SWING_SPEED_CAP. The latch is the one of
  `load_latch`.
- `hcm_fall` (docs/mount_hcm_safe): termination `hcm_fall` (`hcm_fall_termination`), the fall rule of the robot's HCM
  (`hcm_falling`); in training the curriculum term `hcm_scale` relaxes its gyro limit by
  HCM_START_SCALE until the final stage and ramps it to 1 over HCM_RAMP_ITERS iterations.
- `wide_dynamics` (docs/mount_hcm_safe): loop latency 0 to LAG_FIT[1] physics steps instead of
  LAG_FIT, leg joint damping WIDE_DAMPING_RANGE and frictionloss WIDE_FRICTION_RANGE.
"""

import math
from dataclasses import replace
from functools import partial

import mujoco
import torch

from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

from mjlab_piplus.common.ball_stance import sole_clearance
from mjlab_piplus.common.events import all_envs
from mjlab_piplus.common.football import BALL_SIZES
from mjlab_piplus.common.rewards.stance import free_foot_contact
from mjlab_piplus.naming import log_group
from mjlab_piplus.robot.piplus_constants import get_spec_with_leg_dynamics
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_actfit_cfg import (
    ARMATURE_DISTAL,
    ARMATURE_HIP,
    DAMPING_RANGE,
    DISTAL_JOINTS,
    FRICTION_RANGE,
    HIP_JOINTS,
    KD_SCALE,
    KP_SCALE,
    LAG_FIT,
    LEG_JOINTS,
    lag_cap,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_camera_cfg import ball_pos_camera
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_comcenter_cfg import (
    COM_CENTER_RANGE,
    COM_CENTER_WEIGHT,
    COM_GATE_LEVELS,
    COM_SPEED_RANGE,
    COM_STILL_WEIGHT,
    com_center,
    com_gate_curriculum,
    com_still,
    early_end,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import (
    CONTACT_RAMP_ITERS,
    contact_ball_spec,
    contact_ramp,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import (
    DAMPING_RANGE as CONTACT_DAMPING_RANGE,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contactgate_cfg import (
    CONTACT_GATE_LEVELS,
    GATE_DOWN_FACTOR,
    GATE_HOLD_ITERS,
    GATE_MIN_ITERS,
    contact_gate,
    gate_threshold,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_curriculum_cfg import (
    EARLY_ACTION_EXCESS,
    FINAL_STAGE,
    MAX_ACTION_STD,
    MIN_ITERS,
    NO_LATCH,
    STANCE_BONUS_CAP_S,
    STEPS_PER_ITER,
    THRESHOLD,
    _apply_rewards,
    curriculum_stage_obs,
    notap_curriculum,
    piplus_ball_mount_curriculum_ppo_runner_cfg,
    stage_curriculum,
    stage_settings,
    stance_duration,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_kinlatch_cfg import (
    LATCH_DISABLED,
    SOLE_GAP_ERROR,
    SOLE_GAP_LATCH,
    ball_pos_sole_gap_latch,
    sole_gap,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_robotfit_cfg import (
    LEG_EFFORT_LIMIT,
    LEG_KD,
    LEG_KP,
    MOTOR_CURVE_SCALE,
    MOTOR_STALL,
    MOTOR_ZERO_SPEED,
    motor_curve,
    robotfit_spec,
    torque_demand_motor,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_selfcontact_cfg import (
    LEG_GAP_MARGIN,
    LEG_GAP_WEIGHT,
    leg_gap,
    leg_gap_curriculum,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mountmin_env_cfg import (
    _FEET,
    ANKLE_ROLL_SOFT,
    BIG_BALL_MIN_RADIUS,
    ON_BALL_BASE_HEIGHT,
    ankle_roll_excess,
    piplus_ball_mountmin_env_cfg,
    set_lag,
    support_foot_heading,
)

# -ContactCurr (docs/mount_contact_curriculum). Levels: foot-ball sliding friction, ball-floor
# damping, ball-floor sliding friction. Order from the contact sweep after ci4: the foot-ball
# friction first, then the ball-floor damping, then the ball-floor friction. The last level is
# the simulation.
CONTACT_LEVELS = (
    (1.0, 141.0, 1.0),
    (0.8, 141.0, 1.0),
    (0.6, 141.0, 1.0),
    (0.5, 141.0, 1.0),
    (0.4, 141.0, 1.0),
    (0.4, 80.0, 1.0),
    (0.4, 40.0, 1.0),
    (0.4, 20.0, 1.0),
    (0.4, 20.0, 0.7),
    (0.4, 20.0, 0.4),
)
BALL_FLOOR_PAIR = "ball_floor"
# Ball-floor contact of the simulation: stiffness, damping, sliding, torsional, rolling friction.
BALL_FLOOR_SIM = (5000.0, 20.0, 0.4, 0.01, 0.01)
FOOT_BALL_DAMPING = 20.0  # the ci3 recipe: damping of the simulation in every env
LEVEL_MIX = 0.25  # share of reset envs that draw a level below the gate level
# -Accel (docs/mount_imu_accel). Uniform noise on the accelerometer, m/s².
ACCEL_NOISE = 0.5
GRAVITY = 9.81
# -LoadLatch (docs/mount_load_latch). Values from the load probe of `ia1b` (eval_policy.py
# --load-probe --load-torque-error): t = 0.6 fired with < 10% of the weight on the foot in 2% of
# the episodes, 200 ms after half of the weight was on it.
LOAD_LATCH_MIN = 0.6  # vertical foot force, fraction of the robot weight
LOAD_LATCH_STEPS = 3  # control steps in a row
LOAD_TORQUE_SCALE = 0.2  # motor torque reading: per motor and episode a scale 1 +- this
LOAD_TORQUE_NOISE = 1.0  # Nm, uniform per step
# Damped least squares of the foot wrench, float64: finite at a singular leg pose; small against
# the eigenvalues of J^T J (levers of 0.1-0.4 m), so the solution equals the exact one.
LOAD_DAMPING = 1e-9
# -SlowMount (docs/mount_slow_swing). ll1b swung the lifted foot at a median 1.5 m/s; at the
# latch the foot moved at a median 0.52 m/s (load probe, docs/mount_load_latch log).
SWING_SPEED_CAP = 0.5  # m/s, higher foot speed (world) that costs nothing before the latch
# sw1 with -2 slowed the lifted foot only from 1.52 to 1.31 m/s (median) in 1300 iterations.
SWING_SPEED_WEIGHT = -8.0  # per (m/s)^2 above the cap
# The latch stays the one of -LoadLatch: a speed condition relative to the base, a longer run of
# loaded steps, and a mean of the load over steps were all worse (docs/mount_slow_swing log).
# -HcmSafe (docs/mount_hcm_safe). The fall rule of the Mini Pi+ HCM (bitbots_hcm
# decisions/falling.py, hcm_piplus.yaml): per axis, fused roll and pitch against the gyro of the
# same axis; an axis falls when it rotates away from upright (or is past the angle limit) faster
# than HCM_GYRO_LIMIT x (limit - |angle|) / limit; a fall when that holds for 40 ms.
HCM_GYRO_LIMIT = 4.0  # rad/s at upright
HCM_ANGLE_LIMIT = math.radians(40.0)
HCM_HOLD_STEPS = 2  # control steps of 20 ms: 40 ms without a stable sample
HCM_START_SCALE = 3.0  # gyro limit factor until the final stage (sw2 mounts reached 5-7.5 rad/s)
HCM_RAMP_ITERS = 4000  # iterations of the final stage from HCM_START_SCALE to 1
# The Bit-Bots simulation has damping 0.8 and frictionloss 0; the rosbag fit 0-0.1 and 0.2-0.5.
WIDE_DAMPING_RANGE = (0.0, 0.8)  # N m s/rad
WIDE_FRICTION_RANGE = (0.0, 0.5)  # N m
LOAD_LEG_JOINTS = ("hip_pitch", "hip_roll", "thigh", "calf", "ankle_pitch", "ankle_roll")


def ball_contact_obs(env, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """[B, 4] stiffness, damping (the negated direct solref), torsional and rolling friction
    of the ball contact of each env (critic only)."""
    ball = env.scene[ball_cfg.name]
    g = ball.indexing.geom_ids[ball.geom_names.index("ball_geom")]
    model = env.sim.model
    n = env.num_envs
    return torch.stack(
        [
            -model.geom_solref[:, g, 0].expand(n),
            -model.geom_solref[:, g, 1].expand(n),
            model.geom_friction[:, g, 1].expand(n),
            model.geom_friction[:, g, 2].expand(n),
        ],
        dim=-1,
    )


def startup_dr(func, joints: tuple[str, ...], ranges: tuple[float, float]) -> EventTermCfg:
    """Startup randomization of one joint field on `joints` (absolute values)."""
    return EventTermCfg(
        func=func,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=joints), "ranges": ranges},
    )


def base_lin_acc(env) -> torch.Tensor:
    """[B,3] mean specific force of the IMU over the last control step, base frame, m/s²."""
    # The IMU site is the base_link origin. The raw accelerometer at the last physics step carries
    # the foot-ball contact chatter (peaks above 150 m/s²); the robot averages over the step.
    if getattr(env, "_acc_step", None) != env.common_step_counter:
        data = env.scene["robot"].data
        v = data.root_link_lin_vel_w.clone()
        prev = getattr(env, "_acc_v", v)
        a = (v - prev) / env.step_dt
        a[env.episode_length_buf == 0] = 0.0  # no previous step in the episode
        a[:, 2] += GRAVITY
        env._acc_val = quat_apply_inverse(data.root_link_quat_w, a)
        env._acc_v, env._acc_step = v, env.common_step_counter
    return env._acc_val


def static_foot_force(
    anchor: torch.Tensor,
    axis: torch.Tensor,
    com_sum: torch.Tensor,
    mass_sum: torch.Tensor,
    foot: torch.Tensor,
    tau: torch.Tensor,
    gravity: float = GRAVITY,
) -> torch.Tensor:
    """[..., 6] foot wrench (world force N, torque N m) of one leg from the static model
    J^T F = g(q) - tau. Per leg joint (last but one dim, 6): `anchor` and `axis` [..., 6, 3] in the
    world; `com_sum` [..., 6, 3] the sum of mass x centre of mass of the bodies the joint carries;
    `mass_sum` [6] their mass; `foot` [..., 3] the wrench point; `tau` [..., 6] motor torque, N m.
    g(q) is the bias force of gravity (MuJoCo `qfrc_bias` at zero velocity)."""
    g = torch.tensor([0.0, 0.0, -gravity], device=anchor.device, dtype=anchor.dtype)
    lever = com_sum - mass_sum[:, None] * anchor  # sum of m (com - anchor)
    bias = -(axis * torch.cross(lever, g.expand_as(lever), dim=-1)).sum(-1)  # [..., 6]
    jp = torch.cross(axis, foot.unsqueeze(-2) - anchor, dim=-1)  # [..., joint, 3]
    jt = torch.cat([jp, axis], dim=-1)  # J^T: [..., joint, wrench]
    jt, rhs = jt.double(), (bias - tau).unsqueeze(-1).double()
    eye = LOAD_DAMPING * torch.eye(6, device=anchor.device, dtype=torch.float64)
    wrench = jt.transpose(-1, -2) @ torch.linalg.solve(jt @ jt.transpose(-1, -2) + eye, rhs)
    return wrench[..., 0].to(anchor.dtype)


def carried_mass(mj: mujoco.MjModel, jid: list[list[int]]) -> torch.Tensor:
    """[leg, joint, body] mass of each body that the joint carries (its subtree), else 0."""
    weight = torch.zeros(len(jid), len(jid[0]), mj.nbody)
    for leg, ids in enumerate(jid):
        for k, j in enumerate(ids):
            top = int(mj.jnt_bodyid[j])
            for b in range(mj.nbody):
                c = b
                while c not in (0, top):
                    c = int(mj.body_parentid[c])
                if c == top:
                    weight[leg, k, b] = float(mj.body_mass[b])
    return weight


def leg_model(env, feet: SceneEntityCfg) -> dict:
    """Index tables of the static leg model (nominal masses), cached on the env; legs in the
    order of `feet`."""
    if not hasattr(env, "_leg_model"):
        mj, robot, dev = env.sim.mj_model, env.scene["robot"], env.device
        sides = [robot.body_names[i][0] for i in feet.body_ids]  # "r" / "l"
        jid = [[mj.joint(f"robot/{s}_{j}_joint").id for j in LOAD_LEG_JOINTS] for s in sides]
        weight = carried_mass(mj, jid)
        robot_mass = sum(
            float(mj.body_mass[b]) for b in range(mj.nbody) if mj.body(b).name.startswith("robot/")
        )
        an = list(robot.actuator_names)
        env._leg_model = {
            "jid": torch.tensor(jid, device=dev),
            "weight": weight.to(dev),
            "mass": weight.sum(-1).to(dev),  # [leg, joint]
            "foot": torch.tensor(
                [mj.body(f"robot/{s}_ankle_roll_link").id for s in sides], device=dev
            ),
            "act": torch.tensor(
                [[an.index(f"{s}_{j}_joint") for j in LOAD_LEG_JOINTS] for s in sides], device=dev
            ),
            "robot_weight": robot_mass * GRAVITY,
        }
    return env._leg_model


def foot_load(env, feet: SceneEntityCfg, torque_scale: float, torque_noise: float) -> torch.Tensor:
    """[B, 2] static vertical foot force of each leg (order of `feet`), fraction of the robot
    weight, from the motor torques with a reading error: per motor and episode a scale
    1 +- `torque_scale`, per step a noise +- `torque_noise` N m (uniform)."""
    lm = leg_model(env, feet)
    d = env.sim.data
    fresh = env.episode_length_buf == 0
    if not hasattr(env, "_load_scale"):
        env._load_scale = torch.ones(env.num_envs, *lm["jid"].shape, device=env.device)
        fresh = torch.ones_like(fresh)
    if fresh.any():
        env._load_scale[fresh] = (
            1 + (torch.rand_like(env._load_scale[fresh]) * 2 - 1) * torque_scale
        )
    tau = env.scene["robot"].data.actuator_force[:, lm["act"]] * env._load_scale
    tau = tau + (torch.rand_like(tau) * 2 - 1) * torque_noise
    anchor, axis = d.xanchor[:, lm["jid"]], d.xaxis[:, lm["jid"]]  # [B, leg, joint, 3]
    com_sum = torch.einsum("ljb,nbc->nljc", lm["weight"], d.xipos)
    wrench = torch.stack(
        [
            static_foot_force(
                anchor[:, i],
                axis[:, i],
                com_sum[:, i],
                lm["mass"][i],
                d.xpos[:, lm["foot"][i]],
                tau[:, i],
            )
            for i in range(2)
        ],
        dim=1,
    )
    return wrench[..., 2] / lm["robot_weight"]


def foot_speed_rel_base(env, feet: SceneEntityCfg) -> torch.Tensor:
    """[B, 2] speed (m/s) of each foot origin relative to the base (the base velocity and the base
    rotation removed): what the robot computes from its joint velocities (J q_dot). Diagnostic of
    `eval_policy.py --load-probe`."""
    data = env.scene["robot"].data
    pos = data.body_link_pos_w[:, feet.body_ids]
    vel = data.body_link_vel_w[:, feet.body_ids, :3]
    base_w = data.root_link_ang_vel_w.unsqueeze(1).expand_as(vel)
    rel = vel - data.root_link_lin_vel_w.unsqueeze(1)
    rel = rel - torch.cross(base_w, pos - data.root_link_pos_w.unsqueeze(1), dim=-1)
    return rel.norm(dim=-1)


def swing_speed(env, feet: SceneEntityCfg, cap: float) -> torch.Tensor:
    """[B] (m/s)^2 by which the world speed of the higher foot exceeds `cap` (m/s), squared, while
    the on-ball latch has not fired; 0 after it. Use with a negative weight."""
    data = env.scene["robot"].data
    high = sole_clearance(env, feet).argmax(dim=-1)
    vel = data.body_link_vel_w[:, feet.body_ids, :3]
    speed = vel.gather(1, high.view(-1, 1, 1).expand(-1, 1, 3))[:, 0].norm(dim=-1)
    latched = getattr(env, "_on_ball_latch", torch.zeros_like(speed, dtype=torch.bool))
    return torch.clamp(speed - cap, min=0.0).square() * (~latched).float()


def ball_pos_load_latch(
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
    load_min: float,
    load_steps: int,
    torque_scale: float,
    torque_noise: float,
    step_noise: float = 0.0,
) -> torch.Tensor:
    """`ball_pos_camera` with a load-confirmed latch: latched once, for `load_steps` steps in a
    row, the sole gap plus its per-episode error is above `gap` (m), the torso is upright, the
    static foot force of the higher foot (`foot_load`) is above `load_min` of the robot weight."""
    if hasattr(env, "_on_ball_latch") and height_threshold < LATCH_DISABLED:
        fresh = env.episode_length_buf == 0
        robot = env.scene[asset_cfg.name]
        high = sole_clearance(env, kinematic).argmax(dim=-1)
        load = foot_load(env, kinematic, torque_scale, torque_noise)
        load = load.gather(1, high.unsqueeze(1))[:, 0]
        upright = -robot.data.projected_gravity_b[:, 2] > math.cos(max_tilt)
        err = getattr(env, "_gap_error", torch.zeros(env.num_envs, device=env.device))
        ok = (sole_gap(env, kinematic) + err > gap) & upright & (load > load_min) & ~fresh
        run = getattr(env, "_load_run", torch.zeros(env.num_envs, device=env.device))
        env._load_run = torch.where(ok, run + 1, torch.zeros_like(run))
        env._on_ball_latch |= env._load_run >= load_steps
    # The gap alone must not latch: the inner latch gets an infinite gap.
    return ball_pos_camera(
        env,
        asset_cfg,
        ball_cfg,
        height_threshold,
        bias,
        max_tilt,
        kinematic,
        kin_bias,
        math.inf,
        gap_error,
        step_noise=step_noise,
    )


def hcm_falling(env, scale: float = 1.0) -> torch.Tensor:
    """[B] bool: the HCM fall rule fires on roll or pitch at this step. Fused angles from the
    gravity vector in the base frame (roll = asin(-g_y), pitch = asin(g_x)), gyro x and y of the
    base; an axis fires when |gyro| > scale x HCM_GYRO_LIMIT x max(limit - |angle|, 0) / limit
    while it rotates away from upright or is past HCM_ANGLE_LIMIT."""
    data = env.scene["robot"].data
    g = data.projected_gravity_b
    angle = torch.stack([torch.asin((-g[:, 1]).clamp(-1, 1)), torch.asin(g[:, 0].clamp(-1, 1))], 1)
    rate = data.root_link_ang_vel_b[:, :2]
    away = angle * rate > 0
    over = angle.abs() > HCM_ANGLE_LIMIT
    room = torch.clamp((HCM_ANGLE_LIMIT - angle.abs()) / HCM_ANGLE_LIMIT, min=0.0)
    return ((away | over) & (rate.abs() > scale * HCM_GYRO_LIMIT * room)).any(dim=1)


def hcm_fall_termination(env, hold_steps: int) -> torch.Tensor:
    """[B] termination: `hcm_falling` (gyro limit scaled by the curriculum, 1 without it) at
    `hold_steps` control steps in a row."""
    fire = hcm_falling(env, getattr(env, "_hcm_scale", 1.0))
    run = getattr(env, "_hcm_run", torch.zeros(env.num_envs, device=env.device))
    run = torch.where(fire & (env.episode_length_buf > 0), run + 1, torch.zeros_like(run))
    env._hcm_run = run
    return run >= hold_steps


def hcm_scale_curriculum(env, env_ids, start: float, ramp_iters: float) -> dict[str, torch.Tensor]:
    """Gyro limit factor of `hcm_fall`: `start` until the final stage of `stage_curriculum`, then
    linear to 1 over `ramp_iters` iterations. Runs after "stage"."""
    stage_t0 = getattr(env, "_cur_t0", None)
    if getattr(env, "_cur_stage", 0) < FINAL_STAGE or stage_t0 is None:
        scale = start
    else:
        f = min((env.common_step_counter - stage_t0) / STEPS_PER_ITER / ramp_iters, 1.0)
        scale = start + f * (1.0 - start)
    env._hcm_scale = scale
    return {"hcm_scale": torch.tensor(scale)}


def lag_range(env, env_ids, lo: int, hi: int) -> dict[str, torch.Tensor]:
    """Lag range of the actuators: from `lo` to the lag that the stage curriculum set, capped at
    `hi` physics steps. Runs after "stage" (as `lag_cap`)."""
    for act in env.scene["robot"].actuators:
        buf = getattr(act, "_delay_buffer", None)
        if buf is not None:
            top = min(buf.max_lag, hi)
            set_lag(env, lo, top)
            return {"lag_min": torch.tensor(float(lo)), "lag_max": torch.tensor(float(top))}
    return {}


def ball_floor_spec(spec: mujoco.MjSpec) -> None:
    """Scene spec: replace the dynamic ball-floor contact with the explicit pair BALL_FLOOR_PAIR
    (condim 6, direct solref, the values of the simulation). Explicit pairs ignore excludes."""
    floor = spec.body("terrain").geoms[0].name
    ball_body = next(b for b in spec.bodies if any(g.name == "ball/ball_geom" for g in b.geoms))
    spec.add_exclude(bodyname1="terrain", bodyname2=ball_body.name)
    k, b, mu, torsional, rolling = BALL_FLOOR_SIM
    spec.add_pair(
        name=BALL_FLOOR_PAIR,
        geomname1="ball/ball_geom",
        geomname2=floor,
        condim=6,
        friction=[mu, mu, torsional, rolling, rolling],
        solref=[-k, -b],
    )


@requires_model_fields("pair_solref", "pair_friction")
def ball_floor_fields(env, env_ids: torch.Tensor | None) -> None:
    """Startup: no change; it makes the pair fields per env, which `contact_levels` writes."""


def ball_floor_obs(env, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """[B, 3] foot-ball sliding friction, ball-floor damping (the negated direct solref) and
    ball-floor sliding friction of each env (critic only)."""
    ball = env.scene[ball_cfg.name]
    g = ball.indexing.geom_ids[ball.geom_names.index("ball_geom")]
    p = env.sim.mj_model.pair(BALL_FLOOR_PAIR).id
    model = env.sim.model
    n = env.num_envs
    return torch.stack(
        [
            model.geom_friction[:, g, 0].expand(n),
            -model.pair_solref[:, p, 1].expand(n),
            model.pair_friction[:, p, 0].expand(n),
        ],
        dim=-1,
    )


def next_curriculum_level(
    level: int,
    level_iters: float,
    stage_iters: float,
    share: float,
    threshold: float,
    down_factor: float = GATE_DOWN_FACTOR,
    hold_iters: float = GATE_HOLD_ITERS,
) -> int:
    """Gate level of CONTACT_LEVELS after this step: the rules of `next_contact_level`
    (`-CGate`) with the threshold `threshold`; down below `down_factor` of it after
    `hold_iters` at the level."""
    if level < len(CONTACT_LEVELS) - 1 and level_iters >= GATE_MIN_ITERS and share >= threshold:
        return level + 1
    if (
        level > 0
        and level_iters >= hold_iters
        and stage_iters >= MIN_ITERS
        and share < down_factor * threshold
    ):
        return level - 1
    return level


def contact_levels(
    env,
    env_ids: torch.Tensor | None,
    ball_cfg: SceneEntityCfg,
    start_level: int = 0,
    mix: float = LEVEL_MIX,
    advance_share: float = 0.0,
    down_factor: float = GATE_DOWN_FACTOR,
    hold_iters: float = GATE_HOLD_ITERS,
) -> dict[str, torch.Tensor]:
    """Set the contacts of the reset envs. Foot-ball: `contact_gate` at its last level, held,
    damping FOOT_BALL_DAMPING (the `ci3` recipe). On top, CONTACT_LEVELS: a share `mix` of the
    reset envs draws a level below the gate level (uniform), the others take the gate level. The
    gate level goes up when the running stance share of `stage_curriculum` reaches
    `advance_share` (0: the threshold of the stage) and down below `down_factor` of it after
    `hold_iters` iterations at the level. `start_level`: the first gate level, for a resume."""
    contact_gate(
        env,
        env_ids,
        ball_cfg,
        start_level=len(CONTACT_GATE_LEVELS) - 1,
        gate_from_stage=FINAL_STAGE + 1,
        damping_lo=FOOT_BALL_DAMPING,
        damping_hi=FOOT_BALL_DAMPING,
    )
    ball = env.scene[ball_cfg.name]
    g = ball.indexing.geom_ids[ball.geom_names.index("ball_geom")]
    p = env.sim.mj_model.pair(BALL_FLOOR_PAIR).id
    model = env.sim.model
    dev = env.device
    if not hasattr(env, "_ccur_level"):
        env._ccur_level, env._ccur_t0 = start_level, None
        env._ccur_env_level = torch.full((env.num_envs,), start_level, device=dev)
        env._ccur_table = torch.tensor(CONTACT_LEVELS, device=dev)
    now = env.common_step_counter
    if env._ccur_t0 is None and now > 0:
        env._ccur_t0 = now
    t0 = now if env._ccur_t0 is None else env._ccur_t0
    stage_t0 = getattr(env, "_cur_t0", None)
    stage = getattr(env, "_cur_stage", 0)
    level = next_curriculum_level(
        env._ccur_level,
        (now - t0) / STEPS_PER_ITER,
        0.0 if stage_t0 is None else (now - stage_t0) / STEPS_PER_ITER,
        getattr(env, "_cur_share", 0.0),
        advance_share if advance_share > 0 else gate_threshold(stage),
        down_factor,
        hold_iters,
    )
    if level != env._ccur_level:
        env._ccur_level, env._ccur_t0 = level, now
    ids = all_envs(env, env_ids)
    lv = torch.full((len(ids),), level, device=dev)
    if level > 0:
        below = torch.rand(len(ids), device=dev) < mix
        lv[below] = torch.randint(0, level, (int(below.sum()),), device=dev)
    env._ccur_env_level[ids] = lv
    mu_fb, b_bf, mu_bf = env._ccur_table[lv].unbind(-1)
    model.geom_friction[ids, g, 0] = mu_fb
    model.pair_solref[ids, p, 1] = -b_bf
    model.pair_friction[ids, p, 0] = mu_bf
    model.pair_friction[ids, p, 1] = mu_bf
    return {
        "contact_level": torch.tensor(float(level)),
        "contact_level_mean": env._ccur_env_level.float().mean(),
    }


def piplus_mount_env_cfg(
    play: bool = False,
    contact_critic: bool = False,
    actor_history: int = 5,
    contact_curriculum: bool = False,
    imu_accel: bool = False,
    load_latch: bool = False,
    slow_mount: bool = False,
    hcm_fall: bool = False,
    wide_dynamics: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Mount task with everything of `-CGate`; flags in the module docstring."""
    feet = SceneEntityCfg("robot", body_names=_FEET)
    ball = SceneEntityCfg("ball")
    # Base: the MountMin factory with the flags of the staged curriculum.
    cfg = piplus_ball_mountmin_env_cfg(
        play,
        bounded_actions=True,
        blind_on_ball=True,
        latency=True,
        one_foot=True,
        latch_fix=True,
        kin_ball=True,
        free_leg=True,
        straight=False,
        gate=True,
    )
    r = cfg.rewards

    # Staged curriculum (-FullThigh-Ramp-Excess) with -NoTap.
    r["support_foot_heading"] = RewardTermCfg(
        func=support_foot_heading,
        weight=0.0,
        params={"foot_cfg": feet, "ball_cfg": ball, "gated": True},
    )
    cfg.curriculum.pop("latency", None)  # the stage curriculum sets the lag
    r["ankle_roll_excess"] = RewardTermCfg(
        func=ankle_roll_excess,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_ankle_roll_joint",)),
            "limit": ANKLE_ROLL_SOFT,
        },
    )
    r["sole_flat"].params = {**r["sole_flat"].params, "level": False}
    r["posture"].params["release"] = False
    cfg.observations["critic"].terms["curriculum_stage"] = ObservationTermCfg(
        func=curriculum_stage_obs
    )
    r["free_foot_contact"] = RewardTermCfg(
        func=free_foot_contact, weight=0.0, params={"foot_cfg": feet, "ball_cfg": ball}
    )
    r["stance_duration"] = RewardTermCfg(
        func=stance_duration, weight=0.0, params={"cap_s": STANCE_BONUS_CAP_S}
    )
    actor_ball = cfg.observations["actor"].terms["ball_pos"]
    if play:
        st = stage_settings(FINAL_STAGE, 0, EARLY_ACTION_EXCESS, True)
        _apply_rewards(r.__getitem__, list(r), st)
        cfg.events["ball_size"].params["ranges"] = (BIG_BALL_MIN_RADIUS / BALL_SIZES[5][0], 1.0)
        actor_ball.params["height_threshold"] = ON_BALL_BASE_HEIGHT
    else:
        st = stage_settings(0, 0, EARLY_ACTION_EXCESS, True)
        _apply_rewards(r.__getitem__, list(r), st)
        actor_ball.params["height_threshold"] = ON_BALL_BASE_HEIGHT if st["latch"] else NO_LATCH
        cfg.curriculum["stage"] = CurriculumTermCfg(
            func=stage_curriculum,
            params={
                "start_stage": 0,
                "ramp": True,
                "excess0": EARLY_ACTION_EXCESS,
                "late_threshold": THRESHOLD[6],
            },
        )
        cfg.curriculum["notap"] = CurriculumTermCfg(func=notap_curriculum)

    # -LegGap
    r["leg_gap"] = RewardTermCfg(
        func=leg_gap, weight=LEG_GAP_WEIGHT if play else 0.0, params={"margin": LEG_GAP_MARGIN}
    )
    if not play:
        cfg.curriculum["leg_gap"] = CurriculumTermCfg(func=leg_gap_curriculum)

    # -ActFit
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = partial(get_spec_with_leg_dynamics, robot.spec_fn)
    cfg.events["leg_damping"] = startup_dr(dr.joint_damping, LEG_JOINTS, DAMPING_RANGE)
    cfg.events["leg_friction"] = startup_dr(dr.joint_friction, LEG_JOINTS, FRICTION_RANGE)
    cfg.events["hip_armature"] = startup_dr(dr.joint_armature, HIP_JOINTS, ARMATURE_HIP)
    cfg.events["distal_armature"] = startup_dr(dr.joint_armature, DISTAL_JOINTS, ARMATURE_DISTAL)
    cfg.events["pd_gains"].params["kp_range"] = KP_SCALE
    cfg.events["pd_gains"].params["kd_range"] = KD_SCALE
    if play:
        # New articulation object: the base one may be shared with other tasks.
        robot.articulation = replace(
            robot.articulation,
            actuators=tuple(
                replace(a, delay_min_lag=LAG_FIT[0], delay_max_lag=LAG_FIT[1])
                for a in robot.articulation.actuators
            ),
        )
    else:
        cfg.curriculum["lag_cap"] = CurriculumTermCfg(func=lag_cap, params={"hi": LAG_FIT[1]})

    # -ComCenter
    r["com_center"] = RewardTermCfg(
        func=com_center,
        weight=COM_CENTER_WEIGHT if play else 0.0,
        params={"foot_cfg": feet, "ball_cfg": ball, "linear_range": COM_CENTER_RANGE},
    )
    r["com_still"] = RewardTermCfg(
        func=com_still,
        weight=COM_STILL_WEIGHT if play else 0.0,
        params={"foot_cfg": feet, "ball_cfg": ball, "speed_range": COM_SPEED_RANGE},
    )
    r["early_end"] = RewardTermCfg(func=early_end, weight=0.0)
    if play:
        r["single_leg_stance"].params["com_max"] = COM_GATE_LEVELS[-1]
    else:
        cfg.curriculum["com_gate"] = CurriculumTermCfg(
            func=com_gate_curriculum, params={"start_level": 0, "skip_ramp": False}
        )

    # -RobotFit
    robot.spec_fn = partial(robotfit_spec, robot.spec_fn)
    actuators = []
    for act in robot.articulation.actuators:
        if any("hip_pitch" in e for e in act.target_names_expr):
            act = DcMotorActuatorCfg(
                target_names_expr=act.target_names_expr,
                stiffness=LEG_KP,
                damping=LEG_KD,
                effort_limit=LEG_EFFORT_LIMIT,
                saturation_effort=MOTOR_STALL,
                velocity_limit=MOTOR_ZERO_SPEED,
                delay_min_lag=act.delay_min_lag,
                delay_max_lag=act.delay_max_lag,
            )
        actuators.append(act)
    robot.articulation = replace(robot.articulation, actuators=tuple(actuators))
    cfg.events["motor_curve"] = EventTermCfg(
        func=motor_curve, mode="startup", params={"scale_range": MOTOR_CURVE_SCALE}
    )
    r["torque_demand"] = replace(r["torque_demand"], func=torque_demand_motor)

    # -KinLatch
    actor_ball.func = ball_pos_sole_gap_latch
    actor_ball.params = {**actor_ball.params, "gap": SOLE_GAP_LATCH, "gap_error": SOLE_GAP_ERROR}

    # -Contact
    ball_entity = cfg.scene.entities["ball"]
    ball_entity.spec_fn = partial(contact_ball_spec, ball_entity.spec_fn)
    cfg.curriculum["contact"] = CurriculumTermCfg(
        func=contact_ramp,
        params={"ball_cfg": ball, "ramp_iters": 0 if play else CONTACT_RAMP_ITERS},
    )

    # -Camera
    actor_ball.func = ball_pos_camera
    actor_ball.noise = None

    # -CGate
    if not play:
        term = cfg.curriculum["contact"]
        term.func = contact_gate
        term.params = {
            "ball_cfg": term.params["ball_cfg"],
            "start_level": 0,
            "gate_from_stage": 0,
            "damping_lo": CONTACT_DAMPING_RANGE[0],
            "damping_hi": CONTACT_DAMPING_RANGE[1],
            "sliding": 0.0,
        }

    # Flags of the family.
    if contact_critic:
        cfg.observations["critic"].terms["ball_contact"] = ObservationTermCfg(
            func=ball_contact_obs, params={"ball_cfg": ball}
        )
    cfg.observations["actor"].history_length = actor_history
    if contact_curriculum:
        assert cfg.scene.spec_fn is None
        cfg.scene.spec_fn = ball_floor_spec
        if not play:
            cfg.events["ball_floor_fields"] = EventTermCfg(func=ball_floor_fields, mode="startup")
            cfg.curriculum["contact"] = CurriculumTermCfg(
                func=contact_levels,
                params={
                    "ball_cfg": ball,
                    "start_level": 0,
                    "mix": LEVEL_MIX,
                    "advance_share": 0.0,
                    "down_factor": GATE_DOWN_FACTOR,
                    "hold_iters": GATE_HOLD_ITERS,
                },
            )
        cfg.observations["critic"].terms["ball_floor"] = ObservationTermCfg(
            func=ball_floor_obs, params={"ball_cfg": ball}
        )
    if imu_accel:
        gyro = cfg.observations["actor"].terms["base_ang_vel"]
        cfg.observations["actor"].terms["base_lin_acc"] = replace(
            gyro,
            func=base_lin_acc,
            params={},
            noise=replace(gyro.noise, n_min=-ACCEL_NOISE, n_max=ACCEL_NOISE),
        )
    if load_latch:
        actor_ball.func = ball_pos_load_latch
        actor_ball.params = {
            **actor_ball.params,
            "load_min": LOAD_LATCH_MIN,
            "load_steps": LOAD_LATCH_STEPS,
            "torque_scale": LOAD_TORQUE_SCALE,
            "torque_noise": LOAD_TORQUE_NOISE,
        }
    if slow_mount:
        assert load_latch, "slow_mount needs load_latch"
        cfg.rewards["swing_speed"] = RewardTermCfg(
            func=swing_speed,
            weight=SWING_SPEED_WEIGHT,
            params={"feet": SceneEntityCfg("robot", body_names=_FEET), "cap": SWING_SPEED_CAP},
        )
    if hcm_fall:
        cfg.terminations["hcm_fall"] = TerminationTermCfg(
            func=hcm_fall_termination, params={"hold_steps": HCM_HOLD_STEPS}
        )
        if not play:
            cfg.curriculum["hcm_scale"] = CurriculumTermCfg(
                func=hcm_scale_curriculum,
                params={"start": HCM_START_SCALE, "ramp_iters": HCM_RAMP_ITERS},
            )
    if wide_dynamics:
        cfg.events["leg_damping"].params["ranges"] = WIDE_DAMPING_RANGE
        cfg.events["leg_friction"].params["ranges"] = WIDE_FRICTION_RANGE
        robot = cfg.scene.entities["robot"]
        if play:
            robot.articulation = replace(
                robot.articulation,
                actuators=tuple(
                    replace(a, delay_min_lag=0, delay_max_lag=LAG_FIT[1])
                    for a in robot.articulation.actuators
                ),
            )
        else:
            cfg.curriculum.pop("lag_cap")
            cfg.curriculum["lag_range"] = CurriculumTermCfg(
                func=lag_range, params={"lo": 0, "hi": LAG_FIT[1]}
            )
    return cfg


def piplus_mount_ppo_runner_cfg(task_id: str) -> RslRlOnPolicyRunnerCfg:
    """Runner of the `-CGate` task (bounded actions, action noise std capped at MAX_ACTION_STD),
    logging into the log group of `task_id`."""
    cfg = piplus_ball_mount_curriculum_ppo_runner_cfg("", max_std=MAX_ACTION_STD)
    cfg.experiment_name = log_group(task_id)
    return cfg
