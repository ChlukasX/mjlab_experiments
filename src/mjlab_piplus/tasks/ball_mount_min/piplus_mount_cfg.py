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
"""

from dataclasses import replace
from functools import partial

import torch

from mjlab.actuator.dc_actuator import DcMotorActuatorCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg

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
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contactgate_cfg import contact_gate
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_curriculum_cfg import (
    EARLY_ACTION_EXCESS,
    FINAL_STAGE,
    MAX_ACTION_STD,
    NO_LATCH,
    STANCE_BONUS_CAP_S,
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
    SOLE_GAP_ERROR,
    SOLE_GAP_LATCH,
    ball_pos_sole_gap_latch,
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
    support_foot_heading,
)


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


def piplus_mount_env_cfg(
    play: bool = False, contact_critic: bool = False, actor_history: int = 5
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
    return cfg


def piplus_mount_ppo_runner_cfg(task_id: str) -> RslRlOnPolicyRunnerCfg:
    """Runner of the `-CGate` task (bounded actions, action noise std capped at MAX_ACTION_STD),
    logging into the log group of `task_id`."""
    cfg = piplus_ball_mount_curriculum_ppo_runner_cfg("", max_std=MAX_ACTION_STD)
    cfg.experiment_name = log_group(task_id)
    return cfg
