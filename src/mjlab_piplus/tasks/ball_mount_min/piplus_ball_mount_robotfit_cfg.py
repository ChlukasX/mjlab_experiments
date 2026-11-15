"""`-RobotFit` task: the robot model fit to the real Mini Pi+ (docs/mount_robot_fit).

Base: `piplus_ball_mount_comcenter_env_cfg` (the `-ComCenter` task). The observations, the
actions, the rewards and the network are the same, so the `cc2-fall50` actor and critic load.
Two changes of the robot model:

- Leg actuators: explicit PD with the driving-side torque-speed curve of the 2026 rosbag brief
  (full torque to about 3 rad/s, about zero at 8 rad/s, braking not limited), instead of the
  MuJoCo position actuators of the XML, which give the full torque at any speed. `cc2-fall50`
  falls from 82% to 32% survival under this curve (docs/deploy_mount log): its hip pitch
  chatters at about 3 rad/s. The curve scales by MOTOR_CURVE_SCALE per environment (battery
  voltage is not logged).
- Arm geometry of the Bit-Bots stack model (`bitbots_mujoco_sim` `pi_plus.xml`): shoulder roll
  frames not turned (the vendored XML turns them by 0.3 rad), hip roll range of the stack.

`torque_demand` is replaced: the PD torque that the policy asks for beyond what the motor
delivers at the current speed (legs), or beyond the force limit (arms).
"""

from dataclasses import replace
from functools import partial

import mujoco
import torch

from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg, dc_motor_clip
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg

from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_comcenter_cfg import (
    piplus_ball_mount_comcenter_env_cfg,
)

LEG_KP = 50.0  # the leg class of piplus.xml (kp of the position actuators it replaces)
LEG_KD = 1.1  # same, kv
LEG_EFFORT_LIMIT = 20.0  # Nm, the forcerange of the replaced actuators
# Driving-side curve fit to the brief (delivered torque at a PD demand >= 15 Nm): linear from
# MOTOR_STALL at 0 to 0 at MOTOR_ZERO_SPEED, capped at LEG_EFFORT_LIMIT. It gives 15.5 Nm at
# 3 rad/s, 10.1 at 4.75, 7.0 at 5.75, 3.9 at 6.75 and 0.8 at 7.75 (brief: 15-16, 10, 5.5, 2.5, 1).
MOTOR_STALL = 24.8  # Nm
MOTOR_ZERO_SPEED = 8.0  # rad/s
MOTOR_CURVE_SCALE = (0.9, 1.1)  # per environment, on both the stall torque and the zero speed
LEG_LINKS = ("hip_pitch", "hip_roll", "thigh", "calf", "ankle_pitch", "ankle_roll")
STACK_HIP_ROLL_RANGE = {"r": (-3.1, 0.15), "l": (-0.15, 3.1)}  # rad, stack pi_plus.xml


def robotfit_spec(base) -> mujoco.MjSpec:
    """Spec of `base` with the arm geometry of the stack model and without the XML leg
    actuators (the DC-motor actuators of the task replace them)."""
    spec = base()
    for side, joint_range in STACK_HIP_ROLL_RANGE.items():
        body = spec.body(f"{side}_shoulder_roll_link")
        body.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT  # the XML uses euler, which wins
        body.quat = [1.0, 0.0, 0.0, 0.0]
        spec.joint(f"{side}_hip_roll_joint").range = list(joint_range)
    for act in list(spec.actuators):
        if any(f"_{link}" in act.name for link in LEG_LINKS):
            spec.delete(act)
    return spec


def _leg_motors(env) -> list[DcMotorActuator]:
    """The DC-motor actuators of the robot."""
    return [a for a in env.scene["robot"].actuators if isinstance(a, DcMotorActuator)]


def motor_curve(env, env_ids: torch.Tensor | None, scale_range: tuple[float, float]) -> None:
    """Startup: scale the stall torque and the zero-torque speed of the leg motors per
    environment by one draw from `scale_range` (in place: the control law reads the tensors)."""
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    lo, hi = scale_range
    s = lo + torch.rand(len(ids), 1, device=env.device) * (hi - lo)
    for act in _leg_motors(env):
        act.saturation_effort[ids] = MOTOR_STALL * s
        act.velocity_limit_motor[ids] = MOTOR_ZERO_SPEED * s


def torque_demand_motor(env) -> torch.Tensor:
    """[B] sum over the joints of the PD torque the policy asks for beyond what the actuator
    delivers, in units of its force limit. Legs: beyond the torque-speed curve at the current
    joint speed (driving side). Arms (XML position actuators): beyond the force limit, as in
    `torque_demand`. Uses each env's own (randomized) gains and curve."""
    robot = env.scene["robot"]
    target = env.action_manager.get_term("joint_pos")._processed_actions
    names = env.action_manager.get_term("joint_pos").target_names
    if not hasattr(env, "_demand_motor_idx"):
        mj = env.sim.mj_model
        legs, arms = [], []
        motor_joints = {n for a in _leg_motors(env) for n in a.target_names}
        for i, n in enumerate(names):
            j = robot.joint_names.index(n)
            if n in motor_joints:
                legs.append((i, j))
            else:
                jid = int(robot.indexing.joint_ids[j])
                aid = next(k for k in range(mj.nu) if int(mj.actuator_trnid[k, 0]) == jid)
                arms.append((i, j, aid, float(mj.actuator_forcerange[aid, 1])))
        env._demand_motor_idx = (legs, arms)
    legs, arms = env._demand_motor_idx
    q, dq = robot.data.joint_pos, robot.data.joint_vel
    total = torch.zeros(env.num_envs, device=env.device)
    for act in _leg_motors(env):
        cols = [names.index(n) for n in act.target_names]
        joints = [robot.joint_names.index(n) for n in act.target_names]
        tau = act.stiffness * (target[:, cols] - q[:, joints]) - act.damping * dq[:, joints]
        delivered = dc_motor_clip(
            tau, act.saturation_effort, act.velocity_limit_motor, act.force_limit, dq[:, joints]
        )
        total += ((tau - delivered).abs() / LEG_EFFORT_LIMIT).sum(dim=-1)
    if arms:
        i, j, aid, fmax = (torch.tensor(x, device=env.device) for x in zip(*arms))
        kp = env.sim.model.actuator_gainprm[:, aid, 0]
        kv = -env.sim.model.actuator_biasprm[:, aid, 2]
        tau = kp * (target[:, i] - q[:, j]) - kv * dq[:, j]
        total += (tau.abs() / fmax - 1.0).clamp(min=0.0).sum(dim=-1)
    return total


def piplus_ball_mount_robotfit_env_cfg(play: bool = False, **kwargs) -> ManagerBasedRlEnvCfg:
    """`-ComCenter` task with DC-motor leg actuators, the arm geometry of the stack model, the
    startup event `motor_curve` and `torque_demand_motor` in place of `torque_demand`. `kwargs`
    go to `piplus_ball_mount_comcenter_env_cfg`."""
    cfg = piplus_ball_mount_comcenter_env_cfg(play=play, **kwargs)
    robot = cfg.scene.entities["robot"]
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
    # New articulation object: the base one may be shared with other tasks.
    robot.articulation = replace(robot.articulation, actuators=tuple(actuators))
    cfg.events["motor_curve"] = EventTermCfg(
        func=motor_curve, mode="startup", params={"scale_range": MOTOR_CURVE_SCALE}
    )
    cfg.rewards["torque_demand"] = replace(cfg.rewards["torque_demand"], func=torque_demand_motor)
    return cfg
