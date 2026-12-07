"""Evaluate a Mjlab-Piplus-Ball-MountBalance checkpoint by ball size and spawn mode.

Runs one 20 s episode per env (pushes on, observation noise off). An env counts
as a success if it never terminated early and had single-leg stance (sole flat
on the ball, the other sole's lowest corner `--free-foot-clearance` off the floor,
centre of mass over the ball) for at least `--hold-frac` of the last 3 s. Strict
success also requires that the free foot does not touch the ball; level success also that
the support sole is near horizontal (foot near the ball top, not on its flank).
Envs are binned by their own randomized ball radius and by spawn mode.

    uv run python scripts/eval_policy.py \
        --checkpoint logs/rsl_rl/piplus_ball_mountbalance/<run>/model_N.pt

`--probe` (posture, saturation), `--audit` (action size against the clip and the joint limits)
and `--gait` (free-foot placement, floor taps, stance length, foot heading) add diagnostics.
"""

import argparse
import copy
import math
from dataclasses import asdict

import mujoco
import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply

import mjlab_piplus  # noqa: F401  (registers tasks)
from mjlab_piplus.common.ball_stance import (
    COM_OVER_BALL,
    FOOT_BALL_SENSORS,
    FREE_FOOT_LIFT,
    STAND_FOOT_Z,
    ball_contact,
    ball_contact_sensors,
    ball_radii,
    com_to_ball,
    sole_clearance,
    support_foot,
)
from mjlab_piplus.common.rewards.stance import free_foot_contact, single_leg_stance_lifted

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="Mjlab-Piplus-Ball-MountBalance")
parser.add_argument("--num-envs", type=int, default=1024)
parser.add_argument(
    "--seed",
    type=int,
    default=0,
    help="env seed (same DR draws across runs; the default was random)",
)
parser.add_argument("--hold-frac", type=float, default=0.9)
parser.add_argument(
    "--free-foot-clearance",
    type=float,
    default=FREE_FOOT_LIFT,
    help="m the free foot must clear the floor in the success test",
)
parser.add_argument(
    "--probe",
    action="store_true",
    help="also print the posture and actuator saturation over the last 3 s",
)
parser.add_argument(
    "--audit",
    action="store_true",
    help="also print the action audit: raw output size against the runner's clip, targets outside "
    "the joint limits, action change per step (limits: mean |a| 1.0, outside 2%%, change 0.30)",
)
parser.add_argument(
    "--gait",
    action="store_true",
    help="also print how the stance holds on the ball (after 3 s): free foot relative to the support "
    "foot and CoM relative to the ball in the torso heading frame, free-sole floor taps, stance "
    "segment lengths, support foot heading against the torso",
)
parser.add_argument(
    "--torsional",
    type=float,
    default=None,
    help="feet get condim 6 with this torsional friction coefficient (m), a check of the spin",
)
parser.add_argument(
    "--cone", choices=["pyramidal", "elliptic"], default=None, help="override the friction cone"
)
parser.add_argument(
    "--ball-obs-freeze",
    type=float,
    default=None,
    help="from this time (s) on, the actor's ball position stops updating (held at its last value; "
    "a camera that loses the ball under the foot)",
)
parser.add_argument(
    "--ball-obs-zero", action="store_true", help="with --ball-obs-freeze: zeros instead of holding"
)
parser.add_argument(
    "--ball-obs-bias",
    type=float,
    nargs=3,
    default=None,
    help="BlindOnBall tasks: per-episode ball-position error, uniform +- per axis (m)",
)
# Robustness sweep (deployment gaps); see docs/deploy_mount/deploy_mount.md.
parser.add_argument(
    "--obs-noise",
    action="store_true",
    help="keep the training observation noise (play turns it off)",
)
parser.add_argument(
    "--ball-noise-clean-zeros",
    action="store_true",
    help="with --obs-noise: the ball input's per-step noise only before the on-ball latch "
    "(the robot sends exact zeros after it; the term's noise config also hits the zeros)",
)
parser.add_argument(
    "--noise-terms",
    nargs="*",
    default=None,
    help="with --obs-noise: only these actor terms keep their noise",
)
parser.add_argument(
    "--obs-delay",
    type=int,
    default=0,
    help="actor observations this many control steps old (20 ms each)",
)
parser.add_argument(
    "--obs-delay-terms", nargs="+", default=None, help="with --obs-delay: only these actor terms"
)
parser.add_argument(
    "--act-lag",
    type=int,
    nargs=2,
    default=None,
    help="actuator lag range in physics steps (5 ms; trained 0 3)",
)
parser.add_argument(
    "--encoder-bias",
    type=float,
    default=None,
    help="per-joint encoder bias +- this (rad), and the actor reads the biased angles as on the robot",
)
parser.add_argument(
    "--latch-height-bias",
    type=float,
    default=0.0,
    help="BlindOnBall: base-height estimate reads this much too high (m; > 0 latches early, < 0 late)",
)
parser.add_argument(
    "--kp-range", type=float, nargs=2, default=None, help="kp and kd scale range (trained 0.8 1.2)"
)
parser.add_argument(
    "--ball-radius",
    type=float,
    default=None,
    help="fixed ball radius (m) instead of the size 1-5 range",
)
parser.add_argument("--ball-mass", type=float, default=None, help="fixed ball mass (kg), no jitter")
parser.add_argument(
    "--ball-solid",
    action="store_true",
    help="solid-sphere ball inertia (0.4 m r^2) instead of a shell",
)
parser.add_argument(
    "--floor-history",
    action="store_true",
    help="floor-contact termination checks all physics steps of a control step, not only the last",
)
parser.add_argument(
    "--latch-kinematic",
    action="store_true",
    help="BlindOnBall: the on-ball latch reads the base height above the lowest sole corner (what "
    "the robot gets from the IMU and leg kinematics), not above the floor; prints when it fired",
)
parser.add_argument(
    "--mount-fraction",
    type=float,
    default=None,
    help="share of mount spawns (the rest drop onto the ball); 0 = drops only",
)
parser.add_argument(
    "--no-foot-floor",
    action="store_true",
    help="the feet (ankle pitch and roll links) pass through the floor: a probe of the stance "
    "without floor taps; use with --mount-fraction 0 (a mount needs the floor)",
)
parser.add_argument(
    "--ball-foot",
    type=float,
    nargs=4,
    default=None,
    metavar=("K", "B", "TORSIONAL", "ROLLING"),
    help="Contact tasks: the same ball contact in every env (stiffness, damping of the direct "
    "solref, torsional and rolling friction in m); the simulation is 5000 20 0.01 0.01",
)
parser.add_argument(
    "--ball-foot-mu",
    type=float,
    default=None,
    help="sliding friction of the ball geom in every env (event ball_friction)",
)
parser.add_argument(
    "--ball-floor",
    type=float,
    nargs=5,
    default=None,
    metavar=("K", "B", "MU", "TORSIONAL", "ROLLING"),
    help="separate ball-floor contact (condim 6, direct solref): the dynamic ball-floor contact is "
    "excluded and an explicit contact pair replaces it; the ball geom values then act only on "
    "the robot",
)
parser.add_argument(
    "--slip-probe",
    action="store_true",
    help="per step with a foot flat on the ball: foot-ball tangential speed at the contact point, "
    "dips of the foot-ball force within the control step, ball skid speed at the floor, ball "
    "off the floor; printed for all, successful and failed envs",
)
parser.add_argument(
    "--load-probe",
    action="store_true",
    help="per step: share of the knee torque on the higher foot (|tau_knee_high| / sum of both "
    "knees; also knee + hip pitch) against the true foot-ball force of that foot, by phase; the "
    "static foot-force estimate of the high leg (J^T F = g(q) - tau, first 4 s); and sweeps of "
    "load-confirmed latches (sole gap and upright and signal > t for 3 steps)",
)
parser.add_argument(
    "--leg-dynamics",
    type=float,
    nargs=3,
    default=None,
    metavar=("DAMPING", "FRICTIONLOSS", "ARMATURE"),
    help="tasks with the startup events leg_damping, leg_friction, hip_armature, distal_armature "
    "(-ActFit and later): the same leg joint damping (N m s/rad), frictionloss (N m) and armature "
    "(kg m^2) in every env, e.g. the Bit-Bots simulation: 0.8 0 0.01316",
)
parser.add_argument(
    "--physics",
    nargs=4,
    default=None,
    metavar=("TIMESTEP", "ITERATIONS", "LS_ITERATIONS", "INTEGRATOR"),
    help="simulation step (s; the decimation keeps the control step), solver iterations, line "
    "search iterations, integrator (euler, implicitfast, ...), e.g. the Bit-Bots simulation: "
    "0.002 3 5 euler",
)
parser.add_argument(
    "--flat-motor",
    action="store_true",
    help="DC-motor leg actuators (-RobotFit and later) without the torque-speed curve: the effort "
    "limit at every joint speed, like a MuJoCo position actuator with a force range",
)
parser.add_argument(
    "--latency-steps",
    type=int,
    nargs=2,
    default=None,
    metavar=("MIN", "MAX"),
    help="loop latency of all actuators in physics steps (training: 2 5 = 10-25 ms at 0.005 s); "
    "0 0: no latency",
)
parser.add_argument(
    "--load-torque-error",
    type=float,
    nargs=2,
    default=(0.0, 0.0),
    metavar=("SCALE", "NOISE"),
    help="--load-probe: torque error of the static estimate, as a motor torque reading has it: "
    "per motor and episode a scale 1 +- SCALE (uniform), per step a noise +- NOISE Nm (uniform)",
)
parser.add_argument(
    "--contact-level",
    type=int,
    default=None,
    metavar="LEVEL",
    help="-ContactCurr and later: the contacts of the training curriculum `contact_levels`, held at "
    "LEVEL in every env (0: foot-ball friction 1.0, ball-floor damping 141 and friction 1.0), "
    "instead of the simulation contact of the play config; the rest stays the play config",
)
args = parser.parse_args()

dev = "cuda:0"
cfg = load_env_cfg(args.task, play=True)
if args.contact_level is not None:
    train_cfg = load_env_cfg(args.task, play=False)
    assert "ball_floor_fields" in train_cfg.events, "--contact-level needs a -ContactCurr task"
    cfg.curriculum["contact"] = train_cfg.curriculum["contact"]
    cfg.curriculum["contact"].params.update(
        start_level=args.contact_level, mix=0.0, advance_share=1.1, down_factor=0.0
    )  # held: the running stance share never reaches 1.1
    cfg.events["ball_floor_fields"] = train_cfg.events["ball_floor_fields"]
cfg.scene.num_envs = args.num_envs
cfg.seed = args.seed
cfg.episode_length_s = 20.0  # one finite episode per env
if args.physics is not None:
    control_dt = cfg.sim.mujoco.timestep * cfg.decimation
    cfg.sim.mujoco.timestep = float(args.physics[0])
    cfg.decimation = round(control_dt / cfg.sim.mujoco.timestep)
    assert abs(cfg.decimation * cfg.sim.mujoco.timestep - control_dt) < 1e-9, "control step changes"
    cfg.sim.mujoco.iterations = int(args.physics[1])
    cfg.sim.mujoco.ls_iterations = int(args.physics[2])
    cfg.sim.mujoco.integrator = args.physics[3]
    for sensor in cfg.scene.sensors:  # contact histories cover the whole control step again
        if getattr(sensor, "history_length", 0) == round(control_dt / 0.005):
            sensor.history_length = cfg.decimation
if args.flat_motor or args.latency_steps is not None:
    from dataclasses import replace as _replace

    from mjlab.actuator.dc_actuator import DcMotorActuatorCfg

    art = cfg.scene.entities["robot"].articulation
    acts = []
    for a in art.actuators:
        if args.flat_motor and isinstance(a, DcMotorActuatorCfg):
            a = _replace(a, velocity_limit=1e6)
        if args.latency_steps is not None:
            a = _replace(
                a, delay_min_lag=args.latency_steps[0], delay_max_lag=args.latency_steps[1]
            )
        acts.append(a)
    assert not args.flat_motor or any(isinstance(a, DcMotorActuatorCfg) for a in acts)
    cfg.scene.entities["robot"].articulation = _replace(art, actuators=tuple(acts))
if args.leg_dynamics is not None:
    for name, v in zip(
        ("leg_damping", "leg_friction", "hip_armature", "distal_armature"),
        (args.leg_dynamics[0], args.leg_dynamics[1], args.leg_dynamics[2], args.leg_dynamics[2]),
        strict=True,
    ):
        assert name in cfg.events, f"--leg-dynamics needs the startup event {name}"
        cfg.events[name].params["ranges"] = (v, v)
if args.ball_obs_freeze is not None:
    term = cfg.observations["actor"].terms["ball_pos"]
    live = term.func

    def frozen_ball_pos(env, **kw):
        val = live(env, **kw)
        t = env.episode_length_buf * env.step_dt
        if not hasattr(env, "_held_ball"):
            env._held_ball = val.clone()
        keep = t < args.ball_obs_freeze
        env._held_ball[keep] = val[keep]
        return (
            torch.zeros_like(val)
            if args.ball_obs_zero and not keep.all()
            else env._held_ball.clone()
        )

    term.func = frozen_ball_pos
if args.ball_foot is not None:
    from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import contact_ramp

    def fixed_ball_contact(env, env_ids, ball_cfg, ramp_iters):
        contact_ramp(env, env_ids, ball_cfg, 0)  # first call creates the per-env draw
        env._contact_target[:] = torch.tensor(args.ball_foot, device=env.device)
        return contact_ramp(env, env_ids, ball_cfg, 0)

    cfg.curriculum["contact"].func = fixed_ball_contact
if args.ball_foot_mu is not None:
    cfg.events["ball_friction"].params["ranges"] = (args.ball_foot_mu, args.ball_foot_mu)
if args.ball_obs_bias is not None:
    cfg.observations["actor"].terms["ball_pos"].params["bias"] = tuple(args.ball_obs_bias)
if args.cone:
    cfg.sim.mujoco.cone = args.cone
if args.torsional is not None:
    from dataclasses import replace

    foot = r".*_ankle_roll_link_collision[0-9]$"
    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.collisions = tuple(
        replace(
            c,
            condim={foot: 6, ".*": c.condim},
            friction={foot: (0.6, args.torsional, 0.0001), ".*": c.friction or (0.6,)},
        )
        for c in robot_cfg.collisions
    )
actor = cfg.observations["actor"]
actor.enable_corruption = args.obs_noise
if args.obs_noise and args.ball_noise_clean_zeros:
    term = actor.terms["ball_pos"]
    term.params["step_noise"], term.noise = term.noise.n_max, None
if args.noise_terms is not None:
    for name, t in actor.terms.items():
        if name not in args.noise_terms:
            t.noise = None
for name, t in actor.terms.items():
    if name != "actions" and (
        args.obs_delay_terms is None or name in args.obs_delay_terms
    ):  # the node knows its own previous action without delay
        t.delay_min_lag = t.delay_max_lag = args.obs_delay
if args.act_lag is not None:
    from dataclasses import replace

    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.articulation = replace(
        robot_cfg.articulation,
        actuators=tuple(
            replace(a, delay_min_lag=args.act_lag[0], delay_max_lag=args.act_lag[1])
            for a in robot_cfg.articulation.actuators
        ),
    )
if args.encoder_bias is not None:
    cfg.events["encoder_bias"].params["bias_range"] = (-args.encoder_bias, args.encoder_bias)
    actor.terms["joint_pos"].params["biased"] = True
if args.latch_height_bias:
    actor.terms["ball_pos"].params["height_threshold"] -= args.latch_height_bias
if args.latch_kinematic:
    # The robot has no floor reference: base height = height above the lowest sole corner, which
    # is the floor while a foot stands on it and the free foot once both feet are off the floor.
    # The latch is sticky, so it must fire while the true and the kinematic height still agree.
    term = actor.terms["ball_pos"]
    live, params = term.func, term.params
    threshold, max_tilt = params["height_threshold"], params.get("max_tilt", 0.35)
    params["height_threshold"] = 1e9  # the term itself never latches; the wrapper does

    def kinematic_latch_ball_pos(env, **kw):
        if hasattr(env, "_on_ball_latch"):
            if not hasattr(env, "_kin_feet"):
                env._kin_feet = SceneEntityCfg(
                    "robot", body_names=("r_ankle_roll_link", "l_ankle_roll_link")
                )
                env._kin_feet.resolve(env.scene)
                env._kin_latch_step = torch.full((env.num_envs,), -1, device=env.device)
            rb = env.scene["robot"].data
            lowest = sole_clearance(env, env._kin_feet).min(dim=-1).values
            height = rb.root_link_pos_w[:, 2] - lowest
            upright = -rb.projected_gravity_b[:, 2] > math.cos(max_tilt)
            fire = (height > threshold) & upright & (env.episode_length_buf > 0)
            first = fire & ~env._on_ball_latch & (env._kin_latch_step < 0)
            env._kin_latch_step[first] = env.episode_length_buf[first]
            env._on_ball_latch |= fire
        return live(env, **kw)

    term.func = kinematic_latch_ball_pos
if args.kp_range is not None:
    cfg.events["pd_gains"].params["kp_range"] = cfg.events["pd_gains"].params["kd_range"] = tuple(
        args.kp_range
    )
if args.ball_radius is not None:
    from mjlab_piplus.tasks.ball_mount.piplus_ball_mountbalance_env_cfg import RADIUS_RANGE

    cfg.events["ball_size"].params["ranges"] = (args.ball_radius / RADIUS_RANGE[1],) * 2
if args.ball_mass is not None:
    cfg.events["ball_mass_from_size"].params.update(
        mass_range=(args.ball_mass,) * 2, jitter=(1.0, 1.0)
    )
if args.ball_solid:
    cfg.events["ball_mass_from_size"].params["inertia_factor"] = 0.4
if args.floor_history:
    from dataclasses import replace

    cfg.scene.sensors = tuple(
        replace(s, fields=("found", "force"), history_length=cfg.decimation)
        if s.name == "body_floor_contact"
        else s
        for s in cfg.scene.sensors
    )
if args.mount_fraction is not None:
    cfg.events["spawn_mode"].params["mount_fraction"] = args.mount_fraction
if args.no_foot_floor:
    # Compile-time exclude: mujoco_warp filters the collision pairs once, at model creation.
    assert cfg.scene.spec_fn is None

    def no_foot_floor(spec):
        for side in ("r", "l"):
            for link in ("ankle_pitch_link", "ankle_roll_link"):
                spec.add_exclude(bodyname1="terrain", bodyname2=f"robot/{side}_{link}")

    cfg.scene.spec_fn = no_foot_floor
if args.ball_floor is not None:
    # Explicit pairs ignore excludes, so the pair replaces the excluded dynamic contact.
    k_bf, b_bf, mu_bf, tor_bf, rol_bf = args.ball_floor
    prev_spec_fn = cfg.scene.spec_fn

    def split_ball_floor(spec):
        if prev_spec_fn is not None:
            prev_spec_fn(spec)
        floor = spec.body("terrain").geoms[0].name
        ball_body = next(b for b in spec.bodies if any(g.name == "ball/ball_geom" for g in b.geoms))
        spec.add_exclude(bodyname1="terrain", bodyname2=ball_body.name)
        spec.add_pair(
            geomname1="ball/ball_geom",
            geomname2=floor,
            condim=6,
            friction=[mu_bf, mu_bf, tor_bf, rol_bf, rol_bf],
            solref=[-k_bf, -b_bf],
        )

    cfg.scene.spec_fn = split_ball_floor
# Strict test: the free foot must also not touch the ball in any physics step. The stance
# reward without free_off_ball calls a foot free when it is not flat on the ball, which a foot
# resting tilted on the ball passes (two-foot stance; see docs/mount_latency/mount_latency_log.md).
if not any(s.name in FOOT_BALL_SENSORS for s in cfg.scene.sensors):
    cfg.scene.sensors += ball_contact_sensors(cfg.decimation)
clip = load_rl_cfg(args.task).clip_actions
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=dev), clip_actions=clip)
u = env.unwrapped
runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
runner = runner_cls(env, asdict(load_rl_cfg(args.task)), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)

foot_cfg = SceneEntityCfg("robot", body_names=("r_ankle_roll_link", "l_ankle_roll_link"))
foot_cfg.resolve(u.scene)
ball_cfg = SceneEntityCfg("ball")

obs = env.get_observations()
# Spawn mode of each env's first episode (the plain Ball-Mount tasks only have mounts).
mount = getattr(u, "spawn_is_mount", torch.ones(u.num_envs, dtype=torch.bool, device=dev)).clone()
radius = ball_radii(u, ball_cfg, None).clone()
n_steps = int(20.0 / (u.step_dt)) - 1  # stop before the time-out reset
last = int(3.0 / u.step_dt)
failed = torch.zeros(u.num_envs, dtype=torch.bool, device=dev)
hold = torch.zeros(u.num_envs, device=dev)
hold_strict = torch.zeros(u.num_envs, device=dev)
hold_level = torch.zeros(u.num_envs, device=dev)
roll_ids = [j for j, n in enumerate(u.scene["robot"].joint_names) if n.endswith("ankle_roll_joint")]
roll_max = []  # largest |ankle roll| per stance step, rad
first_stance = torch.full((u.num_envs,), float("nan"), device=dev)

# Probe: sums over the last 3 s. Free foot = the one not on the ball (the lower one).
robot = u.scene["robot"]
mj = u.sim.mj_model
force_max = torch.tensor(
    [mj.actuator(f"robot/{n}").forcerange[1] for n in robot.actuator_names], device=dev
)
probe = {
    k: torch.zeros(u.num_envs, device=dev)
    for k in ("com", "base", "free_z", "sole", "on_floor", "on_ball", "yaw", "ball_yaw", "tilt")
}
saturated = torch.zeros(u.num_envs, len(robot.actuator_names), device=dev)

# Audit: raw policy output (before the runner's clip) and the joint targets it asks for.
aterm = u.action_manager.get_term("joint_pos")
a_names = list(aterm.target_names)
a_jids = [int(robot.indexing.joint_ids[robot.joint_names.index(n)]) for n in a_names]
j_lo = torch.tensor([mj.jnt_range[j, 0] for j in a_jids], device=dev)
j_hi = torch.tensor([mj.jnt_range[j, 1] for j in a_jids], device=dev)
audit = {"abs": [], "outside": 0.0, "change": 0.0, "n": 0}
prev_action = None

# Gait: heading frame of the torso (x forward, y left).
torso_id = robot.body_names.index("torso_link")
ar = torch.arange(u.num_envs, device=dev)
gait = {"off": [], "com": [], "yaw": [], "seg": [], "taps": 0.0, "steps": 0.0}
seg_len = torch.zeros(u.num_envs, device=dev)
free_down_prev = torch.zeros(u.num_envs, dtype=torch.bool, device=dev)
# Free-foot state (--gait): steps by support state, free-foot ball and floor events, the training term.
fs = dict.fromkeys(
    ("n", "both", "none", "ball", "floor", "air", "ball_ev", "floor_ev", "term", "any_floor"), 0.0
)
fs_ball_prev = torch.zeros(u.num_envs, dtype=torch.bool, device=dev)
fs_floor_prev = fs_ball_prev.clone()
# Slip probe (--slip-probe): per-env sums over the steps with a foot flat on the ball.
sw = {
    key: torch.zeros(u.num_envs, device=dev)
    for key in ("n", "slip", "slipfrac", "fdip", "dipfrac", "skid", "air")
}
z_hat = torch.tensor([0.0, 0.0, 1.0], device=dev)
# Load probe (--load-probe): per-step samples by phase, latch sweep counters.
LOAD_T = (0.4, 0.5, 0.6, 0.7, 0.8)
LOAD_RUN = 3  # steps the share must stay above t
if args.load_probe:
    an = list(robot.actuator_names)
    knee = torch.tensor([an.index("r_calf_joint"), an.index("l_calf_joint")], device=dev)
    hip = torch.tensor([an.index("r_hip_pitch_joint"), an.index("l_hip_pitch_joint")], device=dev)
    LEG_J = ("hip_pitch", "hip_roll", "thigh", "calf", "ankle_pitch", "ankle_roll")
    legs = torch.tensor(
        [[an.index(f"{side}_{j}_joint") for j in LEG_J] for side in ("r", "l")], device=dev
    )  # [foot, joint]
    weight = 9.81 * sum(
        float(mj.body_mass[i]) for i in range(mj.nbody) if mj.body(i).name.startswith("robot/")
    )
    gap_cfg = cfg.observations["actor"].terms["ball_pos"].params
    gap_t, tilt_t = gap_cfg.get("gap", 0.12), gap_cfg.get("max_tilt", 0.79)
    lp = {
        k: []
        for k in (
            "phase",
            "knee",
            "kneehip",
            "force",
            "tau_hi",
            "tau_lo",
            "vfoot",
            "vz",
            "lsum",
            "vrel",
            "low_clear",
        )
    }
    # Both feet off the floor before the latch: the run of steps with the lower sole > 1 cm up.
    air_run = torch.zeros(u.num_envs, device=dev)
    air_max = torch.zeros(u.num_envs, device=dev)
    # Peaks for a fall detector like the HCM of the robot: base roll/pitch rate (gyro x, y) and tilt,
    # over the mount (from the start to 0.5 s after the task latch) and over the whole episode.
    gyro_mount = torch.zeros(u.num_envs, device=dev)
    tilt_mount = torch.zeros(u.num_envs, device=dev)
    gyro_all = torch.zeros(u.num_envs, device=dev)
    tilt_all = torch.zeros(u.num_envs, device=dev)
    from mjlab_piplus.tasks.ball_mount_min.piplus_mount_cfg import foot_load, foot_speed_rel_base

    fire_v = torch.full(
        (u.num_envs,), float("nan"), device=dev
    )  # high foot speed at the task latch
    # Latch rule sweep on the static load of the higher foot (torque error of the task): a run of N
    # steps above t, or the mean of the last N steps above t; both with sole gap and upright.
    RULES = [
        ("run", 3, 0.6),
        ("run", 5, 0.6),
        ("mean", 3, 0.6),
        ("mean", 5, 0.6),
        ("mean", 5, 0.5),
        ("mean", 8, 0.5),
    ]
    load_hist = torch.zeros(u.num_envs, 8, device=dev)
    rule_run = [torch.zeros(u.num_envs, device=dev) for _ in RULES]
    rule_fire = [torch.full((u.num_envs,), -1, device=dev) for _ in RULES]
    rule_force = [torch.full((u.num_envs,), float("nan"), device=dev) for _ in RULES]
    # Static estimate: CPU model without contacts; robot joint angles, zero velocity.
    m_st = copy.deepcopy(mj)
    m_st.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    d_st = mujoco.MjData(m_st)
    leg_dof = [
        [int(m_st.jnt_dofadr[m_st.joint(f"robot/{side}_{j}_joint").id]) for j in LEG_J]
        for side in ("r", "l")
    ]
    ankle_bid = [m_st.body(f"robot/{side}_ankle_roll_link").id for side in ("r", "l")]
    jacp, jacr = np.zeros((3, m_st.nv)), np.zeros((3, m_st.nv))
    tq_err, tq_noise = args.load_torque_error
    tq_scale = torch.ones(u.num_envs, 2, len(LEG_J), device=dev)
    EST_S = 4.0  # s of each episode with the static estimate (the mount)
    est_samples = {"phase": [], "est": [], "force": []}
    EST_T = (0.2, 0.3, 0.4, 0.5, 0.6)
    est_run = {t: torch.zeros(u.num_envs, device=dev) for t in EST_T}
    est_fire = {t: torch.full((u.num_envs,), -1, device=dev) for t in EST_T}
    est_force = {t: torch.full((u.num_envs,), float("nan"), device=dev) for t in EST_T}
    run = {t: torch.zeros(u.num_envs, device=dev) for t in LOAD_T}
    fire_step = {t: torch.full((u.num_envs,), -1, device=dev) for t in LOAD_T}
    fire_force = {t: torch.full((u.num_envs,), float("nan"), device=dev) for t in LOAD_T}
    base_fire = torch.full((u.num_envs,), -1, device=dev)
    base_force = torch.full((u.num_envs,), float("nan"), device=dev)
    load_on = torch.full(
        (u.num_envs,), -1, device=dev
    )  # first step with >= 50% weight on the high foot


def heading(q):
    x = quat_apply(q, torch.tensor([1.0, 0.0, 0.0], device=q.device).expand(q.shape[:-1] + (3,)))
    return torch.atan2(x[..., 1], x[..., 0])


def to_heading(v, h):  # world xy -> torso heading frame
    c, s_ = torch.cos(h), torch.sin(h)
    return torch.stack([c * v[:, 0] + s_ * v[:, 1], -s_ * v[:, 0] + c * v[:, 1]], dim=-1)


for step in range(n_steps):
    with torch.no_grad():
        action = policy(obs)
    obs, _, dones, _ = env.step(action)
    failed |= dones.bool()
    if args.audit and step >= n_steps - last:
        a = action[~failed]
        target = (
            a * aterm._scale + aterm._offset[~failed]
            if torch.is_tensor(aterm._offset)
            else a * aterm._scale + aterm._offset
        )
        audit["abs"].append(a.abs().flatten())
        audit["outside"] += ((target < j_lo) | (target > j_hi)).float().mean().item()
        if prev_action is not None:
            audit["change"] += (action - prev_action)[~failed].abs().mean().item()
        audit["n"] += 1
    prev_action = action.clone()
    stance = (
        single_leg_stance_lifted(
            u, foot_cfg, ball_cfg, None, True, STAND_FOOT_Z, COM_OVER_BALL, args.free_foot_clearance
        )
        > 0
    )
    new = stance & first_stance.isnan() & ~failed
    first_stance[new] = step * u.step_dt
    if step >= n_steps - last:
        hold += stance.float()
        free = ~support_foot(u, foot_cfg, ball_cfg, None, True)  # [B, 2]; with stance, exactly one
        free_clear = ~(free & ball_contact(u)).any(
            dim=-1
        )  # contact only: a foot may hover beside the ball
        hold_strict += (stance & free_clear).float()
        level = (
            single_leg_stance_lifted(
                u,
                foot_cfg,
                ball_cfg,
                None,
                "level",
                STAND_FOOT_Z,
                COM_OVER_BALL,
                args.free_foot_clearance,
            )
            > 0
        )
        hold_level += (level & free_clear).float()
        roll_max.append(
            u.scene["robot"].data.joint_pos[:, roll_ids].abs().amax(dim=-1)[stance & ~failed]
        )
        free_z = robot.data.body_link_pose_w[:, foot_cfg.body_ids, 2].min(dim=-1).values
        top_z = u.scene["ball"].data.root_link_pos_w[:, 2] + radius
        probe["com"] += com_to_ball(u, foot_cfg, ball_cfg).norm(dim=-1)
        probe["base"] += robot.data.root_link_pos_w[:, 2] - top_z
        probe["free_z"] += free_z - STAND_FOOT_Z
        sole = sole_clearance(u, foot_cfg).min(dim=-1).values  # lower sole's lowest corner
        probe["sole"] += sole
        probe["on_floor"] += (sole < 0.01).float()
        probe["on_ball"] += support_foot(u, foot_cfg, ball_cfg, None, True).any(dim=-1).float()
        probe["yaw"] += robot.data.root_link_vel_w[:, 5]  # rad/s about the world vertical
        probe["ball_yaw"] += u.scene["ball"].data.root_link_vel_w[:, 5]
        probe["tilt"] += torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)).rad2deg()
        saturated += (robot.data.actuator_force.abs() > 0.95 * force_max).float()
    if args.slip_probe:
        k = support_foot(u, foot_cfg, ball_cfg, None, True).any(dim=-1) & ~failed
        fh = torch.stack(
            [u.scene[n].data.force_history[:, 0].norm(dim=-1) for n in FOOT_BALL_SENSORS], dim=1
        )  # [B, foot, physics step]
        si = fh.mean(dim=-1).argmax(dim=-1)  # the foot that carries the ball contact
        f = fh[ar, si]
        dip = f.amin(dim=-1) / f.mean(dim=-1).clamp(min=1e-6)
        bd = u.scene["ball"].data
        c, vb, wb = bd.root_link_pos_w, bd.root_link_vel_w[:, :3], bd.root_link_vel_w[:, 3:]
        fid = torch.tensor(foot_cfg.body_ids, device=dev)[si]
        pf = robot.data.body_link_pose_w[ar, fid, :3]
        vf = robot.data.body_link_vel_w[ar, fid]
        nrm = torch.nn.functional.normalize(pf - c, dim=-1)
        pc = c + radius[:, None] * nrm  # contact point: ball surface below the ankle roll link
        rel = (vf[:, :3] + torch.cross(vf[:, 3:], pc - pf, dim=-1)) - (
            vb + torch.cross(wb, pc - c, dim=-1)
        )
        slip = (rel - (rel * nrm).sum(-1, keepdim=True) * nrm).norm(dim=-1)
        bottom = vb + torch.cross(wb, -radius[:, None] * z_hat.expand_as(vb), dim=-1)
        kf = k.float()
        sw["n"] += kf
        sw["slip"] += slip * kf
        sw["slipfrac"] += (slip > 0.05).float() * kf
        sw["fdip"] += dip * kf
        sw["dipfrac"] += (dip < 0.3).float() * kf
        sw["skid"] += bottom[:, :2].norm(dim=-1) * kf
        sw["air"] += ((c[:, 2] - radius) > 0.002).float() * kf
    if args.load_probe:
        clear = sole_clearance(u, foot_cfg)  # [B, 2] lowest corner height per sole
        hi_i = clear.argmax(dim=-1)
        tau = robot.data.actuator_force.abs()
        tk = tau[:, knee]
        tkh = tk + tau[:, hip]
        share_k = tk[ar, hi_i] / tk.sum(-1).clamp(min=1e-6)
        share_kh = tkh[ar, hi_i] / tkh.sum(-1).clamp(min=1e-6)
        fh = torch.stack(
            [
                u.scene[n].data.force_history[:, 0].norm(dim=-1).mean(dim=-1)
                for n in FOOT_BALL_SENSORS
            ],
            dim=1,
        )  # [B, foot] mean foot-ball force over the control step, N
        f = fh[ar, hi_i] / weight  # high foot's ball force, fraction of the robot weight
        gap = clear.max(dim=-1).values - clear.min(dim=-1).values
        upright = -robot.data.projected_gravity_b[:, 2] > math.cos(tilt_t)
        stance = (
            single_leg_stance_lifted(
                u,
                foot_cfg,
                ball_cfg,
                None,
                True,
                STAND_FOOT_Z,
                COM_OVER_BALL,
                args.free_foot_clearance,
            )
            > 0
        )
        # 0 both low, no ball touch; 1 foot lifted > gap, no ball touch; 2 touch < 30% weight;
        # 3 30-70%; 4 >= 70%, not a held stance; 5 held stance
        phase = torch.where(
            f < 0.02,
            torch.where(gap > gap_t, 1, 0),
            torch.where(f < 0.3, 2, torch.where(f < 0.7, 3, 4)),
        )
        phase = torch.where(stance, 5, phase)
        alive = ~failed & ~dones.bool()
        tl = tau[:, legs]  # [B, foot, joint]
        # High foot velocity (world, m/s) and the static load of both feet (exact torques) summed.
        vh = robot.data.body_link_vel_w[:, foot_cfg.body_ids, :3][ar, hi_i]
        lsum = foot_load(u, foot_cfg, 0.0, 0.0).sum(-1)
        lo_i = 1 - hi_i
        for k, v in (
            ("phase", phase),
            ("knee", share_k),
            ("kneehip", share_kh),
            ("force", f),
            ("tau_hi", tl[ar, hi_i]),
            ("tau_lo", tl[ar, lo_i]),
            ("vfoot", vh.norm(dim=-1)),
            ("vz", vh[:, 2]),
            ("lsum", lsum),
            ("vrel", foot_speed_rel_base(u, foot_cfg)[ar, hi_i]),
            ("low_clear", clear.min(dim=-1).values),
        ):
            lp[k].append(v[alive])
        fresh = u.episode_length_buf == 0
        new = alive & (load_on < 0) & (f >= 0.5)
        load_on[new] = step
        latched = getattr(u, "_on_ball_latch", torch.zeros_like(failed))
        nb = alive & (base_fire < 0) & latched
        base_fire[nb], base_force[nb] = step, f[nb]
        fire_v[nb] = vh.norm(dim=-1)[nb]
        gxy = robot.data.root_link_ang_vel_b[:, :2].norm(dim=-1)
        tilt = torch.acos((-robot.data.projected_gravity_b[:, 2]).clamp(-1, 1)).rad2deg()
        in_mount = alive & ((base_fire < 0) | (step - base_fire <= int(0.5 / u.step_dt)))
        gyro_mount = torch.where(in_mount, torch.maximum(gyro_mount, gxy), gyro_mount)
        tilt_mount = torch.where(in_mount, torch.maximum(tilt_mount, tilt), tilt_mount)
        gyro_all = torch.where(alive, torch.maximum(gyro_all, gxy), gyro_all)
        tilt_all = torch.where(alive, torch.maximum(tilt_all, tilt), tilt_all)
        airborne = alive & ~latched & (clear.min(dim=-1).values > 0.01)
        air_run = torch.where(airborne, air_run + 1, torch.zeros_like(air_run))
        air_max = torch.maximum(air_max, air_run)
        lh = foot_load(u, foot_cfg, 0.2, 1.0).gather(1, hi_i.unsqueeze(1))[:, 0]
        load_hist = torch.where(
            fresh.unsqueeze(1), torch.zeros_like(load_hist), load_hist.roll(1, 1)
        )
        load_hist[:, 0] = lh
        cond = (gap > gap_t) & upright & ~fresh
        for r, (kind, nst, t) in enumerate(RULES):
            if kind == "run":
                rule_run[r] = torch.where(cond & (lh > t), rule_run[r] + 1, 0)
                ok = rule_run[r] >= nst
            else:
                rule_run[r] = torch.where(cond, rule_run[r] + 1, 0)
                ok = (rule_run[r] >= nst) & (load_hist[:, :nst].mean(dim=1) > t)
            nf = alive & (rule_fire[r] < 0) & ok
            rule_fire[r][nf], rule_force[r][nf] = step, f[nf]
        # Static foot force of the high leg (vertical, fraction of the weight), J^T F = g(q) - tau.
        est = torch.zeros(u.num_envs, device=dev)
        if fresh.any() or step == 0:
            new_ep = fresh | (step == 0)
            tq_scale[new_ep] = 1 + (torch.rand_like(tq_scale[new_ep]) * 2 - 1) * tq_err
        if step * u.step_dt < EST_S:
            sel = (alive & ((gap > gap_t) | ((phase >= 1) & (phase <= 4)))).nonzero().flatten()
            if len(sel):
                qpos = u.sim.data.qpos[sel].cpu().numpy()
                tau_t = robot.data.actuator_force[sel][:, legs] * tq_scale[sel]  # [n, foot, joint]
                tau_t = tau_t + (torch.rand_like(tau_t) * 2 - 1) * tq_noise
                tau_s = tau_t.cpu().numpy()
                his = hi_i[sel].cpu().numpy()
                out = np.zeros(len(sel))
                for k in range(len(sel)):
                    d_st.qpos[:] = qpos[k]
                    d_st.qvel[:] = 0.0
                    mujoco.mj_forward(m_st, d_st)
                    h = int(his[k])
                    mujoco.mj_jacBody(m_st, d_st, jacp, jacr, ankle_bid[h])
                    jac = np.vstack([jacp, jacr])[:, leg_dof[h]]  # [6 wrench, 6 joints]
                    rhs = d_st.qfrc_bias[leg_dof[h]] - tau_s[k, h]
                    wrench = np.linalg.lstsq(jac.T, rhs, rcond=None)[0]
                    out[k] = wrench[2] / weight
                est[sel] = torch.as_tensor(out, device=dev, dtype=torch.float32)
                for key, v in (("phase", phase[sel]), ("est", est[sel]), ("force", f[sel])):
                    est_samples[key].append(v)
        for t in EST_T:
            est_run[t] = torch.where(
                (est > t) & (gap > gap_t) & upright & ~fresh, est_run[t] + 1, 0
            )
            nf = alive & (est_fire[t] < 0) & (est_run[t] >= LOAD_RUN)
            est_fire[t][nf], est_force[t][nf] = step, f[nf]
        for t in LOAD_T:
            run[t] = torch.where((share_k > t) & (gap > gap_t) & upright & ~fresh, run[t] + 1, 0)
            nf = alive & (fire_step[t] < 0) & (run[t] >= LOAD_RUN)
            fire_step[t][nf], fire_force[t][nf] = step, f[nf]
    if args.gait and step * u.step_dt > 3.0:
        on = ~failed & getattr(
            u, "_on_ball_latch", support_foot(u, foot_cfg, ball_cfg, None, True).any(dim=-1)
        )
        sup = support_foot(u, foot_cfg, ball_cfg, None, "level")
        si = sup[:, 1].long()
        fi = 1 - si
        single = sup.sum(dim=-1) == 1
        held = (
            single_leg_stance_lifted(
                u,
                foot_cfg,
                ball_cfg,
                None,
                "level",
                STAND_FOOT_Z,
                COM_OVER_BALL,
                args.free_foot_clearance,
            )
            > 0
        )
        pose = robot.data.body_link_pose_w[:, foot_cfg.body_ids]
        h = heading(robot.data.body_link_pose_w[:, torso_id, 3:7])
        k = on & single & held
        gait["off"].append(to_heading(pose[ar, fi, :2] - pose[ar, si, :2], h)[k])
        gait["com"].append(to_heading(-com_to_ball(u, foot_cfg, ball_cfg), h)[k])
        gait["yaw"].append(
            torch.remainder(heading(pose[ar, si, 3:7]) - h + math.pi, 2 * math.pi)[k] - math.pi
        )
        down = sole_clearance(u, foot_cfg)[ar, fi] < 0.01
        gait["taps"] += (on & down & ~free_down_prev).sum().item()
        free_down_prev = down
        gait["steps"] += on.sum().item()
        flat = support_foot(u, foot_cfg, ball_cfg, None, True)  # flat support, as the training term
        single_flat = on & (flat.sum(dim=-1) == 1)
        free_i = (
            1 - flat[:, 1].long()
        )  # the foot that is not the support foot (valid where single_flat)
        free_ball = ball_contact(u)[ar, free_i]
        free_floor = sole_clearance(u, foot_cfg)[ar, free_i] < 0.01
        fs["n"] += single_flat.sum().item()
        fs["both"] += (on & (flat.sum(dim=-1) == 2)).sum().item()
        fs["none"] += (on & (flat.sum(dim=-1) == 0)).sum().item()
        fs["ball"] += (single_flat & free_ball).sum().item()
        fs["floor"] += (single_flat & ~free_ball & free_floor).sum().item()
        fs["air"] += (single_flat & ~free_ball & ~free_floor).sum().item()
        fs["ball_ev"] += (single_flat & free_ball & ~fs_ball_prev).sum().item()
        fs["floor_ev"] += (single_flat & free_floor & ~fs_floor_prev).sum().item()
        fs_ball_prev, fs_floor_prev = single_flat & free_ball, single_flat & free_floor
        fs["term"] += (on & (free_foot_contact(u, foot_cfg, ball_cfg) > 0)).sum().item()
        fs["any_floor"] += (on & (sole_clearance(u, foot_cfg) < 0.01).any(dim=-1)).sum().item()
        ended = on & ~held & (seg_len > 0)
        gait["seg"].append(seg_len[ended] * u.step_dt)
        seg_len = torch.where(on & held, seg_len + 1, torch.zeros_like(seg_len))

success = ~failed & (hold / last >= args.hold_frac)
strict = ~failed & (hold_strict / last >= args.hold_frac)
level = ~failed & (hold_level / last >= args.hold_frac)
edges = [0.0, 0.083, 0.097, 1.0]
names = ["size 1-2 (<0.083 m)", "size 3 (0.083-0.097)", "size 4-5 (>0.097)"]
print(f"\n{args.task}  {args.checkpoint}  ({u.num_envs} envs)")
print(
    f"{'spawn':<6} {'ball radius':<22} {'envs':>5} {'success':>8} {'strict':>7} {'level':>6} {'survived':>9} {'t to stance':>12}"
)
for is_mount, label in ((True, "mount"), (False, "drop")):
    for lo, hi, name in zip(edges[:-1], edges[1:], names):
        m = (mount == is_mount) & (radius >= lo) & (radius < hi)
        if not m.any():
            continue
        t = first_stance[m]
        t_str = f"{t[~t.isnan()].mean().item():.1f}s" if (~t.isnan()).any() else "-"
        print(
            f"{label:<6} {name:<22} {int(m.sum()):>5} {success[m].float().mean().item():>8.0%} {strict[m].float().mean().item():>7.0%} {level[m].float().mean().item():>6.0%}"
            f" {(~failed[m]).float().mean().item():>9.0%} {t_str:>12}"
        )
print(
    f"overall success {success.float().mean().item():.0%}, survived {(~failed).float().mean().item():.0%}, "
    f"strict success (free foot off the ball) {strict.float().mean().item():.0%}, level success {level.float().mean().item():.0%}"
)
if args.latch_kinematic:
    fired = u._kin_latch_step >= 0
    t_latch = u._kin_latch_step[fired].float() * u.step_dt
    print(
        f"kinematic latch: fired in {fired.float().mean().item():.0%} of the envs (first episode), "
        f"median {t_latch.median().item() if fired.any() else float('nan'):.2f} s after the start; "
        f"success where it never fired {success[~fired].float().mean().item() if (~fired).any() else float('nan'):.0%}"
    )
roll = torch.cat(roll_max)
print(
    f"ankle roll in the stance: median max |q| {roll.median().item():.2f} rad, at the stop (> 0.62) {(roll > 0.62).float().mean().item():.0%}"
)

if args.probe:
    print("\nProbe, mean over the last 3 s, envs that survived:")
    print(
        f"{'spawn':<6} {'envs':>5} {'CoM-ball m':>11} {'base-top m':>11} {'free ankle m':>12} {'free sole m':>12} {'on floor':>9} {'on ball':>8}"
    )
    for is_mount, label in ((True, "mount"), (False, "drop")):
        m = (mount == is_mount) & ~failed
        if not m.any():
            continue
        v = {k: (x[m] / last).mean().item() for k, x in probe.items()}
        print(
            f"{label:<6} {int(m.sum()):>5} {v['com']:>11.3f} {v['base']:>11.3f} {v['free_z']:>12.3f} {v['sole']:>12.3f}"
            f" {v['on_floor']:>9.0%} {v['on_ball']:>8.0%}"
        )
        yaw = probe["yaw"][m] / last
        print(
            f"  base yaw rate: mean {yaw.mean().item():+.2f} rad/s, median |.| {yaw.abs().median().item():.2f}, "
            f"envs turning clockwise (<0) {(yaw < 0).float().mean().item():.0%}; ball yaw rate mean "
            f"{(probe['ball_yaw'][m] / last).mean().item():+.2f} rad/s; base tilt mean {(probe['tilt'][m] / last).mean().item():.1f} deg"
        )
        h = hold[m] / last
        print(
            f"  stance held: mean {h.mean().item():.0%} of the last 3 s; envs above 50%: {(h > 0.5).float().mean().item():.0%}"
        )
        sat = (saturated[m] / last).mean(dim=0)
        print(
            "  share of steps at the force limit (>95%): "
            + ", ".join(
                f"{n} {x:.0%}" for n, x in zip(robot.actuator_names, sat.tolist()) if x > 0.02
            )
            or "  none"
        )

if args.audit:
    A = torch.cat(audit["abs"])
    q = A.quantile(0.95).item() if A.numel() < 16_000_000 else float("nan")
    print(
        "\nAction audit, last 3 s, envs alive (limits: mean |a| 1.0, targets outside 2%, change 0.30):"
    )
    print(
        f"  raw |a| mean {A.mean().item():.2f}, median {A.median().item():.2f}, p95 {q:.2f}"
        + (f", past the +-{clip:g} clip {(A > clip).float().mean().item():.0%}" if clip else "")
    )
    print(
        f"  targets outside the joint limits {audit['outside'] / max(audit['n'], 1):.1%}, "
        f"mean |action change| per step {audit['change'] / max(audit['n'] - 1, 1):.3f}"
    )

if args.gait:
    off, com, yaw, seg = (torch.cat(gait[k]) for k in ("off", "com", "yaw", "seg"))
    cm = lambda x, p: x.quantile(p).item() * 100  # noqa: E731
    print(
        "\nGait on the ball (after 3 s, envs alive and on the ball; heading frame x forward, y left):"
    )
    if len(off):
        print(
            f"  in stance: free foot - support foot x median {cm(off[:, 0], 0.5):+.1f} cm (p10 {cm(off[:, 0], 0.1):+.1f}, p90 "
            f"{cm(off[:, 0], 0.9):+.1f}), y {cm(off[:, 1], 0.5):+.1f} cm; behind (< -3 cm) {(off[:, 0] < -0.03).float().mean().item():.0%}, "
            f"in front (> 3 cm) {(off[:, 0] > 0.03).float().mean().item():.0%}"
        )
        print(
            f"  CoM - ball centre x {cm(com[:, 0], 0.5):+.1f} cm, y {cm(com[:, 1], 0.5):+.1f} cm; "
            f"support foot heading - torso median {yaw.median().rad2deg().item():+.0f} deg (p10 {yaw.quantile(0.1).rad2deg().item():+.0f}, "
            f"p90 {yaw.quantile(0.9).rad2deg().item():+.0f})"
        )
    tot = gait["steps"] * u.step_dt
    print(
        f"  stance {len(off) / max(gait['steps'], 1):.0%} of the on-ball steps; free-sole floor taps "
        f"{gait['taps'] / max(tot, 1e-9) * 10:.1f} per 10 s; stance segments "
        + (
            f"median {seg.median().item():.2f} s, p90 {seg.quantile(0.9).item():.2f} s (n {len(seg)})"
            if len(seg)
            else "none"
        )
    )
    st, ns = max(gait["steps"], 1), max(fs["n"], 1)
    print(
        f"  free-foot state: single support {fs['n'] / st:.0%} of the on-ball steps, both feet on the ball {fs['both'] / st:.0%}, "
        f"neither {fs['none'] / st:.0%}"
    )
    print(
        f"  in single support the free foot: touches the ball {fs['ball'] / ns:.1%}, on the floor (no ball) "
        f"{fs['floor'] / ns:.1%}, in the air {fs['air'] / ns:.1%}"
    )
    print(
        f"  free-foot ball-contact events {fs['ball_ev'] / max(tot, 1e-9) * 10:.1f} per 10 s, floor events "
        f"{fs['floor_ev'] / max(tot, 1e-9) * 10:.1f} per 10 s"
    )
    print(
        f"  training term (free_foot_contact) active on {fs['term'] / st:.1%} of the on-ball steps; any sole on the floor "
        f"{fs['any_floor'] / st:.1%}"
    )
if args.load_probe:
    cat = {k: torch.cat(v) for k, v in lp.items()}
    names = (
        "both low",
        "lifted, no touch",
        "touch < 30%",
        "load 30-70%",
        "load >= 70%",
        "held stance",
    )
    qs = torch.tensor([0.05, 0.5, 0.95], device=dev)
    print(
        "load probe: share of the high foot (|tau| knee; knee + hip pitch) by phase (true ball force / weight)"
    )
    for i, nm in enumerate(names):
        m = cat["phase"] == i
        if not m.any():
            print(f"  {nm:<18} steps 0")
            continue
        qk = torch.quantile(cat["knee"][m][:200000], qs).tolist()
        qh = torch.quantile(cat["kneehip"][m][:200000], qs).tolist()
        qf = torch.quantile(cat["force"][m][:200000], qs).tolist()
        print(
            f"  {nm:<18} steps {int(m.sum()):>7}  knee p5/50/95 {qk[0]:.2f}/{qk[1]:.2f}/{qk[2]:.2f}  "
            f"knee+hip {qh[0]:.2f}/{qh[1]:.2f}/{qh[2]:.2f}  force {qf[0]:.2f}/{qf[1]:.2f}/{qf[2]:.2f}"
        )
    print(
        "load probe: high foot speed (m/s) and static load of both feet summed (fraction of the weight) by phase"
    )
    for i, nm in enumerate(names):
        m = cat["phase"] == i
        if m.any():
            qv = torch.quantile(cat["vfoot"][m][:200000], qs).tolist()
            qz = torch.quantile(cat["vz"][m][:200000], qs).tolist()
            ql = torch.quantile(cat["lsum"][m][:200000], qs).tolist()
            qr = torch.quantile(cat["vrel"][m][:200000], qs).tolist()
            lc = cat["low_clear"][m]
            print(
                f"  {nm:<18} lower sole above the floor: > 1 cm {(lc > 0.01).float().mean().item():.1%}, "
                f"p95 {torch.quantile(lc[:200000], 0.95).item() * 100:.1f} cm"
            )
            print(
                f"  {nm:<18} |v| p5/50/95 {qv[0]:.2f}/{qv[1]:.2f}/{qv[2]:.2f}  vz {qz[0]:+.2f}/{qz[1]:+.2f}/{qz[2]:+.2f}  "
                f"load sum {ql[0]:+.2f}/{ql[1]:+.2f}/{ql[2]:+.2f}"
                f"  |v rel base| {qr[0]:.2f}/{qr[1]:.2f}/{qr[2]:.2f}"
            )
    print(
        f"  both feet off the floor before the latch (> 1 cm): in {(air_max >= 1).float().mean().item():.0%} of the envs; "
        f"for >= 3 steps in {(air_max >= 3).float().mean().item():.0%}; longest {air_max.max().item() * u.step_dt * 1000:.0f} ms"
    )
    for lab, m in (("success", success), ("failed", ~success)):
        if not m.any():
            continue
        for wname, g, t in (("mount", gyro_mount, tilt_mount), ("episode", gyro_all, tilt_all)):
            qg = torch.quantile(g[m], qs).tolist()
            qt = torch.quantile(t[m], qs).tolist()
            print(
                f"  peak per env, {lab:<7} {wname:<7}: gyro xy p5/50/95 {qg[0]:.1f}/{qg[1]:.1f}/{qg[2]:.1f} rad/s "
                f"(> 4: {(g[m] > 4).float().mean().item():.0%}), tilt p5/50/95 {qt[0]:.0f}/{qt[1]:.0f}/{qt[2]:.0f} deg "
                f"(> 40: {(t[m] > 40).float().mean().item():.0%})"
            )
    fv = fire_v[~fire_v.isnan()]
    if len(fv):
        q = torch.quantile(fv, qs).tolist()
        print(f"  high foot speed at the task latch p5/50/95 {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f} m/s")

    def auc(a, b):  # P(b > a): 0.5 no separation, 1 b always above a
        a, b = a[:20000], b[:20000]
        r = torch.cat([a, b]).argsort().argsort().float()
        return ((r[len(a) :].sum() - len(b) * (len(b) - 1) / 2) / (len(a) * len(b))).item()

    hi, lo, ph = cat["tau_hi"], cat["tau_lo"], cat["phase"]
    sh = hi / (hi + lo).clamp(min=1e-6)
    a_m, b_m = ph == 1, ph == 4
    print(
        "load probe AUC 'lifted, no touch' vs 'load >= 70%' (high leg): share |tau_hi|/(hi+lo); |tau_hi|"
    )
    for j, nm in enumerate(LEG_J):
        print(
            f"  {nm:<12} share {auc(sh[a_m, j], sh[b_m, j]):.2f}  abs {auc(hi[a_m, j], hi[b_m, j]):.2f}  "
            f"median |tau| no touch {hi[a_m, j].median().item():.2f} loaded {hi[b_m, j].median().item():.2f} Nm"
        )
    sh_all = hi.sum(-1) / (hi.sum(-1) + lo.sum(-1)).clamp(min=1e-6)
    print(
        f"  {'all 6':<12} share {auc(sh_all[a_m], sh_all[b_m]):.2f}  abs {auc(hi.sum(-1)[a_m], hi.sum(-1)[b_m]):.2f}"
    )
    dt_ms = u.step_dt * 1000

    def latch_row(label, st, fo):
        fired = st >= 0
        both = fired & (load_on >= 0)
        delay = (
            ((st - load_on)[both].float() * dt_ms).median().item() if both.any() else float("nan")
        )
        false = (fo[fired] < 0.1).float().mean().item() if fired.any() else float("nan")
        ok_f = success[fired].float().mean().item() if fired.any() else float("nan")
        print(
            f"  {label:<22} fired {fired.float().mean().item():>5.0%}  ball force < 10% at fire {false:>5.1%}  "
            f"median fire - load onset {delay:>+6.0f} ms  success where fired {ok_f:.0%}"
        )

    print(
        f"latch sweep (load onset = first step with >= 50% weight on the high foot, in {load_on.ge(0).float().mean().item():.0%} of envs)"
    )
    latch_row("task latch", base_fire, base_force)
    for r, (kind, nst, t) in enumerate(RULES):
        latch_row(f"{kind} {nst} load > {t}", rule_fire[r], rule_force[r])
    for t in LOAD_T:
        latch_row(f"gap + knee share > {t}", fire_step[t], fire_force[t])
    es = {k: torch.cat(v) for k, v in est_samples.items()}
    print(
        f"static foot-force estimate of the high leg (first {EST_S:.0f} s; vertical, fraction of the weight)"
    )
    for i, nm in enumerate(names[1:5], start=1):
        m = es["phase"] == i
        if m.any():
            q = torch.quantile(es["est"][m], qs).tolist()
            print(
                f"  {nm:<18} steps {int(m.sum()):>6}  estimate p5/50/95 {q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}"
            )
    a_m, b_m = es["phase"] == 1, es["phase"] == 4
    if a_m.any() and b_m.any():
        print(
            f"  AUC 'lifted, no touch' vs 'load >= 70%' {auc(es['est'][a_m], es['est'][b_m]):.2f}"
        )
    t_m = es["phase"] >= 1
    corr = torch.corrcoef(torch.stack([es["est"][t_m], es["force"][t_m]]))[0, 1].item()
    print(f"  correlation estimate vs true ball force (lifted or touching) {corr:.2f}")
    for t in EST_T:
        latch_row(f"gap + estimate > {t}", est_fire[t], est_force[t])
if args.slip_probe:
    for lab, m in (("all", torch.ones_like(success)), ("success", success), ("failed", ~success)):
        n = sw["n"][m].sum().clamp(min=1.0)
        v = {key: (sw[key][m].sum() / n).item() for key in sw}
        print(
            f"slip probe {lab:<8} envs {int(m.sum())} steps {int(sw['n'][m].sum())}: "
            f"slip {v['slip']:.3f} m/s, slip > 5 cm/s {v['slipfrac']:.1%}, "
            f"force min/mean {v['fdip']:.2f}, min/mean < 0.3 {v['dipfrac']:.1%}, "
            f"ball skid {v['skid']:.3f} m/s, ball off floor {v['air']:.1%}"
        )
