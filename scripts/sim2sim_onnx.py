"""Run the exported ONNX policy in the simulation with the robot-side observation code.

PARKED: `deploy/` is not tracked in git. This script works only on a
machine that has the local `deploy/bitbots/` directory, including `mount_obs.py`. It stays until a
deploy strategy exists.

Each step the observation is rebuilt by `deploy/bitbots/mount_obs.py` from raw signals
(encoder angles and velocities, IMU orientation and gyro, ball position in the IMU frame,
base height; with `Accel` the step-mean accelerometer from the change of the base velocity),
exactly as the robot node does, and fed to onnxruntime. Checks that it equals the
training observation and that the targets equal the env's, then reports the success like `eval_policy.py`. Catches ordering, history and latch mistakes.

    uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball.onnx
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import yaml

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply,
    quat_apply_inverse,
    quat_conjugate,
    quat_mul,
)

import mjlab_piplus  # noqa: F401  (registers tasks)
from mjlab_piplus.common.ball_stance import COM_OVER_BALL, STAND_FOOT_Z, ball_radii, sole_clearance
from mjlab_piplus.common.observations import ball_pos_base_obs
from mjlab_piplus.common.rewards.stance import single_leg_stance_lifted

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "bitbots"))
from mount_obs import MountObs, StaticLegs  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--onnx", default="deploy/bitbots/mount_ball.onnx")
parser.add_argument("--task", default="Mjlab-Piplus-Ball-MountMin-BlindOnBall")
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--seconds", type=float, default=20.0)
parser.add_argument("--seed", type=int, default=None, help="env seed (eval_policy.py uses 0)")
args = parser.parse_args()

p = yaml.safe_load(Path(args.onnx).with_suffix(".yaml").read_text())["mount_ball_node"][
    "ros__parameters"
]
j = p["joints"]
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
cfg = load_env_cfg(args.task, play=True)
cfg.scene.num_envs = args.num_envs
cfg.episode_length_s = args.seconds
if args.seed is not None:
    cfg.seed = args.seed
kin = cfg.observations["actor"].terms["ball_pos"].params.get("kinematic") is not None
if kin:  # the node's estimate has no error model; compare against the env's without it
    cfg.observations["actor"].terms["ball_pos"].params["kin_bias"] = 0.0
if "gap" in cfg.observations["actor"].terms["ball_pos"].params:  # -KinLatch: same, for the gap
    cfg.observations["actor"].terms["ball_pos"].params["gap_error"] = 0.0
if "load_min" in cfg.observations["actor"].terms["ball_pos"].params:  # -LoadLatch: exact torques
    cfg.observations["actor"].terms["ball_pos"].params["torque_scale"] = 0.0
    cfg.observations["actor"].terms["ball_pos"].params["torque_noise"] = 0.0
clip = load_rl_cfg(args.task).clip_actions  # the env must clip as in training and on the robot
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device=dev), clip_actions=clip)
u = env.unwrapped
robot, n = u.scene["robot"], args.num_envs
sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
obs_p = p.get("observations", {})  # exports before -Accel have no layout entry: 5, no accel
accel = obs_p.get("accel", False)
ob = p["on_ball"]
legs = (
    StaticLegs(Path(args.onnx).parent / ob["load_model"], j["ordered_relevant_joint_names"])
    if "load_model" in ob
    else None
)
builders = [
    MountObs(
        j["walkready_state"],
        j["lower_limits"],
        j["upper_limits"],
        j["action_scales"][0],
        p["on_ball"].get("height", 0.0),
        p["on_ball"]["max_tilt"],
        # true per-env radius here; on the robot the YAML's (the ball in use)
        None,
        p["on_ball"].get("ankle_above_contact", 0.045),
        j.get("action_clip"),
        p["on_ball"].get("mode", "base_height"),
        p["on_ball"].get("sole_gap"),
        p["on_ball"].get("sole_corners"),
        obs_p.get("history", 5),
        accel,
        legs,
        ob.get("load_min"),
        ob.get("load_steps"),
    )
    for _ in range(n)
]
radius = ball_radii(u, SceneEntityCfg("ball"), None).cpu().numpy()
if kin:
    for b, r in zip(builders, radius):
        b.kin_ball_radius = float(r)
foot_cfg = SceneEntityCfg("robot", body_names=("r_ankle_roll_link", "l_ankle_roll_link"))
foot_cfg.resolve(u.scene)
term = u.action_manager.get_term("joint_pos")


def quat_to_gravity(q):  # (w, x, y, z) -> gravity in the body frame, as GravityHandler
    w, x, y, z = q
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return R.T @ np.array([0.0, 0.0, -1.0])


gravity_w = torch.tensor([0.0, 0.0, 9.81], device=dev)
prev_v = robot.data.root_link_lin_vel_w.clone()
# The builders take joint values in the order of the YAML; the env gives them in robot order.
assert list(robot.joint_names) == list(j["ordered_relevant_joint_names"]), "joint order differs"
an = list(robot.actuator_names)  # the arm actuators have no "_joint" suffix
act_idx = [
    an.index(nm if nm in an else nm.removesuffix("_joint"))
    for nm in j["ordered_relevant_joint_names"]
]
latch_diff = 0  # steps where the robot-side latch and the env's latch differ
# |robot-side - env| static foot force of the higher foot (fraction of the weight): robot side
# with the encoder readings (bias included) and with the true joint angles.
load_err = {"encoders": [], "true joints": []}
if legs is not None:
    from mjlab_piplus.tasks.ball_mount_min.piplus_mount_cfg import foot_load
# Offset of ball_pos in the flat input, for its error.
ball_at = builders[0].history * sum(d for _, d in builders[0].terms[:5])
ball_end = ball_at + 3 * builders[0].history
obs_env = env.get_observations()
steps, last = int(args.seconds / u.step_dt) - 1, int(3.0 / u.step_dt)
failed = np.zeros(n, bool)
hold = np.zeros(n)
obs_err = tgt_err = ball_err = rest_err = 0.0
for step in range(steps):
    q = robot.data.joint_pos_biased.cpu().numpy()
    dq = robot.data.joint_vel.cpu().numpy()
    quat = robot.data.root_link_quat_w.cpu().numpy()
    gyro = robot.data.root_link_ang_vel_b.cpu().numpy()
    height = robot.data.root_link_pos_w[:, 2].cpu().numpy()
    ball = (
        (ball_pos_base_obs(u, SceneEntityCfg("robot"), SceneEntityCfg("ball")) + u._ball_obs_bias)
        .cpu()
        .numpy()
    )
    pose = robot.data.body_link_pose_w[:, foot_cfg.body_ids]  # ankle roll links, world
    rel = quat_apply_inverse(
        robot.data.root_link_quat_w[:, None].expand(-1, 2, -1),
        pose[..., :3] - robot.data.root_link_pos_w[:, None],
    )
    nrm = quat_apply_inverse(
        robot.data.root_link_quat_w[:, None].expand(-1, 2, -1),
        quat_apply(pose[..., 3:7], torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 2, 3)),
    )
    ank, nrm = rel.cpu().numpy(), nrm.cpu().numpy()
    # Ankle roll link rotations in the base (IMU) frame, as the node gets them from tf.
    root_conj = quat_conjugate(robot.data.root_link_quat_w)[:, None].expand(-1, 2, -1)
    rot = matrix_from_quat(quat_mul(root_conj, pose[..., 3:7])).cpu().numpy()
    # Step-mean specific force in the IMU frame (what the node averages from the accelerometer).
    v = robot.data.root_link_lin_vel_w.clone()
    a_w = (v - prev_v) / u.step_dt
    a_w[u.episode_length_buf == 0] = 0.0
    acc = quat_apply_inverse(robot.data.root_link_quat_w, a_w + gravity_w).cpu().numpy()
    prev_v = v
    effort = robot.data.actuator_force[:, act_idx].cpu().numpy()
    obs = np.stack(
        [
            b.build(
                q[i],
                dq[i],
                quat_to_gravity(quat[i]),
                gyro[i],
                ball[i],
                height[i],
                ank[i],
                nrm[i],
                rot[i],
                acc[i] if accel else None,
                effort[i] if legs is not None else None,
            )
            for i, b in enumerate(builders)
        ]
    )
    # The env applied +-2 cm noise to the zeros after the latch only in training; play has no noise.
    if legs is not None:
        env_load = foot_load(u, foot_cfg, 0.0, 0.0).cpu().numpy()
        grav = robot.data.projected_gravity_b.cpu().numpy()
        q_true = robot.data.joint_pos.cpu().numpy()
        high = sole_clearance(u, foot_cfg).argmax(dim=-1).cpu().numpy()
        for i in range(0, n, 8):
            h = int(high[i])
            for key, qq in (("encoders", q[i]), ("true joints", q_true[i])):
                load_err[key].append(
                    abs(legs.foot_load(qq, effort[i], grav[i])[h] - env_load[i, h])
                )
    env_latch = getattr(u, "_on_ball_latch", None)
    if env_latch is not None:
        latch_diff += int(
            (np.array([b.on_ball for b in builders]) != env_latch.cpu().numpy()).sum()
        )
    diff = np.abs(obs - obs_env["actor"].cpu().numpy())
    obs_err = max(obs_err, float(diff.max()))
    ball_err = max(ball_err, float(diff[:, ball_at:ball_end].max()))
    diff[:, ball_at:ball_end] = 0.0
    rest_err = max(rest_err, float(diff.max()))
    act = np.concatenate(
        [sess.run(None, {inp: o[None]})[0] for o in obs]
    )  # batch 1, as on the robot
    tg = np.stack([b.targets(a) for b, a in zip(builders, act)])
    obs_env, _, dones, _ = env.step(torch.as_tensor(act, device=dev))
    tgt_err = (
        max(tgt_err, float(np.abs(tg - term._processed_actions.cpu().numpy()).max()))
        if step == 0
        else tgt_err
    )
    d = dones.cpu().numpy().astype(bool)
    failed |= d
    for i in np.flatnonzero(d):
        builders[i].reset()
    stance = single_leg_stance_lifted(
        u, foot_cfg, SceneEntityCfg("ball"), None, True, STAND_FOOT_Z, COM_OVER_BALL, 0.10
    )
    if step >= steps - last:
        hold += stance.cpu().numpy()
ok = ~failed & (hold / last >= 0.9)
print(
    f"max |robot-side obs - training obs| {obs_err:.2e} (ball_pos {ball_err:.2e}, other terms {rest_err:.2e}); first-step target diff {tgt_err:.2e}"
)
print(f"latch: robot side and env differ on {latch_diff} env steps of {steps * n}")
for key, v in load_err.items():
    if v:
        e = np.asarray(v)
        print(
            f"static foot force (higher foot) |robot side - env|, {key}: median {np.median(e):.2e}, "
            f"p99 {np.quantile(e, 0.99):.2e}, max {e.max():.2e}"
        )
print(
    f"ONNX + robot-side observation: success {ok.mean():.0%}, survived {(~failed).mean():.0%} ({n} envs, {args.seconds:.0f} s)"
)
