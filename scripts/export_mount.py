"""Export the ball-mount policy for the Bit-Bots robot code.

PARKED: `deploy/` is not tracked in git. This script works only on a
machine that has the local `deploy/bitbots/` directory, including `mount_obs.py`. It stays until a
deploy strategy exists.

Writes `<out>/<name>.onnx` (normalizer included; input [1, actor size], output [1, 20]; actor size
345, 1035 with `History` or `ContactCurr`, 1080 with `Accel`) and
`<out>/<name>.yaml`, a `bitbots_rl_motion` parameter file for `deploy/bitbots/mount_ball_node.py`
with the joint order, home pose, gains, joint ranges and on-ball latch taken from the task.
Checks that onnxruntime reproduces the PyTorch policy. For a `LoadLatch` task also
`<out>/<name>_legs.xml`: the robot of the task without geoms (body frames, inertials, joints;
plain MJCF that older MuJoCo versions read), for the static foot force of the latch.

    uv run --with onnxruntime python scripts/export_mount.py \
        --checkpoint logs/rsl_rl/piplus_ball_mountmin_blindonball/<run>/model_N.pt
"""

import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import torch
import yaml

from mjlab.actuator.pd_actuator import IdealPdActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_piplus  # noqa: F401  (registers tasks)
from mjlab_piplus.common.ball_stance import ON_BALL_Z_CENTER, SOLE_CORNERS
from mjlab_piplus.common.football import BALL_SIZES
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mountmin_env_cfg import (
    START_HOLD_S,
    HoldJointPositionAction,
)

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="Mjlab-Piplus-Ball-MountMin-BlindOnBall")
parser.add_argument("--out", default="deploy/bitbots")
parser.add_argument("--name", default="mount_ball")
args = parser.parse_args()


def robot_model_xml(mj) -> str:
    """The robot bodies of the compiled model as MJCF without geoms: frames, inertials, joints."""

    def num(v) -> str:
        return " ".join(f"{float(x):.9g}" for x in v)

    def body(b: int, depth: int) -> list[str]:
        ind = "  " * depth
        name = mj.body(b).name.removeprefix("robot/")
        out = [
            f'{ind}<body name="{name}" pos="{num(mj.body_pos[b])}" quat="{num(mj.body_quat[b])}">'
        ]
        out.append(
            f'{ind}  <inertial pos="{num(mj.body_ipos[b])}" quat="{num(mj.body_iquat[b])}" '
            f'mass="{mj.body_mass[b]:.9g}" diaginertia="{num(mj.body_inertia[b])}"/>'
        )
        for j in range(mj.njnt):
            if mj.jnt_bodyid[j] != b:
                continue
            jn = mj.joint(j).name.removeprefix("robot/")
            if mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                out.append(f'{ind}  <freejoint name="{jn}"/>')
            else:
                assert mj.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE, jn
                out.append(
                    f'{ind}  <joint name="{jn}" type="hinge" pos="{num(mj.jnt_pos[j])}" '
                    f'axis="{num(mj.jnt_axis[j])}"/>'
                )
        for c in range(mj.nbody):
            if c != b and mj.body_parentid[c] == b:
                out += body(c, depth + 1)
        out.append(f"{ind}</body>")
        return out

    root = mj.body("robot/base_link").id
    lines = ['<mujoco model="piplus_static">', '  <compiler angle="radian"/>', "  <worldbody>"]
    return "\n".join(lines + body(root, 2) + ["  </worldbody>", "</mujoco>", ""])


cfg = load_env_cfg(args.task, play=True)
cfg.scene.num_envs = 1
rl_cfg = load_rl_cfg(args.task)
# The runner's clip of the raw output (bounded-action tasks); the ONNX model does not contain it.
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cpu"), clip_actions=rl_cfg.clip_actions)
u = env.unwrapped
runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
runner = runner_cls(env, asdict(rl_cfg), device="cpu")
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location="cpu")
out = Path(args.out)
runner.export_policy_to_onnx(str(out), f"{args.name}.onnx")

# onnxruntime against PyTorch on observations seen in the sim.
policy = runner.get_inference_policy(device="cpu")
sess = ort.InferenceSession(str(out / f"{args.name}.onnx"), providers=["CPUExecutionProvider"])
obs = env.get_observations()
err = 0.0
for _ in range(50):
    with torch.no_grad():
        a = policy(obs)
    a_onnx = sess.run(None, {sess.get_inputs()[0].name: obs["actor"].numpy()})[0]
    err = max(err, float(np.abs(a_onnx - a.numpy()).max()))
    obs, *_ = env.step(a)
assert err < 1e-4, f"ONNX differs from PyTorch by {err}"

term = u.action_manager.get_term("joint_pos")
names = list(term.target_names)
mj = u.sim.mj_model
robot = u.scene["robot"]
act = {mj.actuator(f"robot/{n}").trnid[0]: mj.actuator(f"robot/{n}") for n in robot.actuator_names}
jid = {n: mj.joint(f"robot/{n}").id for n in names}
# Gains per joint: explicit PD actuators (-RobotFit legs) hold them in torch, not in the MuJoCo
# actuator (gain 1, no bias); their defaults are the values before the gain randomization.
gains = {
    n: (float(a.default_stiffness[0, k]), float(a.default_damping[0, k]))
    for a in robot.actuators
    if isinstance(a, IdealPdActuator)
    for k, n in enumerate(a.target_names)
}
for n in names:
    if n not in gains:
        gains[n] = (float(act[jid[n]].gainprm[0]), float(-act[jid[n]].biasprm[2]))
# Target limits: the action term's clip, which training applied (-RobotFit widens the hip roll
# range of the model, not the clip); without a clip the joint range of the task's model
# (-Straight narrows the thigh).
if term.cfg.clip is not None:
    limits = {  # the clip tensor is float32
        n: tuple(round(float(x), 6) for x in term._clip[0, i].tolist()) for i, n in enumerate(names)
    }
else:
    limits = {n: tuple(float(x) for x in mj.joint(f"robot/{n}").range) for n in names}
ball_term = cfg.observations["actor"].terms["ball_pos"].params
params = {
    "model": f"{args.name}.onnx",
    "joints": {
        "ordered_relevant_joint_names": names,
        "walkready_state": [float(x) for x in term._offset[0].tolist()],
        "kp": [gains[n][0] for n in names],
        "kd": [gains[n][1] for n in names],
        # Clip of the raw output before scaling (null: none); also the "last action" input.
        "action_clip": None if rl_cfg.clip_actions is None else float(rl_cfg.clip_actions),
        "action_scales": [
            float(x) for x in torch.as_tensor(term._scale).expand(len(names)).tolist()
        ],
        # This MJCF uses the robot's joint convention (as the Bit-Bots mjlab walk policy). Check on the robot.
        "joint_signs": [1.0] * len(names),
        "lower_limits": [limits[n][0] for n in names],
        "upper_limits": [limits[n][1] for n in names],
    },
    "on_ball": {
        # -KinLatch: the latch reads the gap between the lowest corners of the two soles (corners
        # in the ankle roll link frame, as in training); earlier tasks: the base height.
        **(
            {
                "mode": "sole_gap",
                "sole_gap": float(ball_term["gap"]),
                "sole_corners": [list(c) for c in SOLE_CORNERS],
            }
            if "gap" in ball_term
            else {"mode": "base_height", "height": float(ball_term["height_threshold"])}
        ),
        "max_tilt": float(ball_term["max_tilt"]),
        # -LoadLatch: the latch also needs the static foot force of the higher leg (fraction of the
        # robot weight, from joint_states.effort and the model <name>_legs.xml) for load_steps steps.
        **(
            {
                "mode": "sole_gap_load",
                "load_min": float(ball_term["load_min"]),
                "load_steps": int(ball_term["load_steps"]),
                "load_model": f"{args.name}_legs.xml",
            }
            if "load_min" in ball_term
            else {}
        ),
        # -KinBall: kinematic ball estimate on the ball. Set to the real ball's radius (m);
        # null = zeros on the ball. Default: size 5.
        "kin_ball_radius": BALL_SIZES[5][0] if ball_term.get("kinematic") is not None else None,
        "ankle_above_contact": ON_BALL_Z_CENTER,
    },
    # Actor input layout for mount_obs.py: history length and the -Accel term `base_lin_acc`.
    "observations": {
        "history": int(cfg.observations["actor"].history_length),
        "accel": "base_lin_acc" in cfg.observations["actor"].terms,
    },
    # Home pose (action 0, last-action input 0) this long after activation, then the policy.
    "start_hold_s": START_HOLD_S if isinstance(term, HoldJointPositionAction) else 0.0,
    "phase": {"use_phase": False, "control_dt": float(u.step_dt), "gait_frequency": 0.0},
    "providers": ["CPUExecutionProvider"],
}
if "load_min" in ball_term:
    (out / f"{args.name}_legs.xml").write_text(robot_model_xml(mj))
(out / f"{args.name}.yaml").write_text(
    f"# Generated by scripts/export_mount.py from {args.checkpoint}\n"
    + yaml.safe_dump({"mount_ball_node": {"ros__parameters": params}}, sort_keys=False)
)
print(f"wrote {out / args.name}.onnx and .yaml; max |onnx - torch| = {err:.2e}")
