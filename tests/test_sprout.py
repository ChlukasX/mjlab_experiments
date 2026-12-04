"""Checks for the Sprout package mjlab_sprout (docs/locomotion_sprout/locomotion_sprout.md)."""

import re

import mujoco
import numpy as np
import pytest
import torch

from mjlab.actuator.dc_actuator import dc_motor_clip
from mjlab.envs import ManagerBasedRlEnv

from mjlab_sprout.naming import log_group
from mjlab_sprout.robot.sprout_constants import (
    HOME_KEYFRAME,
    JOINT_MOTORS,
    MOTORS,
    get_sprout_spec,
)
from mjlab_sprout.tasks.sprout.sprout_env_cfg import (
    sprout_locomotion_env_cfg,
    sprout_upright_env_cfg,
)


def hinge_names(model: mujoco.MjModel) -> list[str]:
    """Names of the hinge joints in qpos order."""
    return [
        model.joint(i).name
        for i in range(model.njnt)
        if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE
    ]


def test_model_size_and_cleanup() -> None:
    """27 hinge joints, about 25 kg, no XML motors, no textures (visual meshes dark gray)."""
    model = get_sprout_spec().compile()
    assert len(hinge_names(model)) == 27
    assert model.nu == 0 and model.ntex == 0
    assert 20.0 < model.body_mass.sum() < 30.0


def test_every_joint_has_one_motor_group() -> None:
    """Each joint matches exactly one motor pattern."""
    for name in hinge_names(get_sprout_spec().compile()):
        hits = [p for p in JOINT_MOTORS if re.fullmatch(p, name)]
        assert len(hits) == 1, (name, hits)


def test_home_pose_in_limits_and_feet_near_floor() -> None:
    """Default joint values lie inside the joint ranges; soles start 0-10 cm above the floor."""
    model = get_sprout_spec().compile()
    data = mujoco.MjData(model)
    data.qpos[:3] = HOME_KEYFRAME.pos
    data.qpos[3] = 1.0
    for name in hinge_names(model):
        value = [v for p, v in HOME_KEYFRAME.joint_pos.items() if re.fullmatch(p, name)]
        assert len(value) == 1, name
        joint = model.joint(name)
        low, high = joint.range
        assert low <= value[0] <= high, (name, value[0], joint.range)
        data.qpos[joint.qposadr[0]] = value[0]
    mujoco.mj_kinematics(model, data)
    soles = [data.body(f"{s}_sole_link").xpos[2] for s in ("left", "right")]
    assert np.all((np.array(soles) > 0.0) & (np.array(soles) < 0.1)), soles


@pytest.mark.parametrize(
    ("factory", "actor", "critic"),
    [(sprout_upright_env_cfg, 522, 90), (sprout_locomotion_env_cfg, 540, 93)],
)
def test_env_sizes_and_no_constraint_overflow(factory, actor: int, critic: int, capfd) -> None:
    """Observation sizes stay fixed; 60 steps of random actions (falls) fit in njmax/nconmax."""
    cfg = factory()
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (4, actor) and obs["critic"].shape == (4, critic)
        assert env.action_manager.total_action_dim == 27
        torch.manual_seed(0)
        for _ in range(60):
            obs, reward, *_ = env.step(4.0 * torch.randn(4, 27))
            assert all(torch.isfinite(v).all() for v in obs.values())
            assert torch.isfinite(reward).all()
    finally:
        env.close()
    out = capfd.readouterr()
    assert "overflow" not in out.out + out.err


def test_torque_speed_curve() -> None:
    """Torque stays within the effort limit and the stall curve below the no-load speed."""
    for effort, stall, speed, _ in MOTORS.values():
        vel = torch.linspace(-speed, speed, 41)
        for command in (1e3, -1e3):
            torque = dc_motor_clip(
                torch.full_like(vel, command),
                torch.tensor(stall),
                torch.tensor(speed),
                torch.tensor(effort),
                vel,
            )
            assert (torque.abs() <= effort + 1e-6).all()
            if command > 0:
                assert (torque <= stall * (1 - vel / speed) + 1e-6).all()
            else:
                assert (torque >= stall * (-1 - vel / speed) - 1e-6).all()


def test_sprout_log_group() -> None:
    """Sprout task IDs map to sprout_*; a Pi Plus task ID is refused."""
    assert log_group("Mjlab-Sprout-Locomotion-Velocity") == "sprout_locomotion_velocity"
    with pytest.raises(ValueError):
        log_group("Mjlab-Piplus-Upright")
