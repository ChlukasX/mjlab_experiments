"""Checks for Mjlab-Piplus-Locomotion-Amp and the mjlab_amp motion pipeline."""

import pickle
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mjlab.envs import ManagerBasedRlEnv

from mjlab_amp.discriminator import Discriminator
from mjlab_amp.motion import MirrorAugmentation, MotionFile, MotionLoader
from mjlab_piplus.robot.piplus_constants import get_spec_with_arms
from mjlab_piplus.tasks.locomotion_amp.piplus_locomotion_amp_env_cfg import (
    CLIP_JOINT_NAMES,
    MOTION_DIR,
    clip_to_model,
    piplus_locomotion_amp_env_cfg,
    piplus_mirror_map,
)


def test_clip_joint_order_is_robot_order() -> None:
    """The clips store joints in qpos order of the arms model."""
    spec = get_spec_with_arms()
    hinges = [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    assert tuple(hinges) == CLIP_JOINT_NAMES


def test_mirror_twice_is_identity() -> None:
    """Mirror map is an involution with sign -1 on every joint."""
    index_map, sign_map = piplus_mirror_map()
    mirror = MirrorAugmentation(index_map=tuple(index_map), sign_map=tuple(sign_map))
    rng = np.random.default_rng(0)
    clip = MotionFile(
        fps=30.0,
        root_pos=rng.normal(size=(5, 3)),
        root_rot=[np.array([0.0, 0.0, 0.0, 1.0])] * 5,
        dof_pos=rng.normal(size=(5, len(CLIP_JOINT_NAMES))),
    )
    once = mirror.apply(clip)
    right = CLIP_JOINT_NAMES.index("r_hip_roll_joint")
    left = CLIP_JOINT_NAMES.index("l_hip_roll_joint")
    np.testing.assert_allclose(once.dof_pos[:, left], -clip.dof_pos[:, right])
    np.testing.assert_allclose(mirror.apply(once).dof_pos, clip.dof_pos)


@pytest.mark.skipif(not Path(MOTION_DIR).exists(), reason="run scripts/make_amp_motions.py")
def test_motion_loader_feature_size() -> None:
    """Expert samples have the layout of the amp group: 20 pos, 20 vel, lin vel, gravity."""
    steps = 3
    loader = MotionLoader(
        dataset_root=MOTION_DIR,
        simulation_dt=0.02,
        speed_factor=1.0,
        num_amp_obs_steps=steps,
        include_base_lin_vel=True,
        include_base_ang_vel=False,
        include_projected_gravity=True,
    )
    batch = next(loader.feed_forward_generator(num_mini_batch=1, mini_batch_size=8))
    assert batch.shape == (8, steps * (2 * len(CLIP_JOINT_NAMES) + 3 + 3))
    assert batch.isfinite().all()


def test_clip_to_model_keeps_arm_pose() -> None:
    """A clip pose on the pi_mjlab model (identity shoulder roll frames) equals the mapped pose."""
    rng = np.random.default_rng(1)
    q_clip = rng.uniform(-0.5, 0.5, size=(1, len(CLIP_JOINT_NAMES)))
    clip = MotionFile(
        fps=30.0,
        root_pos=np.zeros((1, 3)),
        root_rot=[np.array([0.0, 0.0, 0.0, 1.0])],
        dof_pos=q_clip,
    )
    ours = get_spec_with_arms()
    theirs = get_spec_with_arms()
    for side in ("r", "l"):
        body = theirs.body(f"{side}_shoulder_roll_link")
        body.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT  # the XML euler wins otherwise
        body.quat = [1.0, 0.0, 0.0, 0.0]

    def arm_points(spec: mujoco.MjSpec, q: np.ndarray) -> np.ndarray:
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[7:] = q
        mujoco.mj_kinematics(model, data)
        names = [f"{s}_{b}" for s in ("r", "l") for b in ("upper_arm_link", "elbow_link")]
        return np.stack([data.body(n).xpos for n in names])

    np.testing.assert_allclose(
        arm_points(ours, clip_to_model(clip).dof_pos[0]), arm_points(theirs, q_clip[0]), atol=1e-6
    )


def test_amp_group_matches_robot_state() -> None:
    """The env's amp group has the layout the motion loader builds for the expert samples."""
    cfg = piplus_locomotion_amp_env_cfg()
    cfg.scene.num_envs = 2
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        env.step(0.3 * torch.randn(2, env.action_manager.total_action_dim))
        amp = env.observation_manager.compute()["amp"]
        robot = env.scene["robot"]
        ids = [robot.joint_names.index(n) for n in CLIP_JOINT_NAMES]
        data = robot.data
        expected = torch.cat(
            [
                data.joint_pos[:, ids] - data.default_joint_pos[:, ids],
                data.joint_vel[:, ids],
                data.root_link_lin_vel_b,
                data.projected_gravity_b,
            ],
            dim=-1,
        )
        assert amp.shape == (2, 2 * len(CLIP_JOINT_NAMES) + 6)
        torch.testing.assert_close(amp, expected)
    finally:
        env.close()


def test_mirror_matches_forward_kinematics() -> None:
    """Mirrored joint values put each body at the y-negated position of its partner body."""
    index_map, sign_map = piplus_mirror_map()
    model = get_spec_with_arms().compile()
    data = mujoco.MjData(model)
    q = np.random.default_rng(2).uniform(-0.4, 0.4, size=len(CLIP_JOINT_NAMES))

    def body_pos(joints: np.ndarray) -> dict[str, np.ndarray]:
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0
        data.qpos[7:] = joints
        mujoco.mj_kinematics(model, data)
        return {model.body(i).name: data.xpos[i].copy() for i in range(1, model.nbody)}

    # Only the limb bodies move with the joints. A central body (camera_link) is 5 mm off y = 0
    # in the model itself, which the mirror cannot change.
    swap = {"r_": "l_", "l_": "r_"}
    plain = body_pos(q)
    mirrored = body_pos(q[index_map] * np.asarray(sign_map))
    limbs = [n for n in plain if n[:2] in swap]
    assert len(limbs) >= 2 * 10
    for name in limbs:
        partner = swap[name[:2]] + name[2:]
        np.testing.assert_allclose(mirrored[partner], plain[name] * [1.0, -1.0, 1.0], atol=1e-3)


def test_mirror_twice_keeps_root() -> None:
    """Mirror applied twice restores the root position and rotation."""
    index_map, sign_map = piplus_mirror_map()
    mirror = MirrorAugmentation(index_map=tuple(index_map), sign_map=tuple(sign_map))
    rng = np.random.default_rng(3)
    quats = rng.normal(size=(4, 4))
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    clip = MotionFile(
        fps=30.0,
        root_pos=rng.normal(size=(4, 3)),
        root_rot=list(quats),
        dof_pos=rng.normal(size=(4, len(CLIP_JOINT_NAMES))),
    )
    twice = mirror.apply(mirror.apply(clip))
    np.testing.assert_allclose(twice.root_pos, clip.root_pos)
    for a, b in zip(twice.root_rot, clip.root_rot):
        assert np.isclose(abs(np.dot(a, b)), 1.0)


def test_discriminator_reward_and_state_roundtrip() -> None:
    """BCE reward is scale * softplus(logit) >= 0; a state_dict load gives the same reward."""

    def make() -> Discriminator:
        return Discriminator(
            input_dim=6,
            hidden_layer_sizes=[8],
            reward_scale=2.0,
            loss_type="bce",
            empirical_normalization=True,
        )

    torch.manual_seed(0)
    disc = make()
    x = torch.randn(16, 6) * 3.0 + 1.0
    disc.update_normalization(x)
    disc.eval()
    reward = disc.predict_reward(x)
    with torch.no_grad():
        logits = disc(x).squeeze(-1)
    torch.testing.assert_close(reward, 2.0 * F.softplus(logits))
    assert (reward >= 0).all()
    fresh = make()
    fresh.load_state_dict(disc.state_dict())
    fresh.eval()
    torch.testing.assert_close(fresh.predict_reward(x), reward)


def test_motion_loader_errors(tmp_path: Path) -> None:
    """Missing dir, empty dir, wrong extension, and a 1-frame clip give clear errors."""

    def load(root: Path) -> MotionLoader:
        return MotionLoader(dataset_root=root, simulation_dt=0.02, speed_factor=1.0)

    with pytest.raises(FileNotFoundError):
        load(tmp_path / "missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        load(tmp_path / "empty")
    (tmp_path / "clip.txt").write_text("x")
    with pytest.raises(ValueError):
        load(tmp_path / "clip.txt")
    short = tmp_path / "short.pkl"
    clip = {
        "fps": 30.0,
        "root_pos": np.zeros((1, 3)),
        "root_rot": [np.array([0.0, 0.0, 0.0, 1.0])],
        "dof_pos": np.zeros((1, len(CLIP_JOINT_NAMES))),
    }
    short.write_bytes(pickle.dumps(clip))
    with pytest.raises(ValueError, match="short.pkl"):
        load(short)
