"""Piplus locomotion with arms and an AMP style reward (docs/locomotion_amp/locomotion_amp.md).

Base: Mjlab-Piplus-Locomotion-Arms (same robot, observations, actions, rewards, events). Adds the
observation group ``amp`` for the discriminator and the AMP runner of ``mjlab_amp``. The
reference motions are the Pi Plus retargets of LAFAN1 walk/run clips and two walk-in-place
clips of bit-bots/pi_mjlab (``scripts/make_amp_motions.py``).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_amp import AmpDiscriminatorCfg, AmpOnPolicyRunnerCfg, AmpPpoAlgorithmCfg
from mjlab_amp.motion import MotionFile
from mjlab_piplus.common.env_parts import ppo_runner_cfg
from mjlab_piplus.naming import log_group
from mjlab_piplus.tasks.locomotion_arms.piplus_locomotion_arms_env_cfg import (
    piplus_locomotion_arms_env_cfg,
)

TASK_ID = "Mjlab-Piplus-Locomotion-Amp"
HIDDEN_DIMS = (256, 128)
MAX_ITERATIONS = 10_000
# Rule S9: bounded raw actions (same bound as the MountMin family).
RAW_ACTION_CLIP = 7.0

MOTION_DIR = "data/motions/piplus_lafan_walk_run_v3_inplace"
# Sampling weight per clip in sorted file order: 7 LAFAN1 clips, then the 2 walk-in-place
# clips (weight 0.4 gives them about a quarter of the data; pi_mjlab value).
MOTION_WEIGHTS = [1.0] * 7 + [0.4, 0.4]
# style weight w: reward = (1 - w) * task + w * dt * style. pi_mjlab value.
STYLE_REWARD_WEIGHT = 0.5

# Joint order of the clips: the 20 hinge joints of piplus.xml with arms (MuJoCo qpos order).
CLIP_JOINT_NAMES = (
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_upper_arm_joint",
    "r_elbow_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_upper_arm_joint",
    "l_elbow_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_thigh_joint",
    "r_calf_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_thigh_joint",
    "l_calf_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
)


# piplus.xml of this repository rotates the shoulder roll bodies about the joint axis (x):
# r -0.3 rad, l +0.3 rad. The clips were retargeted to the pi_mjlab model without this
# rotation. Same arm pose: q_here = q_clip + offset. The offset is antisymmetric, so it
# commutes with the mirror.
SHOULDER_ROLL_OFFSET = {"r_shoulder_roll_joint": 0.3, "l_shoulder_roll_joint": -0.3}


def clip_to_model(clip: MotionFile) -> MotionFile:
    """Map clip joint values of the pi_mjlab model onto this repository's arms model (rad)."""
    dof_pos = clip.dof_pos.copy()
    for name, offset in SHOULDER_ROLL_OFFSET.items():
        dof_pos[:, CLIP_JOINT_NAMES.index(name)] += offset
    return dataclasses.replace(clip, dof_pos=dof_pos)


def piplus_mirror_map() -> tuple[list[int], list[float]]:
    """Left/right mirror of a clip: swap r_X and l_X, negate every joint value.

    piplus.xml mirrors each joint axis between the sides, so every mirrored value changes sign
    (pi_mjlab verified this by forward kinematics).
    """
    names = list(CLIP_JOINT_NAMES)
    index_map = [names.index(("l_" if n.startswith("r_") else "r_") + n[2:]) for n in names]
    return index_map, [-1.0] * len(names)


def amp_obs_group() -> ObservationGroupCfg:
    """Discriminator features; term order must be joint_pos, joint_vel, base_lin_vel, gravity."""
    joints = SceneEntityCfg("robot", joint_names=CLIP_JOINT_NAMES, preserve_order=True)
    return ObservationGroupCfg(
        terms={
            "joint_pos": ObservationTermCfg(
                func=envs_mdp.joint_pos_rel, params={"asset_cfg": joints}
            ),
            "joint_vel": ObservationTermCfg(
                func=envs_mdp.joint_vel_rel, params={"asset_cfg": joints}
            ),
            # Discriminator only (privileged, like the critic). The actor does not read it.
            "base_lin_vel": ObservationTermCfg(func=envs_mdp.base_lin_vel),
            "projected_gravity": ObservationTermCfg(func=envs_mdp.projected_gravity),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


def piplus_locomotion_amp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Locomotion-Arms env with the ``amp`` observation group."""
    cfg = piplus_locomotion_arms_env_cfg(play=play)
    cfg.observations["amp"] = amp_obs_group()
    return cfg


def piplus_locomotion_amp_ppo_runner_cfg() -> AmpOnPolicyRunnerCfg:
    """AMP runner: Locomotion-Arms PPO settings plus discriminator and motion data."""
    index_map, sign_map = piplus_mirror_map()
    base = ppo_runner_cfg(log_group(TASK_ID), HIDDEN_DIMS, MAX_ITERATIONS)
    algorithm = dataclasses.asdict(base.algorithm)
    algorithm.pop("class_name")
    return AmpOnPolicyRunnerCfg(
        actor=base.actor,
        critic=base.critic,
        algorithm=AmpPpoAlgorithmCfg(**algorithm),
        discriminator=AmpDiscriminatorCfg(hidden_layer_sizes=(256, 128), loss_type="bce"),
        experiment_name=log_group(TASK_ID),
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=MAX_ITERATIONS,
        clip_actions=RAW_ACTION_CLIP,
        dataset_root=MOTION_DIR,
        dataset_weights=MOTION_WEIGHTS,
        dataset_transform=f"{__name__}:clip_to_model",
        dataset_augmentations=[
            {"name": "mirror", "index_map": index_map, "sign_map": sign_map},
            {"name": "speed", "percent": 10.0},
            {"name": "speed", "percent": -10.0},
            {"name": "speed", "percent": 20.0},
            {"name": "speed", "percent": -20.0},
        ],
        style_reward_weight=STYLE_REWARD_WEIGHT,
    )
