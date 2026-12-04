"""Sprout standing and walking tasks (docs/locomotion_sprout/locomotion_sprout.md).

``Mjlab-Sprout-Stand-Upright``: stand in the default pose under pushes.
``Mjlab-Sprout-Locomotion-Velocity``: velocity-tracked walking, a port of fauna-lab
``Sprout-Walk-Env-v0`` (commit 2b22b3c7a5f67bb9c74bec8d7ddc3f6b5e8bd551, Apache-2.0) to mjlab
with plain PPO. The actor observations, the action, the command ranges, the main reward terms
and their weights follow fauna-lab ``envs/configs/core``. The design doc lists what is not
ported and where mjlab differs.
"""

import math

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.scene import SceneCfg
from mjlab.sensor.contact_sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import illegal_contact
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from mjlab_sprout.naming import log_group
from mjlab_sprout.robot.sprout_constants import get_sprout_robot_cfg

SIM_TIMESTEP = 0.005  # fauna-lab BASE_SIM_DT
DECIMATION = 4  # 50 Hz control, fauna-lab BASE_DECIMATION
EPISODE_LENGTH_S = 20.0
PLAY_EPISODE_LENGTH_S = 1e9
# Not the repository defaults (200, 100): the mesh collision geoms of all links need many
# constraint rows. Seen: 418 per env at 16 envs, 668 at 4096 envs (spr1 overflowed at 600 and
# stopped on NaN observations). About 2x margin on the largest value.
NJMAX = 1500
NCONMAX = 300

ACTION_SCALE = 0.25
RAW_ACTION_CLIP = 10.0  # rule S9; 10 x 0.25 = 2.5 rad around the default pose
ACTOR_HISTORY = 6  # fauna-lab n_history
HIDDEN_DIMS = (512, 256, 128)
UPRIGHT_ITERATIONS = 1_500
LOCOMOTION_ITERATIONS = 20_000  # fauna-lab walk.yaml num_iterations

VEL_CMD = "base_velocity"
FOOT_SENSOR = "feet_ground_contact"
BODY_SENSOR = "body_ground_contact"
# fauna-lab joint groups of the deviation penalties.
TIGHT_JOINTS = (
    r"(.*knee.*|.*hip.*|.*shoulder.*|.*waist.*|.*neck.*|.*elbow.*|.*wrist.*|.*gripper.*|.*ankle.*)"
)
# Sample an observation lag once per episode (fauna-lab reset_delayed_obs_buffers): larger than
# any episode in control steps.
ONCE_PER_EPISODE = 10**9


def joint_deviation_l1(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Sum of |joint position - default| over the selected joints (rad). Use a negative weight."""
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    return torch.sum(
        torch.abs(asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]), dim=1
    )


def track_lin_vel_xy_exp(env: ManagerBasedRlEnv, std: float, command_name: str) -> torch.Tensor:
    """exp(-|v_xy command - v_xy base|^2 / std^2), base frame, xy only (fauna-lab). In [0, 1]."""
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_lin_vel_b
    return torch.exp(-torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1) / std**2)


def track_ang_vel_z_exp(env: ManagerBasedRlEnv, std: float, command_name: str) -> torch.Tensor:
    """exp(-(yaw rate command - yaw rate)^2 / std^2), yaw only (fauna-lab). In [0, 1]."""
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_ang_vel_b
    return torch.exp(-torch.square(command[:, 2] - actual[:, 2]) / std**2)


def feet_air_time_positive_biped(
    env: ManagerBasedRlEnv, sensor_name: str, command_name: str, threshold: float
) -> torch.Tensor:
    """Isaac Lab biped air time (s): in single stance, min over the feet of the time in the
    current mode (air or contact), capped at threshold; 0 for an xy command below 0.1 m/s."""
    data = env.scene[sensor_name].data
    in_contact = data.current_contact_time > 0.0
    in_mode_time = torch.where(in_contact, data.current_contact_time, data.current_air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance[:, None], in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    command = env.command_manager.get_command(command_name)
    return reward * (torch.norm(command[:, :2], dim=1) > 0.1)


def ang_vel_xy_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Squared roll and pitch rate of the base (rad^2/s^2). Use a negative weight."""
    return torch.sum(torch.square(env.scene["robot"].data.root_link_ang_vel_b[:, :2]), dim=1)


def actor_terms(command: bool) -> dict[str, ObservationTermCfg]:
    """fauna-lab policy terms: noise, a 0-1 step delay drawn once per episode (also in play)."""

    def term(func, noise: float, **params) -> ObservationTermCfg:
        return ObservationTermCfg(
            func=func,
            params=params,
            noise=Unoise(n_min=-noise, n_max=noise),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_update_period=ONCE_PER_EPISODE,
            delay_per_env_phase=False,
        )

    terms = {}
    if command:
        terms["velocity_commands"] = ObservationTermCfg(
            func=envs_mdp.generated_commands, params={"command_name": VEL_CMD}
        )
    terms |= {
        "base_ang_vel": term(envs_mdp.base_ang_vel, 0.2),
        "projected_gravity": term(envs_mdp.projected_gravity, 0.05),
        "joint_pos": term(envs_mdp.joint_pos_rel, 0.01),
        "joint_vel": term(envs_mdp.joint_vel_rel, 1.0),
        "actions": ObservationTermCfg(func=envs_mdp.last_action),
    }
    return terms


def observations(play: bool, command: bool) -> dict[str, ObservationGroupCfg]:
    """Actor: noisy, delayed, 6 steps of history. Critic: the terms without noise and delay,
    plus base_lin_vel."""
    critic = {
        name: ObservationTermCfg(func=t.func, params=t.params)
        for name, t in actor_terms(command).items()
    }
    critic["base_lin_vel"] = ObservationTermCfg(func=envs_mdp.base_lin_vel)
    return {
        "actor": ObservationGroupCfg(
            terms=actor_terms(command),
            enable_corruption=not play,
            history_length=ACTOR_HISTORY,
        ),
        "critic": ObservationGroupCfg(terms=critic, enable_corruption=False),
    }


def contact_sensors() -> tuple[ContactSensorCfg, ...]:
    """Feet on the floor (air time) and pelvis, hip, femur on the floor (termination)."""
    return (
        ContactSensorCfg(
            name=FOOT_SENSOR,
            primary=ContactMatch(
                mode="subtree", pattern=r"^(left|right)_foot_link$", entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
        ),
        ContactSensorCfg(
            name=BODY_SENSOR,
            primary=ContactMatch(
                mode="body", pattern=r"^(pelvis_link|.*_hip_link|.*_femur_.*_link)$", entity="robot"
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found",),
            reduce="netforce",
            num_slots=1,
        ),
    )


def base_events() -> dict[str, EventTermCfg]:
    """Reset to the default pose at a random yaw; fauna-lab push every 10-15 s."""
    robot = SceneEntityCfg("robot")
    return {
        "reset_scene_to_default": EventTermCfg(func=envs_mdp.reset_scene_to_default, mode="reset"),
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-math.pi, math.pi)},
                "velocity_range": {},
                "asset_cfg": robot,
            },
        ),
        "push": EventTermCfg(
            func=envs_mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(10.0, 15.0),
            params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}, "asset_cfg": robot},
        ),
    }


def base_env_cfg(play: bool, command: bool) -> ManagerBasedRlEnvCfg:
    """Scene, observations, action, terminations and events that both tasks share."""
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": get_sprout_robot_cfg(play=play)},
            sensors=contact_sensors(),
            num_envs=1,
        ),
        observations=observations(play, command),
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=(".*",),
                scale=ACTION_SCALE,
                use_default_offset=True,
            )
        },
        rewards={},
        terminations={
            "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
            "base_contact": TerminationTermCfg(
                func=illegal_contact, params={"sensor_name": BODY_SENSOR}
            ),
        },
        events=base_events(),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="torso_link",
            distance=3.0,
            elevation=-15.0,
            azimuth=90.0,
        ),
        sim=SimulationCfg(mujoco=MujocoCfg(timestep=SIM_TIMESTEP), njmax=NJMAX, nconmax=NCONMAX),
        decimation=DECIMATION,
        episode_length_s=EPISODE_LENGTH_S if not play else PLAY_EPISODE_LENGTH_S,
    )


def regularization_rewards() -> dict[str, RewardTermCfg]:
    """fauna-lab regularization terms with their Sprout weights."""
    return {
        "dof_torques_l2": RewardTermCfg(func=envs_mdp.joint_torques_l2, weight=-0.0002),
        "dof_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-2.5e-7),
        "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.05),
        "dof_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-50.0),
        "hip_deviation_l1": RewardTermCfg(
            func=joint_deviation_l1,
            weight=-0.5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*hip_roll.*",))},
        ),
        "tight_deviation_l1": RewardTermCfg(
            func=joint_deviation_l1,
            weight=-0.2,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(TIGHT_JOINTS,))},
        ),
        "loose_deviation_l1": RewardTermCfg(
            func=joint_deviation_l1,
            weight=-0.01,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r".*ankle.*",))},
        ),
        "flat_orientation_l2": RewardTermCfg(func=envs_mdp.flat_orientation_l2, weight=-1.0),
        "ang_vel_xy_l2": RewardTermCfg(func=ang_vel_xy_l2, weight=-0.2),
        "alive": RewardTermCfg(func=envs_mdp.is_alive, weight=1.0),
        "termination_penalty": RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0),
    }


def sprout_upright_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Stand in the default pose under pushes: the regularization terms only."""
    cfg = base_env_cfg(play, command=False)
    cfg.rewards = regularization_rewards()
    return cfg


def sprout_locomotion_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Velocity-tracked walking (fauna-lab Sprout-Walk-Env-v0 commands and rewards)."""
    cfg = base_env_cfg(play, command=True)
    commands: dict[str, CommandTermCfg] = {
        VEL_CMD: UniformVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(10.0, 10.0),
            rel_standing_envs=0.02,
            rel_heading_envs=0.5,
            heading_command=True,
            heading_control_stiffness=0.75,
            ranges=UniformVelocityCommandCfg.Ranges(
                lin_vel_x=(-0.75, 1.25),
                lin_vel_y=(-0.75, 0.75),
                ang_vel_z=(-1.25, 1.25),
                heading=(-math.pi, math.pi),
            ),
        )
    }
    cfg.commands = commands
    cfg.rewards = {
        "track_lin_vel_xy_exp": RewardTermCfg(
            func=track_lin_vel_xy_exp,
            weight=2.0,
            params={"std": math.sqrt(0.25), "command_name": VEL_CMD},
        ),
        "track_ang_vel_z_exp": RewardTermCfg(
            func=track_ang_vel_z_exp,
            weight=1.5,
            params={"std": math.sqrt(0.25), "command_name": VEL_CMD},
        ),
        "feet_air_time": RewardTermCfg(
            func=feet_air_time_positive_biped,
            weight=0.5,
            params={"sensor_name": FOOT_SENSOR, "command_name": VEL_CMD, "threshold": 0.6},
        ),
        **regularization_rewards(),
    }
    return cfg


def sprout_ppo_runner_cfg(task_id: str, max_iterations: int) -> RslRlOnPolicyRunnerCfg:
    """PPO with elu MLPs (512-256-128), adaptive KL schedule, 24 steps per env."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=HIDDEN_DIMS,
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(hidden_dims=HIDDEN_DIMS, activation="elu", obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=log_group(task_id),
        save_interval=50,
        num_steps_per_env=24,
        max_iterations=max_iterations,
        clip_actions=RAW_ACTION_CLIP,
    )
