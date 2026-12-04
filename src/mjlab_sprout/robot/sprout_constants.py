"""Fauna Sprout robot for mjlab (docs/locomotion_sprout/locomotion_sprout.md).

The MJCF and meshes in ``sprout/`` are from Fauna-Robotics/fauna-lab, commit
2b22b3c7a5f67bb9c74bec8d7ddc3f6b5e8bd551, ``assets/robots/sprout`` (CC BY 4.0, see
``sprout/LICENSE``). Leave ``robot.xml`` unchanged: the loader removes the textures (not
vendored), paints the visual meshes dark gray as for the Pi Plus, and removes the XML torque
motors (mjlab adds the PD motors below).

Motor values: fauna-lab ``envs/configs/robots.py`` and ``packages/sprout-motor-params``
(Apache-2.0): one PD gain for all joints (kp 32.5, kd 1.0), a DC torque-speed curve per motor
size, the armature per motor size, and 1-2 physics steps of command delay.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

SPROUT_XML = Path(__file__).parent / "sprout" / "robot.xml"

VISUAL_RGBA = (0.2, 0.2, 0.2, 1.0)
"""Dark gray for the visual meshes, the color of the Pi Plus (mjlab_piplus VISUAL_RGBA)."""

KP = 32.5
KD = 1.0
DELAY_MIN_LAG = 1  # physics steps
DELAY_MAX_LAG = 2
# Draw the lag once per episode (fauna-lab DelayedDCMotor.reset): longer than any episode.
DELAY_UPDATE_PERIOD = 10**9  # physics steps

# Per motor size: effort limit (N m), stall torque (N m), no-load speed (rad/s), armature (kg m^2).
MOTORS = {
    "motor-xl": (30.0, 128.2, 15.4, 0.03875),
    "motor-l": (24.0, 105.12, 19.04, 0.024624),
    "motor-m": (30.0, 114.72, 15.72, 0.027),
    "motor-s": (18.0, 28.50, 37.48, 0.027),
    "motor-xs": (3.5, 4.5, 17.5, 0.027),
}
JOINT_MOTORS = {
    "waist_yaw_joint": "motor-l",
    ".*_hip_pitch_joint": "motor-xl",
    ".*_hip_roll_joint": "motor-xl",
    ".*_hip_yaw_joint": "motor-l",
    ".*_knee_joint": "motor-xl",
    ".*_ankle_joint": "motor-xl",
    "neck_yaw_joint": "motor-s",
    "neck_pitch_joint": "motor-xs",
    ".*_shoulder_pitch_joint": "motor-l",
    ".*_shoulder_roll_joint": "motor-m",
    ".*_shoulder_yaw_joint": "motor-m",
    ".*_elbow_joint": "motor-m",
    ".*_wrist_roll_joint": "motor-s",
    ".*_wrist_pitch_joint": "motor-xs",
    ".*_gripper_joint": "motor-xs",
}

# fauna-lab default pose (robots.py::SPROUT_CFG), root height 0.7 m.
HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.7),
    joint_pos={
        ".*_hip_pitch_joint": -0.06981317,
        ".*_hip_roll_joint": 0.0,
        ".*_hip_yaw_joint": 0.0,
        ".*_knee_joint": 0.122173048,
        ".*_ankle_joint": -0.034906585,
        "waist_yaw_joint": 0.0,
        ".*_shoulder_pitch_joint": 0.073303829,
        "left_shoulder_roll_joint": -1.420698011,
        "right_shoulder_roll_joint": 1.420698011,
        ".*_shoulder_yaw_joint": 0.212930169,
        "left_elbow_joint": -0.174532925,
        "right_elbow_joint": 0.174532925,
        ".*_wrist_roll_joint": 0.0,
        ".*_wrist_pitch_joint": 0.0,
        ".*_gripper_joint": 0.0,
        "neck_yaw_joint": 0.0,
        "neck_pitch_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)


def get_sprout_spec() -> mujoco.MjSpec:
    """Sprout MJCF: no textures (visual meshes dark gray), no XML torque motors."""
    spec = mujoco.MjSpec.from_file(str(SPROUT_XML))
    for texture in list(spec.textures):
        spec.delete(texture)
    for material in spec.materials:
        material.textures = [""] * len(material.textures)
    spec.material("visualgeom").rgba = VISUAL_RGBA
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    return spec


def sprout_actuators(fixed_delay: bool = False) -> tuple[DcMotorActuatorCfg, ...]:
    """One DC motor group per motor size, PD gains of fauna-lab.

    `fixed_delay`: 1 physics step of command delay, the play setting of fauna-lab."""
    groups: dict[str, list[str]] = {}
    for joints, motor in JOINT_MOTORS.items():
        groups.setdefault(motor, []).append(joints)
    actuators = []
    for motor, joints in groups.items():
        effort, stall, speed, armature = MOTORS[motor]
        actuators.append(
            DcMotorActuatorCfg(
                target_names_expr=tuple(joints),
                stiffness=KP,
                damping=KD,
                effort_limit=effort,
                saturation_effort=stall,
                velocity_limit=speed,
                armature=armature,
                delay_min_lag=DELAY_MIN_LAG,
                delay_max_lag=DELAY_MIN_LAG if fixed_delay else DELAY_MAX_LAG,
                delay_update_period=DELAY_UPDATE_PERIOD,
                delay_per_env_phase=False,
            )
        )
    return tuple(actuators)


def get_sprout_robot_cfg(play: bool = False) -> EntityCfg:
    """Sprout entity: all 27 joints actuated, collision geoms of the MJCF (floor only)."""
    return EntityCfg(
        init_state=HOME_KEYFRAME,
        spec_fn=get_sprout_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=sprout_actuators(fixed_delay=play), soft_joint_pos_limit_factor=0.9
        ),
    )
