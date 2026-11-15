"""The `-RobotFit` task (docs/mount_robot_fit): the leg actuators, the arm geometry, one event and
the function of `torque_demand` differ from `-ComCenter`.

GPU-free: the configs and the spec load without a simulation.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from mjlab.actuator.dc_actuator import DcMotorActuatorCfg, dc_motor_clip

from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_robotfit_cfg as rf

PREFIX = "Mjlab-Piplus-"
COMCENTER = PREFIX + "Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter"
ROBOTFIT = COMCENTER + "-RobotFit"


def _cfg(task: str, play: bool = False):
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401  (registers the tasks)

    return load_env_cfg(task, play=play)


def _legs(cfg):
    acts = cfg.scene.entities["robot"].articulation.actuators
    return next(a for a in acts if any("hip_pitch" in e for e in a.target_names_expr))


@pytest.mark.parametrize("play", [False, True])
def test_only_the_robot_model_and_torque_demand_differ(play: bool) -> None:
    a, b = _cfg(COMCENTER, play), _cfg(ROBOTFIT, play)
    for group in ("actor", "critic"):
        assert list(a.observations[group].terms) == list(b.observations[group].terms)
    assert list(a.rewards) == list(b.rewards)
    for k in a.rewards:
        assert a.rewards[k].weight == b.rewards[k].weight, k
        same = a.rewards[k].func is b.rewards[k].func
        assert same == (k != "torque_demand"), k
    assert b.rewards["torque_demand"].func is rf.torque_demand_motor
    assert list(b.events) == list(a.events) + ["motor_curve"]
    assert list(a.terminations) == list(b.terminations)
    assert list(a.curriculum) == list(b.curriculum)
    assert a.actions["joint_pos"].clip == b.actions["joint_pos"].clip


@pytest.mark.parametrize("play", [False, True])
def test_leg_actuators_are_dc_motors_with_the_base_lag(play: bool) -> None:
    old, new = _legs(_cfg(COMCENTER, play)), _legs(_cfg(ROBOTFIT, play))
    assert isinstance(new, DcMotorActuatorCfg)
    assert new.target_names_expr == old.target_names_expr
    assert (new.delay_min_lag, new.delay_max_lag) == (old.delay_min_lag, old.delay_max_lag)
    assert (new.stiffness, new.damping, new.effort_limit) == (rf.LEG_KP, rf.LEG_KD, 20.0)
    assert not isinstance(_legs(_cfg(COMCENTER, play)), DcMotorActuatorCfg)  # base not mutated


def _models():
    base = _cfg(COMCENTER).scene.entities["robot"].spec_fn
    return base().compile(), rf.robotfit_spec(base).compile()


def test_spec_has_the_stack_arm_geometry_and_no_xml_leg_actuators() -> None:
    old, new = _models()
    for side in ("r", "l"):
        assert new.body(f"{side}_shoulder_roll_link").quat == pytest.approx([1, 0, 0, 0])
        assert old.body(f"{side}_shoulder_roll_link").quat[0] < 0.99  # turned in the XML
        lo, hi = rf.STACK_HIP_ROLL_RANGE[side]
        assert new.joint(f"{side}_hip_roll_joint").range == pytest.approx([lo, hi])
    names = [new.actuator(i).name for i in range(new.nu)]
    assert not any(f"_{link}" in n for n in names for link in rf.LEG_LINKS)
    assert len(names) == 8  # the arm actuators stay
    # The replaced XML leg actuators had the gains and the force limit of the DC motors.
    hip = old.actuator("r_hip_pitch")
    assert hip.gainprm[0] == pytest.approx(rf.LEG_KP)
    assert -hip.biasprm[2] == pytest.approx(rf.LEG_KD)
    assert hip.forcerange[1] == pytest.approx(rf.LEG_EFFORT_LIMIT)


def test_curve_matches_the_brief() -> None:
    # Delivered torque at a large driving demand (brief: 15-16, 10, 5.5, 2.5, 1 Nm).
    speed = torch.tensor([3.0, 4.75, 5.75, 6.75, 7.75])
    full = dc_motor_clip(
        torch.full_like(speed, 100.0),
        torch.tensor(rf.MOTOR_STALL),
        torch.tensor(rf.MOTOR_ZERO_SPEED),
        torch.tensor(rf.LEG_EFFORT_LIMIT),
        speed,
    )
    assert full.tolist() == pytest.approx([15.5, 10.1, 7.0, 3.9, 0.8], abs=0.1)
    # Braking (torque against the motion) is not limited by the speed.
    brake = dc_motor_clip(
        torch.tensor([-100.0]),
        torch.tensor(rf.MOTOR_STALL),
        torch.tensor(rf.MOTOR_ZERO_SPEED),
        torch.tensor(rf.LEG_EFFORT_LIMIT),
        torch.tensor([7.0]),
    )
    assert brake.item() == pytest.approx(-rf.LEG_EFFORT_LIMIT)


def test_motor_curve_scales_each_env_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    act = SimpleNamespace(
        saturation_effort=torch.zeros(4, 12), velocity_limit_motor=torch.zeros(4, 12)
    )
    keep = act.saturation_effort
    monkeypatch.setattr(rf, "_leg_motors", lambda env: [act])
    rf.motor_curve(SimpleNamespace(num_envs=4, device="cpu"), None, rf.MOTOR_CURVE_SCALE)
    assert act.saturation_effort is keep  # the control law holds this tensor
    s = act.saturation_effort[:, 0] / rf.MOTOR_STALL
    assert torch.allclose(act.velocity_limit_motor[:, 0] / rf.MOTOR_ZERO_SPEED, s)
    assert ((s >= 0.9) & (s <= 1.1)).all()
    assert torch.allclose(act.saturation_effort, act.saturation_effort[:, :1].expand(-1, 12))
    assert not math.isclose(float(s.min()), float(s.max()))
