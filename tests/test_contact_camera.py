"""The `-Contact` task (docs/mount_ball_contact).

GPU-free: the configs load without a simulation; the contact runs on CPU.
"""

import mujoco
import pytest
import torch

from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_contact_cfg as bc

KINLATCH = (
    "Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter"
    "-RobotFit-KinLatch"
)
CONTACT = KINLATCH + "-Contact"


def _cfg(task: str, play: bool = False):
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401  (registers the tasks)

    return load_env_cfg(task, play=play)


@pytest.mark.parametrize("play", [False, True])
def test_contact_adds_only_the_ball_priority_and_the_ramp(play: bool) -> None:
    a, b = _cfg(KINLATCH, play), _cfg(CONTACT, play)
    for group in ("actor", "critic"):
        assert list(a.observations[group].terms) == list(b.observations[group].terms)
        for name, term in a.observations[group].terms.items():
            assert term.func is b.observations[group].terms[name].func, (group, name)
    assert list(a.rewards) == list(b.rewards)
    assert list(a.events) == list(b.events)
    assert list(a.terminations) == list(b.terminations)
    assert list(b.curriculum) == [*a.curriculum, "contact"]
    assert b.curriculum["contact"].params["ramp_iters"] == (0 if play else bc.CONTACT_RAMP_ITERS)
    spec = b.scene.entities["ball"].spec_fn()
    assert spec.geom("ball_geom").priority == bc.BALL_PRIORITY
    assert a.scene.entities["ball"].spec_fn().geom("ball_geom").priority == 0


def _contact_kb(solref: str) -> tuple[float, float]:
    """Stiffness and damping (efc_KBIP) of a ball resting on a plane, ball in priority."""
    xml = f"""<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
    <body pos="0 0 0.099"><freejoint/>
    <geom type="sphere" size="0.1" mass="0.4" priority="2" solref="{solref}"/></body>
    </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return float(d.efc_KBIP[0, 0]), float(d.efc_KBIP[0, 1])


@pytest.mark.parametrize("tc", [0.01, 0.02, 0.03])
def test_direct_solref_is_the_trained_contact(tc: float) -> None:
    k, b = bc.direct_solref(torch.tensor(tc))
    assert _contact_kb(f"{tc} 1") == pytest.approx(_contact_kb(f"{-float(k)} {-float(b)}"))


def test_ranges_hold_the_simulation_values() -> None:
    for (lo, hi), sim in zip(
        (bc.STIFFNESS_RANGE, bc.DAMPING_RANGE, bc.TORSIONAL_RANGE, bc.ROLLING_RANGE),
        (5000.0, 20.0, 0.01, 0.01),
    ):
        assert lo < sim < hi

