"""The `-Contact` task (docs/mount_ball_contact) and the `-Camera` task (docs/ball_perception).

GPU-free: the configs load without a simulation; the contact and the camera geometry run on CPU.
"""

import math

import mujoco
import pytest
import torch

from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_camera_cfg as cam
from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_contact_cfg as bc

KINLATCH = (
    "Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter"
    "-RobotFit-KinLatch"
)
CONTACT = KINLATCH + "-Contact"
CAMERA = CONTACT + "-Camera"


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


@pytest.mark.parametrize("play", [False, True])
def test_camera_changes_only_the_ball_input(play: bool) -> None:
    a, b = _cfg(CONTACT, play), _cfg(CAMERA, play)
    for group in ("actor", "critic"):
        assert list(a.observations[group].terms) == list(b.observations[group].terms)
    old, new = a.observations["actor"].terms["ball_pos"], b.observations["actor"].terms["ball_pos"]
    assert new.func is cam.ball_pos_camera and new.noise is None
    assert new.params == old.params
    assert list(a.curriculum) == list(b.curriculum)
    assert list(a.rewards) == list(b.rewards)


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


def _head_pose(z: float = 0.6) -> torch.Tensor:
    return torch.tensor([[0.0, 0.0, z, 1.0, 0.0, 0.0, 0.0]])


def test_ipm_inverts_the_projection() -> None:
    head = _head_pose()
    yaw, pitch = torch.tensor([0.2]), torch.tensor([0.9])
    pos, rot = cam.camera_pose(head, yaw, pitch)
    ball = torch.tensor([[0.35, 0.05, 0.11]])
    u, v, depth = cam.to_pixels(pos, rot, ball.unsqueeze(1))
    assert depth.item() > 0
    point, down = cam.ipm(pos, rot, u[:, 0], v[:, 0], torch.tensor([0.11]))
    assert down.item()
    assert torch.allclose(point, ball, atol=1e-5)


def test_principal_point_is_the_forward_axis() -> None:
    pos, rot = cam.camera_pose(_head_pose(), torch.tensor([0.0]), torch.tensor([0.0]))
    u, v, _ = cam.to_pixels(pos, rot, (pos + rot[:, :, 0]).unsqueeze(1))
    assert u.item() == pytest.approx(cam.PRINCIPAL[0]) and v.item() == pytest.approx(
        cam.PRINCIPAL[1]
    )
    # Positive pitch looks down: a point below the forward axis moves to the image centre.
    _, rot_down = cam.camera_pose(_head_pose(), torch.tensor([0.0]), torch.tensor([0.5]))
    assert rot_down[0, 2, 0] < 0


def test_head_target_points_the_head_at_the_target() -> None:
    head = _head_pose()
    target = torch.tensor([[0.4, -0.2, 0.1]])
    yaw, pitch = cam.head_target(head, target)
    _, rot = cam.camera_pose(head, yaw, pitch)
    joint = head[:, :3] + torch.tensor(cam.HEAD_PITCH_JOINT)
    want = (target - joint) / (target - joint).norm()
    assert torch.allclose(rot[:, :, 0], want, atol=1e-5)
    # Straight down is beyond the pitch limit: the head stops at the limit.
    _, pitch = cam.head_target(head, torch.tensor([[0.0, 0.0, 0.0]]))
    assert pitch.item() == pytest.approx(cam.HEAD_PITCH_LIMIT[1])


def test_latency_fits_the_pending_slots() -> None:
    assert cam.LATENCY_RANGE[1] < cam.PENDING / cam.CAMERA_RATE_HZ
    assert math.isclose(1.0 / (cam.CAMERA_RATE_HZ * 0.02), 5.0)

