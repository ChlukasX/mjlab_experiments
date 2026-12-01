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


CONTACT_GATE = CAMERA + "-CGate"


@pytest.mark.parametrize("play", [False, True])
def test_contact_gate_changes_only_the_contact_term(play: bool) -> None:
    from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_contactgate_cfg as cg

    a, b = _cfg(CAMERA, play), _cfg(CONTACT_GATE, play)
    for group in ("actor", "critic"):
        assert list(a.observations[group].terms) == list(b.observations[group].terms)
    assert list(a.rewards) == list(b.rewards)
    assert list(a.events) == list(b.events)
    assert list(a.curriculum) == list(b.curriculum)
    func = b.curriculum["contact"].func
    assert func is (bc.contact_ramp if play else cg.contact_gate)


def test_contact_gate_levels() -> None:
    from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_contactgate_cfg as cg

    nxt, t, top = cg.next_contact_level, cg.COM_GATE_SHARE, len(cg.CONTACT_GATE_LEVELS) - 1
    long = 10_000.0
    assert nxt(0, 8, long, long, t) == 1  # up on the threshold
    assert nxt(0, 8, cg.GATE_MIN_ITERS - 1, long, t) == 0  # waits at the level
    assert nxt(top, 8, long, long, 1.0) == top  # the last level stays
    assert nxt(5, 8, long, long, 0.5 * t) == 4  # down below the factor
    assert nxt(5, 8, long, long, cg.GATE_DOWN_FACTOR * t) == 5  # hold between
    assert nxt(5, 8, cg.GATE_HOLD_ITERS - 1, long, 0.0) == 5  # down waits at the level
    assert nxt(5, 3, long, cg.MIN_ITERS - 1, 0.0) == 5  # down waits after a stage advance
    assert nxt(0, 8, long, long, 0.0) == 0  # never below 0
    assert nxt(0, 0, long, long, cg.THRESHOLD[0]) == 1  # earlier stages: their threshold
    assert cg.CONTACT_GATE_LEVELS[0] == 0.0 and cg.CONTACT_GATE_LEVELS[-1] == 1.0


def test_contact_gate_writes_the_split_contact() -> None:
    from types import SimpleNamespace

    from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_contactgate_cfg as cg

    n, tc = 8, 0.02
    model = SimpleNamespace(
        geom_solref=torch.tensor([[tc, 1.0]]).repeat(n, 1, 1),
        geom_friction=torch.tensor([[0.6, 0.01, 0.001]]).repeat(n, 1, 1),
    )
    ball = SimpleNamespace(indexing=SimpleNamespace(geom_ids=[0]), geom_names=["ball_geom"])
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        sim=SimpleNamespace(model=model),
        scene={"ball": ball},
        common_step_counter=0,
        _cur_stage=8,
        _cur_t0=0,
        _cur_share=0.0,
    )
    out = cg.contact_gate(env, None, SimpleNamespace(name="ball"), start_level=5)
    assert float(out["contact_gate"]) == 0.5
    k0, b0 = bc.direct_solref(torch.tensor(tc))
    target = env._cgate_target
    assert torch.allclose(-model.geom_solref[:, 0, 0], target[:, 0])  # stiffness: draw
    assert torch.allclose(model.geom_friction[:, 0, 1], target[:, 2])  # torsional: draw
    assert torch.allclose(-model.geom_solref[:, 0, 1], b0 + 0.5 * (target[:, 1] - b0))
    roll = bc.TRAINED_ROLLING + 0.5 * (target[:, 3] - bc.TRAINED_ROLLING)
    assert torch.allclose(model.geom_friction[:, 0, 2], roll)


def test_contact_gate_damping_range_and_hold() -> None:
    from types import SimpleNamespace

    from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_contactgate_cfg as cg

    n = 8
    model = SimpleNamespace(
        geom_solref=torch.tensor([[0.02, 1.0]]).repeat(n, 1, 1),
        geom_friction=torch.tensor([[0.6, 0.01, 0.001]]).repeat(n, 1, 1),
    )
    ball = SimpleNamespace(indexing=SimpleNamespace(geom_ids=[0]), geom_names=["ball_geom"])
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        sim=SimpleNamespace(model=model),
        scene={"ball": ball},
        common_step_counter=10**6,
        _cur_stage=8,
        _cur_t0=0,
        _cur_share=0.0,  # would step a level down without the hold
    )
    top = len(cg.CONTACT_GATE_LEVELS) - 1
    for _ in range(3):
        out = cg.contact_gate(
            env,
            None,
            SimpleNamespace(name="ball"),
            top,
            gate_from_stage=9,
            damping_lo=20,
            damping_hi=20,
            sliding=0.4,
        )
        env.common_step_counter += 10**6
    assert float(out["contact_gate"]) == 1.0
    assert torch.allclose(-model.geom_solref[:, 0, 1], torch.full((n,), 20.0))
    assert torch.allclose(model.geom_friction[:, 0, 0], torch.full((n,), 0.4))
