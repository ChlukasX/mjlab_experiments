"""The `-KinLatch` task (docs/mount_kin_latch): only the latch of the actor input `ball_pos`
differs from `-RobotFit`.

GPU-free: the configs load without a simulation, and the latch runs on a stand-in env.
"""

from types import SimpleNamespace

import pytest
import torch

from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_kinlatch_cfg as kl

PREFIX = "Mjlab-Piplus-"
ROBOTFIT = (
    PREFIX + "Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit"
)
KINLATCH = ROBOTFIT + "-KinLatch"


def _cfg(task: str, play: bool = False):
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401  (registers the tasks)

    return load_env_cfg(task, play=play)


@pytest.mark.parametrize("play", [False, True])
def test_only_the_latch_of_ball_pos_differs(play: bool) -> None:
    a, b = _cfg(ROBOTFIT, play), _cfg(KINLATCH, play)
    for group in ("actor", "critic"):
        assert list(a.observations[group].terms) == list(b.observations[group].terms)
        for name, term in a.observations[group].terms.items():
            other = b.observations[group].terms[name]
            if (group, name) == ("actor", "ball_pos"):
                continue
            assert term.func is other.func, (group, name)
    old, new = a.observations["actor"].terms["ball_pos"], b.observations["actor"].terms["ball_pos"]
    assert new.func is kl.ball_pos_sole_gap_latch
    assert new.params == {**old.params, "gap": kl.SOLE_GAP_LATCH, "gap_error": kl.SOLE_GAP_ERROR}
    assert list(a.rewards) == list(b.rewards)
    for k in a.rewards:
        assert a.rewards[k].weight == b.rewards[k].weight, k
    assert list(a.events) == list(b.events)
    assert list(a.terminations) == list(b.terminations)
    assert list(a.curriculum) == list(b.curriculum)


def test_gap_margin() -> None:
    # Smallest ball top (size 3, r 0.083 m) above the latch plus the largest error, and standing far below.
    assert 2 * 0.083 > kl.SOLE_GAP_LATCH + kl.SOLE_GAP_ERROR + 0.02
    assert kl.SOLE_GAP_LATCH - kl.SOLE_GAP_ERROR > 0.08


def _env(gap: torch.Tensor, tilt_z: float = -1.0, steps: int = 5) -> SimpleNamespace:
    n = len(gap)
    robot = SimpleNamespace(
        data=SimpleNamespace(projected_gravity_b=torch.tensor([[0, 0, tilt_z]] * n))
    )
    return SimpleNamespace(
        num_envs=n,
        device="cpu",
        episode_length_buf=torch.full((n,), steps),
        scene={"robot": robot},
        _on_ball_latch=torch.zeros(n, dtype=torch.bool),
        _gap=gap,
    )


def _run(monkeypatch: pytest.MonkeyPatch, env, threshold: float = 0.42) -> torch.Tensor:
    monkeypatch.setattr(kl, "sole_gap", lambda e, feet: e._gap)
    monkeypatch.setattr(kl, "ball_pos_until_on_ball", lambda *a, **k: torch.zeros(env.num_envs, 3))
    kl.ball_pos_sole_gap_latch(
        env, SceneEntityCfgStub, None, threshold, (0, 0, 0), 0.79, None, 0.0, kl.SOLE_GAP_LATCH, 0.0
    )
    return env._on_ball_latch.clone()


SceneEntityCfgStub = SimpleNamespace(name="robot")


def test_latch_fires_on_the_gap_only_upright_and_sticks(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env(torch.tensor([0.0, 0.11, 0.13, 0.18]))
    assert _run(monkeypatch, env).tolist() == [False, False, True, True]
    env._gap = torch.zeros(4)  # the foot comes down: the latch stays
    assert _run(monkeypatch, env).tolist() == [False, False, True, True]
    tilted = _env(torch.tensor([0.2]), tilt_z=-0.5)  # 60 deg tilt, above max_tilt
    assert _run(monkeypatch, tilted).tolist() == [False]


def test_latch_off_while_the_stage_disables_it(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env(torch.tensor([0.2]))
    assert _run(monkeypatch, env, threshold=1e9).tolist() == [False]


def test_gap_error_is_drawn_per_episode(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _env(torch.zeros(256), steps=0)
    monkeypatch.setattr(kl, "sole_gap", lambda e, feet: e._gap)
    monkeypatch.setattr(kl, "ball_pos_until_on_ball", lambda *a, **k: torch.zeros(256, 3))
    kl.ball_pos_sole_gap_latch(
        env, SceneEntityCfgStub, None, 0.42, (0, 0, 0), 0.79, None, 0.0, 0.12, kl.SOLE_GAP_ERROR
    )
    err = env._gap_error
    assert err.abs().max() <= kl.SOLE_GAP_ERROR and err.std() > 0.005
    env.episode_length_buf[:] = 3  # not a fresh episode: the error stays
    kl.ball_pos_sole_gap_latch(
        env, SceneEntityCfgStub, None, 0.42, (0, 0, 0), 0.79, None, 0.0, 0.12, kl.SOLE_GAP_ERROR
    )
    assert torch.equal(env._gap_error, err)
