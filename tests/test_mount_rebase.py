"""The Mount-Rebase family (docs/mount_contact_info).

`Mjlab-Piplus-Mount-Rebase` must equal the -CGate task of the chain: same managers, terms,
functions, parameters, entities and runner (except the log group). GPU-free.
"""

import importlib.util
from pathlib import Path

import pytest

CGATE = (
    "Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter"
    "-RobotFit-KinLatch-Contact-Camera-CGate"
)
REBASE = "Mjlab-Piplus-Mount-Rebase"


def _check_tasks():
    path = Path(__file__).parents[1] / "scripts" / "check_tasks.py"
    spec = importlib.util.spec_from_file_location("check_tasks", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cfgs(task: str):
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    import mjlab_piplus.tasks  # noqa: F401  (registers the tasks)

    return load_env_cfg(task), load_env_cfg(task, play=True), load_rl_cfg(task)


def test_rebase_equals_cgate() -> None:
    ct = _check_tasks()
    a, b = _cfgs(CGATE), _cfgs(REBASE)
    assert ct.norm(a[0]) == ct.norm(b[0]), "training config"
    assert ct.norm(a[1]) == ct.norm(b[1]), "play config"
    rl_a, rl_b = a[2], b[2]
    assert rl_b.experiment_name == "piplus_mount_rebase"
    rl_b.experiment_name = rl_a.experiment_name
    assert ct.norm(rl_a) == ct.norm(rl_b), "runner config"
    assert ct.task_key_order(CGATE) == ct.task_key_order(REBASE), "key order"


@pytest.mark.parametrize("play", [False, True])
def test_rebase_flags(play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401

    base = load_env_cfg(REBASE, play=play)
    critic = load_env_cfg(REBASE + "-Critic", play=play)
    hist = load_env_cfg(REBASE + "-Critic-History", play=play)
    assert list(critic.observations["critic"].terms) == [
        *base.observations["critic"].terms,
        "ball_contact",
    ]
    assert list(critic.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert critic.observations["actor"].history_length == 5
    assert hist.observations["actor"].history_length == 15
    assert list(hist.observations["critic"].terms) == list(critic.observations["critic"].terms)


def test_padded_actor_history_keeps_the_actions(tmp_path: Path) -> None:
    import subprocess
    import sys

    import torch

    dims, h_old, h_new, rows = [20, 20, 3, 3, 20, 3], 5, 15, 16
    a_old, c_old = h_old * sum(dims), 87
    g = torch.Generator().manual_seed(0)

    def norm_sd(n: int) -> dict:
        return {
            "obs_normalizer._mean": torch.randn(1, n, generator=g),
            "obs_normalizer._var": torch.rand(1, n, generator=g) + 0.5,
            "obs_normalizer._std": torch.rand(1, n, generator=g) + 0.5,
            "mlp.0.weight": torch.randn(rows, n, generator=g),
            "mlp.0.bias": torch.randn(rows, generator=g),
        }

    actor, critic = norm_sd(a_old), norm_sd(c_old)
    opt = {
        "state": {
            0: {"exp_avg": torch.randn(rows, a_old, generator=g)},
            1: {"exp_avg": torch.randn(rows, c_old, generator=g)},
        },
        "param_groups": [],
    }
    src, dst = tmp_path / "src.pt", tmp_path / "dst.pt"
    ck = {"actor_state_dict": actor, "critic_state_dict": critic, "optimizer_state_dict": opt}
    torch.save(ck, src)
    script = Path(__file__).parents[1] / "scripts" / "make_padded_init.py"
    args = ["--actor-history", "5", "15", "--actor-term-dims", ",".join(map(str, dims))]
    subprocess.run([sys.executable, str(script), str(src), str(dst), "92", *args], check=True)
    new = torch.load(dst, weights_only=False)
    na, nc = new["actor_state_dict"], new["critic_state_dict"]
    assert na["mlp.0.weight"].shape == (rows, h_new * sum(dims))
    assert nc["mlp.0.weight"].shape == (rows, 92)
    assert new["optimizer_state_dict"]["state"][0]["exp_avg"].shape == (rows, h_new * sum(dims))

    def first_layer(sd: dict, x: torch.Tensor) -> torch.Tensor:
        mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
        return (x - mean) / std @ sd["mlp.0.weight"].T + sd["mlp.0.bias"]

    # The new layout: per term the 10 new steps (any values), then the 5 old steps.
    x_old = torch.randn(4, a_old, generator=g)
    parts, start = [], 0
    for d in dims:
        parts += [torch.randn(4, (h_new - h_old) * d, generator=g), x_old[:, start : start + 5 * d]]
        start += 5 * d
    x_new = torch.cat(parts, dim=-1)
    torch.testing.assert_close(first_layer(na, x_new), first_layer(actor, x_old))
    x_c = torch.randn(4, c_old, generator=g)
    x_c_new = torch.cat([x_c, torch.randn(4, 5, generator=g)], dim=-1)
    torch.testing.assert_close(first_layer(nc, x_c_new), first_layer(critic, x_c))


CONTACT_CURR = REBASE + "-ContactCurr"


@pytest.mark.parametrize("play", [False, True])
def test_contact_curr_flags(play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    hist = load_env_cfg(REBASE + "-Critic-History", play=play)
    cur = load_env_cfg(CONTACT_CURR, play=play)
    assert list(cur.observations["critic"].terms) == [
        *hist.observations["critic"].terms,
        "ball_floor",
    ]
    assert list(cur.observations["actor"].terms) == list(hist.observations["actor"].terms)
    assert cur.observations["actor"].history_length == 15
    assert list(cur.rewards) == list(hist.rewards)
    assert cur.scene.spec_fn is pm.ball_floor_spec
    func = cur.curriculum["contact"].func
    assert func is (hist.curriculum["contact"].func if play else pm.contact_levels)
    assert ("ball_floor_fields" in cur.events) is not play


def _ball_floor_model():
    import mujoco

    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain").add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.1]
    )
    ball = spec.worldbody.add_body(name="ball/ball", pos=[0, 0, 0.12])
    ball.add_freejoint()
    ball.add_geom(name="ball/ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.11, 0, 0])
    pm.ball_floor_spec(spec)
    return spec.compile()


def test_ball_floor_pair_holds_the_simulation_contact() -> None:
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    m = _ball_floor_model()
    assert m.nexclude == 1 and m.npair == 1
    k, b, mu, torsional, rolling = pm.BALL_FLOOR_SIM
    assert list(m.pair_solref[0]) == [-k, -b]
    assert list(m.pair_friction[0]) == pytest.approx([mu, mu, torsional, rolling, rolling])
    assert pm.CONTACT_LEVELS[-1] == (0.4, b, mu)  # the last level is the simulation


def test_contact_levels_gate_and_mix() -> None:
    from types import SimpleNamespace

    import torch

    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    nxt, t, top = pm.next_curriculum_level, 0.4, len(pm.CONTACT_LEVELS) - 1
    long = 10_000.0
    assert nxt(0, long, long, t, t) == 1
    assert nxt(0, pm.GATE_MIN_ITERS - 1, long, t, t) == 0
    assert nxt(top, long, long, 1.0, t) == top
    assert nxt(5, long, long, 0.5 * t, t) == 4
    # ia1c settings: down only below 0.6 of the threshold, after 500 iterations at the level.
    assert nxt(7, long, long, 0.29, t, 0.6, 500) == 7
    assert nxt(7, 499, long, 0.2, t, 0.6, 500) == 7
    assert nxt(7, 500, long, 0.2, t, 0.6, 500) == 6

    n = 256
    model = SimpleNamespace(
        geom_solref=torch.tensor([[0.02, 1.0]]).repeat(n, 1, 1),
        geom_friction=torch.tensor([[0.6, 0.01, 0.001]]).repeat(n, 1, 1),
        pair_solref=torch.tensor([[-5000.0, -20.0]]).repeat(n, 1, 1),
        pair_friction=torch.tensor([[0.4, 0.4, 0.01, 0.01, 0.01]]).repeat(n, 1, 1),
    )
    ball = SimpleNamespace(indexing=SimpleNamespace(geom_ids=[0]), geom_names=["ball_geom"])
    env = SimpleNamespace(
        num_envs=n,
        device="cpu",
        sim=SimpleNamespace(model=model, mj_model=_ball_floor_model()),
        scene={"ball": ball},
        common_step_counter=0,
        _cur_stage=8,
        _cur_t0=0,
        _cur_share=0.0,
    )
    out = pm.contact_levels(env, None, SimpleNamespace(name="ball"), start_level=6, mix=0.5)
    assert float(out["contact_level"]) == 6
    lv = env._ccur_env_level
    assert set(lv.tolist()) <= set(range(7)) and (lv == 6).any() and (lv < 6).any()
    table = torch.tensor(pm.CONTACT_LEVELS)[lv]
    assert torch.allclose(model.geom_friction[:, 0, 0], table[:, 0])
    assert torch.allclose(-model.pair_solref[:, 0, 1], table[:, 1])
    assert torch.allclose(model.pair_friction[:, 0, 0], table[:, 2])
    assert torch.allclose(model.pair_friction[:, 0, 1], table[:, 2])
    assert torch.allclose(-model.geom_solref[:, 0, 1], torch.full((n,), pm.FOOT_BALL_DAMPING))


ACCEL = CONTACT_CURR + "-Accel"


@pytest.mark.parametrize("play", [False, True])
def test_accel_flags(play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    cur = load_env_cfg(CONTACT_CURR, play=play)
    acc = load_env_cfg(ACCEL, play=play)
    actor = acc.observations["actor"].terms
    assert list(actor) == [*cur.observations["actor"].terms, "base_lin_acc"]
    assert actor["base_lin_acc"].func is pm.base_lin_acc
    critic = (cur.observations["critic"].terms, acc.observations["critic"].terms)
    assert list(critic[0]) == list(critic[1])
    assert list(cur.rewards) == list(acc.rewards)


def test_base_lin_acc_is_the_step_mean_with_gravity() -> None:
    from types import SimpleNamespace

    import torch

    from mjlab_piplus.tasks.ball_mount_min.piplus_mount_cfg import base_lin_acc

    data = SimpleNamespace(
        root_link_lin_vel_w=torch.zeros(2, 3),
        root_link_quat_w=torch.tensor([[1.0, 0, 0, 0], [0.7071068, 0, 0, 0.7071068]]),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        step_dt=0.02,
        common_step_counter=0,
        episode_length_buf=torch.zeros(2, dtype=torch.long),
    )
    assert torch.allclose(base_lin_acc(env), torch.tensor([[0.0, 0, 9.81]] * 2))
    data.root_link_lin_vel_w = torch.tensor([[0.02, 0, 0]] * 2)  # +1 m/s² along world x
    env.common_step_counter, env.episode_length_buf = 1, torch.tensor([1, 1])
    # env 1 is yawed by 90°: world x is base -y.
    want = torch.tensor([[1.0, 0, 9.81], [0, -1.0, 9.81]])
    assert torch.allclose(base_lin_acc(env), want, atol=1e-5)
    assert torch.allclose(base_lin_acc(env), want, atol=1e-5)  # one value per control step


def test_padded_actor_append_keeps_the_actions(tmp_path: Path) -> None:
    import subprocess
    import sys

    import torch

    g = torch.Generator().manual_seed(0)
    rows, a_old = 8, 12
    actor = {
        "obs_normalizer._mean": torch.randn(1, a_old, generator=g),
        "obs_normalizer._var": torch.ones(1, a_old),
        "obs_normalizer._std": torch.ones(1, a_old),
        "mlp.0.weight": torch.randn(rows, a_old, generator=g),
    }
    critic = {k: v[:, :5] if v.dim() == 2 else v for k, v in actor.items()}
    opt = {"state": {0: {"exp_avg": torch.randn(rows, a_old, generator=g)}}, "param_groups": []}
    src, dst = tmp_path / "src.pt", tmp_path / "dst.pt"
    ck = {"actor_state_dict": actor, "critic_state_dict": critic, "optimizer_state_dict": opt}
    torch.save(ck, src)
    script = Path(__file__).parents[1] / "scripts" / "make_padded_init.py"
    args = [str(src), str(dst), "5", "--actor-append", "2", "0,0,9.8", "6,4,8"]
    subprocess.run([sys.executable, str(script), *args], check=True)
    na = torch.load(dst, weights_only=False)["actor_state_dict"]
    assert na["mlp.0.weight"].shape == (rows, a_old + 6)
    assert torch.equal(na["mlp.0.weight"][:, :a_old], actor["mlp.0.weight"])
    assert not na["mlp.0.weight"][:, a_old:].any()
    assert torch.allclose(na["obs_normalizer._mean"][0, a_old:], torch.tensor([0, 0, 9.8] * 2))
    assert torch.allclose(na["obs_normalizer._std"][0, a_old:], torch.tensor([6.0, 4, 8] * 2))


def test_padded_critic_norm_and_optimizer_reset(tmp_path: Path) -> None:
    import subprocess
    import sys

    import torch

    g = torch.Generator().manual_seed(0)
    rows, c_old = 8, 5
    critic = {
        "obs_normalizer._mean": torch.randn(1, c_old, generator=g),
        "obs_normalizer._var": torch.ones(1, c_old),
        "obs_normalizer._std": torch.ones(1, c_old),
        "mlp.0.weight": torch.randn(rows, c_old, generator=g),
    }
    opt = {"state": {0: {"exp_avg": torch.randn(rows, c_old, generator=g)}}, "param_groups": []}
    src, dst = tmp_path / "src.pt", tmp_path / "dst.pt"
    ck = {"actor_state_dict": {}, "critic_state_dict": critic, "optimizer_state_dict": opt}
    torch.save(ck, src)
    script = Path(__file__).parents[1] / "scripts" / "make_padded_init.py"
    args = [str(src), str(dst), "7", "--critic-norm", "6000,0.7", "2000,0.2", "--reset-optimizer"]
    subprocess.run([sys.executable, str(script), *args], check=True)
    out = torch.load(dst, weights_only=False)
    nc = out["critic_state_dict"]
    assert torch.equal(nc["mlp.0.weight"][:, :c_old], critic["mlp.0.weight"])
    assert not nc["mlp.0.weight"][:, c_old:].any()
    assert torch.equal(nc["obs_normalizer._mean"][0, :c_old], critic["obs_normalizer._mean"][0])
    assert torch.allclose(nc["obs_normalizer._mean"][0, c_old:], torch.tensor([6000, 0.7]))
    assert torch.allclose(nc["obs_normalizer._std"][0, c_old:], torch.tensor([2000, 0.2]))
    assert torch.allclose(nc["obs_normalizer._var"][0, c_old:], torch.tensor([2000**2, 0.04]))
    assert out["optimizer_state_dict"]["state"] == {}


LOAD_LATCH = "Mjlab-Piplus-Mount-Rebase-LoadLatch"


@pytest.mark.parametrize("play", [False, True])
def test_load_latch_flags(play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    acc = load_env_cfg(ACCEL, play=play)
    ll = load_env_cfg(LOAD_LATCH, play=play)
    for group in ("actor", "critic"):
        assert list(ll.observations[group].terms) == list(acc.observations[group].terms)
    ball = ll.observations["actor"].terms["ball_pos"]
    assert ball.func is pm.ball_pos_load_latch
    assert ball.params["load_min"] == pm.LOAD_LATCH_MIN
    assert ball.params["load_steps"] == pm.LOAD_LATCH_STEPS
    assert list(ll.rewards) == list(acc.rewards)


def test_static_foot_force_equals_mujoco() -> None:
    """J^T F = qfrc_bias - tau with MuJoCo's own Jacobian and gravity bias, on random poses."""
    import mujoco
    import numpy as np
    import torch

    from mjlab_piplus.robot.piplus_constants import get_spec
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    m = get_spec().compile()
    d = mujoco.MjData(m)
    jid = [[m.joint(f"{s}_{j}_joint").id for j in pm.LOAD_LEG_JOINTS] for s in ("r", "l")]
    mass = pm.carried_mass(m, jid).double()
    rng = np.random.default_rng(0)
    jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(5):
        d.qpos[:] = m.qpos0
        d.qpos[3:7] = rng.normal(size=4) / 10 + [1, 0, 0, 0]
        d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
        d.qpos[7:] += rng.uniform(-0.4, 0.4, m.nq - 7)
        mujoco.mj_forward(m, d)
        for leg in range(2):
            dof = [int(m.jnt_dofadr[j]) for j in jid[leg]]
            foot = m.body(f"{'rl'[leg]}_ankle_roll_link").id
            tau = rng.normal(0, 5, 6)
            mujoco.mj_jacBody(m, d, jacp, jacr, foot)
            jac = np.vstack([jacp, jacr])[:, dof]
            want = np.linalg.solve(jac.T, d.qfrc_bias[dof] - tau)
            t = torch.as_tensor
            got = pm.static_foot_force(
                t(d.xanchor[jid[leg]]),
                t(d.xaxis[jid[leg]]),
                torch.einsum("jb,bc->jc", mass[leg], t(d.xipos)),
                mass[leg].sum(-1),
                t(d.xpos[foot]),
                t(tau),
                gravity=-float(m.opt.gravity[2]),
            )
            assert np.allclose(got.numpy(), want, rtol=1e-3, atol=1e-2)


SLOW_MOUNT = "Mjlab-Piplus-Mount-Rebase-SlowMount"


@pytest.mark.parametrize("play", [False, True])
def test_slow_mount_flags(play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    ll = load_env_cfg(LOAD_LATCH, play=play)
    sm = load_env_cfg(SLOW_MOUNT, play=play)
    for group in ("actor", "critic"):
        assert list(sm.observations[group].terms) == list(ll.observations[group].terms)
    ball = (sm.observations["actor"].terms["ball_pos"], ll.observations["actor"].terms["ball_pos"])
    assert ball[0].func is ball[1].func and ball[0].params == ball[1].params
    assert list(sm.rewards) == [*ll.rewards, "swing_speed"]
    assert sm.rewards["swing_speed"].weight == pm.SWING_SPEED_WEIGHT < 0


def test_swing_speed_is_the_squared_excess_of_the_higher_foot_before_the_latch() -> None:
    from types import SimpleNamespace
    from unittest import mock

    import torch

    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    vel = torch.zeros(3, 2, 6)
    vel[:, 0, 2] = 1.5  # right foot rises at 1.5 m/s
    vel[:, 1, 0] = 0.2
    robot = SimpleNamespace(data=SimpleNamespace(body_link_vel_w=vel))
    env = SimpleNamespace(scene={"robot": robot}, _on_ball_latch=torch.tensor([False, False, True]))
    feet = SimpleNamespace(body_ids=[0, 1])
    # env 0: right foot higher; env 1: left foot higher; env 2: right higher but latched
    clear = torch.tensor([[0.2, 0.0], [0.0, 0.2], [0.2, 0.0]])
    with mock.patch.object(pm, "sole_clearance", return_value=clear):
        out = pm.swing_speed(env, feet, cap=0.5)
    assert torch.allclose(out, torch.tensor([1.0, 0.0, 0.0]))


HCM_SAFE = "Mjlab-Piplus-Mount-Rebase-HcmSafe"


@pytest.mark.parametrize("play", [False, True])
def test_hcm_safe_flags(play: bool) -> None:
    from mjlab.tasks.registry import load_env_cfg

    import mjlab_piplus.tasks  # noqa: F401
    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    ll = load_env_cfg(LOAD_LATCH, play=play)
    hs = load_env_cfg(HCM_SAFE, play=play)
    for group in ("actor", "critic"):
        assert list(hs.observations[group].terms) == list(ll.observations[group].terms)
    assert list(hs.rewards) == list(ll.rewards)
    assert list(hs.terminations) == [*ll.terminations, "hcm_fall"]
    assert hs.terminations["hcm_fall"].func is pm.hcm_fall_termination
    assert hs.events["leg_damping"].params["ranges"] == pm.WIDE_DAMPING_RANGE
    assert hs.events["leg_friction"].params["ranges"] == pm.WIDE_FRICTION_RANGE
    lags = {
        (a.delay_min_lag, a.delay_max_lag)
        for a in hs.scene.entities["robot"].articulation.actuators
    }
    assert all(lo == 0 for lo, _ in lags)
    if play:
        assert "hcm_scale" not in (hs.curriculum or {})
    else:
        assert "lag_cap" not in hs.curriculum and "lag_range" in hs.curriculum
        assert hs.curriculum["hcm_scale"].params["start"] == pm.HCM_START_SCALE


def test_hcm_falling_is_the_rule_of_the_hcm() -> None:
    """Per axis: rotating away from upright faster than 4 rad/s x (40 deg - |angle|) / 40 deg."""
    import math
    from types import SimpleNamespace

    import torch

    from mjlab_piplus.tasks.ball_mount_min import piplus_mount_cfg as pm

    def env_with(roll_deg: float, pitch_deg: float, wx: float, wy: float):
        r, p = math.radians(roll_deg), math.radians(pitch_deg)
        # roll = asin(-g_y), pitch = asin(g_x)
        g = torch.tensor(
            [[math.sin(p), -math.sin(r), -math.sqrt(1 - math.sin(p) ** 2 - math.sin(r) ** 2)]]
        )
        w = torch.tensor([[wx, wy, 0.0]])
        data = SimpleNamespace(projected_gravity_b=g, root_link_ang_vel_b=w)
        return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})

    # 20 deg roll: limit 2 rad/s
    assert pm.hcm_falling(env_with(20, 0, 2.1, 0))[0]  # away, above the limit
    assert not pm.hcm_falling(env_with(20, 0, 1.9, 0))[0]  # away, below
    assert not pm.hcm_falling(env_with(20, 0, -3.0, 0))[0]  # fast, but back toward upright
    assert not pm.hcm_falling(env_with(20, 0, 2.1, 0), scale=2.0)[0]  # relaxed limit 4 rad/s
    # pitch: 30 deg, limit 1 rad/s
    assert pm.hcm_falling(env_with(0, -30, 0, -1.1))[0]
    assert not pm.hcm_falling(env_with(0, -30, 0, 1.1))[0]
    # past 40 deg any rate fires, also toward upright
    assert pm.hcm_falling(env_with(0, 45, 0, -0.1))[0]
