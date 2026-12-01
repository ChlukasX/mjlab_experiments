"""`-CGate` task: damping and rolling friction of the ball contact on a stance gate
(docs/mount_contact_gate).

Base: `piplus_ball_mount_camera_env_cfg` (the `-Camera` task). The observations, the actions, the
rewards, the robot model and the network are the same, so the actor and critic of a `-Camera`,
`-Contact` or `-KinLatch` run load. Play is the play config of `-Camera` (the full drawn contact).

In training the curriculum term `contact` gets the function `contact_gate` instead of
`contact_ramp`. The draw per environment is the draw of `-Contact`. Stiffness and torsional
friction take their drawn values from the first step: alone they cost `kl1-kinlatch` nothing
(86% and 87% success against 90%). Damping and rolling friction (alone 3% and 52%) move from the
trained contact to the draw in the steps of CONTACT_GATE_LEVELS. A level goes up when the running
stance share of `stage_curriculum` holds the threshold of the stage, and down when it falls below
GATE_DOWN_FACTOR of it. `bp1b-camera` lost the stance under the fixed ramp of `-Contact`.
"""

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_piplus.common.events import all_envs
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_camera_cfg import (
    piplus_ball_mount_camera_env_cfg,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_comcenter_cfg import COM_GATE_SHARE
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import (
    DAMPING_RANGE,
    ROLLING_RANGE,
    STIFFNESS_RANGE,
    TORSIONAL_RANGE,
    TRAINED_ROLLING,
    TRAINED_TORSIONAL,
    direct_solref,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_curriculum_cfg import (
    FINAL_STAGE,
    MIN_ITERS,
    STEPS_PER_ITER,
    THRESHOLD,
)

CONTACT_GATE_LEVELS = tuple(i / 10 for i in range(11))  # share of the way to the draw
GATE_MIN_ITERS = 200  # iterations at a level before it can go up
GATE_HOLD_ITERS = 100  # iterations at a level before it can go down
GATE_DOWN_FACTOR = 0.75  # a level goes down below this share of the threshold of the stage
# Columns of the contact: stiffness, damping, torsional friction, rolling friction. True: on the
# gate; False: the draw from the first step.
GATED = (False, True, False, True)


def gate_threshold(stage: int) -> float:
    """Stance share that a level needs: the advance threshold of the stage (stage 8:
    COM_GATE_SHARE). Stages 6 and 7 use THRESHOLD, not a `late_threshold` override."""
    return THRESHOLD[stage] if stage < FINAL_STAGE else COM_GATE_SHARE


def next_contact_level(
    level: int, stage: int, level_iters: float, stage_iters: float, share: float
) -> int:
    """Gate level after this step. `level_iters`: iterations at the level; `stage_iters`:
    iterations in the stage (the stage resets the share to 0 when it advances)."""
    t = gate_threshold(stage)
    if level < len(CONTACT_GATE_LEVELS) - 1 and level_iters >= GATE_MIN_ITERS and share >= t:
        return level + 1
    if (
        level > 0
        and level_iters >= GATE_HOLD_ITERS
        and stage_iters >= MIN_ITERS
        and share < GATE_DOWN_FACTOR * t
    ):
        return level - 1
    return level


def contact_gate(
    env,
    env_ids: torch.Tensor | None,
    ball_cfg: SceneEntityCfg,
    start_level: int = 0,
    gate_from_stage: int = 0,
    damping_lo: float = DAMPING_RANGE[0],
    damping_hi: float = DAMPING_RANGE[1],
    sliding: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Set the ball contact of the reset envs: stiffness and torsional friction at the draw,
    damping and rolling friction the share CONTACT_GATE_LEVELS[level] of the way from the
    trained contact to the draw. It runs after `stage_curriculum` and reads its stage, clock and
    stance share. The level clock starts at the first call during training (a resume restores
    the step counter after the first call); `start_level` is the first level, for a resume.
    Below the stage `gate_from_stage` the level does not change. `damping_lo`, `damping_hi`: the
    range of the damping draw (DAMPING_RANGE of `-Contact` by default). `sliding` > 0 sets the
    sliding friction of the ball (else the startup draw of `ball_friction` stays)."""
    ball = env.scene[ball_cfg.name]
    g = ball.indexing.geom_ids[ball.geom_names.index("ball_geom")]
    model = env.sim.model
    if not hasattr(env, "_cgate_start"):
        n, dev = env.num_envs, env.device
        k0, b0 = direct_solref(model.geom_solref[:, g, 0].expand(n).clone())
        env._cgate_start = torch.stack(
            [k0, b0, torch.full_like(k0, TRAINED_TORSIONAL), torch.full_like(k0, TRAINED_ROLLING)],
            dim=-1,
        )
        lo, hi = (
            torch.tensor(x, device=dev)
            for x in zip(STIFFNESS_RANGE, (damping_lo, damping_hi), TORSIONAL_RANGE, ROLLING_RANGE)
        )
        env._cgate_target = lo + torch.rand(n, 4, device=dev) * (hi - lo)
        env._cgate_mask = torch.tensor(GATED, device=dev)
        env._cgate_level, env._cgate_t0 = start_level, None
    now = env.common_step_counter
    if env._cgate_t0 is None and now > 0:
        env._cgate_t0 = now
    t0 = now if env._cgate_t0 is None else env._cgate_t0
    stage_t0 = getattr(env, "_cur_t0", None)
    stage = getattr(env, "_cur_stage", 0)
    # Below `gate_from_stage` the level holds (cg2-cold: the gate climbed in the easy stages).
    level = env._cgate_level
    if stage >= gate_from_stage:
        level = next_contact_level(
            level,
            stage,
            (now - t0) / STEPS_PER_ITER,
            0.0 if stage_t0 is None else (now - stage_t0) / STEPS_PER_ITER,
            getattr(env, "_cur_share", 0.0),
        )
    if level != env._cgate_level:
        env._cgate_level, env._cgate_t0 = level, now
    f = CONTACT_GATE_LEVELS[level]
    ids = all_envs(env, env_ids)
    start = env._cgate_start[ids]
    share = torch.where(env._cgate_mask, f, 1.0)
    v = start + share * (env._cgate_target[ids] - start)
    model.geom_solref[ids, g, 0] = -v[:, 0]
    model.geom_solref[ids, g, 1] = -v[:, 1]
    model.geom_friction[ids, g, 1] = v[:, 2]
    model.geom_friction[ids, g, 2] = v[:, 3]
    if sliding > 0:
        model.geom_friction[ids, g, 0] = sliding
    return {"contact_gate": torch.tensor(f), "contact_level": torch.tensor(float(level))}


def piplus_ball_mount_contactgate_env_cfg(play: bool = False, **kwargs) -> ManagerBasedRlEnvCfg:
    """`-Camera` task with the curriculum term `contact` on `contact_gate` (training only).
    `kwargs` go to `piplus_ball_mount_camera_env_cfg`."""
    cfg = piplus_ball_mount_camera_env_cfg(play=play, **kwargs)
    if not play:
        term = cfg.curriculum["contact"]
        term.func = contact_gate
        term.params = {
            "ball_cfg": term.params["ball_cfg"],
            "start_level": 0,
            "gate_from_stage": 0,
            "damping_lo": DAMPING_RANGE[0],
            "damping_hi": DAMPING_RANGE[1],
            "sliding": 0.0,
        }
    return cfg
