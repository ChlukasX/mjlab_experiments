"""`-Contact` task: the ball contact of the Bit-Bots simulation (docs/mount_ball_contact).

Base: `piplus_ball_mount_kinlatch_env_cfg` (the `-KinLatch` task). The observations, the actions,
the rewards, the robot model and the network are the same, so the `kl1-kinlatch` actor and critic
load.

In `bitbots_mujoco_sim` (`adult_field.xml`, `kid_field.xml`) the ball geom has contact priority
over the feet, so its parameters act on the foot-ball contact: condim 6, friction (0.4, 0.01,
0.01), solref (-5000, -20) (direct stiffness and damping: a bouncy contact, damping ratio about
0.14). In every earlier task the feet have priority 1: the foot-ball contact is condim 3 with the
friction of the foot and a critically damped contact (time constant 0.01 to 0.03 s), and the
ball-floor contact has rolling friction 0.001. `kl1-kinlatch` `model_38200` falls on the contact
of the simulation (0% success; 1% with its rolling friction alone, 0% with its solref alone).

This task gives the ball priority over the feet and draws per environment a contact around the
values of the simulation: torsional and rolling friction, stiffness and damping. The sliding
friction stays with the `ball_friction` event (0.3 to 1.2; the simulation has 0.4). Training
ramps the contact in from the trained one over CONTACT_RAMP_ITERS; play uses the full contact.
"""

from functools import partial

import mujoco
import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_piplus.common.events import all_envs
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_curriculum_cfg import STEPS_PER_ITER
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_kinlatch_cfg import (
    piplus_ball_mount_kinlatch_env_cfg,
)

BALL_PRIORITY = 2  # above the feet (priority 1): the ball's parameters set the foot-ball contact
# Per-environment ranges around the simulation's values (torsional 0.01 m, rolling 0.01 m,
# solref -5000 / -20), a factor of 2 to each side.
TORSIONAL_RANGE = (0.005, 0.02)  # m
ROLLING_RANGE = (0.005, 0.02)  # m
STIFFNESS_RANGE = (2500.0, 10000.0)  # -solref[0], 1/s^2
DAMPING_RANGE = (10.0, 40.0)  # -solref[1], 1/s
# Start of the ramp: the ball-floor contact of the earlier tasks (torsional 0.01 m and rolling
# 0.001 m of get_ball_spec), and the time constant of each env's contact_stiffness draw at a
# damping ratio of 1, in the direct form (stiffness 1/tc^2, damping 2/tc gives the same contact).
TRAINED_TORSIONAL = 0.01  # m
TRAINED_ROLLING = 0.001  # m
CONTACT_RAMP_ITERS = 1500  # iterations from the trained contact to the drawn one (training)


def contact_ball_spec(base) -> mujoco.MjSpec:
    """Spec of `base` (the ball builder) with the ball geom above the feet in contact priority."""
    spec = base()
    spec.geom("ball_geom").priority = BALL_PRIORITY
    return spec


def direct_solref(timeconst: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stiffness and damping (the negated direct solref) of a contact (timeconst, dampratio 1)."""
    return 1.0 / timeconst**2, 2.0 / timeconst


def contact_ramp(
    env, env_ids: torch.Tensor | None, ball_cfg: SceneEntityCfg, ramp_iters: float
) -> dict[str, torch.Tensor]:
    """Set the ball contact of the reset envs: stiffness, damping (direct solref), torsional and
    rolling friction, a share f of the way from the trained contact to the env's draw. f rises
    linearly from 0 to 1 over `ramp_iters` iterations from the first call during training (a
    resume restores the step counter after the first call, as in `stage_curriculum`); f is 1 for
    `ramp_iters` <= 0. The draw and the start are fixed per env at the first call, after the
    startup events (the start reads the time constant of `contact_stiffness`)."""
    ball = env.scene[ball_cfg.name]
    g = ball.indexing.geom_ids[ball.geom_names.index("ball_geom")]
    model = env.sim.model
    if not hasattr(env, "_contact_start"):
        n, dev = env.num_envs, env.device
        k0, b0 = direct_solref(model.geom_solref[:, g, 0].expand(n).clone())
        env._contact_start = torch.stack(
            [k0, b0, torch.full_like(k0, TRAINED_TORSIONAL), torch.full_like(k0, TRAINED_ROLLING)],
            dim=-1,
        )
        lo, hi = (
            torch.tensor(x, device=dev)
            for x in zip(STIFFNESS_RANGE, DAMPING_RANGE, TORSIONAL_RANGE, ROLLING_RANGE)
        )
        env._contact_target = lo + torch.rand(n, 4, device=dev) * (hi - lo)
        env._contact_t0 = None
    if env._contact_t0 is None and env.common_step_counter > 0:
        env._contact_t0 = env.common_step_counter
    t0 = env.common_step_counter if env._contact_t0 is None else env._contact_t0
    iters = (env.common_step_counter - t0) / STEPS_PER_ITER
    f = 1.0 if ramp_iters <= 0 else min(iters / ramp_iters, 1.0)
    ids = all_envs(env, env_ids)
    start = env._contact_start[ids]
    v = start + f * (env._contact_target[ids] - start)
    model.geom_solref[ids, g, 0] = -v[:, 0]
    model.geom_solref[ids, g, 1] = -v[:, 1]
    model.geom_friction[ids, g, 1] = v[:, 2]
    model.geom_friction[ids, g, 2] = v[:, 3]
    return {"contact_ramp": torch.tensor(f)}


def piplus_ball_mount_contact_env_cfg(play: bool = False, **kwargs) -> ManagerBasedRlEnvCfg:
    """`-KinLatch` task with the ball above the feet in contact priority and the curriculum term
    `contact_ramp` (play: the full drawn contact). `kwargs` go to
    `piplus_ball_mount_kinlatch_env_cfg`."""
    cfg = piplus_ball_mount_kinlatch_env_cfg(play=play, **kwargs)
    ball = cfg.scene.entities["ball"]
    ball.spec_fn = partial(contact_ball_spec, ball.spec_fn)
    cfg.curriculum["contact"] = CurriculumTermCfg(
        func=contact_ramp,
        params={
            "ball_cfg": SceneEntityCfg("ball"),
            "ramp_iters": 0 if play else CONTACT_RAMP_ITERS,
        },
    )
    return cfg
