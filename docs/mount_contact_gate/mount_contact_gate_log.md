# mount_contact_gate run log

Design: [mount_contact_gate.md](mount_contact_gate.md). Run ID prefix `cg`. Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate`.

## Checks before `cg1` (Nov 18 2026)

**Probe.** `kl1-kinlatch` `model_38200` with drawn stiffness and torsional friction, damping and rolling friction at the trained contact (the contact of gate level 0): 80% success, 85% survived. Script and other rows: [mount_ball_contact log](../mount_ball_contact/mount_ball_contact_log.md), section of Nov 18 2026.

```
CONTACT_ONLY=stiffness,torsional uv run python eval_contactonly.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0
```

**Smoke test** `cg0-smoke` (40 iterations from 38200, 64 envs, tensorboard, gate start level 5): no NaN, the logs show `Curriculum/contact/contact_gate` 0.5 and `contact_level` 5. The test ran under the first name of the task (flag `ContactGate`), in the log group `…_contact_camera_contactgate`. The code is the same as `-CGate`. `tests/test_contact_camera.py` checks the gate rules and the written contact.

```
uv run train Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-ContactGate --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name cg0-smoke --agent.max-iterations 40 --agent.resume True --agent.load-run 2026-11-18_00-00-00_init-from-kl1-38200 --agent.load-checkpoint model_38200.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 5 --env.rewards.early-end.weight -50
```

## `cg1-gate`

Warm start from `kl1-kinlatch` `model_38200` (byte-identical copy `2026-11-18_00-00-00_init-from-kl1-38200` in the log group) with the recipe of `bp1`, 6000 iterations (38200 → 44200), seed 42, 4096 envs. Wandb `lawpiptg`, run directory `2026-11-18_19-05-15_cg1-gate`, started Nov 18 2026 19:05 in the tmux session `train-cg1-gate` (server `tmux -L mjlab`), linger on. Code: branch `feat/mount-contact-gate`, uncommitted (the diff is in the run directory, `git/`). About 4.7 s per iteration.

The first launch under the flag name `ContactGate` stopped before iteration 0: wandb refused the project name of 129 characters.

**Outcome:** finished Nov 19 2026 02:23 (44200 iterations, last checkpoint `model_44199`), no NaN. The gate held the stance but did not reach the full contact: it stopped at level 7 (g = 0.7).

Training values (running stance share `stance_share`, gate `contact_gate`):

| Iteration | g | share | `single_leg_stance` | `base_too_low` | ep len |
|---|---|---|---|---|---|
| 38450 | 0.1 | 0.53 | 6.25 | 3.8 | 577 |
| 38950 | 0.3 | 0.50 | 6.03 | 4.1 | 541 |
| 39200 | 0.5 | 0.45 | 5.18 | 5.1 | 460 |
| 39450 | 0.6 | 0.32 | 3.13 | 10.2 | 291 |
| 40700 | 0.6 | 0.40 | 4.22 | 7.7 | 416 |
| 40950 | 0.7 | 0.32 | 2.84 | 10.3 | 352 |
| 44199 | 0.7 | 0.38 | 3.75 | 8.4 | 379 |

The gate went up from 0 to 0.5 in about 1000 iterations, faster than the share fell: the share lags the level. At 0.6 the share fell to 0.32 and came back to 0.40 in 1250 iterations. At 0.7 it fell to 0.32 again and reached 0.38 in 3250 iterations, below the threshold 0.4. It never fell below 0.30 (the down limit), so no level went down. Compare `bp1b-camera` under the fixed ramp: share 0.06 to 0.10 at full contact.

Evaluation of `model_44199` (play config, 512 envs, seed 0, mount spawn):

| Contact | Success | Survived |
|---|---|---|
| gate level 0 (stiffness and torsional friction drawn) | 86% | 96% |
| gate level 7 (g = 0.7) | 78% | 80% |
| full contact (play config, g = 1) | 23% | 24% |

Reading: the gate kept the stance on the earlier contact (86% at level 0, against 80% for `kl1` and 29% for `bp1b` on the trained contact). The policy holds 78% at g = 0.7. The last 0.3 of the way to the draw (damping and rolling friction) costs 55 percentage points. Full contact: 23%, the same as `bp1b` (22%).

The levels 7 and 0 used a copy of `scripts/eval_policy.py` (`eval_gatelevel.py`, one-off, not kept) with these lines before `if args.ball_obs_bias is not None:`, run with `GATE_LEVEL=<level>`:

```python
import os
if os.environ.get("GATE_LEVEL"):
    # one-off: the contact of the -CGate gate at a fixed level (play otherwise has the full contact)
    from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contactgate_cfg import contact_gate
    _t = cfg.curriculum["contact"]
    _t.func = contact_gate
    _t.params = {"ball_cfg": _t.params["ball_cfg"], "start_level": int(os.environ["GATE_LEVEL"])}
```

```
GATE_LEVEL=<level> uv run python eval_gatelevel.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate/2026-11-18_19-05-15_cg1-gate/model_44199.pt --num-envs 512 --seed 0
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate/2026-11-18_19-05-15_cg1-gate/model_44199.pt --num-envs 512 --seed 0
```

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --name cg1-gate --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-18_00-00-00_init-from-kl1-38200 --agent.load-checkpoint model_38200.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50 --agent.max-iterations 6000 --agent.seed 42
```

## `cg1b-gate`

Resume of `cg1-gate` from `model_44199` at gate level 7 (`--env.curriculum.contact.params.start-level 7`), 6000 iterations (44199 → 50199), seed 42, 4096 envs. In `cg1` the share stayed below the threshold 0.4 at level 7 (0.38 at the end); the run tests whether more iterations at level 7 let the gate continue. Wandb `ss0h82ui`, run directory `2026-11-19_09-20-18_cg1b-gate`, started Nov 19 2026 in the tmux session `train-cg1b-gate` (server `tmux -L mjlab`), linger on. Code: same as `cg1` (no change in `src/`). About 4.8 s per iteration.

**Outcome:** finished Nov 19 2026 16:42 (50199 iterations, last checkpoint `model_50198`), no NaN. The gate went up to level 8 four times and down to level 7 three times. It ended at level 8 (g = 0.8).

| Iteration | g | share | `single_leg_stance` | `base_too_low` | ep len |
|---|---|---|---|---|---|
| 44449 | 0.7 | 0.37 | 3.83 | 8.4 | 407 |
| 44699 | 0.8 | 0.28 | 2.39 | 12.8 | 294 |
| 45449 | 0.7 | 0.40 | 3.93 | 7.4 | 367 |
| 45699 | 0.8 | 0.29 | 2.28 | 12.9 | 294 |
| 46949 | 0.8 | 0.30 | 2.47 | 12.3 | 336 |
| 47449 | 0.7 | 0.42 | 4.24 | 7.9 | 400 |
| 47699 | 0.8 | 0.31 | 2.62 | 11.4 | 239 |
| 48949 | 0.8 | 0.33 | 2.58 | 11.6 | 287 |
| 50198 | 0.8 | 0.34 | 2.81 | 10.2 | 295 |

At level 7 the share reached 0.39 to 0.42 and passed the threshold 0.4 now and then. Each step to level 8 took the share to 0.28 to 0.31 within about 250 iterations, and three times below the down limit 0.30. The last stay at level 8 (from about 47500) held: share 0.31 → 0.34 in 2500 iterations.

Evaluation of `model_50198` (play config, 512 envs, seed 0, mount spawn; `eval_gatelevel.py` of the `cg1-gate` section for the levels):

| Contact | Success | Survived | `cg1` `model_44199` success |
|---|---|---|---|
| gate level 0 | 71% | 82% | 86% |
| gate level 7 (g = 0.7) | 76% | 80% | 78% |
| gate level 8 (g = 0.8) | 64% | 67% | not measured |
| full contact (g = 1) | 29% | 30% | 23% |

Reading: 6000 iterations moved the gate by one level and the full-contact success from 23% to 29%. The success at level 0 fell from 86% to 71%. At this rate the gate does not reach the full contact in a run of practical length.

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --name cg1b-gate --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-18_19-05-15_cg1-gate --agent.load-checkpoint model_44199.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7 --env.rewards.early-end.weight -50 --agent.max-iterations 6000 --agent.seed 42
```

## `cg1b-gate` `model_50198` on fixed contacts (Nov 19 2026)

Every environment gets the same contact: stiffness 5000, torsional and rolling friction 0.01 m (the values of the Bit-Bots simulation), and the listed damping. Play config of `-CGate` otherwise (size 3 to 5 balls, sliding friction drawn 0.3 to 1.2), 512 envs, seed 0, mount spawn. The damping ratio is damping / (2 √stiffness).

| Damping | Damping ratio | Success | Survived |
|---|---|---|---|
| 10 | 0.07 | 0% | 0% |
| 20 (simulation) | 0.14 | 8% | 9% |
| 25 | 0.18 | 40% | 43% |
| 30 | 0.21 | 62% | 64% |
| 40 | 0.28 | 82% | 83% |
| 20, plus sliding friction 0.4 and the ball of `adult_field.xml` (radius 0.11 m, 0.41 kg) | 0.14 | 0% | 0% |

Reading: the damping of the simulation itself is the hard part, not the low end of the draw. The success falls from 82% at damping 40 to 8% at 20; the steepest part is between 25 and 20. At gate level 8 a damping draw of 20 trains at about 29 to 56 (0.8 of the way from the trained 67 to 200), so the training has not reached the damping of the simulation yet.

A copy of `scripts/eval_policy.py` (`eval_simcontact.py`, one-off, not kept) has these lines before `if args.ball_obs_bias is not None:`:

```python
import os
if os.environ.get("SIM_CONTACT"):
    # one-off: every env gets the same contact (stiffness, damping, torsional, rolling)
    from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import contact_ramp
    _fixed = [float(x) for x in os.environ["SIM_CONTACT"].split(",")]

    def _fixed_contact(env, env_ids, ball_cfg, ramp_iters):
        contact_ramp(env, env_ids, ball_cfg, 0)
        env._contact_target[:] = torch.tensor(_fixed, device=env.device)
        return contact_ramp(env, env_ids, ball_cfg, 0)

    cfg.curriculum["contact"].func = _fixed_contact
    if os.environ.get("SIM_SLIDE"):
        cfg.events["ball_friction"].params["ranges"] = (0.4, 0.4)
```

```
SIM_CONTACT=5000,<damping>,0.01,0.01 uv run python eval_simcontact.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate/2026-11-19_09-20-18_cg1b-gate/model_50198.pt --num-envs 512 --seed 0
SIM_CONTACT=5000,20,0.01,0.01 SIM_SLIDE=1 uv run python eval_simcontact.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate/2026-11-19_09-20-18_cg1b-gate/model_50198.pt --num-envs 512 --seed 0 --ball-radius 0.11 --ball-mass 0.41
```

## `cg2-cold`

Cold start of `-CGate` (stage 0, no init), 20000 iterations, seed 42, **8192 envs** (all earlier runs of this chain: 4096 or 2048; at 8192 envs one iteration has twice the samples). No curriculum or reward overrides (`early_end` weight 0, the task default). Wandb `1jtfb6hy`, run directory `2026-11-20_14-00-37_cg2-cold`, started Nov 20 2026 in the tmux session `train-cg2-cold` (server `tmux -L mjlab`), linger on. Code: same as `cg1` (no change in `src/`).

**Env count.** Benchmark on the RTX 4090 (15 iterations each, warm start from `cg1b` `model_50198` at stage 8, tensorboard runs `cg0-bench-<n>` in the log group): 4096 envs 4.25 s per iteration (62k steps per second, 6.2 GB), 8192 envs 5.04 s (104k steps per second, 11.5 GB), 16384 envs: NaN in the actor observations before the first iteration (cause not found).

**Smoke test** `cg0-smoke-cold` (40 iterations from stage 0, 64 envs, tensorboard): no NaN, stage 0, gate level 0.

```
uv run train Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name cg0-smoke-cold --agent.max-iterations 40
```

**Go / no-go checks** (decision of Nov 20 2026; stop the run when a check fails):

1. Mount: stage 0 → 1 by iteration 4500 (`cur4`: 4566 at 2048 envs).
2. The gate leaves level 0 in the early stages.
3. At stages 4 and 8: evaluation at the simulation contact (damping 20, `eval_simcontact.py`), against `cg1b` `model_50198` (8%).

**Outcome:** crashed Nov 21 2026 07:16 at iteration 15585 (last checkpoint `model_15550`): `ValueError: The observation group 'actor' returned by the environment contains NaN values.` (`rsl_rl` `check_nan`). Before the crash the run had failed: from iteration 10486 (stage 5) the stance share was 0 and stayed 0 for 5100 iterations.

| Iteration | Stage | g | share | `single_leg_stance` | ep len |
|---|---|---|---|---|---|
| 6000 | 0 | 0.0 | 0.32 | 2.35 | 916 |
| 6358 | 1 (mount reached) | 0.0 | 0.09 | 3.69 | 891 |
| 6858 | 2 | 0.1 | 0.10 | 4.03 | 885 |
| 7358 | 3 | 0.2 | 0.09 | 7.42 | 879 |
| 8900 | 3 | 0.8 | 0.50 | 7.03 | 790 |
| 9687 | 4 (latency) | 0.8 | 0.14 | 6.60 | 853 |
| 9692 | 4 | 0.9 | 0.41 | 6.85 | 883 |
| 10000 | 4 | 0.8 | 0.26 | 3.17 | 738 |
| 10187 | 5 (one foot, level) | 0.8 | 0.14 | 5.81 | 700 |
| 10487 | 5 | 0.7 | 0.00 | 0.00 | 1000 |
| 11187 | 5 | 0.0 | 0.00 | 0.00 | 989 |
| 15500 | 5 | 0.0 | 0.00 | 0.00 | 987 |

Go / no-go: check 1 failed (stage 1 at 6358, limit 4500); the run was not stopped, because nobody looked at it before the crash. Check 2 passed. Check 3 not reached.

Reading:

- The gate climbed in the stages 1 to 3, where the share passes the advance threshold 0.5 easily: g = 0.8 at iteration 8900, before the latency (stage 4), the one-foot and level stance (stage 5), the noise and the blind latch. Stage 5 then started at g = 0.8.
- Correction (Nov 23 2026): `ci1-critic-hist` ([mount_contact_info log](../mount_contact_info/mount_contact_info_log.md)) also collapsed in stage 5 with the gate held at level 0. The gate at level 8 is therefore not shown to be the cause of the collapse below.
- In stage 5 the share fell to 0 within 300 iterations. The down rule waits `MIN_ITERS` (300) after a stage advance, so the gate went down only from iteration 10486, one level per 100 iterations, to 0 at 11187. The policy had stopped mounting (episode length 1000: it stands on the floor until the time-out) and did not mount again at g = 0 in 4400 iterations.
- The NaN: at 8192 envs after 15585 iterations; the benchmark with 16384 envs had NaN in the actor observations before the first iteration. `bp1`, `bp1b`, `cg1`, `cg1b` (4096 envs, 6000 iterations each) had none. Cause not found.

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --name cg2-cold --num-envs 8192 --env.scene.env-spacing 1.0 --agent.max-iterations 20000 --agent.seed 42
```

## NaN of `cg2-cold` and of the 16384-env benchmark (Nov 21 2026)

**Repro.** Training config of `-CGate`, 16384 envs, stage 8 settings, random episode clocks (as `init_at_random_ep_len`), random actions (normal, std 0.5). One env goes non-finite in `qpos` and `qvel` within 40 to 90 control steps, from a normal state (largest joint speed 6 to 8 rad/s in the steps before) to NaN in one control step. All actor terms of that env are then NaN. It is a blow-up of the physics state, not of an observation term: the camera model and the kinematic ball estimate only pass it on.

**Rate.** mjlab's termination `nan_detection` (`mjlab.envs.mdp.terminations`) resets an env whose physics state is non-finite, before the observations are computed. With it added, the script below counts the events. 16384 envs, 200 steps (3.3 million env-steps) per row unless stated:

| Task, contact | NaN events | per million env-steps |
|---|---|---|
| `-ComCenter` (400 steps) | 1 | 0.15 |
| `-KinLatch` (200 and 400 steps) | 2 + 4 | 0.61 |
| `-Contact`, f = 0 (trained contact) | 4 | 1.22 |
| `-Contact`, f = 1 (full draw) | 5 | 1.53 |
| `-Contact`, only stiffness drawn | 1 | 0.31 |
| `-Contact`, only damping drawn | 2 | 0.61 |
| `-Contact`, only torsional friction drawn | 1 | 0.31 |
| `-Contact`, only rolling friction drawn | 0 | 0.00 |

No observation was non-finite with the termination on.

Reading: the blow-up exists before the contact of `-Contact` (`-KinLatch`, `-ComCenter`). With 0 to 6 events per row, the rows do not separate the contact parameters. `-RobotFit` (DC-motor leg actuators) may raise the rate (`-ComCenter` 1 in 6.5 million, `-KinLatch` 6 in 9.8 million), but one event is not enough to say so. With a trained policy the event is much rarer: no NaN in `bp1`, `bp1b`, `cg1`, `cg1b` (6000 iterations at 4096 envs each, 1.6 billion env-steps per run); one in `cg2-cold` (8.2 billion env-steps). The 16384-env benchmark started from `cg1b` with exploration noise and met it in its first rollout (1 million env-steps). The cause inside the physics step is not found: the NaN guard dump of mjlab (`sim.nan_guard`) has `qpos` and `qvel` but not the actuator inputs or the per-env model values, so a CPU replay would not repeat the step.

Script (one-off, not kept):

```python
"""Debug: physics NaN events per million env-steps, per task and contact setting.

usage: nan_rate.py <task> <num_envs> <steps> [--only=cols] [--fix=col:val,...]
cols: 0 stiffness, 1 damping, 2 torsional, 3 rolling (drawn values of contact_ramp, f = 1).
--only: drawn only for these columns, the rest at the trained start. --fix: fixed value.
"""
import sys

import torch

import mjlab_piplus.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs.mdp.terminations import nan_detection
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg

task, n, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
opts = dict(a[2:].split("=", 1) for a in sys.argv[4:] if "=" in a)
cfg = load_env_cfg(task, play=False)
cfg.scene.num_envs = n
cfg.scene.env_spacing = 1.0
cur = cfg.curriculum
cur["stage"].params["start_stage"] = 8
if "com_gate" in cur:
    cur["com_gate"].params.update(start_level=5, skip_ramp=True)
count = {"nan": 0}


def nan_count(env):
    m = nan_detection(env)
    count["nan"] += int(m.sum())
    return m


cfg.terminations = {"nan": TerminationTermCfg(func=nan_count), **cfg.terminations}
if "contact" in cur and ("only" in opts or "fix" in opts):
    from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import contact_ramp

    only = [int(c) for c in opts.get("only", "0123").split(",") if c != ""]
    fix = {int(k): float(v) for k, v in (p.split(":") for p in opts.get("fix", "").split(",") if p)}

    def fixed(env, env_ids, ball_cfg, ramp_iters):
        contact_ramp(env, env_ids, ball_cfg, 0)
        rest = [c for c in range(4) if c not in only]
        env._contact_target[:, rest] = env._contact_start[:, rest]
        for c, v in fix.items():
            env._contact_target[:, c] = v
        return contact_ramp(env, env_ids, ball_cfg, 0)

    cur["contact"].func = fixed
    cur["contact"].params = {"ball_cfg": cur["contact"].params["ball_cfg"], "ramp_iters": 0}
elif "contact" in cur and "ramp_iters" in cur["contact"].params and opts.get("f") == "1":
    cur["contact"].params["ramp_iters"] = 0
env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
env.episode_length_buf = torch.randint_like(env.episode_length_buf, high=int(env.max_episode_length))
torch.manual_seed(0)
dim = env.action_manager.total_action_dim
for _ in range(steps):
    obs, *_ = env.step(torch.randn(n, dim, device="cuda:0") * 0.5)
    assert torch.isfinite(obs["actor"]).all(), "NaN reached the observation"
print(f"RESULT {sys.argv[4:]} nan={count['nan']} per_Msteps={count['nan'] / (n * steps) * 1e6:.2f}")
```

```
uv run python nan_rate.py <task> 16384 <steps> [--f=1] [--only=<column>]
```


**Decision of the user (Nov 21 2026):** no code change. Runs of this chain train at 4096 envs (no NaN in four runs of 1.6 billion env-steps each); 8192 envs met the NaN once (`cg2-cold`).
