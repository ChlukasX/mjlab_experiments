# mount_ball_contact run log

Design: [mount_ball_contact.md](mount_ball_contact.md). Run ID prefix `bc`. Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact`.

No training run of this task alone. The planned run trains this task together with the camera model of [ball_perception](../ball_perception/ball_perception.md) (task `-Contact-Camera`, run `bp1`).

## Contact of the Bit-Bots simulation, one factor at a time (Nov 17 2026)

Policy `kl1-kinlatch` `model_38200` on the `-KinLatch` play config, 512 envs, seed 0, mount spawn, ball radius 0.11 m and mass 0.41 kg (the ball of `adult_field.xml`). A copy of `scripts/eval_policy.py` (`eval_stackball.py`, one-off, not kept) has these lines before `if args.ball_obs_bias is not None:`. `STACK_BALL` gives `condim`, sliding, torsional and rolling friction, and 1 for the direct `solref` of the simulation:

```python
import os
if os.environ.get("STACK_BALL"):
    # one-off: ball contact of bitbots_mujoco_sim adult_field.xml (priority 1 over the feet there)
    _bc = cfg.scene.entities["ball"]; _orig = _bc.spec_fn
    def _stack_ball():
        s = _orig(); g = s.geom("ball_geom")
        cd, mu, tors, roll, sr = os.environ["STACK_BALL"].split(",")
        g.priority = 2; g.condim = int(cd); g.friction = [float(mu), float(tors), float(roll)]
        if sr == "1":
            g.solref = [-5000.0, -20.0]
        return s
    _bc.spec_fn = _stack_ball
    cfg.events["ball_friction"].params["ranges"] = (0.4, 0.4)
    if os.environ["STACK_BALL"].endswith(",1"):
        del cfg.events["contact_stiffness"]
```

```
STACK_BALL=<value> uv run python eval_stackball.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0 --ball-radius 0.11 --ball-mass 0.41
```

The ball has priority over the feet and over the floor, so each row sets the foot-ball and the ball-floor contact.

| Contact | `STACK_BALL` | Success | Survived |
|---|---|---|---|
| training contact | (not set) | 86% | 91% |
| sliding friction 0.4 | `3,0.4,0,0,0` | 86% | 87% |
| plus torsional friction 0.01 m | `4,0.4,0.01,0,0` | 90% | 94% |
| plus rolling friction 0.01 m | `6,0.4,0,0.01,0` | 1% | 2% |
| `solref` −5000, −20 | `3,0.4,0,0,1` | 0% | 0% |
| torsional 0.002 m, rolling 0.001 m | `6,0.4,0.002,0.001,0` | 87% | 89% |
| friction of the simulation (0.4, 0.01, 0.01) | `6,0.4,0.01,0.01,0` | 0% | 0% |
| contact of the simulation (friction and `solref`) | `6,0.4,0.01,0.01,1` | 0% | 0% |

Reading: the rolling friction and the bouncy `solref` of the simulation each take `kl1` to 0 to 1%. The sliding friction 0.4 and the torsional friction cost nothing. The rows do not separate the foot-ball from the ball-floor contact.

## `kl1-kinlatch` on this task (Nov 17 2026)

`scripts/eval_policy.py --num-envs 512 --seed 0`, mount spawn, `kl1-kinlatch` `model_38200`, play config of this task (size 3 to 5 balls). The row "f = 0" used a copy of `scripts/eval_policy.py` (`eval_contactf0.py`, one-off, not kept) with these lines before `if args.ball_obs_bias is not None:`, run with `CONTACT_F0=1`:

```python
import os
if os.environ.get("CONTACT_F0"):
    cfg.curriculum["contact"].params["ramp_iters"] = 1e12  # one-off: f stays 0 (trained contact)
```

| Contact | Success | Survived |
|---|---|---|
| full draw (f = 1, the play config) | 0% | 0% |
| f = 0 (start of the ramp) | 91% | 95% |

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0
CONTACT_F0=1 uv run python eval_contactf0.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0
```

Reading: f = 0 is a contact that `kl1` holds (91% against 82% on `-KinLatch`: the torsional friction at the foot helps, as in the table above). The full contact needs the training ramp.

## `bp1b-camera` and `kl1-kinlatch` on this contact, one parameter at a time (Nov 18 2026)

Policies `bp1b-camera` `model_41199` (end of the camera run, [ball_perception](../ball_perception/ball_perception.md)) and `kl1-kinlatch` `model_38200` (its start), play config of the `-Contact-Camera` task (size 3 to 5 balls, mount spawn), 512 envs, seed 0. Each row sets the listed parameters of the foot-ball contact to the per-environment draw of `contact_ramp` (f = 1) and keeps the others at the trained start (f = 0). The row "none" is f = 0, the row "all" is the play config. A copy of `scripts/eval_policy.py` (`eval_contactonly.py`, one-off, not kept) has these lines before `if args.ball_obs_bias is not None:`, run with `CONTACT_ONLY=<row>` (no variable for "all"):

```python
import os
if os.environ.get("CONTACT_ONLY") is not None:
    # one-off: the drawn contact (f = 1) only for the listed parameters, the rest at the trained start
    from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import contact_ramp
    _cols = {"stiffness": 0, "damping": 1, "torsional": 2, "rolling": 3}
    _keep = [_cols[k] for k in os.environ["CONTACT_ONLY"].split(",") if k]

    def _contact_only(env, env_ids, ball_cfg, ramp_iters):
        out = contact_ramp(env, env_ids, ball_cfg, 0)
        rest = [c for c in range(4) if c not in _keep]
        env._contact_target[:, rest] = env._contact_start[:, rest]
        return contact_ramp(env, env_ids, ball_cfg, 0) if rest else out

    cfg.curriculum["contact"].func = _contact_only
```

```
CONTACT_ONLY=<row> uv run python eval_contactonly.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --checkpoint <checkpoint> --num-envs 512 --seed 0
```

| Drawn parameters | `bp1b` success | `bp1b` survived | `kl1` success | `kl1` survived |
|---|---|---|---|---|
| none (trained contact) | 29% | 51% | 90% | 94% |
| stiffness (2500-10000) | 35% | 60% | 86% | 89% |
| damping (10-40) | 23% | 29% | 3% | 4% |
| stiffness and damping (`solref`) | 22% | 26% | 0% | 1% |
| torsional friction (0.005-0.02 m) | 28% | 49% | 87% | 91% |
| rolling friction (0.005-0.02 m) | 18% | 33% | 52% | 58% |
| torsional and rolling friction | 16% | 31% | 50% | 57% |
| all (play config) | 22% | 23% | 1% | 1% |

Reading: the low damping is the main cause for `kl1` (3% alone). The trained contact had damping 2/tc = 67 to 200 (time constant 0.01 to 0.03 s, damping ratio 1); the draw has 10 to 40. Stiffness and torsional friction cost nothing. Rolling friction costs about 40% of the successes of each policy (`kl1` 90% → 52%, `bp1b` 29% → 18%). The camera input costs `kl1` nothing (90% here against 91% on `-Contact`). `bp1b` adapted to the damping (23% against 29% with the trained contact) and holds 22% on the full contact, but it lost the stance on the trained contact (29% against 90% for `kl1`).

## Timestep and ball inertia of the Bit-Bots simulation (Nov 20 2026)

The Bit-Bots simulation has two more differences to the training besides the contact: the physics timestep 0.002 s (training 0.005 s) and a solid ball (inertia 2/5 m r²; training: shell, 2/3 m r²). Policies `kl1-kinlatch` `model_38200` on the play config of `-KinLatch` (its own contact) and `cg1b-gate` `model_50198` on the play config of `-CGate` with every environment on stiffness 5000, damping 40, torsional and rolling friction 0.01 m. 512 envs, seed 0, mount spawn.

| Change | `kl1` success | `kl1` survived | `cg1b` success | `cg1b` survived |
|---|---|---|---|---|
| none | 84% | 88% | 82% | 83% |
| timestep 0.002 s | 85% | 91% | 88% | 89% |
| solid ball | 81% | 87% | 80% | 82% |
| both | 83% | 88% | 88% | 89% |

`cg1b` at damping 20 (the simulation contact) with both changes: 12% success, 14% survived (8% and 9% without them, [mount_contact_gate log](../mount_contact_gate/mount_contact_gate_log.md), section of Nov 19 2026).

Reading: the timestep and the ball inertia cost nothing (within 4 points). Of the differences checked, the damping of the contact is the only one that breaks the stance.

The timestep 0.002 s keeps the control step at 0.02 s (decimation 10) and the same delays in milliseconds: the actuator lag goes from 2 to 5 to 5 to 12 physics steps (10 to 25 ms becomes 10 to 24 ms), the lag hold probability per physics step from 0.9 to 0.9^0.4 = 0.959, and the history of the foot-ball contact sensors from 4 to 10 physics steps. A copy of `scripts/eval_policy.py` (`eval_gaps.py`, one-off, not kept) has the `SIM_CONTACT` lines of `eval_simcontact.py` (mount_contact_gate log) and these lines before `if args.ball_obs_bias is not None:`:

```python
if os.environ.get("TS2"):
    # one-off: physics timestep 0.002 s of bitbots_mujoco_sim, control step kept at 0.02 s
    from dataclasses import replace as _replace

    _r = 0.005 / 0.002
    cfg.sim.mujoco.timestep = 0.002
    cfg.decimation = 10
    _rc = cfg.scene.entities["robot"]
    _rc.articulation = _replace(
        _rc.articulation,
        actuators=tuple(
            _replace(
                a,
                delay_min_lag=round(a.delay_min_lag * _r),
                delay_max_lag=int(a.delay_max_lag * _r),
                delay_hold_prob=a.delay_hold_prob ** (1 / _r) if a.delay_hold_prob else 0.0,
            )
            for a in _rc.articulation.actuators
        ),
    )
    for _s in cfg.scene.sensors:
        if getattr(_s, "history_length", 0) == 4:
            _s.history_length = 10
if os.environ.get("TS2"):
if os.environ.get("SOLID"):
    # one-off: solid-sphere ball inertia (2/5 m r^2) as in bitbots_mujoco_sim, not a shell (2/3)
    cfg.events["ball_mass_from_size"].params["inertia_factor"] = 0.4
```

```
[TS2=1] [SOLID=1] uv run python eval_gaps.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0
[TS2=1] [SOLID=1] SIM_CONTACT=5000,<damping>,0.01,0.01 uv run python eval_gaps.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate/2026-11-19_09-20-18_cg1b-gate/model_50198.pt --num-envs 512 --seed 0
```

