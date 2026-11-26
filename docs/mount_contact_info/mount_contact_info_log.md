# mount_contact_info run log

Design: [mount_contact_info.md](mount_contact_info.md). Run ID prefix `ci`. Tasks `Mjlab-Piplus-Mount-Rebase`, `Mjlab-Piplus-Mount-Rebase-Critic`, `Mjlab-Piplus-Mount-Rebase-Critic-History`; log groups `piplus_mount_rebase`, `piplus_mount_rebase_critic`, `piplus_mount_rebase_critic_history`.

## Checks before `ci1` (Nov 21 2026)

**Equality.** `tests/test_mount_rebase.py::test_rebase_equals_cgate`: the normalized training, play and runner configs (`scripts/check_tasks.py::norm`, runner without `experiment_name`) and the key order of `Mount-Rebase` equal those of `-CGate`. Passed. A training run is not deterministic: two runs of `-CGate` from `cg1b-gate` `model_50198` with seed 42 (64 envs, 10 iterations, tensorboard, `cg0-smoke-eq`, `cg0-smoke-eq2`) differ in the mean reward by up to 7.9 per iteration; the run of `Mount-Rebase` (`ci0-smoke-eq`, from the copy `2026-11-21_00-00-00_init-from-cg1b-50198`) differs from them by as much (up to 11.0). The rewards of the three runs rise alike, from about −48 to about +8.

**Compatibility.** C1: 64 tasks load. C2: differences only for the three new tasks and for `-CGate` (training config: the new parameter `gate_from_stage` of `contact_gate`, default 0, same behavior); baseline updated. C3: crashed (`RuntimeError: Error launching kernel: _ray on device cuda:0: Warp CUDA error 700: an illegal memory access was encountered`). Cause: `piplus_ball_mount_camera_cfg.py::_first_hits` casts the rays under `wp.ScopedStream(wp.stream_from_torch())`, the current CUDA stream of torch, also when the env runs on the CPU, as C3's `task_dims` does; the kernel then runs on `cuda:0` with CPU arrays. A CPU env of `-Camera` crashes at the first detection (play config, 2 envs, zero actions). It exists since `-Camera`; training on the GPU is not affected. Fixed Nov 23 2026 on request of the user: `_first_hits` passes the torch stream only when `env.sim.wp_device.is_cuda` (`wp.ScopedStream(None)` is a no-op). The CPU repro then runs 30 steps; C3: 2338 checkpoints checked, 0 problems. C2 is unchanged: the fingerprint hashes `ball_pos_camera`, not the functions it calls. The GPU path is the same as before.

**Init copies.** `scripts/make_padded_init.py` from `logs/rsl_rl/piplus_ball_mountmin_clip/2026-10-10_13-29-54_mm1-min-clip/model_5999.pt`:

```
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_ball_mountmin_clip/2026-10-10_13-29-54_mm1-min-clip/model_5999.pt logs/rsl_rl/piplus_mount_rebase_critic_history/2026-11-21_00-00-00_init-from-mm1-5999/model_5999.pt 92 --actor-history 5 15 --actor-term-dims 20,20,3,3,20,3
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_ball_mountmin_clip/2026-10-10_13-29-54_mm1-min-clip/model_5999.pt logs/rsl_rl/piplus_mount_rebase_critic/2026-11-21_00-00-00_init-from-mm1-5999/model_5999.pt 92
```

**Smoke tests** (64 envs, 40 iterations, tensorboard, from the `mm1` copies, with the flags of `ci1`): `ci0-smoke` (`-Critic-History`) and `ci0-smoke-nohist` (`-Critic`). No NaN. The parameters reach the run (`params/env.yaml`: `late_threshold: 0.3`, `gate_from_stage: 8`). Mean episode length 36 → 32 steps (`-Critic-History`) and 38 → 33 (`-Critic`); most episodes end on `base_too_low` (2.19 and 2.16 per log interval). `mm1` held 99% of its episodes on `MountMin-Clip`. The equal result without the history padding shows that the padding is not the cause: `mm1` does not stand on the robot model of the family (the leg dynamics of `-ActFit` and the DC-motor actuators of `-RobotFit` came after `mm1`).

```
uv run train Mjlab-Piplus-Mount-Rebase-Critic-History --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name ci0-smoke --agent.max-iterations 40 --agent.seed 42 --agent.resume True --agent.load-run 2026-11-21_00-00-00_init-from-mm1-5999 --agent.load-checkpoint model_5999.pt --env.curriculum.contact.params.gate-from-stage 8 --env.curriculum.stage.params.late-threshold 0.3
```

## `ci1-critic-hist`

Warm start from `mm1-min-clip` `model_5999` (padded copy, actor 1035 inputs, critic 92), stage 0, 20000 iterations (5999 → 25999), seed 42, 4096 envs. Wandb `8xscc54w`, run directory `2026-11-21_12-57-59_ci1-critic-hist`, started Nov 21 2026 in the tmux session `train-ci1-critic-hist` (server `tmux -L mjlab`), linger on. Code: branch `feat/mount-contact-info`, uncommitted (the diff is in the run directory, `git/`). About 2.9 s per iteration at the start (short episodes).

Go / no-go checks, in the iteration count of the run (it starts at 5999):

1. Stage 1 by iteration 7999.
2. Stage 8 by iteration 20999.
3. In stage 8: the gate above level 8 within 3000 iterations of reaching it.

**Outcome:** finished Nov 22 2026 06:43 (25999 iterations, last checkpoint `model_25998`), no NaN. Failed: the policy collapsed in stage 5 and never reached stage 8, so the question of the experiment (contact information at the full contact) is not answered.

| Iteration | Stage | share | `single_leg_stance` | ep len | `base_too_low` |
|---|---|---|---|---|---|
| 5999 | 0 | 0.00 | 0.00 | 36 | 64.0 |
| 7399 | 1 (mount reached) | 0.20 | 0.29 | 120 | 26.7 |
| 8999 | 1 | 0.00 | 0.01 | 437 | 7.0 |
| 14999 | 1 | 0.01 | 0.05 | 783 | 1.7 |
| 17999 | 1 | 0.48 | 3.31 | 814 | 1.6 |
| 18288 | 2 | 0.10 | 3.56 | 873 | 1.2 |
| 19522 | 3 | 0.04 | 7.16 | 813 | 1.4 |
| 21522 | 4 (latency) | 0.06 | 7.45 | 704 | 2.5 |
| 22022 | 5 (one foot, level) | 0.05 | 6.80 | 743 | 2.8 |
| 22999 | 5 | 0.00 | 0.00 | 24 | 175.2 |
| 25998 | 5 | 0.00 | 0.00 | 38 | 107.5 |

Go / no-go: check 1 passed (stage 1 at 7399, limit 7999). Check 2 failed (stage 3 at 20999, limit stage 8); the run was not stopped, because nobody looked at it before its end. Check 3 not reached. The gate stayed at level 0 (`gate_from_stage` 8).

Reading:

- The warm start from `mm1` relearned to stand in about 1400 iterations (episode length 36 → 120 at stage 1). Stage 1 (free-foot clearance 6 cm) then took 10900 iterations, with a stance share near 0 for about 8000 of them.
- Stage 5 collapsed: in stage 4 an episode had +14.9 reward and −8.5 penalties (`action_excess` −5.2) over 723 steps; 300 iterations into stage 5 the episodes were 21 steps long with +0.07 and −0.12. The policy ends each episode at once (`base_too_low`). With `early_end` at weight 0 (the task default) a fall costs nothing, and the stage-5 settings made the reward per step negative. `cur2` collapsed the same way in stage 3 ([mount_curriculum log](../mount_curriculum/mount_curriculum_log.md)).
- `cg2-cold` also lost the stance in stage 5, with the gate at level 8. Here the gate was at level 0. Stage 5 breaks the curriculum of this config from the early stages with and without the contact gate.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-Critic-History --name ci1-critic-hist --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-21_00-00-00_init-from-mm1-5999 --agent.load-checkpoint model_5999.pt --env.curriculum.contact.params.gate-from-stage 8 --env.curriculum.stage.params.late-threshold 0.3 --agent.max-iterations 20000 --agent.seed 42
```

## `ci2-cg1b-hist`

Decision of the user (Nov 23 2026): after `ci1`, test the question at stage 8 directly. Warm start from `cg1b-gate` `model_50198` (`-CGate`, gate level 8 at its end), padded to the `-Critic-History` inputs (actor 345 → 1035, critic 88 → 92), recipe of `cg1b`, 6000 iterations (50198 → 56198), seed 42, 4096 envs. Wandb `qphzldun`, run directory `2026-11-23_09-33-39_ci2-cg1b-hist`, started Nov 23 2026 in the tmux session `train-ci2-cg1b-hist` (server `tmux -L mjlab`). Code: branch `feat/mount-contact-info`, uncommitted, with the camera fix above. About 4.3 s per iteration.

Reference: `cg1b-gate` (same recipe, `-CGate` inputs) reached level 8 and held it with a share of 0.31 to 0.34 for its last 2500 iterations. Stop rule: stop when the gate is not above level 8 after 3000 iterations (iteration 53198). Success: on the play config at the fixed simulation contact (damping 20) at least 50% (`cg1b`: 8%), on the full drawn contact at least 50% (`cg1b`: 29%).

```
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera_cgate/2026-11-19_09-20-18_cg1b-gate/model_50198.pt logs/rsl_rl/piplus_mount_rebase_critic_history/2026-11-23_00-00-00_init-from-cg1b-50198/model_50198.pt 92 --actor-history 5 15 --actor-term-dims 20,20,3,3,20,3
```

**Smoke test** `ci0-smoke-cg1b` (64 envs, 40 iterations, tensorboard, same flags): no NaN, stage 8, gate 0.8, episode length 289 at the end.

**Interim (Nov 23 2026 12:35, iteration 52645):** gate at level 8 since the start; stance share 0.33 at 50360, then flat at 0.34 to 0.35 (`cg1b` at level 8: 0.31 to 0.34). `model_52600` on the play config, 512 envs, seed 0: 10% success at the fixed simulation contact (damping 20; `cg1b`: 8%), 30% on the full drawn contact (`cg1b`: 29%).

**Outcome:** finished Nov 23 2026 16:58 (56198 iterations, last checkpoint `model_56197`), no NaN. The run was not stopped at the stop rule (iteration 53198, gate still at level 8); it ran to its end. The gate stayed at level 8 for all 6000 iterations; the stance share rose from 0.35 (iteration 51198) to 0.37 (56197).

Evaluation of `model_56197` against `cg1b-gate` `model_50198` (play config, 512 envs, seed 0, mount spawn; fixed contacts: stiffness 5000, torsional and rolling friction 0.01 m, `eval_simcontact.py` of the mount_contact_gate log):

| Contact | `ci2` success | `cg1b` success |
|---|---|---|
| damping 20 (simulation) | 11% | 8% |
| damping 25 | 44% | 40% |
| damping 30 | 65% | 62% |
| damping 40 | 82% | 82% |
| full drawn contact (play config) | 31% | 29% |
| damping 20, sliding friction 0.4, ball 0.11 m / 0.41 kg | 0% | 0% |

Reading: the contact values for the critic and the 15-step actor history moved no row by more than 4 points (evaluations of one policy with seeds 0, 1, 2 differ by up to 2 points, [deploy_mount log](../deploy_mount/deploy_mount_log.md)). The success criteria (50% at damping 20, 50% on the full contact) are not met. With these inputs and this reward set, the policy does not learn the damping of the simulation in 6000 iterations from `cg1b`.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-Critic-History --name ci2-cg1b-hist --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-23_00-00-00_init-from-cg1b-50198 --agent.load-checkpoint model_50198.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 8 --env.rewards.early-end.weight -50 --agent.max-iterations 6000 --agent.seed 42
```

## `ci3-damp20`

Decision of the user (Nov 24 2026): train only at the damping of the simulation, without the draw of the damping and without the gate. The question: can the policy learn damping 20 at all, when every env trains on it?

**Code.** `contact_gate` gets the parameters `damping_lo` and `damping_hi` (default `DAMPING_RANGE` of `-Contact`, 10 and 40: same behavior). Two floats, because the command line does not fill a tuple in the `params` dict (`--env.curriculum.contact.params.damping-range 20 20`: `Unrecognized options: 20`). C2: the training configs of `-CGate` and of the three `Mount-Rebase` tasks changed (new parameter keys); baseline updated; C3: 2459 checkpoints, 0 problems. `tests/test_contact_camera.py::test_contact_gate_damping_range_and_hold` checks the fixed damping and the held level.

**Run.** Resume of `ci2-cg1b-hist` `model_56197`, 6000 iterations (56197 → 62197), seed 42, 4096 envs, recipe of `ci2`, gate at level 10 (g = 1: stiffness, torsional and rolling friction at their draw) and held (`gate-from-stage 9`: stage 9 never comes), damping 20 in every env. Wandb `x4wgb9a2`, run directory `2026-11-24_09-36-21_ci3-damp20`, started Nov 24 2026 in the tmux session `train-ci3-damp20` (server `tmux -L mjlab`). Code: branch `feat/mount-contact-info`, uncommitted. About 4.3 s per iteration.

**Smoke test** `ci0-smoke-d20` (64 envs, 20 iterations, tensorboard, same flags): no NaN, `contact_gate` 1.0, `params/env.yaml`: `damping_lo: 20.0`, `damping_hi: 20.0`, `gate_from_stage: 9`.

Measure: on the play config at the fixed simulation contact (damping 20, `eval_simcontact.py`): `ci2` `model_56197` 11%. Success: at least 50%.

**Interim (Nov 24 2026 12:00, iteration 58113):** stance share 0.18 (56697) → 0.19 (58113), `single_leg_stance` 0.67 → 0.88, episode length 129 → 148. `model_58100` on the play config, 512 envs, seed 0, fixed contact (stiffness 5000, torsional and rolling friction 0.01 m, `eval_simcontact.py`):

| Contact | Success | `ci2` `model_56197` |
|---|---|---|
| damping 20 | 48% | 11% |
| damping 40 | 38% | 82% |
| damping 20, ball 0.11 m / 0.41 kg | 56% | not measured |
| damping 20, sliding friction 0.4 | 0% | not measured |
| damping 20, sliding friction 0.4, ball 0.11 m / 0.41 kg (the Bit-Bots simulation) | 0% | 0% |

Reading: training at damping 20 raised the success at damping 20 from 11% to 48% in about 1900 iterations; the success at damping 40 fell from 82% to 38%. The ball of the simulation costs nothing. The sliding friction 0.4 of the simulation takes the policy to 0% (training draws 0.3 to 1.2, `ball_friction` event). With the trained, damped contact, 0.4 cost `kl1` nothing (86%, [mount_ball_contact log](../mount_ball_contact/mount_ball_contact_log.md), Nov 17 2026).

**Outcome:** stopped Nov 24 2026 by the user at about iteration 58300 (last checkpoint `model_58300`), to continue at the sliding friction of the simulation (`ci4-sim-contact` from `model_58100`).

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-Critic-History --name ci3-damp20 --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-23_09-33-39_ci2-cg1b-hist --agent.load-checkpoint model_56197.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 10 --env.curriculum.contact.params.gate-from-stage 9 --env.curriculum.contact.params.damping-lo 20 --env.curriculum.contact.params.damping-hi 20 --env.rewards.early-end.weight -50 --agent.max-iterations 6000 --agent.seed 42
```

## `ci4-sim-contact`

Decision of the user (Nov 24 2026): stop `ci3` and train at the contact of the Bit-Bots simulation for the two parameters that break the stance: damping 20 and sliding friction 0.4. Stiffness, torsional and rolling friction keep their draws.

**Code.** `contact_gate` gets the parameter `sliding` (default 0: the startup draw of the event `ball_friction`, 0.3 to 1.2, stays; same behavior). A value above 0 sets the sliding friction of the ball geom of each reset env. The ball has contact priority, so it acts on the foot-ball and the ball-floor contact. C2: the training configs of `-CGate` and of the three `Mount-Rebase` tasks changed (new parameter key); baseline updated; C3: 2504 checkpoints, 0 problems. `tests/test_contact_camera.py::test_contact_gate_damping_range_and_hold` also checks `sliding`.

**Run.** Warm start from `ci3-damp20` `model_58100`, 6000 iterations (58100 → 64100), seed 42, 4096 envs, recipe of `ci3` plus `--env.curriculum.contact.params.sliding 0.4`. Wandb `k59n7dgz`, run directory `2026-11-24_12-23-56_ci4-sim-contact`, started Nov 24 2026 in the tmux session `train-ci4-sim-contact` (server `tmux -L mjlab`). Code: branch `feat/mount-contact-info`, uncommitted. About 4.4 s per iteration.

**Smoke test** `ci0-smoke-slide` (64 envs, 20 iterations, tensorboard, same flags): no NaN, `params/env.yaml`: `damping_lo: 20.0`, `damping_hi: 20.0`, `sliding: 0.4`.

Measure: the Bit-Bots simulation contact in `eval_simcontact.py` (damping 20, `SIM_SLIDE=1`, ball 0.11 m / 0.41 kg): `ci3` `model_58100` 0%. Success: at least 50%.

**Outcome:** finished Nov 24 2026 19:55 (64100 iterations, last checkpoint `model_64099`), no NaN. Failed: 1% success at the contact of the simulation (success criterion: at least 50%).

| Iteration | share | `single_leg_stance` | ep len | `base_too_low` | `fell_over` |
|---|---|---|---|---|---|
| 59100 | 0.098 | 0.18 | 96 | 36.1 | 9.4 |
| 60100 | 0.096 | 0.19 | 101 | 35.2 | 10.8 |
| 62100 | 0.093 | 0.17 | 91 | 33.8 | 11.0 |
| 64099 | 0.091 | 0.17 | 100 | 30.9 | 10.1 |

`ci3` at iteration 58113 (damping 20, drawn sliding friction): share 0.19, `single_leg_stance` 0.88, episode length 148. The gate stayed at level 10, `com_gate` at 0.04 m, stage 8, for all 6000 iterations.

Evaluation of `model_64099` (play config, 512 envs, seed 0, mount spawn, ball 0.11 m / 0.41 kg; fixed contact: stiffness 5000, damping 20, torsional and rolling friction 0.01 m, `eval_simcontact.py` of the mount_contact_gate log):

| Contact | `ci4` `model_64099` | `ci3` `model_58100` |
|---|---|---|
| sliding friction 0.4 (the Bit-Bots simulation) | 1% (survived 2%) | 0% |
| sliding friction of the `ball_friction` draw (0.3 to 1.2) | 26% (survived 29%) | 56% |

```
SIM_CONTACT=5000,20,0.01,0.01 SIM_SLIDE=1 uv run python eval_simcontact.py --task Mjlab-Piplus-Mount-Rebase-Critic-History --num-envs 512 --seed 0 --checkpoint logs/rsl_rl/piplus_mount_rebase_critic_history/2026-11-24_12-23-56_ci4-sim-contact/model_64099.pt --ball-radius 0.11 --ball-mass 0.41
SIM_CONTACT=5000,20,0.01,0.01 uv run python eval_simcontact.py --task Mjlab-Piplus-Mount-Rebase-Critic-History --num-envs 512 --seed 0 --checkpoint logs/rsl_rl/piplus_mount_rebase_critic_history/2026-11-24_12-23-56_ci4-sim-contact/model_64099.pt --ball-radius 0.11 --ball-mass 0.41
```

Reading:

- The share fell by half in the first 1000 iterations at sliding friction 0.4 and did not recover in 5000 iterations. Most episodes end in a fall (`base_too_low`, `fell_over`), after about 100 steps (2 s).
- The training at sliding friction 0.4 did not teach the stance at 0.4 (0% → 1%), and it lost half of the success of `ci3` at the drawn sliding friction (56% → 26%).
- Damping 20 and sliding friction 0.4 together are a step that this warm start does not learn. With the trained, damped contact, 0.4 cost `kl1` nothing (86%).

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-Critic-History --name ci4-sim-contact --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-24_09-36-21_ci3-damp20 --agent.load-checkpoint model_58100.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 10 --env.curriculum.contact.params.gate-from-stage 9 --env.curriculum.contact.params.damping-lo 20 --env.curriculum.contact.params.damping-hi 20 --env.curriculum.contact.params.sliding 0.4 --env.rewards.early-end.weight -50 --agent.max-iterations 6000 --agent.seed 42
```


## Contact sweep after `ci4` (Nov 26 2026)

No training run. Question: which part of the contact of the simulation stops `ci3` and `ci4`: the foot-ball contact or the ball-floor contact? The ball has contact priority, so in training and in the simulation the ball values act on both contacts. The sweep separates them.

**Code.** `scripts/eval_policy.py` gets four flags:

- `--ball-foot K B TORSIONAL ROLLING`: the same ball contact in every env (stiffness, damping of the direct solref, torsional and rolling friction). Replaces the env-var recipe of `eval_simcontact.py`.
- `--ball-foot-mu MU`: the sliding friction of the ball geom in every env (event `ball_friction`).
- `--ball-floor K B MU TORSIONAL ROLLING`: a separate ball-floor contact. An exclude removes the dynamic contact between the ball body and the terrain. An explicit contact pair (condim 6) replaces it. Explicit pairs ignore excludes. The ball geom values then act only on the robot.
- `--slip-probe`: per step with a foot flat on the ball, until the episode ends: the tangential speed between foot and ball at the contact point (ball surface below the ankle roll link), the ratio min/mean of the foot-ball force over the physics steps of the control step, the skid speed of the ball at the floor, and the share of steps with the ball more than 2 mm off the floor. Printed for all, successful and failed envs.

**Run.** Play config, 512 envs, seed 0, mount spawn, ball 0.11 m / 0.41 kg. Foot-ball contact fixed at the simulation (stiffness 5000, damping 20, torsional and rolling friction 0.01 m). Variables: foot-ball sliding friction 1.0, 0.6, 0.4; six ball-floor contacts:

| Name | `--ball-floor` | Meaning |
|---|---|---|
| shared | (flag not set) | ball values on both contacts, as in the simulation; ball-floor sliding friction = foot-ball sliding friction |
| sim | `5000 20 0.4 0.01 0.01` | the simulation values, separate pair |
| damped | `5000 141 1.0 0.01 0.001` | damping ratio 1, sliding friction 1.0, rolling friction 0.001 m |
| d141 | `5000 141 0.4 0.01 0.01` | sim, damping 141 (damping ratio 1) |
| mu1 | `5000 20 1.0 0.01 0.01` | sim, sliding friction 1.0 |
| roll001 | `5000 20 0.4 0.01 0.001` | sim, rolling friction 0.001 m |

The sweep ran from a scratchpad copy of `eval_policy.py` with the same code behind environment variables. Two cells ran again with the tracked flags (`ci3`, foot-ball sliding friction 0.4): sim 1% (sweep 1%), damped 28% (sweep 32%). The difference is in the spread of repeated GPU runs (standard error about 2 points at 512 envs).

```
for ck in 2026-11-24_09-36-21_ci3-damp20/model_58100.pt 2026-11-24_12-23-56_ci4-sim-contact/model_64099.pt; do
  for mu in 1.0 0.6 0.4; do
    for bf in "" "--ball-floor 5000 20 0.4 0.01 0.01" "--ball-floor 5000 141 1.0 0.01 0.001" "--ball-floor 5000 141 0.4 0.01 0.01" "--ball-floor 5000 20 1.0 0.01 0.01" "--ball-floor 5000 20 0.4 0.01 0.001"; do
      uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-Critic-History --num-envs 512 --seed 0 --checkpoint logs/rsl_rl/piplus_mount_rebase_critic_history/$ck --ball-radius 0.11 --ball-mass 0.41 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu $mu $bf --slip-probe
    done
  done
done
```

**Outcome.** Success (%), columns: foot-ball sliding friction.

| Ball-floor | `ci3` 1.0 | `ci3` 0.6 | `ci3` 0.4 | `ci4` 1.0 | `ci4` 0.6 | `ci4` 0.4 |
|---|---|---|---|---|---|---|
| shared | 82 | 46 | 1 | 40 | 18 | 1 |
| sim | 67 | 17 | 1 | 33 | 11 | 1 |
| damped | 77 | 51 | 32 | 26 | 16 | 14 |
| d141 | 87 | 52 | 17 | 59 | 34 | 11 |
| mu1 | 82 | 49 | 9 | 39 | 21 | 9 |
| roll001 | 62 | 20 | 1 | 19 | 6 | 2 |

Slip probe of `ci3` (all envs, foot-ball sliding friction 1.0 / 0.6 / 0.4):

| Ball-floor | force min/mean < 0.3 | ball skid (m/s) | ball off the floor |
|---|---|---|---|
| sim | 51% / 63% / 70% | 0.056 / 0.072 / 0.086 | 0.0% / 0.2% / 0.3% |
| damped | 32% / 47% / 55% | 0.010 / 0.011 / 0.012 | 0.0% / 0.0% / 0.0% |
| d141 | 34% / 49% / 58% | 0.022 / 0.024 / 0.027 | 0.0% / 0.0% / 0.0% |

The foot-ball tangential speed of `ci3` is 0.31 to 0.50 m/s (all envs) in the 18 cells, 0.36 m/s in successful and 0.47 m/s in failed envs (`ci3`, 1.0, shared). The policy moves the ball during the stance (32-env check: ball speed about 0.25 m/s, angular speed about 3 rad/s). Use the value only to compare cells.

**Separate checks (plain MuJoCo, scratchpad scripts, full text below).**

- Timestep. A ball (0.11 m, 0.41 kg, ball values of the simulation) falls 0.5 m onto the floor. Rebound 21.6 cm at 0.002 s (the simulation) and 21.2 cm at 0.005 s (training): coefficient of restitution 0.66 and 0.65. With damping 141: no rebound at both timesteps. The training timestep reproduces the bounce of the simulation.
- Creep. A 6 kg box (sole 10 cm x 6 cm) stands on a plane tilted 10°. tan(10°) = 0.18 is below the sliding friction, so a rigid contact holds the box. Mean speed from 1 s to 3 s (plane priority, direct solref):

| Stiffness | Damping | Damping ratio | condim 3, μ 0.4 | condim 3, μ 1.0 | condim 6, μ 0.4 | condim 6, μ 1.0 |
|---|---|---|---|---|---|---|
| 5000 | 141 | 1.0 | 0.4 mm/s | 0.6 mm/s | 0.6 mm/s | 0.6 mm/s |
| 5000 | 40 | 0.28 | 5.5 mm/s | 2.9 mm/s | 13.9 mm/s | 6.5 mm/s |
| 5000 | 20 | 0.14 | 14.7 mm/s | 5.7 mm/s | 14.3 mm/s | 13.2 mm/s |
| 2500 | 20 | 0.20 | 8.9 mm/s | 4.7 mm/s | 10.6 mm/s | 10.1 mm/s |
| 10000 | 20 | 0.10 | 42.1 mm/s | 8.2 mm/s | 19.9 mm/s | 26.3 mm/s |

```python
# drop test
import mujoco, numpy as np
X='''<mujoco><option timestep="{dt}"/><worldbody><geom type="plane" size="5 5 .1" friction="1 .005 .0001"/>
<body pos="0 0 {h}"><freejoint/><geom type="sphere" size="0.11" mass="0.41" priority="2" condim="6"
 friction="0.4 0.01 0.01" solref="-{k} -{b}"/></body></worldbody></mujoco>'''
for k,b in [(5000,20),(5000,141)]:
  for dt in (0.002,0.005):
    m=mujoco.MjModel.from_xml_string(X.format(dt=dt,h=0.11+0.5,k=k,b=b)); d=mujoco.MjData(m)
    z=[]
    while d.time<2.5: mujoco.mj_step(m,d); z.append(d.qpos[2]-0.11)
    z=np.array(z); i=np.argmin(z[:int(1.0/dt)])  # first impact
    reb=z[i:i+int(0.8/dt)].max()
    print(f"k{k} b{b} dt{dt}: rebound {reb*100:.1f} cm of 50 -> e={np.sqrt(max(reb,0)/0.5):.2f}")

# creep test
X='''<mujoco><option timestep="{dt}"/><worldbody>
<geom type="plane" size="5 5 .1" euler="0 10 0" priority="2" condim="{cd}" friction="{mu} 0.01 0.01" solref="-{k} -{b}"/>
<body pos="0 0 0.05" euler="0 10 0"><freejoint/><geom type="box" size="0.05 0.03 0.01" mass="6"/></body>
</worldbody></mujoco>'''
for cd in (3, 6):
  for mu in (0.4, 1.0):
    for k, b in [(5000, 20), (5000, 40), (5000, 141), (2500, 20), (10000, 20)]:
      m = mujoco.MjModel.from_xml_string(X.format(dt=0.005, mu=mu, k=k, b=b, cd=cd)); d = mujoco.MjData(m)
      while d.time < 1.0: mujoco.mj_step(m, d)
      x0 = d.qpos[:3].copy(); t0 = d.time
      while d.time < 3.0: mujoco.mj_step(m, d)
      print(cd, mu, k, b, np.linalg.norm(d.qpos[:3] - x0) / (d.time - t0))
```

Reading:

- The foot-ball sliding friction is the main cause. With the sim ball-floor contact, `ci3` falls from 67% (1.0) to 17% (0.6) to 1% (0.4).
- The ball-floor contact is the second cause. At foot-ball sliding friction 0.4, the damped ball-floor contact lifts `ci3` from 1% to 32%. Damping alone gives 17%, sliding friction 1.0 alone gives 9%, rolling friction 0.001 m alone gives 1%. Rolling friction is not a cause.
- The ball does not hop (off the floor in at most 0.3% of the steps). At damping 20 it skids on the floor at 0.06 to 0.09 m/s; with damping 141 at 0.02 to 0.03 m/s.
- The foot-ball force falls below 0.3 of its mean within a control step more often as the sliding friction drops (`ci3`, sim: 51%, 63%, 70%). The values of successful and failed envs are close, so this measure alone does not separate them.
- Damping 20 lets a contact creep below the friction limit: about 25 times the creep at damping 141, at both sliding friction values. The damping of the direct solref also acts on the friction rows. This is a property of the contact of the simulation, not of the bounce alone.
- `ci4` is below `ci3` in 14 of 18 cells, equal in 3, above in 1 (roll001 at 0.4: 2% against 1%). At its own training contact both reach 1%. The training at sliding friction 0.4 lost skill and gained none.
- The sweep cannot rank the foot-ball damping: `ci3` trained only at damping 20. At foot-ball damping 141 and sliding friction 1.0 (shared), `ci3` reaches 0% (32 envs, scratchpad check).
- Order for a curriculum on the contact, from this sweep: foot-ball sliding friction (1.0, 0.6, 0.4), then ball-floor damping (141 to 20), then ball-floor sliding friction (1.0 to 0.4). Start point: `ci3` reaches 77% at foot-ball sliding friction 1.0 with the damped ball-floor contact.
