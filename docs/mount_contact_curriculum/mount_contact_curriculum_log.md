# mount_contact_curriculum run log

## Checks before `ct1` (Nov 26 2026)

**Config.** `tests/test_mount_rebase.py`: `test_contact_curr_flags` (critic terms, actor, rewards, `spec_fn`, curriculum function and startup event in training and play), `test_ball_floor_pair_holds_the_simulation_contact` (one exclude, one pair at the simulation values), `test_contact_levels_gate_and_mix` (gate rules, per-env levels, written values). Passed. C1: 65 tasks load. C2: only the new task differs; baseline updated. C3: 2629 checkpoints, 0 problems.

**Live env** (8 envs, `start_level` 6, `mix` 0.5, 50 steps): env levels 6, 5, 0, 6, 6, 5, 6, 1; ball-floor damping and the foot-ball sliding friction of each env follow the table; foot-ball damping 20 in every env; the critic term `ball_floor` reads the same values.

**Smoke test** `ct0-smoke` (cold, 64 envs, 40 iterations, tensorboard): no NaN, curriculum logs `contact_level` and `contact_level_mean`.

```
uv run train Mjlab-Piplus-Mount-Rebase-ContactCurr --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name ct0-smoke --agent.max-iterations 40
```

**Init copy.** `ci3-damp20` `model_58100`, critic 92 → 95:

```
mkdir -p logs/rsl_rl/piplus_mount_rebase_contactcurr/2026-11-26_00-00-00_init-from-ci3-58100
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_mount_rebase_critic_history/2026-11-24_09-36-21_ci3-damp20/model_58100.pt logs/rsl_rl/piplus_mount_rebase_contactcurr/2026-11-26_00-00-00_init-from-ci3-58100/model_58100.pt 95
```

**Smoke test** `ct0-smoke-warm` (warm start from the copy, 64 envs, 10 iterations, seed 42, recipe of `ci3`): loads, no NaN. Gate level 0. Mean reward 33 to 46 in the last 3 iterations (`ci4`: about −48). Running stance share 0.013 after 10 iterations (the share restarts at 0 on a resume).

```
uv run train Mjlab-Piplus-Mount-Rebase-ContactCurr --env.scene.num-envs 64 --env.scene.env-spacing 1.0 --agent.logger tensorboard --agent.run-name ct0-smoke-warm --agent.max-iterations 10 --agent.seed 42 --agent.resume True --agent.load-run 2026-11-26_00-00-00_init-from-ci3-58100 --agent.load-checkpoint model_58100.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50
```

**Term parameters on the command line.** The training config now lists `start_level`, `mix` and `advance_share` in the params of the curriculum term `contact` (the command line only takes keys that the config has). C2: only the new task differs; baseline updated. C3: 2632 checkpoints, 0 problems. A 3-iteration check (`ct0-smoke-flags`, flags of `ct1`, 64 envs, tensorboard) writes `advance_share: 0.25`, `schedule: fixed`, `learning_rate: 3.0e-05` into `params/`.

## `ct1-levels`

**Run.** Warm start from the copy `2026-11-26_00-00-00_init-from-ci3-58100` (`ci3-damp20` `model_58100`, critic padded to 95), 6000 iterations (58100 → 64100), seed 42, 4096 envs, recipe of `ci3`. Gate threshold `advance_share` 0.25 (decision of the user, Nov 26 2026: the stage threshold 0.4 is above the share of `ci3`, about 0.19). Fixed learning rate 3e-5 (decision of the user, Nov 26 2026: `ci4` sat at the floor 1e-5 of the adaptive schedule for 95% of its iterations). Started Nov 26 2026 15:10 in the tmux session `train-ct1-levels` (server `tmux -L mjlab`). Code: branch `feat/mount-contact-curriculum`, uncommitted.

Measure: success at the contact of the simulation (design doc, section Measure). Success: at least 50%. Check after about 500 iterations: the gate level must have left 0; else lower `advance_share` on a resume.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr --name ct1-levels --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-26_00-00-00_init-from-ci3-58100 --agent.load-checkpoint model_58100.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.advance-share 0.25 --agent.algorithm.schedule fixed --agent.algorithm.learning-rate 3e-5 --env.rewards.early-end.weight -50 --agent.max-iterations 6000 --agent.seed 42
```

**Outcome:** stopped Nov 26 2026 15:27 at iteration 58226 (last checkpoint `model_58200`), gate level 0. The running stance share at level 0 was 0.68 at iteration 58226, not about 0.25 as estimated. With the threshold 0.25 the gate goes up every 200 iterations while the share holds 0.25 and goes down only below 0.19: it can reach the simulation contact without a held stance on the levels before it. Mean reward 342, episode length 647 steps. About 6.6 to 6.9 s per iteration (the GPU runs a job of another user). Wandb `u7p1k4wk`.

## `ct1b-share40`

**Run.** Resume of `ct1-levels` `model_58200`, 5900 iterations (58200 → 64100), recipe of `ct1` with the gate threshold `advance_share` 0.4, the threshold of stage 8 (decision of the user, Nov 26 2026). Up at a share of 0.4, down below 0.3. Started Nov 26 2026 in the tmux session `train-ct1b-share40` (server `tmux -L mjlab`). Code: branch `feat/mount-contact-curriculum`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr --name ct1b-share40 --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-26_15-10-17_ct1-levels --agent.load-checkpoint model_58200.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.advance-share 0.4 --agent.algorithm.schedule fixed --agent.algorithm.learning-rate 3e-5 --env.rewards.early-end.weight -50 --agent.max-iterations 5900 --agent.seed 42
```

**Outcome:** stopped Nov 26 2026 22:42 at iteration 61706 (last checkpoint `model_61700`), gate level 4. The gate went up every 200 iterations: level 1 at 58400, level 2 at 58600, level 3 at 58800, level 4 at 59000. At level 4 (foot-ball sliding friction 0.4, ball-floor damping 141 and sliding friction 1.0) the running stance share stayed at 0.32 to 0.35 from iteration 59100 to 61706: below the up threshold 0.4 and above the down threshold 0.3. Mean reward 23 to 97, episode length 212 to 304 steps (level 0: 422 and 734). About 6.6 to 6.9 s per iteration. Wandb `5qikfdh9`.

| Iteration | Gate level | Share | Mean reward | Episode length |
|---|---|---|---|---|
| 58300 | 0 | 0.71 | 355 | 645 |
| 58400 | 1 | 0.71 | 422 | 734 |
| 58600 | 2 | 0.63 | 280 | 563 |
| 58800 | 3 | 0.49 | 144 | 395 |
| 59000 | 4 | 0.40 | 96 | 321 |
| 59100 to 60400 | 4 | 0.32 to 0.34 | 23 to 97 | 212 to 304 |

Evaluation of `model_60450` with the ball-floor of the simulation (the `ball_floor` pair of the task), ball 0.11 m / 0.41 kg, 512 envs:

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-ContactCurr --checkpoint logs/rsl_rl/piplus_mount_rebase_contactcurr/2026-11-26_15-28-04_ct1b-share40/model_60450.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu <mu>
```

| Foot-ball sliding friction | Success | `ci3`, row `sim` of the contact sweep (docs/mount_contact_info) |
|---|---|---|
| 1.0 | 73% | 67% |
| 0.4 | 2% | 1% |

Reading: the share did not change for 1400 iterations at the fixed learning rate 3e-5. `ct1c` resumes with the adaptive learning rate.

## `ct1c-adaptive`

**Run.** Resume of `ct1b-share40` `model_61700`, 5900 iterations (61700 → 67600), recipe of `ct1b` with the adaptive learning rate schedule of the task (`learning_rate` 0.001 at the start, `desired_kl` 0.01) instead of the fixed 3e-5 (decision of the user, Nov 26 2026). The gate starts at level 4 (`start-level 4`). Started Nov 26 2026 in the tmux session `train-ct1c-adaptive` (server `tmux -L mjlab`). Code: branch `feat/mount-contact-curriculum`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr --name ct1c-adaptive --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-26_15-28-04_ct1b-share40 --agent.load-checkpoint model_61700.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 4 --env.curriculum.contact.params.advance-share 0.4 --env.rewards.early-end.weight -50 --agent.max-iterations 5900 --agent.seed 42
```

**Outcome:** stopped Nov 26 2026 23:54 at iteration 62255 (last checkpoint `model_62250`), gate level 4 (decision of the user). The share stayed at 0.345 to 0.355 from iteration 61800 to 62255, as in `ct1b`. The adaptive schedule held the learning rate at 1.5e-5 to 5e-5 (wandb history `Loss/learning_rate`): the KL reached its target 0.01 at these steps. Action std 0.69. Wandb `ics417gs`.

Slip probe of `model_62250` with the ball-floor of the simulation, ball 0.11 m / 0.41 kg, 512 envs:

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-ContactCurr --checkpoint logs/rsl_rl/piplus_mount_rebase_contactcurr/2026-11-26_22-42-47_ct1c-adaptive/model_62250.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu <mu> --slip-probe
```

| Foot-ball sliding friction | Envs | Success | Foot-ball tangential speed (m/s) | force min/mean < 0.3 | Ball skid (m/s) | Ball off the floor |
|---|---|---|---|---|---|---|
| 1.0 | all | 67% | 0.330 | 50.6% | 0.057 | 0.0% |
| 1.0 | success | | 0.318 | 50.0% | 0.054 | 0.0% |
| 1.0 | failed | | 0.387 | 53.2% | 0.071 | 0.1% |
| 0.4 | all | 4% | 0.454 | 67.7% | 0.083 | 0.3% |
| 0.4 | success | | 0.384 | 64.5% | 0.065 | 0.1% |
| 0.4 | failed | | 0.465 | 68.2% | 0.086 | 0.3% |

Reading: at 0.4 the failed envs stay on the ball for about 219 control steps (4.4 s) before the fall. The successful and the failed envs differ only a little in each value: the probe shows no single slip event. The next step is the accelerometer input of docs/mount_imu_accel (run `ia1-accel`).
