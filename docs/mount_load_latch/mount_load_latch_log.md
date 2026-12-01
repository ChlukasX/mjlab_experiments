# mount_load_latch run log

## Probe of `ia1b` (Nov 28 2026)

Checkpoint `logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_14-18-28_ia1b/model_74048.pt`, task `Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel`, contact of the simulation, ball 0.11 m / 0.41 kg (FIFA size 5), 512 envs. Success 51%.

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --checkpoint logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_14-18-28_ia1b/model_74048.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu 0.4 --load-probe [--load-torque-error <scale> <noise>]
```

The higher foot is the foot with the higher lowest sole corner. Load onset: the first step with at least 50% of the robot weight on the higher foot (true foot-ball force of the contact sensor).

Separation of "foot lifted above the gap, no ball contact" and "at least 70% of the weight on the ball", area under the curve (AUC; 0.5: none, 1: full), higher leg:

| Signal | AUC |
|---|---|
| knee torque | 0.52 |
| hip pitch torque | 0.78 |
| sum of the 6 leg joint torques | 0.62 |
| static foot force (J^T F = g(q) − τ) | 0.81 |

Static foot force by phase, fraction of the robot weight (p5 / median / p95): lifted, no contact −0.82 / 0.09 / 1.13; contact below 30% −0.68 / 0.02 / 0.96; 30-70% −0.47 / 0.31 / 1.26; at least 70% −0.19 / 1.01 / 2.24.

Latch rules (sole gap, upright, signal above t for 3 steps). "False": fired with less than 10% of the weight on the higher foot. "Delay": median of fire step minus load onset.

| Rule | Torque error | Fired | False | Delay |
|---|---|---|---|---|
| sole gap only (the task latch) | | 100% | 100% | −140 ms |
| knee share > 0.5 | none | 98% | 39% | +20 ms |
| static foot force > 0.5 | none | 99% | 3.7% | +180 ms |
| static foot force > 0.6 | none | 99% | 1.2% | +200 ms |
| static foot force > 0.6 | ± 10%, ± 0.5 N m | 99% | 2.2% | +200 ms |
| static foot force > 0.6 | ± 20%, ± 0.5 N m | 100% | 2.3% | +200 ms |
| static foot force > 0.6 | ± 20%, ± 1.0 N m | 100% | 2.0% | +200 ms |

The probe computes the static foot force on the CPU with MuJoCo (`mj_jacBody`, `qfrc_bias`, `numpy.linalg.lstsq`) in the first 4 s of each episode. The success of the runs is 48-51%: the random draws of the probe move the random sequence of the env.

## `ll0-smoke`

**Run.** Smoke run of the new task, 64 envs, tensorboard, 5 iterations, from the init copy of `ia1b` `model_74048` (Nov 28 2026). Code: branch `feat/mount-load-latch`, uncommitted.

```
uv run train Mjlab-Piplus-Mount-Rebase-LoadLatch --env.scene.num-envs 64 --env.scene.env-spacing 1.0 --agent.logger tensorboard --agent.run-name ll0-smoke --agent.max-iterations 5 --agent.resume True --agent.load-run 2026-11-28_00-00-00_init-from-ia1b-74048 --agent.load-checkpoint model_74048.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7
```

**Outcome:** the loop runs (iterations 74049 to 74053, gate level 7).

Evaluation of `ia1b` `model_74048` on the new task (play config, the load latch with the torque error), command of the probe with `--task Mjlab-Piplus-Mount-Rebase-LoadLatch`: success 48%; task latch fired 99%, false 2.4%, delay +180 ms.

Checks: `tests/test_mount_rebase.py` load-latch tests pass (the static foot force equals MuJoCo on 10 random leg poses). C1 67 tasks, 0 problems. C2 0 differences after `--update-baseline` (only the new task). C3 3036 checkpoints, 0 problems.

**Video** `model_74052` (Nov 28 2026 18:14): [video.mp4](../media/mount_load_latch/ll0-smoke_74052.mp4)

![ll0-smoke model_74052](../media/mount_load_latch/ll0-smoke_74052.gif)

## `ll1-loadlatch`

**Run.** Warm start from the init copy of `ia1b` `model_74048`, 3000 iterations (74048 → 77048). The recipe of `ia1c-slowdown`: gate at level 7 (ball-floor damping 20), threshold 0.4, `down_factor` 0.6, `hold_iters` 500. Started by the tmux session `wait-ll1` (server `tmux -L mjlab`) after the end of `ia1c-slowdown` (decision of the user, Nov 28 2026), in the tmux session `train-ll1-loadlatch`. Code: branch `feat/mount-load-latch`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-LoadLatch --name ll1-loadlatch --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-28_00-00-00_init-from-ia1b-74048 --agent.load-checkpoint model_74048.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --env.rewards.early-end.weight -50 --agent.max-iterations 3000 --agent.seed 42
```

**Outcome:** started Nov 28 2026 21:35 (`ia1c-slowdown` ended 21:34), finished at iteration 77047 (`model_77047`), gate level 7 for the whole run, share 0.319 (mean of iterations 76548-77047; 0.298 in the first 500). `ia1c-slowdown` over the same iterations: 0.301 to 0.316. Wandb `en90ic3i`.

Evaluation of `model_77047` on its task (play config, load latch with the torque error), level command of `ia1b` of mount_imu_accel (Nov 29 2026): level 5 (ball-floor damping 80) 99%, level 6 (40) 98%, level 7 (20) 93%, level 9 (simulation) 53%. `ia1c-slowdown` `model_77000` at level 9: 54%. Load probe at level 9: task latch fired 100%, with less than 10% of the weight on the higher foot 1.6% (`ia1c-slowdown` `model_79947`, sole gap latch: 100%), median +220 ms after the load onset (`ia1c`: −140 ms).

Reading: the load latch costs no success at the same iteration count (53% against 54%) and does not fire before the foot carries load.

**Video** `model_77047` (Nov 29 2026 01:37): [video.mp4](../media/mount_load_latch/ll1-loadlatch_77047.mp4)

![ll1-loadlatch model_77047](../media/mount_load_latch/ll1-loadlatch_77047.gif)

## `ll1b`

**Run.** Resume of `ll1-loadlatch` `model_77047`, 2900 iterations (77047 → 79947), so the total equals `ia1c-slowdown` of mount_imu_accel. Recipe of `ll1` (decision of the user, Nov 29 2026). Started Nov 29 2026 13:31 in the tmux session `train-ll1b` (server `tmux -L mjlab`). Code: branch `feat/mount-load-latch`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-LoadLatch --name ll1b --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-28_21-35-38_ll1-loadlatch --agent.load-checkpoint model_77047.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --env.rewards.early-end.weight -50 --agent.max-iterations 2900 --agent.seed 42
```

**Outcome:** finished Nov 29 2026 at iteration 79946 (`model_79946`), gate level 7 for the whole run, share 0.334 (mean of the last 400 iterations; `ia1c-slowdown`: 0.339). Wandb `3u5u6f9z`.

Evaluation of `model_79946` on its task, level command of `ll1` (Nov 29 2026): level 5 (ball-floor damping 80) 97%, level 6 (40) 98%, level 7 (20) 95%, level 9 (simulation) 59%. `ia1c-slowdown` `model_79947`: 99%, 98%, 96%, 59%. Load probe at level 9: task latch fired 99%, with less than 10% of the weight on the higher foot 1.6%, median +200 ms after the load onset.

Reading: at the same iteration count the load latch gives the success of the sole gap latch (59%) and fires after the foot carries load.

**Video** `model_79946` (Nov 29 2026 17:55): [video.mp4](../media/mount_load_latch/ll1b_79946.mp4)

![ll1b model_79946](../media/mount_load_latch/ll1b_79946.gif)

Export for the robot (Nov 29 2026): `deploy/bitbots/mount_ball_ll1b.onnx`, `.yaml` and `_legs.xml` (local, not in git). ONNX input [1, 1080], ONNX against PyTorch 7.7e-06. The YAML has `on_ball.mode: sole_gap_load`, `load_min: 0.6`, `load_steps: 3`, `load_model: mount_ball_ll1b_legs.xml` (the robot of the task without geoms: body frames, inertials, joints). `deploy/bitbots/mount_obs.py` computes the static foot force with MuJoCo from that model and `joint_states.effort` (`StaticLegs`, the damped solve of the task).

```
uv run --with onnxruntime python scripts/export_mount.py --task Mjlab-Piplus-Mount-Rebase-LoadLatch --checkpoint logs/rsl_rl/piplus_mount_rebase_loadlatch/2026-11-29_13-31-31_ll1b/model_79946.pt --name mount_ball_ll1b
uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball_ll1b.onnx --task Mjlab-Piplus-Mount-Rebase-LoadLatch --num-envs 256 --seed 0
```

`scripts/sim2sim_onnx.py` (256 envs, seed 0, play config; the torque error of the env set to 0): robot-side input against training input 6e-08 for all terms except `ball_pos`. Static foot force of the higher foot, robot side against env: median 4.6e-06 of the weight with the true joint angles, 4.6e-02 with the encoder readings (the encoder bias of the task; the env computes the latch from the true joint angles). The latches differ on 1227 of 255744 env steps (0.5%); there `ball_pos` differs (up to 1.0 m). Success 52% (`mount_ball_ia1b`, same command and task `-ContactCurr-Accel`: 46%).

## Swing speed of `ll1b` (Nov 30 2026)

The Bit-Bots simulation test of `mount_ball_ll1b` (bitbots session, Nov 30 2026) reported: the swing foot rose at about 1.3 m/s, pushed the ball away, and the load latch fired with the foot in the air; the robot fell 80 ms later. The two static foot loads summed to −3 to +6 of the robot weight during the swing (1.0 standing). Probe of `model_79946` in mjlab, command of the probe with `--task Mjlab-Piplus-Mount-Rebase-LoadLatch` (512 envs, exact torques for the load sum):

| Phase | High foot speed p5 / median / p95 (m/s) | Vertical speed p5 / median / p95 (m/s) | Load sum of both feet p5 / median / p95 |
|---|---|---|---|
| both low | 0.38 / 1.00 / 2.25 | −1.01 / +0.16 / +1.52 | −5.98 / +0.93 / +7.10 |
| lifted, no touch | 0.37 / 1.52 / 2.04 | −0.91 / +0.35 / +1.27 | −12.23 / +0.56 / +7.00 |
| touch below 30% | 0.21 / 0.53 / 1.49 | −0.60 / −0.12 / +0.33 | −5.53 / +1.18 / +7.23 |
| load 30-70% | 0.23 / 0.51 / 1.24 | −0.44 / −0.07 / +0.28 | −5.70 / +1.68 / +11.42 |
| load at least 70% | 0.22 / 0.49 / 1.03 | −0.31 / 0.00 / +0.30 | −9.37 / +1.63 / +13.03 |
| held stance | 0.22 / 0.60 / 1.26 | −0.56 / 0.00 / +0.63 | −9.53 / +0.78 / +8.55 |

High foot speed when the task latch fired: 0.28 / 0.52 / 0.77 m/s (p5 / median / p95).

Reading: the policy swings the foot as fast in mjlab as in the Bit-Bots simulation (median 1.5 m/s while lifted, vertical p95 1.3 m/s). The static load is as noisy in mjlab; the latch fires correctly there because the foot lands on the ball within the swing. In the Bit-Bots test the foot missed the ball (ball pushed away), then stayed in the air, where 3 noisy steps passed the load condition.
