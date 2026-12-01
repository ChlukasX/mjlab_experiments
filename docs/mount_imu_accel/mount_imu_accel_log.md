# mount_imu_accel run log

## Checks before `ia1` (Nov 27 2026)

- `uv run pytest`: 223 passed. `ruff check` and `ruff format --check` on the changed files: clean.
- C1: 66 tasks, 0 problems. C2: 0 differences after `--update-baseline` (new task only). C3: 2720 checkpoints, 0 problems.
- Smoke run `ia0-smoke-warm` (`uv run train`, 64 envs, tensorboard, 20 iterations, warm start of `ia1`): runs; gate level 4; action std 0.69.
- Normalizer values: a rollout of the padded checkpoint with a placeholder normalizer (scratchpad script, play config, 256 envs, 500 steps, foot-ball sliding friction 1.0; 79576 samples of the alive envs after step 50). Mean (−1.33, 2.09, 9.55), standard deviation (5.92, 3.60, 8.07), 1% and 99% quantiles x −13.8 / 11.3, y −7.4 / 12.0, z −2.3 / 30.5 m/s². The raw accelerometer at the last physics step: standard deviation (6.8, 4.3, 8.8), maximum 159 m/s².

Init copy:

```
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_mount_rebase_contactcurr/2026-11-26_22-42-47_ct1c-adaptive/model_62250.pt logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_00-00-00_init-from-ct1c-62250/model_62250.pt 95 --actor-append 15 -1.3,2.1,9.6 5.9,3.6,8.1
```

## `ia1-accel`

**Run.** Warm start from `ct1c-adaptive` `model_62250` (actor padded, 1035 to 1080 inputs), 5900 iterations (62250 → 68150), recipe of `ct1c`. Started Nov 27 2026 00:08 in the tmux session `train-ia1-accel` (server `tmux -L mjlab`). Code: branch `feat/mount-imu-accel`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --name ia1-accel --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-27_00-00-00_init-from-ct1c-62250 --agent.load-checkpoint model_62250.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 4 --env.curriculum.contact.params.advance-share 0.4 --env.rewards.early-end.weight -50 --agent.max-iterations 5900 --agent.seed 42
```

**Outcome:** finished Nov 27 2026 14:18 at iteration 68149 (`model_68149`), gate level 6, share 0.37, mean reward 78, episode length 276 steps. `ia1b` resumes it.

**Progress at iteration 67573 (Nov 27 2026 12:58).** Gate level 4 to 5 at iteration 63696 (share 0.35 at the start, 0.38 at 63600), 5 to 6 at 64986, down to 5 at 65127, 6 again at 65350. At level 6 the share went from 0.32 to 0.36 (iterations 65400 to 67573). Action std 0.69 to 0.70. Wandb `gz9xl20x`.

Evaluation of `model_67550` with the contact of the simulation (ball-floor: the `ball_floor` pair of the task), ball 0.11 m / 0.41 kg, 512 envs:

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --checkpoint logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_00-08-21_ia1-accel/model_67550.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu <mu> --slip-probe
```

| Foot-ball sliding friction | Success | `ct1c` `model_62250` | Foot-ball tangential speed (m/s) | force min/mean < 0.3 | Ball skid (m/s) |
|---|---|---|---|---|---|
| 1.0 | 91% | 67% | 0.266 | 46.9% | 0.044 |
| 0.4 | 37% | 4% | 0.363 | 62.6% | 0.058 |

Values of the slip probe for all envs. `ct1c` at 0.4: 0.454 m/s, 67.7%, 0.083 m/s (docs/mount_contact_curriculum).

## `ia1b`

**Run.** Resume of `ia1-accel` `model_68149`, 5900 iterations (68149 → 74049), recipe of `ia1` with the gate start level at the final level of `ia1` (6) (decision of the user, Nov 27 2026). Started Nov 27 2026 14:18 in the tmux session `train-ia1b` (server `tmux -L mjlab`) by a scratchpad script that waited for the end of `ia1`. Code: branch `feat/mount-imu-accel`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --name ia1b --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-27_00-08-21_ia1-accel --agent.load-checkpoint model_68149.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 6 --env.curriculum.contact.params.advance-share 0.4 --env.rewards.early-end.weight -50 --agent.max-iterations 5900 --agent.seed 42
```

**Outcome:** finished Nov 28 2026 at iteration 74048 (`model_74048`), gate level 6, share 0.41, mean reward 56, episode length 241 steps. About 9.7 s per iteration (the GPU ran a training and a play job of another user). Wandb `xiiiu3og`.

The share at level 6 went from 0.37 (iteration 68200) to 0.40 (iteration 70981). From iteration 70982 the gate went up to level 7 (ball-floor damping 20) 10 times: at iterations 70982, 71301, 71606, 71908, 72208, 72522, 72822, 73123, 73423 and 73723. Each time the share fell from about 0.40 to 0.28 to 0.31 within 100 iterations, and the gate went down to level 6 after the minimum 100 iterations at the level. The share at level 6 between the attempts was 0.39 to 0.41.

Evaluation of `model_74048` with the contact of the simulation, ball 0.11 m / 0.41 kg, 512 envs (command of `ia1`, checkpoint `logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_14-18-28_ia1b/model_74048.pt`):

| Foot-ball sliding friction | Success | `ia1` `model_67550` | Foot-ball tangential speed (m/s) | force min/mean < 0.3 | Ball skid (m/s) |
|---|---|---|---|---|---|
| 1.0 | 91% | 91% | 0.228 | 45.3% | 0.041 |
| 0.4 | 49% | 37% | 0.328 | 62.3% | 0.051 |

Reading: at the contact of the simulation the success is 49%, 1 point below the measure of 50%. The policy did not train at ball-floor damping 20 for more than 100 iterations at a time.

Evaluation of `model_74048` at the gate levels (Nov 28 2026), for a real-robot test on a floor that is possibly more damped than the simulation. Foot-ball sliding friction 0.4, ball 0.11 m / 0.41 kg (FIFA size 5), 512 envs:

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --checkpoint logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_14-18-28_ia1b/model_74048.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu 0.4 --ball-floor 5000 <damping> <mu> 0.01 0.01
```

| Level | Ball-floor damping | Ball-floor sliding friction | Success |
|---|---|---|---|
| 5 | 80 | 1.0 | 98% |
| 6 | 40 | 1.0 | 97% |
| 7 | 20 | 1.0 | 90% |
| 9 (simulation) | 20 | 0.4 | 49% |

Reading: the ball-floor sliding friction, not the damping, causes most of the loss at the contact of the simulation.

Export for the robot (Nov 28 2026): `deploy/bitbots/mount_ball_ia1b.onnx` and `.yaml` (local, not in git). ONNX input [1, 1080], ONNX against PyTorch 6.7e-06. The YAML has the new entry `observations` (`history: 15`, `accel: true`); `deploy/bitbots/mount_obs.py` takes both. `scripts/sim2sim_onnx.py` (64 envs, seed 0, play contact = simulation): robot-side input against training input 6e-08 for all terms except `ball_pos` (4.5e-02: the script feeds the true ball, the task the camera model), success 48%.

```
uv run --with onnxruntime python scripts/export_mount.py --task Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --checkpoint logs/rsl_rl/piplus_mount_rebase_contactcurr_accel/2026-11-27_14-18-28_ia1b/model_74048.pt --name mount_ball_ia1b
uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball_ia1b.onnx --task Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --num-envs 64 --seed 0
```

## `ia1c-slowdown`

**Run.** Resume of `ia1b` `model_74048`, 5900 iterations (74048 → 79948). The gate starts at level 7 (ball-floor damping 20). The gate goes down only below 0.6 of the threshold (share 0.24) and only after 500 iterations at the level (`down_factor` 0.6, `hold_iters` 500; `ia1b`: 0.75 and 100), so the policy trains at level 7 (decision of the user, Nov 28 2026). Everything else is the recipe of `ia1b`. Started Nov 28 2026 12:31 in the tmux session `train-ia1c-slowdown` (server `tmux -L mjlab`). Code: branch `feat/mount-imu-accel`, uncommitted.

Checks: `uv run pytest` 223 passed. C1 66 tasks, 0 problems. C2 0 differences after `--update-baseline`: the params `down_factor` and `hold_iters` of the curriculum term `contact` change the fingerprint of `-ContactCurr` and `-ContactCurr-Accel`; their defaults keep the old rule. C3 2961 checkpoints, 0 problems. Smoke run `ia0-smoke-down` (64 envs, tensorboard, 5 iterations): `params/env.yaml` holds `down_factor: 0.6` and `hold_iters: 500`, gate level 7.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel --name ia1c-slowdown --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-27_14-18-28_ia1b --agent.load-checkpoint model_74048.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --env.rewards.early-end.weight -50 --agent.max-iterations 5900 --agent.seed 42
```

**Outcome:** finished Nov 28 2026 21:34 at iteration 79947 (`model_79947`), gate level 7 for the whole run, share 0.339 (mean of the last 400 iterations; 0.301 in the first 500). The gate never went down. Wandb `orz5qfla`.

Evaluation of `model_79947` with the level command of `ia1b` (Nov 29 2026): level 5 (ball-floor damping 80) 99%, level 6 (40) 98%, level 7 (20) 96%, level 9 (simulation) 59%. At the contact of the simulation 59%, 10 points above `ia1b` and above the measure of 50%. `model_77000` (for the comparison with `ll1-loadlatch` of mount_load_latch, same iteration count): level 9 54%.

Progress (Nov 28 2026, iteration 75800): gate level 7 from the start, share 0.30 to 0.32 (mean of 250 iterations: 0.302 at 74048-74297, 0.310 at 75548-75789). Evaluation of `model_75800` with the level command of `ia1b`: level 5 98%, level 6 96%, level 7 90%, level 9 (simulation) 45%.

**Video** `model_79947` (Nov 28 2026 21:35): [video.mp4](../media/mount_imu_accel/ia1c-slowdown_79947.mp4)

![ia1c-slowdown model_79947](../media/mount_imu_accel/ia1c-slowdown_79947.gif)
