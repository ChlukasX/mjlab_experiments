# mount_robot_fit run log

Design: [mount_robot_fit.md](mount_robot_fit.md). Run ID prefix `rf`. Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit`.

Start of all runs: a copy of `cc2-fall50` `model_36649.pt` (SHA-256 `37fcdf093d70db63…`, byte-identical to the protected checkpoint) as `logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit/2026-11-14_00-00-00_init-from-cc2-36649`.

## `rf0-smoke`

Smoke run, 40 iterations (36649 → 36689), warm start from `cc2-fall50` `model_36649`, 64 environments, tensorboard (no wandb). The loop runs, no error. `Curriculum/stage/stage` 8 and `Curriculum/com_gate/com_gate` 0.04 from the first iteration. Last iteration: mean reward 6.2, episode length 241 (`cc2-fall50` on its own task: about 700), `Episode_Termination/base_too_low` 0.92, `Episode_Reward/torque_demand` −0.37. The warm-started policy falls under the torque-speed curve, as the zero-shot probe showed.

```
uv run train Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name rf0-smoke --agent.max-iterations 40 --agent.resume True --agent.load-run 2026-11-14_00-00-00_init-from-cc2-36649 --agent.load-checkpoint model_36649.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50
```

## `rf1-robotfit`

Warm start from `cc2-fall50` `model_36649`, stage 8, last gate level (0.04 m) without the stage-8 ramp, `early_end` −50, 3000 iterations (36649 → 39649), seed 42, 4096 envs. The recipe of `cc2-fall50`; only the robot model differs. Wandb `ris7csub`, run directory `2026-11-14_14-59-04_rf1-robotfit`, started Nov 14 2026 14:59 in the tmux session `mjlab-train-rf1` (the command ran inside the session, without `--tmux`). Code: branch `feat/mount-robot-fit`, uncommitted (the diff is in the run directory, `git/`). The GPU was not shared: about 4 s per iteration at the start.

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit --name rf1-robotfit --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-14_00-00-00_init-from-cc2-36649 --agent.load-checkpoint model_36649.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50 --agent.max-iterations 3000 --agent.seed 42
```

**Outcome:** finished 3000 iterations (36649 → 39649, last checkpoint `model_39648`). Stable: no NaN. Mean of 20 iterations at each point:

| Iteration | Mean reward | Episode length | Stance share (0.04 m gate) | `torque_demand` | `early_end` | `single_leg_stance` | `stance_duration` | `time_out` / iteration | `base_too_low` / iteration | `fell_over` / iteration |
|---|---|---|---|---|---|---|---|---|---|---|
| 37049 | 265.4 | 611 | 0.47 | −0.75 | −1.49 | 6.05 | 1.31 | 2.72 | 3.33 | 0.39 |
| 37849 | 242.5 | 606 | 0.47 | −0.89 | −1.52 | 5.92 | 1.20 | 2.61 | 3.24 | 0.41 |
| 38649 | 224.4 | 571 | 0.47 | −0.90 | −1.64 | 5.73 | 1.19 | 2.45 | 3.67 | 0.68 |
| 39648 | 195.6 | 525 | 0.46 | −0.92 | −1.74 | 5.39 | 1.22 | 2.33 | 3.96 | 0.87 |

The episode length came back from 241 (`rf0-smoke`) to about 610 within the first 400 iterations. After that the falls rise and the reward falls.

**Evaluation.** `scripts/eval_policy.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit --checkpoint <model> --num-envs 512 --seed 0 --gait --probe` (play config of this task, mount spawn). `cc2-fall50` row: its `model_36649` on this task (the init copy):

| Policy | Success | Survived | Taps per 10 s | Stance segment median / p90 | `r_hip_pitch` at the force limit | Base tilt |
|---|---|---|---|---|---|---|
| `cc2-fall50` `model_36649` | 33% | 39% | 1.2 | 0.12 s / 2.46 s | 44% | 15.2° |
| `rf1` `model_37050` | 82% | 88% | 0.3 | 0.30 s / 4.30 s | 35% | 15.6° |
| `rf1` `model_37450` | 83% | 86% | 0.2 | 0.30 s / 4.23 s | 36% | 15.0° |
| `rf1` `model_38250` | 82% | 85% | 0.3 | 0.24 s / 3.92 s | 37% | 14.0° |
| `rf1` `model_39648` | 79% | 80% | 0.2 | 0.30 s / 4.66 s | 39% | 18.0° |

Seeds and the two deploy conditions (same command without `--gait --probe`; success / survived):

| Policy | Seed 1 | Seed 2 | Seed 0, `--obs-noise` | Seed 0, `--act-lag 6 6` (30 ms) |
|---|---|---|---|---|
| `rf1` `model_37050` | 83% / 88% | 81% / 86% | 69% / 82% | 66% / 76% |
| `rf1` `model_37450` | 84% / 88% | 82% / 86% | 69% / 81% | 67% / 74% |
| `rf1` `model_39648` | 77% / 80% | 76% / 78% | 69% / 74% | 59% / 67% |

For comparison, `cc2-fall50` on its own task (no torque-speed curve, [deploy_mount log](../deploy_mount/deploy_mount_log.md)): 75 / 74 / 73% success and 82 / 82 / 81% survived at seeds 0 / 1 / 2, 59% / 76% with the noise, 42% / 60% at 30 ms.

Reading: the policy relearns the stance under the torque-speed curve in about 400 iterations. The early checkpoints are better than `cc2-fall50` was on the old model: higher success and survival, a larger latency margin, less loss from noise, less hip saturation. Training beyond about iteration 37500 makes the policy worse (more falls, more tilt), in training and in the evaluation.
