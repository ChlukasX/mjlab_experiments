# mount_kin_latch run log

Design: [mount_kin_latch.md](mount_kin_latch.md). Run ID prefix `kl`. Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch`.

Start of all runs: a copy of `rf1-robotfit` `model_37450.pt` (SHA-256 `1baf930df68eb21c…`, byte-identical to the protected checkpoint) as `logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_00-00-00_init-from-rf1-37450`.

Check before the runs (256 envs, play config, `rf1` `model_37450`, 2 s): the latch fired in 100% of the envs, median 0.22 s after the start; the per-episode gap error spans ±0.015 m.

## `kl0-smoke`

Smoke run, 40 iterations (37450 → 37490), warm start from `rf1-robotfit` `model_37450`, 64 environments, tensorboard (no wandb). The loop runs, no error. `Curriculum/stage/stage` 8 and `Curriculum/com_gate/com_gate` 0.04 from the first iteration. Last iteration: mean reward 95.5, episode length 395, `Episode_Reward/free_foot_contact` −0.41.

```
uv run train Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name kl0-smoke --agent.max-iterations 40 --agent.resume True --agent.load-run 2026-11-15_00-00-00_init-from-rf1-37450 --agent.load-checkpoint model_37450.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50
```

## `kl1-kinlatch`

Warm start from `rf1-robotfit` `model_37450`, stage 8, last gate level (0.04 m) without the stage-8 ramp, `early_end` −50, 1500 iterations (37450 → 38950), seed 42, 4096 envs. The recipe of `rf1-robotfit`; only the latch differs. Wandb `0u2i2mrv`, run directory `2026-11-15_17-17-31_kl1-kinlatch`, started Nov 15 2026 17:17 in the tmux session `mjlab-train-kl1` (the command ran inside the session, without `--tmux`). Code: branch `feat/mount-kin-latch`, uncommitted (the diff is in the run directory, `git/`). The GPU was not shared: about 4 s per iteration.

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --name kl1-kinlatch --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-15_00-00-00_init-from-rf1-37450 --agent.load-checkpoint model_37450.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50 --agent.max-iterations 1500 --agent.seed 42
```

**Outcome:** finished 1500 iterations (37450 → 38950, last checkpoint `model_38949`). Stable: no NaN. Mean of 20 iterations at each point:

| Iteration | Mean reward | Episode length | Stance share (0.04 m gate) | `free_foot_contact` | `torque_demand` | `early_end` | `time_out` / iteration | `base_too_low` / iteration | `fell_over` / iteration |
|---|---|---|---|---|---|---|---|---|---|
| 37700 | 257.9 | 635 | 0.47 | −0.51 | −0.88 | −1.51 | 2.64 | 3.08 | 0.55 |
| 38200 | 238.4 | 608 | 0.46 | −0.46 | −0.93 | −1.55 | 2.59 | 3.28 | 0.52 |
| 38700 | 238.1 | 595 | 0.47 | −0.44 | −0.96 | −1.55 | 2.60 | 3.27 | 0.50 |
| 38949 | 226.7 | 577 | 0.46 | −0.41 | −0.99 | −1.60 | 2.54 | 3.51 | 0.57 |

**Evaluation.** `scripts/eval_policy.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --checkpoint <model> --num-envs 512 --seed 0 --gait --probe` (play config of this task: latch on the sole gap with the ±0.015 m error; mount spawn). First row: `rf1-robotfit` `model_37450` on this task (the init copy):

| Policy | Success | Survived | Taps per 10 s | Stance segment median / p90 | `r_hip_pitch` at the force limit | Base tilt |
|---|---|---|---|---|---|---|
| `rf1` `model_37450` | 70% | 75% | 0.3 | 0.28 s / 4.32 s | 36% | 15.1° |
| `kl1` `model_37700` | 81% | 88% | 0.4 | 0.26 s / 3.50 s | 37% | 14.9° |
| `kl1` `model_37950` | 82% | 87% | 0.4 | 0.24 s / 3.78 s | 37% | 14.9° |
| `kl1` `model_38200` | 82% | 88% | 0.4 | 0.24 s / 3.42 s | 35% | 14.8° |
| `kl1` `model_38450` | 83% | 88% | 0.3 | 0.24 s / 3.52 s | 36% | 15.3° |
| `kl1` `model_38949` | 84% | 86% | 0.2 | 0.28 s / 4.08 s | 38% | 15.9° |

Seeds and the two deploy conditions (same command without `--gait --probe`; success / survived):

| Policy | Seed 1 | Seed 2 | Seed 0, `--obs-noise` | Seed 0, `--act-lag 6 6` (30 ms) |
|---|---|---|---|---|
| `kl1` `model_38200` | 83% / 89% | 84% / 88% | 69% / 80% | 62% / 70% |
| `kl1` `model_38450` | 84% / 89% | 83% / 88% | 72% / 81% | 59% / 66% |
| `kl1` `model_38949` | 82% / 86% | 82% / 85% | 68% / 80% | 48% / 53% |

For comparison, `rf1` `model_37450` on `-RobotFit` (latch on the floor height, [mount_robot_fit log](../mount_robot_fit/mount_robot_fit_log.md)): 83 / 84 / 82% success and 86 / 88 / 86% survived at seeds 0 / 1 / 2, 69% / 81% with the noise, 67% / 74% at 30 ms.

Reading: with the latch on the sole gap the policy reaches the success and survival of `rf1` with the floor latch, within 250 iterations. Success and survival stay flat over the run, but the margin at 30 ms falls with training: 62% at `model_38200`, 59% at `model_38450`, 48% at `model_38949`. The latch fires earlier than before (about 0.2 s after the start); the gait on the ball is unchanged.
