# mount_kin_latch: the on-ball latch on a signal the robot has

Status: active (Nov 16 2026). Selected policy: `kl1-kinlatch` `model_38200` (protected checkpoint; selected by the user on Nov 16 2026). It replaces `rf1-robotfit` `model_37450` for the deploy.
Code: branch `feat/mount-kin-latch` (off `feat/deploy-mount`). Files: `tasks/ball_mount_min/piplus_ball_mount_kinlatch_cfg.py`, `tests/test_kinlatch.py`.
Tasks: `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch`.
Log: [mount_kin_latch_log.md](mount_kin_latch_log.md). Run ID prefix: `kl`.

## Why

The actor input `ball_pos` gives the ball position from the camera until the robot is on the ball, and the kinematic ball estimate (from the support foot) after it. The switch is a latch. In every earlier task it fires when the base is more than 0.42 m above the floor while upright. The robot has no floor reference: it gets the base height above its lowest sole corner, which peaks at about 0.405 m during the mount. With that signal the latch of the selected policy `rf1-robotfit` `model_37450` almost never fires, and the success falls from 83% to 9%. A lower threshold on the robot works only in a window of about 5 mm ([deploy_mount log](../deploy_mount/deploy_mount_log.md), "On-ball latch from the robot's signals").

## Design

Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch` (flag `KinLatch`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch`). The factory `piplus_ball_mount_kinlatch_env_cfg` calls the `-RobotFit` factory and replaces the function of the actor term `ball_pos` by `ball_pos_sole_gap_latch`. The observation terms and their sizes, the actions, the rewards, the robot model and the network are the same, so the `rf1-robotfit` actor and critic load.

**Latch.** `ball_pos_sole_gap_latch` latches when the sole gap plus a per-episode error is above `SOLE_GAP_LATCH` while the torso is upright (tilt below `max_tilt`, 0.79 rad as before). Then it calls `ball_pos_until_on_ball`, which never latches by the height, so the camera estimate before the latch and the kinematic ball estimate after it are unchanged.

| Quantity | Value | Why |
|---|---|---|
| sole gap | lowest corner of the higher sole minus lowest corner of the lower sole (m, vertical) | the robot computes it from the IMU and the leg kinematics |
| `SOLE_GAP_LATCH` | 0.12 m | ball top 0.166 m or more (size 3); standing about 0 |
| `SOLE_GAP_ERROR` | ±0.015 m per episode, uniform | about the kinematics error of the encoder bias; in play too |
| switch | the stage curriculum's `height_threshold` (below 1e8: on) | the latch stays off before stage 7, as before |

**Side effect.** The latch now fires when the first foot is up on the ball (about 0.2 s after the start), not after the weight transfer (about 0.7 s). `free_foot_contact` (`-NoTap`) reads the same latch, so it now also acts on the last floor contacts of the mount.

**Robot side.** The node computes the same gap from the sole frames (tf, `r_sole` and `l_sole` corners) and the IMU orientation, and latches at the same threshold.

**Run.** Warm start from `rf1-robotfit` `model_37450` with its settings (stage 8, last gate level without the ramp, `early_end` −50), seed 42, 4096 envs, 1500 iterations. `rf1` had its best checkpoints 400 to 800 iterations after its warm start, so the checkpoints are compared.

**How the result is measured.** `scripts/eval_policy.py --num-envs 512 --seed 0 --gait --probe` on the play config of this task, seeds 0 to 2, plus `--obs-noise` and `--act-lag 6 6`, against `rf1` `model_37450` on `-RobotFit`.

## Result

With the latch on the sole gap, the policy reaches the success and the survival that `rf1-robotfit` had with the floor latch, which the robot cannot use: `kl1-kinlatch` `model_38200` holds the stance in 82 to 84% of the episodes and survives in 88 to 89% (seeds 0 to 2, gap error ±0.015 m). `rf1` on the new latch, without training: 70% and 75%. The policy relearns the latch within 250 iterations. Success and survival stay flat over the run; the margin at 30 ms latency falls with training, so the selected checkpoint is an early one. The numbers are in the [log](mount_kin_latch_log.md).

The export of `model_38200` and its sim2sim check are in the [deploy_mount log](../deploy_mount/deploy_mount_log.md).

## Next steps

- The robot node computes the sole gap from the ankle roll link poses (tf) and the IMU, with the sole corners of the YAML: [deploy_mount](../deploy_mount/deploy_mount.md).
- The sole corners of the training (`SOLE_CORNERS`) differ from the sole corner frames of the robot description by 1 to 2 cm. The node uses the corners of the YAML, so it computes what the training computed.

## Re-run

Copy `rf1-robotfit` `model_37450.pt` as `logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_00-00-00_init-from-rf1-37450/`. The full launch command of `kl1-kinlatch` is in the [log](mount_kin_latch_log.md). The selected checkpoint is `model_38200` of that run, not its last one.

