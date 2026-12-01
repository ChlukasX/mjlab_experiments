# mount_imu_accel: the accelerometer of the IMU as an actor input

Status: active (Nov 28 2026). `ia1b` finished: 49% success at the contact of the simulation (foot-ball sliding friction 0.4). `ia1c-slowdown` finished (Nov 28 2026): 59% at the contact of the simulation, gate level 7, share 0.34.
Code: branch `feat/mount-imu-accel` (off `feat/mount-contact-curriculum`), uncommitted. Files: `tasks/ball_mount_min/piplus_mount_cfg.py` (flag `imu_accel`, `piplus_mount_cfg::base_lin_acc`), `tasks/ball_mount_min/__init__.py` (`REBASE_VARIANTS`), `scripts/make_padded_init.py` (`--actor-append`), `tests/test_mount_rebase.py`.
Tasks: `Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel`.
Log: [mount_imu_accel_log.md](mount_imu_accel_log.md). Run ID prefix: `ia`.

## Why

The contact curriculum stops at foot-ball sliding friction 0.4 ([mount_contact_curriculum log](../mount_contact_curriculum/mount_contact_curriculum_log.md)). In `ct1b` and `ct1c` the running stance share stayed at 0.32 to 0.35 for 2000 iterations at gate level 4. The fixed learning rate 3e-5 and the adaptive learning rate gave the same share: the adaptive schedule held the learning rate at 1.5e-5 to 5e-5.

The slip probe of `ct1c` `model_62250` with the contact of the simulation (same log) shows no single slip event that the failed envs have and the successful envs do not have. At sliding friction 0.4 the ball skids on the floor (0.083 m/s) and the foot-ball force drops below 0.3 of its mean within the control step in 68% of the steps.

A skid of the ball moves the robot without a rotation. The gyro (`base_ang_vel`) and `projected_gravity` do not measure a translation. The joint encoders measure it only through the leg. The accelerometer of the IMU measures it. This is hypothesis 7 of the inventory (observability, decision of the user, Nov 26 2026). The Mini Pi+ has an IMU with an accelerometer. A joint effort or motor current input waits for the answer of the user: it is not known if the robot reports it.

## Design

Task `Mjlab-Piplus-Mount-Rebase-ContactCurr-Accel`: flags of `-ContactCurr` plus `imu_accel=True` of `piplus_mount_env_cfg`. Log group `piplus_mount_rebase_contactcurr_accel`.

**Actor term `base_lin_acc`** (`piplus_mount_cfg::base_lin_acc`), after `ball_pos`. The specific force of the IMU (acceleration minus gravity, so 9.81 m/s² up at rest) in the base frame, m/s². The IMU site is the origin of `base_link`. The value is the mean over the control step: the change of the base velocity over the step, divided by 0.02 s, plus gravity, rotated into the base frame. The first step of an episode gives gravity only. Noise: uniform ±0.5 m/s² (`ACCEL_NOISE`). History 15 steps, as the other actor terms.

The raw MuJoCo accelerometer at the last physics step has peaks above 150 m/s² in the stance (foot-ball contact chatter). The mean over the step has peaks of 78 m/s². The deploy node must give the same value: the mean of the accelerometer samples over the 20 ms control step.

| Actor term | Size | History | Input |
|---|---|---|---|
| `joint_pos` | 20 | 15 | 300 |
| `joint_vel` | 20 | 15 | 300 |
| `projected_gravity` | 3 | 15 | 45 |
| `base_ang_vel` | 3 | 15 | 45 |
| `actions` | 20 | 15 | 300 |
| `ball_pos` | 3 | 15 | 45 |
| `base_lin_acc` | 3 | 15 | 45 |
| total | | | 1080 |

The critic (95 inputs), the rewards, and the curriculum are the same as in `-ContactCurr`.

**Warm start.** `ct1c-adaptive` `model_62250`. `scripts/make_padded_init.py --actor-append` appends 45 zero-weight actor columns: the actor gives the same actions as before. The normalizer count of the checkpoint is about 6e9 samples, so the normalizer of the new columns does not move in training. The script sets it from a rollout of the policy (256 envs, 500 steps, play config, foot-ball sliding friction 1.0): mean (−1.3, 2.1, 9.6), standard deviation (5.9, 3.6, 8.1) m/s².

**Run settings.** The recipe of `ct1c`: gate at level 4, threshold 0.4, adaptive learning rate.

**Measure.** The share at gate level 4 against `ct1c` (0.35). Then the evaluation of `mount_contact_curriculum` with the contact of the simulation: success at least 50%.
