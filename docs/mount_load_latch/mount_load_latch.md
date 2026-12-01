# mount_load_latch: the on-ball latch needs load on the foot

Status: active (Nov 29 2026). `ll1b` finished: 59% at the contact of the simulation, equal to `ia1c-slowdown` of mount_imu_accel at the same iteration count; the latch fired with less than 10% of the weight on the foot in 1.6% of the episodes (sole gap latch: 100%).
Code: branch `feat/mount-load-latch` (off `feat/mount-imu-accel`), uncommitted. Files: `tasks/ball_mount_min/piplus_mount_cfg.py` (flag `load_latch`, `piplus_mount_cfg::static_foot_force`, `piplus_mount_cfg::foot_load`, `piplus_mount_cfg::ball_pos_load_latch`), `tasks/ball_mount_min/__init__.py` (`REBASE_VARIANTS`), `scripts/eval_policy.py` (`--load-probe`, `--load-torque-error`), `tests/test_mount_rebase.py`.
Tasks: `Mjlab-Piplus-Mount-Rebase-LoadLatch`.
Log: [mount_load_latch_log.md](mount_load_latch_log.md). Run ID prefix: `ll`.

## Why

The actor input `ball_pos` is the camera estimate until the on-ball latch fires. After the latch it is the kinematic estimate from the support foot, which assumes that the foot is on the ball. The latch of `-KinLatch` fires on the sole gap (above 0.12 m) while the torso is upright. A lifted foot fires it without a contact with the ball.

The load probe of `ia1b` `model_74048` (log, section Probe) shows: the latch fired in 100% of the episodes while the higher foot carried less than 10% of the robot weight, median 140 ms before the first step with half of the weight on the foot. The user asked for a latch that also uses the physical contact of the foot with the ball (Nov 28 2026).

The Mini Pi+ has no foot force sensor. The motor driver (`livelybot_serial` `robot.cc`) publishes the motor torque of each joint in `joint_states.effort` (N m). Joint torques alone do not separate a loaded foot from a lifted foot (knee: area under the curve (AUC) 0.52, best joint hip pitch 0.78): the position controller torque of a moving leg is larger than the load. A static model of the leg separates them better.

## Design

Task `Mjlab-Piplus-Mount-Rebase-LoadLatch`: flags of `-ContactCurr-Accel` plus `load_latch=True` of `piplus_mount_env_cfg`. Log group `piplus_mount_rebase_loadlatch`. The task ID has the flag name only, not `-ContactCurr-Accel`: a task ID has at most 2 variant segments (decision of the user, Nov 28 2026).

**Static foot force** (`piplus_mount_cfg::static_foot_force`). Per leg, the 6 joints (hip pitch, hip roll, thigh, calf, ankle pitch, ankle roll) and the foot wrench F at the origin of the ankle roll link: J^T F = g(q) − τ. J is the 6 × 6 Jacobian of the ankle roll link, g(q) the gravity bias force of the bodies that each joint carries (MuJoCo `qfrc_bias` at zero velocity, nominal masses), τ the motor torque. Velocity and acceleration terms are not in the model. Solve: damped least squares, float64, damping 1e-9 (`LOAD_DAMPING`). The test `test_static_foot_force_equals_mujoco` compares the solution with MuJoCo's Jacobian and bias force.

**Torque reading error** (`piplus_mount_cfg::foot_load`). The motor torque gets a scale 1 ± 0.2 per motor and episode and a noise ± 1.0 N m per step (uniform, `LOAD_TORQUE_SCALE`, `LOAD_TORQUE_NOISE`). Training and play use the error.

**Latch** (`piplus_mount_cfg::ball_pos_load_latch`). The latch fires when, for 3 control steps in a row (`LOAD_LATCH_STEPS`), all of these are true:

- the sole gap plus its per-episode error (± 0.015 m) is above 0.12 m;
- the torso tilt is below `max_tilt`;
- the vertical static foot force of the higher foot is above 0.6 of the robot weight (`LOAD_LATCH_MIN`).

The latch of `ball_pos_camera` gets an infinite gap, so the gap alone does not fire it. The observation terms and sizes (actor 1080, critic 95), the rewards, the curriculum, and the network are the same as in `-ContactCurr-Accel`.

**Warm start.** `ia1b` `model_74048`, copied to `logs/rsl_rl/piplus_mount_rebase_loadlatch/2026-11-28_00-00-00_init-from-ia1b-74048/`. The actor input layout is the same, so no padding.

**Robot side.** The deploy node needs `joint_states.effort` and the same static model (Jacobian and gravity bias force of the leg from the robot model) every control step.

**Measure.** Success at the contact of the simulation against `ia1b` (49%). Latch with less than 10% of the weight on the higher foot: at most 5% of the episodes (`eval_policy.py --load-probe`, row `task latch`).
