# mount_hcm_safe: a mount inside the fall rule of the robot, robust to latency and damping

Status: active (Dec 7 2026). The cold starts with history 15 did not mount (`hs1b` to `hs6`). Warm start from `hs7` (history 5): `hs9b` holds the HCM rule at the trained contact; `hs9c` (contact curriculum) running.
Code: branch `feat/mount-load-latch`, uncommitted. Files: `tasks/ball_mount_min/piplus_mount_cfg.py` (flags `hcm_fall`, `wide_dynamics`; `piplus_mount_cfg::hcm_falling`, `piplus_mount_cfg::hcm_fall_termination`, `piplus_mount_cfg::hcm_scale_curriculum`, `piplus_mount_cfg::lag_range`), `tasks/ball_mount_min/__init__.py` (`REBASE_VARIANTS`), `scripts/eval_policy.py` (`--leg-dynamics`, `--physics`, `--flat-motor`, `--latency-steps`, `--contact-level`, fall peaks and flight in `--load-probe`), `scripts/make_padded_init.py` (`--critic-norm`, `--reset-optimizer`), `tests/test_mount_rebase.py`.
Tasks: `Mjlab-Piplus-Mount-Rebase-HcmSafe`.
Log: [mount_hcm_safe_log.md](mount_hcm_safe_log.md). Run ID prefix: `hs`.

## Why

The Bit-Bots simulation tests of `sw2` (mount_slow_swing log, Dec 1 2026) and the replays in mjlab showed three problems of the `ll1b` / `sw2` policies:

- The mount is a short jump onto the ball: both feet leave the floor before the latch in every episode (up to 120 ms in mjlab, 210 ms in the Bit-Bots simulation).
- The HCM (hardware control manager) of the robot calls every mount of `sw2` a fall, also every successful one: the base rotates at 5-7.5 rad/s at 21-29° tilt, 3-7 times the limit of the HCM. With the HCM rule, `sw2` has 0% success in mjlab.
- The policy fails below 10 ms loop latency (0 ms: 0%, 5 ms: 1%, 10 ms: 31% success) and with the leg damping 0.8 of the Bit-Bots simulation (1%); training drew 10-25 ms and damping 0-0.15 from the rosbag fit. The Bit-Bots simulation has about 5 ms latency and damping 0.8.

The user chose a cold start with the fall rule and wider dynamics (Dec 1 2026), together with a Bit-Bots simulation made representative for the mount test (bitbots session).

## Design

Task `Mjlab-Piplus-Mount-Rebase-HcmSafe`: flags of `-LoadLatch` (contact critic, actor history 15, contact curriculum, accelerometer, load latch) plus `hcm_fall=True` and `wide_dynamics=True` of `piplus_mount_env_cfg`. Log group `piplus_mount_rebase_hcmsafe`. No `swing_speed` reward (it did not slow the swing in `sw2`).

**Termination `hcm_fall`** (`piplus_mount_cfg::hcm_falling`, `piplus_mount_cfg::hcm_fall_termination`). The fall rule of the Mini Pi+ HCM (bitbots_hcm `decisions/falling.py`, `hcm_piplus.yaml`, from the bitbots session): per axis, the fused roll (asin(−g_y)) and pitch (asin(g_x)) from the gravity vector in the base frame and the gyro of the same axis (base angular velocity x, y). An axis fires when |gyro| > scale × 4 rad/s × max(40° − |angle|, 0) / 40° while it rotates away from upright (angle × gyro > 0) or is past 40°. A fall when it fires at 2 control steps in a row (40 ms without a stable sample). Training and play. The gyro has no noise in the rule.

**Curriculum term `hcm_scale`** (`piplus_mount_cfg::hcm_scale_curriculum`, training only). The scale is 3 (`HCM_START_SCALE`) until the final stage of `stage_curriculum`, then it goes linearly to 1 over 4000 iterations (`HCM_RAMP_ITERS`). Play uses scale 1 (the rule of the robot).

**Wider dynamics** (`wide_dynamics`). Loop latency from 0 to the lag of the stage curriculum, at most 5 physics steps (0-25 ms; curriculum term `lag_range` instead of `lag_cap`; play 0-25 ms). Leg joint damping 0-0.8 N m s/rad (`WIDE_DAMPING_RANGE`), frictionloss 0-0.5 N m (`WIDE_FRICTION_RANGE`); armature unchanged.

The observation terms and sizes (actor 1080, critic 95), the rewards, the network, and the latch are the ones of `-LoadLatch`.

**Run.** Cold start through all stages and the contact curriculum, the gate rule of `ia1c` (threshold 0.4, `down_factor` 0.6, `hold_iters` 500), `early_end` weight 0 (a resume at the final stage can set it).

**Measure.** HCM falls in successful episodes 0% (play rule), flight before the latch, success at the contact of the simulation, success with latency 0 and 5 ms and with damping 0.8 (`eval_policy.py --latency-steps`, `--leg-dynamics`), latch in the air.
