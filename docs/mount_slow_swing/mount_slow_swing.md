# mount_slow_swing: a slower swing foot and a latch that needs a slow foot

Status: active (Nov 30 2026). `sw1` stopped (the latch speed condition kept the latch from firing); task changed to the swing penalty only (weight −8); `sw2` finished: 59% at the contact of the simulation (`ll1b` 59%), swing not slower (median 1.46 m/s).
Code: branch `feat/mount-load-latch`, uncommitted. Files: `tasks/ball_mount_min/piplus_mount_cfg.py` (flag `slow_mount`, `piplus_mount_cfg::swing_speed`, `piplus_mount_cfg::foot_speed_rel_base` for the probe), `tasks/ball_mount_min/__init__.py` (`REBASE_VARIANTS`), `scripts/eval_policy.py` (`--load-probe`: foot speed and load sum), `tests/test_mount_rebase.py`.
Tasks: `Mjlab-Piplus-Mount-Rebase-SlowMount`.
Log: [mount_slow_swing_log.md](mount_slow_swing_log.md). Run ID prefix: `sw`.

## Why

The Bit-Bots simulation test of `ll1b` (mount_load_latch log, section "Swing speed of `ll1b`") showed: the swing foot rose at about 1.3 m/s, pushed the ball away, and the load latch fired with the foot in the air. The probe in mjlab shows the same speed (median 1.5 m/s while the foot is lifted without ball contact). The static foot force J^T F = g(q) − τ has no velocity and acceleration terms: during a fast swing, the two foot loads sum to −12 to +7 of the robot weight instead of about 1. The user asked for a slower mount by retraining, with both parts below (Nov 30 2026).

## Design

Task `Mjlab-Piplus-Mount-Rebase-SlowMount`: flags of `-LoadLatch` plus `slow_mount=True` of `piplus_mount_env_cfg`. Log group `piplus_mount_rebase_slowmount`.

**Reward `swing_speed`** (`piplus_mount_cfg::swing_speed`, weight −8, `SWING_SPEED_WEIGHT`). Before the on-ball latch: the world speed of the higher foot above 0.5 m/s (`SWING_SPEED_CAP`), squared, (m/s)². After the latch: 0. A speed below the cap costs nothing.

**Latch.** The latch of `-LoadLatch`, unchanged. The first version (run `sw1`) also needed the higher foot slower than 0.5 m/s relative to the base; a foot on the ball moves at a median 0.83 m/s relative to the swaying base, so the latch did not fire (log, `sw1`). A run of 5 loaded steps and a mean of the load over 3 to 8 steps latched more often in the air than the run of 3 steps (log, rule sweep).

The observation terms and sizes (actor 1080, critic 95), the curriculum, and the network are the same as in `-LoadLatch`.

**Measure.** Swing speed of the higher foot while lifted without ball contact (median below 0.5 m/s), spread of the load sum, latch with less than 10% of the weight on the higher foot, success at the contact of the simulation against `ll1b` (59%).
