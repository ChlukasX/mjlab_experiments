# mount_hcm_safe: a mount inside the fall rule of the robot, robust to latency and damping

Status: finished (Dec 8 2026), goal not met. No policy meets the HCM rule at the contact of the simulation.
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

## Result

The goal is not met: no policy mounts inside the HCM rule at the contact of the simulation. Details and all commands are in the [log](mount_hcm_safe_log.md).

- **Cold start does not mount.** Every cold start with actor history 15 parked in a hover: one sole level over the ball top, the weight on the floor foot (`hs1b`, `hs2` to `hs6`; `-HcmSafe`, `-LoadLatch`, `-ContactCurr`, `-Critic-History`). The cold starts of `-Mount-Rebase` (history 5) mounted at about iteration 1800-2000 (`hs7`, `hs8`). The HCM rule, the wide dynamics, the env count, and the code since Nov 20 are not the cause. The cause is history 15 or the contact critic inputs of `-Critic`; this was not separated.
- **Warm start needs two fixes of the padded init.** `scripts/make_padded_init.py` gained `--critic-norm` and `--reset-optimizer`. Without them a padded copy of `hs7` fell within 1 s under PPO updates.
- **At the trained contact the policy meets the rule.** `hs9b` `model_59999` (warm start from `hs7`, contact curriculum held at level 0): success 98% under the HCM rule at scale 1, 94% at 0 ms latency, 99% at 5 ms, 98% at leg damping 0.8, 97% with the Bit-Bots leg values (`sw2`: 0-1%).
- **At the contact of the simulation it fails.** `hs9b`: success 0% (simulation contact, every latency and damping). The mount is still a short jump (both feet off the floor before the latch in 100% of the envs), and successful mounts peak at about 42° base tilt.
- **The contact curriculum broke the policy.** `hs9c` (resume of `hs9b` with the contact curriculum on) reached contact level 9 within 2000 iterations and degraded at each new stage.

## Next steps

None planned in this experiment (decision of the user, Dec 8 2026: the approach does not work). Open points for a new experiment:

- A cold start that mounts with history 15: separate history 15 from the contact critic inputs (cold start of `-Mount-Rebase-Critic`).
- A contact curriculum that advances only at the final stage, or a manual step-up of the contact by resumes.
- A mount without the jump; the HCM rule alone does not prevent it.

## Re-run

Best checkpoint: `hs9b` `model_59999` (`logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-05_15-07-09_hs9b/`). It needs `hs7` `model_10950` and the init copy of section `hs9-warm-hs7` in the log; the commands of `hs7`, the init copy, `hs9`, and `hs9b` are in the log. Code: commit `2cafe80` (`--critic-norm`, `--reset-optimizer`, `--contact-level`). Evaluation:

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-HcmSafe --checkpoint logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-05_15-07-09_hs9b/model_59999.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --contact-level 0
```
