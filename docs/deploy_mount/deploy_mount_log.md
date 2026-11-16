# deploy_mount log

Design and interface: [deploy_mount.md](deploy_mount.md).

## Export of `bob2-up05` (Oct 29 2026)

`scripts/export_mount.py --checkpoint logs/rsl_rl/piplus_ball_mountmin_blindonball/2026-10-15_11-49-58_bob2-up05/model_39988.pt` → `deploy/bitbots/mount_ball.{onnx,yaml}` (the `bob1` export is kept as `mount_ball_bob1.*`; the parameter files are identical). ONNX against PyTorch: max difference 6.9e-6.

`scripts/sim2sim_onnx.py` (512 envs, 20 s, batch-1 ONNX, robot-side observation from raw signals with the ±0.015 rad encoder bias): **96% success, 97% survive** (`bob1`: 93% / 97%). Largest observation difference 1.5e-2 (the encoder bias); first-step targets identical.

## Robustness sweep, `bob2-up05` (Oct 29 2026)

One factor at a time on `MountMin-BlindOnBall` (play config: pushes on, ball-estimate error ±3/±3/±1 cm per episode as in training, observation noise off unless stated). `scripts/eval_mountbalance.py`, 2048 envs, 20 s, `--seed 0` (new flag: the seed used to be random, which explains the ±2 points between earlier evals of the same checkpoint). New flags: `--obs-noise`, `--obs-delay` (control steps, 20 ms; `--obs-delay-terms` to pick terms; the previous action is never delayed), `--act-lag` (physics steps, 5 ms), `--encoder-bias` (range and the actor reads biased angles), `--latch-height-bias`, `--kp-range`, `--ball-radius`, `--ball-mass`, `--ball-solid`.

Success by ball size 1-2 / 3 / 4-5 (radius <0.083 / 0.083-0.097 / >0.097 m):

| Condition | Size 1-2 | Size 3 | Size 4-5 | Success | Survive |
|---|---|---|---|---|---|
| baseline, seeds 0 / 1 / 2 | 90-92% | 99% | 99-100% | **96 / 97 / 96%** | 98-99% |
| observation noise on (training levels) | 78% | 96% | 98% | 90% | 95% |
| encoder bias ±0.015 rad, read by the actor (trained bias range, not in the training obs) | 87% | 96% | 98% | 94% | 96% |
| encoder bias ±0.03 | 81% | 90% | 94% | 89% | 92% |
| encoder bias ±0.05 | 65% | 82% | 87% | 78% | 84% |
| **training-like:** noise on + encoder bias ±0.015 | 71% | 94% | 97% | **87%** | 92% |
| actuator lag 15 ms fixed (top of the trained 0-15 ms) | 87% | 97% | 99% | 94% | 96% |
| actuator lag 20 ms fixed | 42% | 68% | 77% | 62% | 66% |
| actuator lag 25 ms fixed | 28% | 55% | 58% | 47% | 49% |
| actuator lag 20-30 ms | 12% | 36% | 43% | 30% | 33% |
| actuator lag 30-40 ms | 0% | 0% | 0% | 0% | 0% |
| observation delay 20 ms, all terms but the previous action | 0% | 0% | 0% | 0% | 0% |
| observation delay 20 ms, `ball_pos` only (256 envs) | | | | 95% | 95% |
| observation delay 20 ms, `projected_gravity` only (256 envs) | | | | 97% | 99% |
| observation delay 20 ms, `joint_pos` only (256 envs) | | | | 5% | 8% |
| observation delay 20 ms, `joint_vel` only (256 envs) | | | | 12% | 19% |
| observation delay 20 ms, `base_ang_vel` only (256 envs) | | | | 3% | 5% |
| latch height estimate +2 cm (latches early) | 91% | 99% | 100% | 96% | 99% |
| latch height estimate −2 cm (latches late) | 92% | 99% | 99% | 97% | 99% |
| latch height estimate +4 cm | 0% | 0% | 0% | 0% | 0% |
| latch height estimate −4 cm | 91% | 98% | 99% | 96% | 98% |
| kp, kd ×0.6-1.4 (trained 0.8-1.2) | 89% | 98% | 99% | 95% | 98% |
| kp, kd ×0.5-0.8 (weak motors) | 78% | 98% | 100% | 92% | 98% |
| ball r 0.077 m (RoboCup ball, `soccer_ipm` default) | 96% | | | 96% | 98% |
| ball r 0.10 m | | | 99% | 99% | 99% |
| ball r 0.11 m | | | 99% | 99% | 99% |
| `bitbots_mujoco_sim` ball: r 0.07 m, 0.205 kg, solid | 89% | | | 89% | 98% |

**Findings**
- **Latency is the blocker.** The policy holds up to the trained 15 ms and falls apart past it: 62% at 20 ms, 47% at 25 ms, 0% from 30 ms. A 20 ms delay of any fast proprioceptive signal (joint angles, joint velocities, gyro) alone takes it to 3-12%; delaying the gravity vector or the ball input does nothing. A ROS loop (IMU → node → HCM → motor bus) is very likely above 15 ms in total, so this policy will most likely not work on the robot as is.
- **The headline 96-97% is optimistic.** All evaluations so far ran without the observation noise the policy was trained with (play config). With the noise and the encoder bias the actor will see on the robot: 87%, and 71% on size 1-2 balls.
- **Encoder bias** beyond the trained ±0.015 rad costs 5 points at ±0.03 and 16 at ±0.05; the calibration of the real joints matters.
- **The latch is safe in one direction only:** a height estimate reading low (late latch) costs nothing even at −4 cm; reading high by 4 cm latches while standing on the floor (base at most 0.379 m) and fails everything. On the robot, raising the threshold to ~0.44 m gives margin for free (equivalent to the −2 cm row: 97%).
- **Gains** ±40% and the RoboCup and size 4-5 balls are fine (96-99%). Weak motors and the solid size-1 ball of the Bit-Bots simulator hurt the small balls only (78% / 89%). For sim2sim in `bitbots_mujoco_sim`, put a size 4-5 ball in the scene.

**Next:** resume `bob2-up05` with observation delay and a wider actuator lag (range to be set from a measured or estimated robot loop latency), encoder bias in the actor observation (`joint_pos_rel(biased=True)`) and a wider bias range; evaluate with `--obs-noise` from now on.

## Export of `cc2-fall50` (Nov 14 2026)

Policy: `cc2-fall50` `model_36649` (task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter`), selected in [mount_com_center](../mount_com_center/mount_com_center.md). Files: `deploy/bitbots/mount_ball_cc2.{onnx,yaml}` (not in git). The `bob2-up05` files `mount_ball.{onnx,yaml}` are kept.

Change of the export chain before the export: the policy was trained with bounded actions (the runner clips the raw output to ±7, `clip_actions`). The ONNX model does not contain this clip. `scripts/export_mount.py` now builds the env with the clip of the task's runner and writes it to the YAML (`joints.action_clip`, 7.0; null for tasks without it). `deploy/bitbots/mount_obs.py` (`MountObs`, new argument `action_clip`, default None) clips the raw output before the joint target and stores the clipped output as the next "last action" input, as in training. `scripts/sim2sim_onnx.py` builds the env with the clip and passes `action_clip` to `MountObs`. New flag `--seed`.

```
uv run --with onnxruntime python scripts/export_mount.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter/2026-11-13_21-53-14_cc2-fall50/model_36649.pt --name mount_ball_cc2
```

ONNX against PyTorch: max difference 4.3e-6. YAML: legs kp 50 / kd 1.1, arms kp 6 / kd 0.6, `action_clip` 7.0, latch height 0.42 m and tilt 0.79 rad, `kin_ball_radius` 0.11 (size 5; set it to the radius of the ball in use), `start_hold_s` 0.

**sim2sim** (`scripts/sim2sim_onnx.py`: ONNX with batch 1, the observation built by `mount_obs.py` from raw signals, play config of the task, 512 envs, 20 s, mount spawn):

| Seed | Success | Survived | Max obs difference | First-step target difference |
|---|---|---|---|---|
| default (none) | 70% | 81% | 1.33e-6 | 0 |
| 0 | 76% | 83% | 1.35e-6 | 0 |

`eval_policy.py` on the same policy (512 envs): success 75 / 74 / 73%, survived 82 / 82 / 81% for seeds 0 / 1 / 2. With the same seed the sim2sim result equals the eval result within one point, and the robot-side observation equals the training observation. The 70% of the run without a seed is a different draw of the randomization.

```
uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball_cc2.onnx --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter --num-envs 512 --seed 0
```

## Robustness sweep, `cc2-fall50` (Nov 14 2026)

One factor at a time. `scripts/eval_policy.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit --checkpoint <cc2-fall50 model_36649> --num-envs 512 --seed 0 <flags>`, mount spawn, play config (actuator lag 10-25 ms, pushes on, observation noise off unless stated). Success = held stance in 90% of the last 3 s.

| Condition | Flags | Success size 3 | Success size 4-5 | Success | Survived |
|---|---|---|---|---|---|
| baseline | — | 68% | 80% | 74% | 82% |
| training observation noise | `--obs-noise` | 53% | 66% | 59% | 76% |
| lag 10 ms | `--act-lag 2 2` | 71% | 74% | 72% | 78% |
| lag 20 ms | `--act-lag 4 4` | 81% | 87% | 83% | 89% |
| lag 30 ms | `--act-lag 6 6` | 34% | 51% | 42% | 60% |
| lag 40 ms | `--act-lag 8 8` | 0% | 0% | 0% | 1% |
| lag 10-40 ms | `--act-lag 2 8` | 14% | 21% | 17% | 33% |
| sensor delay 20 ms (on top of the lag) | `--obs-delay 1` | 0% | 0% | 0% | 0% |
| noise and lag 20 ms | `--obs-noise --act-lag 4 4` | 69% | 75% | 72% | 81% |
| encoder bias ±0.03 rad | `--encoder-bias 0.03` | 71% | 80% | 75% | 84% |
| kp and kd ×0.75 | `--kp-range 0.75 0.75` | 61% | 70% | 65% | 81% |
| kp and kd ×1.5 | `--kp-range 1.5 1.5` | 38% | 48% | 43% | 54% |
| kp and kd ×2 | `--kp-range 2.0 2.0` | 7% | 5% | 6% | 9% |
| ball of the stack simulation (r 0.11 m, 0.41 kg) | `--ball-radius 0.11 --ball-mass 0.41` | — | 76% | 76% | 83% |
| size 3 ball (r 0.085 m) | `--ball-radius 0.085` | 66% | — | 66% | 79% |
| ball position error ±5/±5/±2 cm | `--ball-obs-bias 0.05 0.05 0.02` | 73% | 78% | 75% | 84% |
| latch height reads 2 cm high | `--latch-height-bias 0.02` | 68% | 77% | 72% | 82% |
| latch height reads 4 cm low | `--latch-height-bias -0.04` | 72% | 79% | 75% | 86% |
| latch height reads 4 cm high | `--latch-height-bias 0.04` | 43% | 15% | 30% | 36% |

Reading:

- **Latency is the limit.** The policy holds up to 20-25 ms of actuator lag (the trained range is 10-25 ms) and fails above it: 42% at 30 ms, 0% at 40 ms. A sensor delay of one control step (20 ms) on top of the trained lag takes the success to 0%. The fit of [mount_actuator_fit](../mount_actuator_fit/mount_actuator_fit.md) measured command to torque only; the delay from the sensors to the command is not measured.
- **Gains:** the policy needs the gains of the YAML (legs kp 50, kd 1.1). At ×1.5 the success halves, at ×2 it is 6%. The robot model of the Bit-Bots stack simulation has leg kp 100: a test there needs the gains of the YAML.
- **Latch:** a height that reads high (latch too early) costs much from 4 cm; a height that reads low costs nothing up to 4 cm. A robot-side height estimate must err low.
- Encoder bias, ball position error, the ball of the stack simulation and a kp drop to ×0.75 cost 0 to 9 points. The training observation noise costs 15 points.

## Stack robot model against the training model (Nov 14 2026)

Comparison of `bitbots_main` `src/bitbots_simulation/bitbots_mujoco_sim/xml/pi_plus.xml` (branch `feature/balance_ball_rl`) with the training model (`get_spec_with_arms()`): the joint axes, the body positions, the masses and the inertias are the same. Differences:

- **Shoulder roll zero:** the training model turns `r_shoulder_roll_link` and `l_shoulder_roll_link` by −0.3 / +0.3 rad about x (`euler` in `piplus.xml`); the stack model does not turn them. The same arm pose reads 0.3 rad apart.
- **Hip roll range:** training −1.0 to 0.15 rad (right; mirrored left), stack −3.1 to 0.15 rad.
- **Collision primitives:** the torso, head, elbow and wrist primitives differ.
- **Gains and joint dynamics:** stack legs kp 100 / kv 1.0, arms kp 30; training legs kp 50 / kv 1.1, arms kp 6, leg dynamics of `-ActFit`.

The team said (Nov 14 2026) that the gain difference is normal, and that the zero positions are critical; they prefer a retraining to a remapping.

**Zero-shot probe.** `cc2-fall50` `model_36649` on the training model with the stack's shoulder roll zero and hip roll range patched into the robot spec (everything else of the play config unchanged). The probe ran `scripts/eval_policy.py` through this patch of the robot `spec_fn` (one-off, not kept):

```python
def patch(spec):
    for side in ("r", "l"):
        b = spec.body(f"{side}_shoulder_roll_link")
        b.alt.type = mujoco.mjtOrientation.mjORIENTATION_QUAT  # the XML uses euler, which wins
        b.quat = [1, 0, 0, 0]
        spec.joint(f"{side}_hip_roll_joint").range = [-3.1, 0.15] if side == "r" else [-0.15, 3.1]
```

| Model | Success, seeds 0 / 1 / 2 | Survived, seeds 0 / 1 / 2 |
|---|---|---|
| training model | 75 / 74 / 73% | 82 / 82 / 81% |
| shoulder roll zero of the stack only (seed 0) | 80% | 88% |
| shoulder roll zero and hip roll range of the stack | 78 / 81 / 77% | 87 / 89 / 86% |

The policy loses nothing on the stack geometry (a check of the patch showed the compiled shoulder frames at identity and the hip ranges of the stack; a first try without the `alt.type` line left the frames unchanged and is not counted).

## Export of `rf1-robotfit` (Nov 14 2026)

Policy: `rf1-robotfit` `model_37450` (task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit`), selected in [mount_robot_fit](../mount_robot_fit/mount_robot_fit.md). It replaces `cc2-fall50` for the deploy. Files: `deploy/bitbots/mount_ball_rf1.{onnx,yaml}` (not in git; the `cc2` files are kept).

Change of `scripts/export_mount.py` before the export:

- **Gains:** the `-RobotFit` legs are explicit PD actuators. MuJoCo holds them as motors (gain 1, no bias), so the gains of the MuJoCo actuator are wrong for them. The script now takes kp and kd of an explicit PD actuator from its default stiffness and damping (the values before the gain randomization), and the gains of the other actuators from MuJoCo, as before.
- **Limits:** `lower_limits` and `upper_limits` now come from the clip of the action term, which training applied, and from the joint range of the model only for tasks without a clip. `-RobotFit` widens the hip roll range of the model (stack geometry) but not the clip (−1.0 to 0.15 rad).
- Check: a new export of `cc2-fall50` with the changed script gives a YAML equal to the file of the first export (all lines after the header).

```
uv run --with onnxruntime python scripts/export_mount.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit/2026-11-14_14-59-04_rf1-robotfit/model_37450.pt --name mount_ball_rf1
```

ONNX against PyTorch: max difference 4.3e-6. YAML: legs kp 50 / kd 1.1, arms kp 6 / kd 0.6, hip roll limits −1.0 to 0.15 rad (right; left mirrored), `action_clip` 7.0, latch height 0.42 m and tilt 0.79 rad, `kin_ball_radius` 0.11 (set it to the radius of the ball in use), `start_hold_s` 0.

**sim2sim** (512 envs, 20 s, mount spawn, seed 0): **success 84%, survived 88%**; robot-side observation against training observation 1.32e-6; first-step targets identical. `eval_policy.py` with the same seed: 83% and 86%.

```
uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball_rf1.onnx --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit --num-envs 512 --seed 0
```

The motor curve is a property of the real actuator, so the node does not reproduce it. The YAML has no curve parameters.

## On-ball latch from the robot's signals (Nov 15 2026)

The latch of every exported policy fires when the base (IMU) is more than 0.42 m above the floor while upright. The robot has no floor reference. From the IMU and the leg kinematics it gets the base height above its lowest sole corner: equal to the floor height while a foot stands on the floor, but measured to the free foot once both feet are off the floor.

**Probe `--latch-kinematic`** (new flag of `scripts/eval_policy.py`): the latch reads the base height above the lowest sole corner (`sole_clearance`) instead of the height above the floor, with the threshold of the task (0.42 m), or the threshold minus `--latch-height-bias`. Policy `rf1-robotfit` `model_37450`, task `-RobotFit`, 512 envs, seed 0:

| Latch signal and threshold | Latch fired | Fired at (median) | Success | Survived |
|---|---|---|---|---|
| height above the floor, 0.42 m (training) | 100% | 0.68 s | 84% | 87% |
| above the lowest sole corner, 0.42 m | 0-1% (seeds 0, 1) | — | 9-10% | 9-11% |
| above the lowest sole corner, 0.385 m | 100% | 0.24 s | 68% | 69% |
| above the lowest sole corner, 0.39 m | 100% | 0.28 s | 83% | 88% |
| above the lowest sole corner, 0.395 m | 99% | 0.30 s | 78% | 84% |
| above the lowest sole corner, 0.40 m | 92% | 0.32 s | 61% | 64% |
| above the lowest sole corner, 0.405 m | 54% | 0.32 s | 33% | 35% |

The kinematic height peaks at 0.405 m (median per episode; p90 0.411 m), the floor height at 0.536 m: the floor height passes 0.42 m only after both feet are off the floor. Without the latch the policy fails (9%). A threshold of 0.39 m works in the simulation, but 5 mm off costs 5 to 15 points, and the robot's kinematic height has errors of about 1 cm (encoder bias). The first row is a check of the probe: the same wrapper with the lowest corner set to the floor (0 m) reproduces the trained result. That check and the per-episode maxima of the heights came from a copy of `eval_policy.py` with these lines changed (one-off, not kept): `lowest = sole_clearance(env, env._kin_feet).min(dim=-1).values * 0.0`, and the maxima of `height` and of `root_link_pos_w[:, 2]` over the episode steps.

**Sole gap.** A signal with more margin: the vertical gap between the lowest corners of the two soles, about 0 standing and the ball top height (0.166 m or more) with one foot on the ball and the other on the floor. A copy of `eval_policy.py` with `--latch-kinematic` (one-off, not kept) replaced the latch height and threshold by

```python
cl = sole_clearance(env, env._kin_feet)
height = cl.max(dim=-1).values - cl.min(dim=-1).values  # sole gap
height = height + env._gap_err  # per episode, uniform +-GAP_ERR, drawn at the episode start
threshold = float(os.environ["GAP"])
```

| Sole gap threshold | Gap error | Latch fired, at (median) | Success | Survived |
|---|---|---|---|---|
| 0.06 m | 0 / ±1.5 cm | 100%, 0.20 s | 46% / 43% | 48% / 46% |
| 0.10 m | 0 / ±1.5 cm | 100%, 0.22 s | 62% / 62% | 64% / 65% |
| 0.14 m | 0 / ±1.5 cm | 100%, 0.26 s | 83% / 79% | 85% / 83% |

The low thresholds fire while a foot swings up, before it is on the ball; `rf1` was not trained for that. The latch on the sole gap is trained in [mount_kin_latch](../mount_kin_latch/mount_kin_latch.md).

## Export of `kl1-kinlatch` (Nov 16 2026)

Policy: `kl1-kinlatch` `model_38200` (task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch`), selected in [mount_kin_latch](../mount_kin_latch/mount_kin_latch.md). It replaces `rf1-robotfit` for the deploy. Files: `deploy/bitbots/mount_ball_kl1.{onnx,yaml}` (not in git; the earlier files are kept).

Changes before the export:

- `scripts/export_mount.py`: `on_ball.mode` is `sole_gap` for a task whose `ball_pos` term has the parameter `gap`, with `on_ball.sole_gap` (the threshold, m) and `on_ball.sole_corners` (the four sole corners in the ankle roll link frame, `SOLE_CORNERS` of the training); for the other tasks `base_height` with `on_ball.height`, as before.
- `deploy/bitbots/mount_obs.py` (`MountObs`): new arguments `on_ball_mode` (default `base_height`, the old behavior), `on_ball_sole_gap`, `sole_corners`; new method `sole_gap(ankle_pos_b, ankle_rot_b, gravity_b)`; `build` takes the ankle roll link rotations in the IMU frame (`ankle_rot_b`, [2, 3, 3]) and needs them every step in mode `sole_gap`.
- `scripts/sim2sim_onnx.py`: passes the ankle roll link rotations in the base frame and the latch settings of the YAML to `MountObs`; sets the gap error of the env to 0 (the node has no error model), as it does for `kin_bias`.

```
uv run --with onnxruntime python scripts/export_mount.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --name mount_ball_kl1
```

ONNX against PyTorch: max difference 5.1e-6. YAML: as `mount_ball_rf1.yaml`, but `on_ball`: `mode: sole_gap`, `sole_gap: 0.12`, `sole_corners` (x −0.10 and 0.065 m, y ±0.035 m, z −0.05 m in the ankle roll link frame), `max_tilt: 0.79`, no `height`.

**sim2sim** (512 envs, 20 s, mount spawn, seed 0): **success 82%, survived 86%**; robot-side observation against training observation 1.31e-6, including the ball input, so the latch computed by `MountObs.sole_gap` fires on the same step as the training latch; first-step targets identical. `eval_policy.py` with the same seed (gap error ±0.015 m): 82% and 88%. The `rf1` export (YAML without `on_ball.mode`) through the changed scripts: 85% and 88%, observation difference 1.37e-6.

```
uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball_kl1.onnx --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch --num-envs 512 --seed 0
```

**Robot frames.** The sole corner frames of `piplus_description` (`r_sole_front_left` and the others) lie 1 to 2 cm from the training corners (in the ankle roll link frame: front x 0.049 m against 0.065 m, back x −0.111 m against −0.10 m). The node must use the corners of the YAML on the ankle roll link frames, not the sole corner frames.
