# mount_slow_swing run log

## `sw0-smoke`

**Run.** Smoke run of the new task, 64 envs, tensorboard, 5 iterations, from the init copy of `ll1b` `model_79946` of mount_load_latch (`logs/rsl_rl/piplus_mount_rebase_slowmount/2026-11-30_00-00-00_init-from-ll1b-79946/`, model only) (Nov 30 2026). Code: branch `feat/mount-load-latch`, uncommitted.

```
uv run train Mjlab-Piplus-Mount-Rebase-SlowMount --env.scene.num-envs 64 --env.scene.env-spacing 1.0 --agent.logger tensorboard --agent.run-name sw0-smoke --agent.max-iterations 5 --agent.resume True --agent.load-run 2026-11-30_00-00-00_init-from-ll1b-79946 --agent.load-checkpoint model_79946.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7
```

**Outcome:** the loop runs (iterations 79947 to 79951). `Episode_Reward/swing_speed` −0.095.

Checks: `tests/test_mount_rebase.py` slow-mount tests pass. C1 68 tasks, 0 problems. C2 0 differences after `--update-baseline`: the new task, and `-LoadLatch` (the source of `ball_pos_load_latch` with the new parameter `speed_max`; its default keeps the latch). C3 3205 checkpoints, 0 problems.

**Video** `model_79950` (Nov 30 2026 15:53): [video.mp4](../media/mount_slow_swing/sw0-smoke_79950.mp4)

![sw0-smoke model_79950](../media/mount_slow_swing/sw0-smoke_79950.gif)

## `sw1`

**Run.** Warm start from the init copy of `ll1b` `model_79946`, 3000 iterations (79946 → 82946). The recipe of `ll1b`: gate at level 7 (ball-floor damping 20), threshold 0.4, `down_factor` 0.6, `hold_iters` 500 (decision of the user, Nov 30 2026: warm start first, cold start later as the deploy candidate). Started Nov 30 2026 15:54 in the tmux session `train-sw1` (server `tmux -L mjlab`). Code: branch `feat/mount-load-latch`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-SlowMount --name sw1 --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-30_00-00-00_init-from-ll1b-79946 --agent.load-checkpoint model_79946.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --env.rewards.early-end.weight -50 --agent.max-iterations 3000 --agent.seed 42
```

**Task version:** the first design: `swing_speed` weight −2; the latch also needed the higher foot slower than 0.5 m/s relative to the base (`LATCH_SPEED_MAX`).

**Outcome:** stopped Nov 30 2026 at iteration 81250 (`model_81250`), decision of the user. Gate level 7, share 0.297 / 0.319 / 0.312 (means of iterations 79946-80445 / 80446-80945 / 80946-81146), `swing_speed` −0.12 per episode, flat. Wandb `xqlny5gx`.

Probe of `model_81100` (task `-SlowMount`, contact of the simulation, 512 envs): success 51% (`ll1b`: 59%); task latch fired in about 0% of the episodes. Speed of the higher foot (median): lifted without ball contact 1.31 m/s (`ll1b` 1.52 m/s); with at least 70% of the weight on the ball 0.49 m/s in the world, 0.83 m/s relative to the base (p5 0.46, p95 1.28); held stance 0.91 m/s relative to the base. The latch speed condition is not met by a foot on the ball: the base sways. `ball_pos` stayed the camera estimate for the whole episode.

## Latch rule sweep (Nov 30 2026)

`ll1b` `model_79946`, task `-LoadLatch`, contact of the simulation, 512 envs, `eval_policy.py --load-probe` (rules on the static load of the higher foot with the torque error of the task, with sole gap and upright). Success 60%.

| Rule | Fired | Fired with less than 10% of the weight on the foot | Median delay after the load onset |
|---|---|---|---|
| load > 0.6, 3 steps in a row (task latch) | 99% | 1.4% | +200 ms |
| load > 0.6, 5 steps in a row | 54% | 7.6% | +260 ms |
| mean of 3 steps > 0.6 | 100% | 3.5% | +120 ms |
| mean of 5 steps > 0.6 | 100% | 5.3% | +180 ms |
| mean of 5 steps > 0.5 | 100% | 6.6% | +140 ms |
| mean of 8 steps > 0.5 | 99% | 2.4% | +180 ms |

The same checkpoint on `-SlowMount` with a 5-step latch: success 43%, latch fired in 56%, 10.8% of them in the air. Decision: the latch of `-LoadLatch` stays; `-SlowMount` changes only the reward (weight −8).

## `sw2`

**Run.** Warm start from the init copy of `ll1b` `model_79946`, 3000 iterations (79946 → 82946), recipe of `sw1`. Task version: `swing_speed` weight −8, latch of `-LoadLatch` (decision of the user, Nov 30 2026). Smoke run `sw0-smoke-b` (64 envs, 3 iterations, tensorboard): `swing_speed` −0.135. Started Nov 30 2026 17:56 in the tmux session `train-sw2` (server `tmux -L mjlab`). Code: branch `feat/mount-load-latch`, uncommitted. Checks: `tests/test_mount_rebase.py` 18 passed; C1 68 tasks, 0 problems; C2 0 differences after `--update-baseline` (only `-SlowMount`); C3 3234 checkpoints, 0 problems.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-SlowMount --name sw2 --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-30_00-00-00_init-from-ll1b-79946 --agent.load-checkpoint model_79946.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.start-level 7 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --env.rewards.early-end.weight -50 --agent.max-iterations 3000 --agent.seed 42
```

**Outcome:** finished Nov 30 2026 at iteration 82945 (`model_82945`), gate level 7 for the whole run, share 0.334 / 0.339 / 0.338 / 0.342 / 0.343 (means of 500 iterations from 79946), `swing_speed` −0.138 in the first 500 iterations, −0.128 from iteration 81000 on (flat). Wandb `ra91kot0`.

Probe of `model_81450` (task `-SlowMount`, contact of the simulation, 512 envs): success 68%; lifted foot speed median 1.50 m/s; latch with less than 10% of the weight on the foot 0.8%.

Evaluation of `model_82945`, level command of `ll1` of mount_load_latch (Nov 30 2026): level 5 (ball-floor damping 80) 99%, level 6 (40) 98%, level 7 (20) 95%, level 9 (simulation) 59%. Load probe at level 9: lifted foot speed 0.38 / 1.46 / 2.01 m/s (p5 / median / p95), vertical p95 +1.26 m/s; task latch fired 100%, with less than 10% of the weight on the higher foot 0.8%, median +200 ms after the load onset, foot speed at the latch median 0.48 m/s.

Reading: the warm start with weight −8 does not slow the swing (median 1.46 m/s; `ll1b` 1.52 m/s). Success equals `ll1b` (59%); the 68% of `model_81450` is not kept. The latch fires in the air half as often as in `ll1b` (0.8% against 1.6%).

**Video** `model_82945` (Nov 30 2026 21:58): [video.mp4](../media/mount_slow_swing/sw2_82945.mp4)

![sw2 model_82945](../media/mount_slow_swing/sw2_82945.gif)

Export for the robot (Dec 1 2026): `deploy/bitbots/mount_ball_sw2.onnx`, `.yaml` and `_legs.xml` (local, not in git). ONNX against PyTorch 6.7e-06. The YAML equals the one of `mount_ball_ll1b` except the names; the leg model is identical. `scripts/sim2sim_onnx.py` (128 envs, seed 0): robot-side input against training input 6e-08 for all terms except `ball_pos`; static foot force with the true joint angles median 4.1e-06 of the weight; the latches differ on 245 of 127872 env steps (encoder bias); success 54%. Handed to the Bit-Bots session for the simulation test (decision of the user).

```
uv run --with onnxruntime python scripts/export_mount.py --task Mjlab-Piplus-Mount-Rebase-SlowMount --checkpoint logs/rsl_rl/piplus_mount_rebase_slowmount/2026-11-30_17-56-08_sw2/model_82945.pt --name mount_ball_sw2
uv run --with onnxruntime python scripts/sim2sim_onnx.py --onnx deploy/bitbots/mount_ball_sw2.onnx --task Mjlab-Piplus-Mount-Rebase-SlowMount --num-envs 128 --seed 0
```

## Stance foot and dynamics against the Bit-Bots simulation (Dec 1 2026)

The Bit-Bots simulation test of `mount_ball_sw2` (bitbots session, Dec 1 2026, with the IPM-plane correction of the ball input) reported: the planted foot lifted off during the swing, the swing foot knocked the ball sideways, the load latch fired on 3 noisy steps with the foot not on the ball, and the robot fell.

Probe of `sw2` `model_82945` in mjlab (task `-SlowMount`, contact of the simulation, 512 envs, `eval_policy.py --load-probe`), success 57%: before the latch both feet were more than 1 cm above the floor in 100% of the episodes, for 3 steps or more in 90%, at most 120 ms. While the higher foot was lifted without ball contact, the lower sole was more than 1 cm up in 46% of the steps (p95 21.7 cm). Reading: the mount of `sw2` is a short jump onto the ball in mjlab too.

Training model (`-SlowMount`, nominal values of the play config) against the Bit-Bots simulation (`bitbots_mujoco_sim/xml/pi_plus.xml`, `adult_field.xml`):

| Quantity | mjlab training | Bit-Bots simulation |
|---|---|---|
| Timestep, control | 0.005 s, decimation 4 (50 Hz) | 0.002 s, node at 50 Hz |
| Solver | implicitfast, 100 iterations, 50 line search | Euler (eulerdamp off), 3 iterations, 5 line search |
| Leg joint damping | 0.05 N m s/rad (training: 0-0.15, rosbag fit) | 0.8 |
| Leg armature | 0.02 kg m² (training: hips 0.02-0.044, others 0.017-0.025) | 0.01316 |
| Leg frictionloss | 0.3 N m (training: 0.2-0.5) | 0 |
| Leg actuator | explicit PD in torch (kp 50, kd 1.1; training scales 0.75-1.1, 0.65-1.1), 20 N m, torque-speed curve (zero torque at 8 rad/s) | MuJoCo position actuator with the kp, kd of the joint command, force range ±20 N m, no torque-speed curve |
| Loop latency | 10-25 ms | not modelled in the simulation |
| Foot-floor friction | 0.6 (foot geoms with priority 1) | 1.0 |
| Foot collision geoms | box and 4 capsules per foot | the same |

The leg damping, frictionloss, armature and the torque-speed curve of training come from the fit to the RoboCup 2026 game rosbags (docs/mount_actuator_fit): the Bit-Bots simulation has 5-16 times the damping of the fit and no torque-speed curve.

## Fall detection of the robot against training (Dec 1 2026)

The Bit-Bots simulation test with ground-truth contacts (bitbots session, Dec 1 2026) showed the whole robot in the air for 210 ms before the landing on the ball, and the HCM (hardware control manager) of the robot reported a fall during the hop, before the landing; the policy stopped there. The Mini Pi+ HCM detects a fall at a gyro rate of 4 rad/s (scaled by the tilt) or at 40° orientation (bitbots session).

Training terminations of `-SlowMount` (training and play): `time_out`, `fell_over` (tilt above 60°), `body_on_floor`, `base_too_low` (base below 0.3 m), `ball_escaped` (ball more than 3 m away). No limit on the angular rate.

Probe of `sw2` `model_82945` (`eval_policy.py --load-probe`, contact of the simulation, 512 envs, success 57%): peak base roll and pitch rate (gyro x, y) and tilt per env, mount window = start to 0.5 s after the task latch:

| Envs, window | Gyro x, y peak p5 / median / p95 | Above 4 rad/s | Tilt peak p5 / median / p95 | Above 40° |
|---|---|---|---|---|
| successful, mount | 5.1 / 6.2 / 7.5 rad/s | 100% | 21 / 25 / 29° | 0% |
| successful, episode | 5.1 / 6.2 / 7.5 rad/s | 100% | 22 / 26 / 31° | 0% |
| failed, mount | 5.1 / 6.3 / 7.6 rad/s | 100% | 22 / 25 / 29° | 0% |
| failed, episode | 5.2 / 6.3 / 7.7 rad/s | 100% | 25 / 38 / 59° | 46% |

Reading: every mount of `sw2`, also every successful one, passes 4 rad/s; the tilt stays below 40°. A fall detector with the unscaled gyro limit of the HCM stops every mount.

## Replay of `sw2` with the dynamics of the Bit-Bots simulation (Dec 1 2026)

`sw2` `model_82945`, task `-SlowMount`, contact of the simulation, 512 envs, `eval_policy.py --load-probe` with the new options `--leg-dynamics DAMPING FRICTIONLOSS ARMATURE` (the same leg values in every env instead of the startup randomization) and `--physics TIMESTEP ITERATIONS LS_ITERATIONS INTEGRATOR` (the decimation keeps the control step at 20 ms; the contact sensor histories follow the decimation). "In the air": the task latch fired with less than 10% of the robot weight on the higher foot.

| Dynamics | Options | Success | Latch in the air | Longest flight before the latch |
|---|---|---|---|---|
| training | | 60% | 0.8% | 120 ms |
| leg damping 0.8 | `--leg-dynamics 0.8 0.3 0.02` | 1% | 1.4% | 960 ms |
| Bit-Bots legs | `--leg-dynamics 0.8 0 0.01316` | 0% | 1.0% | 420 ms |
| Bit-Bots solver | `--physics 0.005 3 5 implicitfast` | 72% | 1.2% | 760 ms |
| Bit-Bots timestep | `--physics 0.002 100 50 implicitfast` | 72% | 0.8% | |
| Bit-Bots physics | `--physics 0.002 3 5 euler` | 72% | 0.6% | 120 ms |
| Bit-Bots physics and legs | `--physics 0.002 3 5 euler --leg-dynamics 0.8 0 0.01316` | 12% | 0.2% | 220 ms |

The first run of the three cases with timestep 0.002 s kept the contact sensor history of 4 physics steps (8 ms of the 20 ms control step) and gave 8.6-10.5% "in the air": an artifact of the probe; the rows above are the reruns with the full history.

Actuator model and loop latency (same command; options `--flat-motor`: the DC-motor leg actuators without the torque-speed curve, the effort limit at every speed; `--latency-steps MIN MAX`: the loop latency of all actuators in physics steps, training 2-5 = 10-25 ms):

| Dynamics | Options | Success | Latch in the air |
|---|---|---|---|
| flat motor | `--flat-motor` | 61% | 1.0% |
| latency 0 ms | `--latency-steps 0 0` | 0% | 4.9% |
| latency 5 ms | `--latency-steps 1 1` | 1% | 2.2% |
| latency 10 ms | `--latency-steps 2 2` | 31% | 1.0% |
| latency 25 ms | `--latency-steps 5 5` | 53% | 0.2% |
| flat motor, latency 0 ms | `--flat-motor --latency-steps 0 0` | 0% | 3.9% |
| flat motor, latency 0 ms, Bit-Bots physics | `--flat-motor --latency-steps 0 0 --physics 0.002 3 5 euler` | 4% | 2.2% |

Reading: two differences of the Bit-Bots simulation each make `sw2` fail: the leg damping 0.8 (16 times the rosbag fit; it came in with a merge commit, the commented alternative is a motor-spec estimate, bitbots session) and a loop latency below 10 ms (the Bit-Bots simulation does not model the latency; training draws 10-25 ms from the rosbag fit). Without latency the latch also fires in the air more often (4-5%). The torque-speed curve, the solver, the timestep and the integrator do not matter. The policy never saw a latency below 10 ms in training.

Loop latency of the Bit-Bots simulation (bitbots session, Dec 1 2026, real-time factor about 1): the sim clock at the arrival of the joint command minus the stamp of the joint state it was computed from, 200 commands: median 4 ms, p95 8 ms, max 8 ms (2 ms clock resolution); plus about 1 ms for the forwarding and 0-2 ms to the next simulation step: about 5 ms median, 10 ms max end to end. Most of it is the age of the joint state (published every 8 ms). This is the range where `sw2` fails in the replay (0-5 ms: 0-1% success).
