# mount_robot_fit: the selected policy on a robot model fit to the real Mini Pi+

Status: active (Nov 14 2026). Selected policy: `rf1-robotfit` `model_37450` (protected checkpoint; selected by the user on Nov 14 2026). It replaces `cc2-fall50` `model_36649` for the deploy.
Code: branch `feat/mount-robot-fit` (off `feat/deploy-mount`). Files: `tasks/ball_mount_min/piplus_ball_mount_robotfit_cfg.py`, `tests/test_robotfit.py`.
Tasks: `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit`.
Log: [mount_robot_fit_log.md](mount_robot_fit_log.md). Run ID prefix: `rf`.

## Why

The deploy checks of the selected policy `cc2-fall50` `model_36649` ([deploy_mount log](../deploy_mount/deploy_mount_log.md), Nov 14 2026) found two differences between the training model and the real robot:

- **Torque-speed curve.** The 2026 rosbag brief (the source of [mount_actuator_fit](../mount_actuator_fit/mount_actuator_fit.md)) measured the leg motors: full torque up to about 3 rad/s, about zero at 8 rad/s when driving, braking not limited. The training model gives the full torque at any speed. `cc2-fall50` drives its support hip pitch back and forth at about 3 rad/s (velocity sign changes about 18 times per second). Under the measured curve its survival falls from 82% to 32% and its held-stance success from 75% to 28%.
- **Arm zero positions.** The robot model of the Bit-Bots stack simulation turns the shoulder roll frames 0.3 rad from the training model and has a wider hip roll range. `cc2-fall50` loses nothing on that geometry. The team prefers one training model that matches the robot to a remapping on the robot.

The real loop latency is about 20 ms (team, Nov 14 2026), inside the trained range (10-25 ms), so the latency stays.

## Design

Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit` (flag `RobotFit`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit`). The factory `piplus_ball_mount_robotfit_env_cfg` calls the `-ComCenter` factory. The observations, the actions, the rewards and their weights, the curriculum, the terminations, and the network are the same, so the `cc2-fall50` actor and critic load without padding.

**Leg actuators.** `DcMotorActuatorCfg` of mjlab (explicit PD with a linear torque-speed curve on the driving side) replaces the 12 XML position actuators of the legs. The spec function `robotfit_spec` deletes the XML leg actuators, so each leg joint has one actuator.

| Parameter | Value | Source |
|---|---|---|
| kp, kd | 50, 1.1 | the replaced XML actuators |
| force limit | 20 Nm | the replaced XML actuators |
| stall torque | 24.8 Nm | fit to the brief |
| zero-torque speed | 8.0 rad/s | fit to the brief |
| curve scale per environment | 0.9 to 1.1 (startup event `motor_curve`, on the stall torque and the zero-torque speed) | battery voltage is not logged |
| lag | the lag of the `-ComCenter` legs | unchanged |

Delivered driving torque of the curve: 20 Nm to 1.55 rad/s, 15.5 Nm at 3 rad/s, 10.1 at 4.75, 7.0 at 5.75, 3.9 at 6.75, 0.8 at 7.75 rad/s (brief: 15-16, 10, 5.5, 2.5, 1). The randomization of the joint dynamics and of the PD gains of `-ActFit` acts on the new actuators (`dr.pd_gains` scales their per-environment kp and kd).

Check of the actuator implementation (deploy log): `cc2-fall50` with explicit PD and no curve gives 72% success and 82% survival, equal to the XML position actuators (75% and 82%). The drop comes from the curve.

**Arm geometry.** `robotfit_spec` sets the shoulder roll frames to the identity and the hip roll range to the stack values (right −3.1 to 0.15 rad, left mirrored). The target clip of the action is unchanged (hip roll −1.0 to 0.15 rad).

**`torque_demand`.** The base term reads the PD gains of the XML position actuators, which the legs no longer have. `torque_demand_motor` replaces its function (name and weight unchanged): for the legs, the PD torque the policy asks for beyond what the motor delivers at the current joint speed; for the arms, beyond the force limit, as before. Both in units of the force limit, summed over the joints. A command that the motor cannot follow at speed now costs, which gives a slope away from the hip chatter.

**Run.** Warm start from `cc2-fall50` `model_36649` with its settings: stage 8, last gate level (`start_level 5`, `skip_ramp True`), `early_end` −50, seed 42, 4096 envs, 3000 iterations.

**How the result is measured.** `scripts/eval_policy.py --num-envs 512 --seed 0 --gait --probe` on the play config of this task, against `cc2-fall50` on the same play config. Then the latency and gain checks of the deploy sweep.

## Result

The policy relearns the stance under the torque-speed curve. `rf1-robotfit` `model_37450` holds the single-leg stance in 82 to 84% of the episodes and survives in 86 to 88% (play config of this task, seeds 0 to 2). On the old model without the curve, `cc2-fall50` reached 73 to 75% and 81 to 82%. The new policy also has a larger latency margin, loses less to observation noise and saturates the hip less. The numbers are in the [log](mount_robot_fit_log.md).

The best checkpoints come early (iterations 37050 to 37450, about 400 to 800 iterations after the warm start). Longer training makes the policy worse: more falls and more base tilt, in training and in the evaluation.

The export of `model_37450` and its sim2sim check are in the [deploy_mount log](../deploy_mount/deploy_mount_log.md).

## Next steps

- Tests of the export in the Bit-Bots stack simulation, with the gains of the YAML (leg kp 50, kd 1.1): [deploy_mount](../deploy_mount/deploy_mount.md).
- The falls after iteration 37500 are not explained. A run that continues from `model_37450` with a lower learning rate is one test.

## Re-run

Copy `cc2-fall50` `model_36649.pt` as `logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit/2026-11-14_00-00-00_init-from-cc2-36649/`. The full launch command of `rf1-robotfit` is in the [log](mount_robot_fit_log.md). The selected checkpoint is `model_37450` of that run, not its last one.

