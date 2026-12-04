# locomotion_sprout: the Fauna Sprout humanoid in mjlab, standing and velocity-tracked walking

Status: planned (Dec 3 2026). Smoke tests passed; no training run yet.
Code: branch `feat/sprout-robot`, uncommitted. Files: `src/mjlab_sprout/` (robot, tasks, naming), `tests/test_sprout.py`, tooling for two robot packages (`src/mjlab_piplus/naming.py`, `src/mjlab_piplus/cli.py`, `scripts/check_tasks.py`).
Tasks: `Mjlab-Sprout-Stand-Upright`, `Mjlab-Sprout-Locomotion-Velocity`.
Log: none yet. Run ID prefix: `spr`.

## Why

Fauna Robotics published fauna-lab (Dec 2 2026): the RL environment of the Sprout humanoid (27 joints, about 23 kg, 1.07 m) for Isaac Lab 3.0, with an MJCF of the robot. The user wants the Sprout in this repository, as a robot package next to the Pi Plus and decoupled from it (decision of Dec 3 2026). The checks of this repository cover both packages.

## Design

**Package `mjlab_sprout`** (`src/mjlab_sprout/`, own `mjlab.tasks` entry point). It does not import `mjlab_piplus` (`tests/test_imports.py::test_sprout_package_is_decoupled`). Source: fauna-lab commit `2b22b3c7a5f67bb9c74bec8d7ddc3f6b5e8bd551`. The MJCF and meshes are CC BY 4.0 (`src/mjlab_sprout/robot/sprout/LICENSE`); the code is Apache-2.0.

**Robot** (`sprout_constants::get_sprout_robot_cfg`).

- MJCF `robot.xml` and meshes unchanged. The textures are not vendored. `sprout_constants::get_sprout_spec` removes the texture references, paints the visual meshes dark gray (the Pi Plus color), and removes the 27 XML torque motors.
- Actuators (`sprout_constants::sprout_actuators`): mjlab `DcMotorActuatorCfg` per motor size, kp 32.5, kd 1.0 for all joints, command delay 1-2 physics steps drawn once per episode (1 step in play, as in fauna-lab). Values of fauna-lab `robots.py` and `sprout-motor-params`:

| Motor | Joints | Effort limit (N m) | Stall torque (N m) | No-load speed (rad/s) | Armature (kg m²) |
|---|---|---|---|---|---|
| motor-xl | hip pitch, hip roll, knee, ankle | 30 | 128.2 | 15.4 | 0.03875 |
| motor-l | waist yaw, hip yaw, shoulder pitch | 24 | 105.12 | 19.04 | 0.024624 |
| motor-m | shoulder roll, shoulder yaw, elbow | 30 | 114.72 | 15.72 | 0.027 |
| motor-s | neck yaw, wrist roll | 18 | 28.50 | 37.48 | 0.027 |
| motor-xs | neck pitch, wrist pitch, gripper | 3.5 | 4.5 | 17.5 | 0.027 |

- Torque-speed curve: equal to the Isaac Lab `DelayedDCMotor` up to the no-load speed. Above it, mjlab (`dc_motor_clip`) gives a braking torque (−4.99 N m for motor-xl at 16 rad/s); Isaac Lab gives 0.
- Default pose and spawn height 0.7 m of fauna-lab (`HOME_KEYFRAME`). The soles start 5.8 cm above the floor.
- Collision: the collision geoms of all links touch the floor (contype 0, conaffinity 1); no self-collision in the physics. fauna-lab collides the legs only (`robot_legs_only.usd`), with self-collision on in PhysX and a self-collision penalty between the feet. Friction: MJCF value 1.0; fauna-lab sets 0.8 static, 0.6 dynamic.
- `njmax` 1500 and `nconmax` 300 instead of 200 and 100: the mesh collision geoms need up to 418 constraint rows per env at 16 envs and 668 at 4096 envs (`spr1` overflowed at `njmax` 600 and stopped on NaN observations at iteration 6). `tests/test_sprout.py` checks 60 steps of random actions for overflow.
- Total mass 25.0 kg in the MJCF (the technical report gives 22.7 kg).

**Shared parts** (`sprout_env_cfg::base_env_cfg`). 0.005 s timestep, decimation 4 (50 Hz), 20 s episodes, flat plane. Action: joint position targets of all 27 joints around the default pose, scale 0.25, `clip_actions` 10 (rule S9). Terminations: `time_out`, `base_contact` (pelvis, hip, or femur touches the floor). Events: reset to the default pose at a random position (±0.5 m) and yaw, push ±0.5 m/s every 10-15 s.

Observations (fauna-lab `WalkPolicyCfg`):

| Group | Term | Size | Noise | Note |
|---|---|---|---|---|
| actor | `velocity_commands` | 3 | — | Locomotion only |
| actor | `base_ang_vel` | 3 | ±0.2 | delay 0-1 step, drawn once per episode |
| actor | `projected_gravity` | 3 | ±0.05 | delay 0-1 step |
| actor | `joint_pos` | 27 | ±0.01 | delay 0-1 step |
| actor | `joint_vel` | 27 | ±1.0 | delay 0-1 step |
| actor | `actions` | 27 | — | |
| critic | the actor terms without noise and delay, plus `base_lin_vel` | +3 | — | no history. fauna-lab gives the critic the delayed values of the actor and also `default_joint_pos`, `mass`, and height scans |

The actor has 6 steps of history (fauna-lab `n_history`): 540 inputs for Locomotion, 522 for Upright. The critic has 93 and 90 inputs. The default of rule S8 is 5 steps; the port keeps the 6 steps of fauna-lab (decision of the user, Dec 3 2026).

**`Mjlab-Sprout-Stand-Upright`** (`sprout_env_cfg::sprout_upright_env_cfg`). The regularization rewards below, no command. 1500 iterations.

**`Mjlab-Sprout-Locomotion-Velocity`** (`sprout_env_cfg::sprout_locomotion_env_cfg`). Command `base_velocity`: x −0.75 to 1.25 m/s, y ±0.75 m/s, yaw rate ±1.25 rad/s, half the envs on heading control (stiffness 0.75), 2 % standing, resampled every 10 s. Rewards, with the fauna-lab functions written again in `sprout_env_cfg` (the mjlab functions of the same name differ): `track_lin_vel_xy_exp` +2.0 (xy only) and `track_ang_vel_z_exp` +1.5 (yaw only), std 0.5; `feet_air_time` +0.5 (`feet_air_time_positive_biped`: in single stance, the shorter time in the current mode of the two feet, capped at 0.6 s, for an xy command above 0.1 m/s); and the regularization terms. 20 000 iterations (fauna-lab `walk.yaml`).

Regularization rewards (fauna-lab weights): `dof_torques_l2` −0.0002, `dof_acc_l2` −2.5e-7, `action_rate_l2` −0.05, `dof_pos_limits` −50, `hip_deviation_l1` −0.5 (hip roll), `tight_deviation_l1` −0.2 (knee, hip, shoulder, waist, neck, elbow, wrist, gripper, ankle), `loose_deviation_l1` −0.01 (ankle, in addition), `flat_orientation_l2` −1, `ang_vel_xy_l2` −0.2, `alive` +1, `termination_penalty` −200.

PPO: actor and critic 512-256-128 elu, 24 steps per env, adaptive KL schedule.

**Not ported** (add when a run shows the need):

- Algorithms: HIM and FIM PPO, and their symmetry regularization. The compliant walk task.
- Terrain: the uneven terrain generator and the `terrain_levels` curriculum (start level 5). The port uses a flat plane.
- Commands: the `command_magnitude` curriculum (ranges ramp up from 0 over 10 000 env steps). The `UniformWalkCommand` env classes (2 % turning, 2 % lateral, 4 % forward/backward) and `speed_scaling_factor`.
- Rewards: foot clearance (ray cast), foot slip, second-order action difference, both feet in the air, the self-collision penalty.
- Terminations: the joint limit termination and `robot_state_diverged`.
- Events: mass and center of mass randomization, `randomize_default_pos` (±0.02 rad on the default joint positions per reset).
- Physics: leg-only collision, self-collision, the fixed friction 0.8 / 0.6.
- Critic inputs: the delayed actor values, `default_joint_pos`, `mass`, height scans.
- The bus current limit model.

Launch command of the first run (planned): `bash scripts/train.sh Mjlab-Sprout-Locomotion-Velocity --name spr1`.
