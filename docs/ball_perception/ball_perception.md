# ball_perception: the ball input of the mount policy from a model of the camera pipeline

Status: active (Nov 17 2026). Smoke run only. Earlier: a placeholder of roadmap phase 2 (a stand-in for a camera ball detector with noise, dropout, latency and a field of view limit); this experiment builds that model, first for the mount.
Code: branch `feat/mount-ball-contact` (off `main` at `710f528`). Files: `tasks/ball_mount_min/piplus_ball_mount_camera_cfg.py`, `tests/test_contact_camera.py`.
Tasks: `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera`.
Log: [ball_perception_log.md](ball_perception_log.md). Run ID prefix: `bp`.

## Why

Before the on-ball latch, the actor input `ball_pos` of every earlier task is the true ball position plus a per-episode error (±3, ±3, ±1 cm) and a per-step noise (±2 cm). The robot gets the ball from the camera pipeline of the Bit-Bots stack (`bitbots_main`):

1. The ZED Mini camera on the head takes an image. The head mover tracks the ball estimate (`TRACK_BALL`, set by the node on activation).
2. The detector finds the ball in the image.
3. `soccer_ipm` projects the detected centre onto the plane at the height of the ball centre (inverse perspective mapping, IPM), with the camera pose from the head joints and the inertial measurement unit (IMU).
4. `bitbots_ball_filter` keeps the estimate in the odom frame. A detection replaces the estimate. Without a detection the estimate stays.
5. The node (`mjlab_balance_ball_node`) transforms the estimate into the base frame each control step.

So the robot gets a sequence of detections at the camera rate, late by the latency, held between detections, with errors that depend on the camera pose and on what the robot hides with its own body.

Check on the Bit-Bots robot model ([log](ball_perception_log.md)): with the head pitched down to its limit (1.01 rad), the camera sees the whole ball from the start pose until the latch, in 32 of 32 mounts of `kl1-kinlatch`. After the latch the support foot and the body hide most of the ball. With the head at a pitch of 0.5 rad or less, the ball is below the image at the start pose.

## Design

Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera` (flag `Camera`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera`). The factory `piplus_ball_mount_camera_env_cfg` calls the `-Contact` factory ([mount_ball_contact](../mount_ball_contact/mount_ball_contact.md)) and replaces the function of the actor term `ball_pos` by `ball_pos_camera`. The term has no noise config. The observation terms, their sizes and their order are those of `-KinLatch` (the interface of the export: [deploy_mount](../deploy_mount/deploy_mount.md)), so the `kl1-kinlatch` actor and critic load.

`ball_pos_camera` calls `ball_pos_sole_gap_latch` (latch and kinematic estimate of `-KinLatch`, unchanged). Before the latch it returns `camera_ball_estimate`:

| Stage | Model | Value | Source |
|---|---|---|---|
| head | yaw and pitch turn to the current estimate (the head_pitch_link x axis points at it) | at most `HEAD_SPEED` 3 rad/s; yaw ±1.23 rad, pitch −1.23 to 1.01 rad (positive: down) | speed assumed; limits `head_config.yml` |
| head at the start | aims at the ball | the prepare phase of the node (3 s blend, 1 s hold) tracks it | `mjlab_balance_ball_model.yaml` |
| camera pose | head_yaw_link pose of the robot model × yaw × pitch; left optical centre | `HEAD_PITCH_JOINT` (0, 0, 0.0275) m, `CAMERA_OFFSET` (0.0789, 0.0294, 0.0585) m | `pi_plus_22dof.urdf.xacro` |
| intrinsics | pinhole | 672 × 376 px, focal length 362.65 px, centre (329.59, 182.36) px | `bitbots_mujoco_sim/camera.py` |
| frame rate | one frame each 5 control steps, random phase per episode | `CAMERA_RATE_HZ` 10 Hz | decision of the user |
| visibility | 13 points of the ball (centre, 12 points at 0.8 r around it): share in the image and not hidden by a robot geom (`mujoco_warp` rays, all geom groups except the visual meshes) | detection needs `MIN_VISIBLE` 0.3 | assumed |
| detection | with probability `DETECT_PROB` | 0.95 | assumed |
| detected centre | centroid of the visible points (an image edge or a leg shifts it) plus Gaussian noise | `PIXEL_NOISE` 2 px | assumed |
| IPM | back-projection with the camera orientation and a per-episode rotation error, onto the plane at the ball centre height plus a per-episode error | `CAMERA_ROT_ERROR` ±0.02 rad per axis, `IPM_HEIGHT_ERROR` ±0.005 m | assumed |
| latency | per episode, image to estimate | `LATENCY_RANGE` 50 to 150 ms | assumed |
| filter | a detection replaces the estimate when it arrives; else the estimate stays | — | `ball_filter.py` |
| first estimate | one detection at the start pose, without latency | — | the prepare phase |

After the latch the kinematic ball estimate of `-KinLatch` is unchanged. Its per-step noise (`KIN_STEP_NOISE`, ±0.02 m uniform, the noise of the base term) acts only with the observation corruption on (training; `eval_policy.py --obs-noise`).

**Not modelled.**

- Odometry error. Before the latch the support foot of the odometry (`motion_odometry.cpp`: the lower foot) stands on the floor.
- False detections. The filter ignores measurements far from its estimate.
- The head motion in the dynamics. The head joints are commented out in `piplus.xml`; the head pose is computed.
- A wrong `ball_diameter` of `soccer_ipm` (default 0.153 m). The node checks the ball centre height against `on_ball.kin_ball_radius` (`ball.radius_tolerance` 0.02 m).

The values marked "assumed" follow the decision of the user (Nov 17 2026: 10 Hz, otherwise a sensible noise). A recording of the Bit-Bots simulation with the true ball pose can fit them later.

## Result

No training run yet. `kl1-kinlatch` `model_38200` with the camera model and the contact at the start of the ramp: 89% success, 93% survived, 2 points below the same contact without the camera model. The smoke run passes. Numbers: [log](ball_perception_log.md).

## Next steps

- Run `bp1`: warm start from `kl1-kinlatch` `model_38200` on this task, 3000 iterations (the contact ramp of `-Contact` takes 1500), 4096 envs. Planned command: [log](ball_perception_log.md).
- Select the checkpoint by its worst case: play config, `--obs-noise`, `--act-lag 6 6`.
- Robot side: the node is unchanged. The head mover must reach a pitch of about 0.8 rad or more at the start pose, else the ball is below the image.
