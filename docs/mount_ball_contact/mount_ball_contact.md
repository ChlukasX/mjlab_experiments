# mount_ball_contact: the ball contact of the Bit-Bots simulation in training

Status: active (Nov 17 2026). No training run yet.
Code: branch `feat/mount-ball-contact` (off `main` at `710f528`). Files: `tasks/ball_mount_min/piplus_ball_mount_contact_cfg.py`, `tests/test_contact_camera.py`.
Tasks: `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact`.
Log: [mount_ball_contact_log.md](mount_ball_contact_log.md). Run ID prefix: `bc`.

## Why

The deploy policy `kl1-kinlatch` `model_38200` falls in the Bit-Bots simulation (`bitbots_mujoco_sim` of `bitbots_main`). The ball contact of that simulation differs from the training contact:

| Parameter | Training (`-KinLatch`) | Bit-Bots simulation (`adult_field.xml`, `kid_field.xml`) |
|---|---|---|
| contact priority | feet 1, ball 0: the parameters of the foot act on the foot-ball contact | ball 1, feet 0: the parameters of the ball act on the foot-ball contact |
| foot-ball `condim` | 3: no torsional and no rolling friction | 6 |
| sliding friction | foot 0.3 to 1.2 (`foot_friction` event) | 0.4 |
| torsional and rolling friction | at the foot none; ball-floor 0.01 m and 0.001 m | 0.01 m and 0.01 m |
| `solref` | time constant 0.01 to 0.03 s, damping ratio 1 | direct: stiffness 5000, damping 20 (damping ratio about 0.14: a ball that bounces) |
| timestep | 0.005 s | 0.002 s |

With the contact of the simulation, `kl1` holds the stance in 0% of the episodes. The rolling friction alone gives 1%, the `solref` alone 0%. The sliding friction 0.4 and the torsional friction cost nothing ([log](mount_ball_contact_log.md)).

Decision of the user (Nov 17 2026): the values of the simulation are the values for the training.

## Design

Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact` (flag `Contact`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact`). The factory `piplus_ball_mount_contact_env_cfg` calls the `-KinLatch` factory. The observations, the actions, the rewards, the robot model and the network are the same, so the `kl1-kinlatch` actor and critic load.

**Priority.** `contact_ball_spec` gives the ball geom the contact priority 2 (the feet have 1). The parameters of the ball act on the foot-ball and on the ball-floor contact, as in the simulation. The ball has `condim` 6 (`get_ball_spec`).

**Draw.** The curriculum term `contact` (`contact_ramp`) draws per environment, at its first call, one contact around the values of the simulation (a factor of 2 to each side):

| Parameter | Range | Simulation |
|---|---|---|
| stiffness (−`solref[0]`) | 2500 to 10000 | 5000 |
| damping (−`solref[1]`) | 10 to 40 | 20 |
| torsional friction | 0.005 to 0.02 m | 0.01 m |
| rolling friction | 0.005 to 0.02 m | 0.01 m |
| sliding friction | 0.3 to 1.2 (`ball_friction` event, unchanged) | 0.4 |

**Ramp.** `kl1` falls at once on the full contact. In training, `contact_ramp` sets each reset environment to a share f of the way from the trained contact to its draw. f rises linearly from 0 to 1 over `CONTACT_RAMP_ITERS` (1500 iterations), counted from the first training step (a resume restores the step counter after the first call, as in `stage_curriculum`). Play uses f = 1.

The trained contact in the direct form: stiffness 1/tc², damping 2/tc, with tc the time constant of the `contact_stiffness` draw of the environment. This is the same contact as (tc, 1) (`tests/test_contact_camera.py::test_direct_solref_is_the_trained_contact`). Torsional friction 0.01 m and rolling friction 0.001 m: the ball-floor values of `get_ball_spec`.

At f = 0 the contact is not exactly the `-KinLatch` contact: the foot-ball contact has `condim` 6 with torsional friction 0.01 m and rolling friction 0.001 m, and the sliding friction of the ball. `kl1` holds the stance there in 91% of the episodes (82% on `-KinLatch`; [log](mount_ball_contact_log.md)).

**Not changed.** The timestep (0.005 s). The inertia of the ball (a shell, 2/3 m r²; the simulation computes a solid sphere). Both cost nothing in a probe ([log](mount_ball_contact_log.md), Nov 20 2026). The critic inputs: the contact parameters are not privileged inputs, because a new critic input changes the critic size.

## Next steps

- Train on `-Contact-Camera`, which adds the camera model: [ball_perception](../ball_perception/ball_perception.md).
- If the policy collapses during the ramp: a longer ramp (`--env.curriculum.contact.params.ramp_iters`).
- The fixed ramp broke the stance in `bp1b-camera`. A ramp on a stance gate: [mount_contact_gate](../mount_contact_gate/mount_contact_gate.md).
- Measure the real ball: a bounce test (restitution gives the damping ratio) and a roll-out on turf (deceleration gives the rolling friction).
