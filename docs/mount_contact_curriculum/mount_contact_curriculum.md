# mount_contact_curriculum: a curriculum on the foot-ball and the ball-floor contact

Status: active (Nov 27 2026). `ct1c-adaptive` stopped at gate level 4. The curriculum continues in run `ia1-accel` of [mount_imu_accel](../mount_imu_accel/mount_imu_accel.md).
Code: branch `feat/mount-contact-curriculum` (off `feat/mount-contact-info` at `c3b605f`), uncommitted. Files: `tasks/ball_mount_min/piplus_mount_cfg.py` (flag `contact_curriculum`), `tasks/ball_mount_min/__init__.py` (`REBASE_VARIANTS`), `tests/test_mount_rebase.py`.
Tasks: `Mjlab-Piplus-Mount-Rebase-ContactCurr`.
Log: [mount_contact_curriculum_log.md](mount_contact_curriculum_log.md). Run ID prefix: `ct`.

## Why

No policy holds the stance at the contact of the Bit-Bots simulation. `ci4-sim-contact` trained at that contact for 6000 iterations and reached 1% success ([mount_contact_info log](../mount_contact_info/mount_contact_info_log.md)). The contact sweep after `ci4` (same log) separates the foot-ball and the ball-floor contact:

- The foot-ball sliding friction is the main cause. `ci3` falls from 67% (1.0) to 17% (0.6) to 1% (0.4) with the ball-floor contact of the simulation.
- The ball-floor contact is the second cause. At foot-ball sliding friction 0.4, a damped ball-floor contact with sliding friction 1.0 lifts `ci3` from 1% to 32%.
- `ci3` reaches 77% at foot-ball sliding friction 1.0 with the damped ball-floor contact. This is a start point with a reward signal: `ci4` ended at a mean reward of −48 because about 100% of its episodes fell.

`ci4` put the full contact into every env at once. The gate of `-CGate` was held at its last level. Nothing could step back, and no env had an easier contact. The simulation stays the target (decision of the user, Nov 26 2026).

## Design

Task `Mjlab-Piplus-Mount-Rebase-ContactCurr`: flags `contact_critic=True, actor_history=15, contact_curriculum=True` of `piplus_mount_env_cfg` (adds `ContactCurr` to `-Critic-History`). Log group `piplus_mount_rebase_contactcurr`. The task ID has one variant segment (decision of the user, Nov 26 2026: `Critic` and `History` are not repeated in the name).

**Ball-floor contact.** The ball has contact priority, so the ball values act on the foot-ball and the ball-floor contact. `ball_floor_spec` (scene `spec_fn`) excludes the dynamic contact between the ball body and the terrain and adds the explicit contact pair `ball_floor` (ball geom and floor geom, condim 6, direct solref). Explicit pairs ignore excludes. The values in the spec are the ball-floor values of the simulation (`BALL_FLOOR_SIM`): stiffness 5000, damping 20, sliding friction 0.4, torsional and rolling friction 0.01 m. Play uses these values. The ball geom values then act only on the robot.

**Curriculum term `contact` (training).** `contact_levels` replaces `contact_gate`:

1. It calls `contact_gate` at its last level, held (`gate_from_stage` 9), damping 20: the foot-ball contact of the `ci3` recipe (stiffness 2500 to 10000, torsional and rolling friction 0.005 to 0.02 m, drawn per env).
2. It sets the foot-ball sliding friction and the ball-floor damping and sliding friction of each reset env from `CONTACT_LEVELS`:

| Level | Foot-ball sliding friction | Ball-floor damping | Ball-floor sliding friction |
|---|---|---|---|
| 0 | 1.0 | 141 | 1.0 |
| 1 | 0.8 | 141 | 1.0 |
| 2 | 0.6 | 141 | 1.0 |
| 3 | 0.5 | 141 | 1.0 |
| 4 | 0.4 | 141 | 1.0 |
| 5 | 0.4 | 80 | 1.0 |
| 6 | 0.4 | 40 | 1.0 |
| 7 | 0.4 | 20 | 1.0 |
| 8 | 0.4 | 20 | 0.7 |
| 9 | 0.4 | 20 | 0.4 (the simulation) |

The order follows the sweep: foot-ball sliding friction, then ball-floor damping, then ball-floor sliding friction. Ball-floor stiffness, torsional and rolling friction stay at the simulation values (rolling friction 0.001 m against 0.01 m changed nothing in the sweep). Damping 141 at stiffness 5000 is a damping ratio of 1.

3. Gate level: the rules of `-CGate` (`next_curriculum_level`). Up after at least 200 iterations at the level when the running stance share of `stage_curriculum` reaches the threshold. Down below 0.75 of the threshold, after at least 100 iterations at the level (parameters `down_factor` and `hold_iters`, added Nov 28 2026 for `ia1c` of docs/mount_imu_accel; the defaults are these values). Threshold: parameter `advance_share`; 0 gives the threshold of the stage (stage 8: 0.4). `start_level` sets the first level for a resume.
4. Level of each reset env: a share `mix` (default 0.25, `LEVEL_MIX`) draws a level below the gate level (uniform), the others take the gate level. Every batch then holds easier contacts: the return keeps a contrast, and the policy keeps the easier contacts.

The startup event `ball_floor_fields` makes `pair_solref` and `pair_friction` per env (mjlab expands a model field only for an event that declares it). Logged: `Curriculum/contact/contact_level` (gate level) and `contact_level_mean` (mean level of the envs).

**Critic.** New term `ball_floor` [B, 3] after `ball_contact`: foot-ball sliding friction, ball-floor damping, ball-floor sliding friction of each env. Critic input 92 → 95. The actor is the actor of `-Critic-History` (input 1035, 15 steps of history).

| Critic term (order) | Size |
|---|---|
| terms of `-Critic-History` (ends with `curriculum_stage`, `ball_contact`) | 92 |
| `ball_floor` | 3 |

**Warm start.** `ci3-damp20` `model_58100`, critic padded with 3 zero-weight columns (`scripts/make_padded_init.py`), copy `2026-11-26_00-00-00_init-from-ci3-58100` in the log group of the task. Recipe of `ci3`: `start_stage 8`, `com_gate` at 0.04 m (`start-level 5`, `skip-ramp`), `early_end` −50.

**Measure.** The evaluation of the contact sweep with the simulation contact (`--ball-foot 5000 20 0.01 0.01 --ball-foot-mu 0.4`, ball-floor shared or `--ball-floor 5000 20 0.4 0.01 0.01`, ball 0.11 m / 0.41 kg, 512 envs). Success: at least 50%. Also the level 0 contact, to check that the policy keeps it.

**Run settings of `ct1` (decision of the user, Nov 26 2026).**

- Threshold `advance_share`: 0.25 in `ct1` (estimate from the share of `ci3`, about 0.19). The share at level 0 was 0.68, so `ct1` stopped at iteration 58226 and `ct1b` resumed with 0.4, the threshold of stage 8.
- Fixed learning rate 3e-5. `ci4` sat at the floor of the adaptive schedule (1e-5) for 95% of its iterations. In `ct1b` the share stayed at 0.33 at gate level 4 for 1400 iterations, so `ct1c` resumed with the adaptive schedule.
