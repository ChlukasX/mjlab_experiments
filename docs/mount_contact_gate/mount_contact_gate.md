# mount_contact_gate: damping and rolling friction of the ball contact on a stance gate

Status: active (Nov 18 2026). Run `cg1-gate` started.
Code: branch `feat/mount-contact-gate` (off `feat/mount-ball-contact`, uncommitted). Files: `tasks/ball_mount_min/piplus_ball_mount_contactgate_cfg.py`, `tests/test_contact_camera.py`.
Tasks: `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera-CGate`.
Log: [mount_contact_gate_log.md](mount_contact_gate_log.md). Run ID prefix: `cg`.

## Why

`bp1b-camera` trained on the `-Contact-Camera` task with a fixed ramp of the full ball contact ([ball_perception log](../ball_perception/ball_perception_log.md)). The stance broke down during the ramp. The running stance share went from 0.55 (ramp 0.05) to 0.50 (0.30), 0.36 (0.55), 0.18 (0.80) and 0.06 (1.00). At full contact it stayed at about 0.10 for 1500 iterations. The ramp did not wait for the policy.

The one-parameter probe ([mount_ball_contact log](../mount_ball_contact/mount_ball_contact_log.md), Nov 18 2026) separates the parameters of the contact. Success of `kl1-kinlatch` `model_38200` with one drawn parameter and the others at the trained contact:

| Drawn parameter | `kl1` success |
|---|---|
| none (trained contact) | 90% |
| stiffness | 86% |
| torsional friction | 87% |
| rolling friction | 52% |
| damping | 3% |
| all | 1% |

Two parameters make the contact hard: the damping (10 to 40 against 67 to 200 in the trained contact) and the rolling friction. The stiffness and the torsional friction cost nothing.

`bp1b` also lost the stance on the trained contact: 29% success against 90% for `kl1`. A fixed ramp that goes past what the policy can hold damages the policy.

## Design

Task `…-Contact-Camera-CGate` (flag `CGate`). The factory `piplus_ball_mount_contactgate_env_cfg` calls the `-Camera` factory (`piplus_ball_mount_camera_env_cfg`). The observations, the actions, the rewards, the robot model and the network are the same as in `-Camera`. The actor input table is in [ball_perception](../ball_perception/ball_perception.md). The `kl1-kinlatch` actor and critic load.

The task replaces the function of the curriculum term `contact` (`contact_ramp`) with `contact_gate`. The key `contact` stays, so the curriculum logs keep the name `Curriculum/contact/…`. The ranges of the draw are the ranges of `-Contact` (`STIFFNESS_RANGE`, `DAMPING_RANGE`, `TORSIONAL_RANGE`, `ROLLING_RANGE`, imported from `piplus_ball_mount_contact_cfg`). The draw is fixed per environment at the first call, as in `contact_ramp`.

**Split.** Each environment gets the contact `start + f · (draw − start)` per parameter, with two shares f:

| Parameter | f | Reason |
|---|---|---|
| stiffness | 1 from the first step | costs nothing (probe: 86%) |
| torsional friction | 1 from the first step | costs nothing (probe: 87%) |
| damping | gate level g | probe: 3% |
| rolling friction | gate level g | probe: 52% |

`start` is the trained contact of `-Contact` (damping 2/tc of the `contact_stiffness` draw, rolling friction 0.001 m). With the drawn stiffness (2500 to 10000) and the trained damping (67 to 200), the damping ratio is 0.33 to 2. The probe row "stiffness" is this contact.

**Gate.** g steps through `CONTACT_GATE_LEVELS` = 0.0, 0.1, 0.2, …, 1.0 (11 levels). The gate reads the running stance share of `stage_curriculum` (`env._cur_share`, the same share as the stage advance and `com_gate`). It runs after `stage_curriculum` and `com_gate`.

| Rule | Condition | Action |
|---|---|---|
| up | g < 1.0, at least `GATE_MIN_ITERS` (200) iterations at the level, share ≥ T | g one level up |
| down | g > 0.0, at least `GATE_HOLD_ITERS` (100) iterations at the level, at least `MIN_ITERS` (300) iterations in the stage, share < 0.75 · T | g one level down |
| hold | otherwise | g unchanged |

T is the advance threshold of the current stage (`THRESHOLD[stage]`, stages 6 and 7: `late_threshold`). In stage 8, which has no advance threshold, T is `COM_GATE_SHARE` (0.4). The stage resets the share to 0 when it advances, so the down rule waits `MIN_ITERS` into a new stage. A level change resets the clock of the level.

Expected course from `bp1b` (share 0.50 at f 0.30, 0.36 at f 0.55): the gate climbs to about g = 0.3 to 0.5 at once and then moves only when the share recovers. With 200 iterations per level, the full contact needs at least 2000 iterations.

The term logs `contact_gate` (g) and `contact_level` (level index).

**Play.** g = 1 and f = 1 for all parameters: the full drawn contact, as in the play config of `-Contact`.

**Runs.**

| Run | Start | Settings | Budget |
|---|---|---|---|
| `cg1` | warm: copy of `kl1-kinlatch` `model_38200` as `init-from-kl1-38200` in the new log group | recipe of `bp1`: `start_stage 8`, `com-gate start-level 5`, `skip-ramp`, `early-end` −50, seed 42, 4096 envs | 6000 iterations (about 8 h at 4.7 s per iteration) |
| `cg2` | cold: stage 0, no init | no overrides, seed 42, 4096 envs | 30000 iterations (about 39 h) |

`cg1` comes first. It is cheaper, and it shows whether the gate holds the share. `cg2` tests if a policy that learns the mount on the bouncy contact from the first step does better than a warm start that must unlearn the trained contact. In `cg2` the gate runs from stage 0. Stiffness and torsional friction are drawn from the first step, and damping and rolling friction step up when a stage holds its share. No cold start of the full flag chain (`-ActFit` to `-Camera`) has run yet: the `kl1` lineage is a chain of warm starts from `cur4c`.

**Checks before `cg1`.**

- The probe row "stiffness and torsional friction" for `kl1` (not measured yet; both alone cost nothing). Expected: about 85%.
- Smoke test (40 iterations, tensorboard, no wandb): the gate logs, g moves up when the share is above T.
- Unit test of the gate rules (up, down, hold, stage reset), in the style of `tests/test_contact_camera.py`.
- `uv run python scripts/check_tasks.py --load --fingerprint`: the old tasks keep their fingerprints. `contact_ramp` is not changed.

**Success.** On the play config (f = 1, 512 envs, seed 0, `scripts/eval_policy.py`): success ≥ 80% (`kl1` on its own contact: 82% on `-KinLatch`, 90% at f = 0 of `-Contact-Camera`). The one-parameter probe repeated on the end policy: no row below 70%.

**Not changed.** The ranges of the draw. The critic inputs: the contact parameters do not become privileged inputs, because a new critic input changes the critic size.

**Code.** `contact_gate` repeats the write of the contact from `contact_ramp` (about 15 lines). A shared helper would change the source of `contact_ramp`, and check C2 hashes that source, so the fingerprints of `-Contact` and `-Camera` would change.

**Naming.** The flag is `CGate`, not `ContactGate`: `scripts/train.sh` uses the task ID as the wandb project, and wandb limits a project name to 128 characters. The `-Camera` task ID has 122, so `-ContactGate` (129) failed at the launch of `cg1`. The `-CGate` task ID has 128. Decision of the user (Nov 18 2026): the flags of the later tasks in this chain get compact names. The log group `piplus_…_contact_camera_cgate` has 122 characters, against the rule limit of 100. The chain already breaks that limit (`-Camera`: 116, `-Contact`: 109).

**Fallbacks.**

- The share does not hold at any level above 0: split the gate into two gates, rolling friction first, damping second (the probe gives rolling friction 52%, damping 3%).
- `cg2` stalls in an early stage: start the gate only from a later stage (a parameter `from_stage`, default 0).
