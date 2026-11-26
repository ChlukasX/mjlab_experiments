# mount_contact_info: a new mount family with contact information for actor and critic

Status: active (Nov 21 2026). Run `ci1-critic-hist` started.
Code: branch `feat/mount-contact-info` (off `feat/mount-contact-gate`, uncommitted). Files: `tasks/ball_mount_min/piplus_mount_cfg.py`, `tasks/ball_mount_min/__init__.py` (`REBASE_VARIANTS`), `tasks/ball_mount_min/piplus_ball_mount_contactgate_cfg.py` (`gate_from_stage`), `scripts/make_padded_init.py` (`--actor-history`), `tests/test_mount_rebase.py`.
Tasks: `Mjlab-Piplus-Mount-Rebase`, `Mjlab-Piplus-Mount-Rebase-Critic`, `Mjlab-Piplus-Mount-Rebase-Critic-History`.
Log: [mount_contact_info_log.md](mount_contact_info_log.md). Run ID prefix: `ci`.

## Why

No policy holds the stance at the damping of the Bit-Bots simulation. `cg1b-gate` `model_50198` reaches 82% success at damping 40, 62% at 30, 40% at 25 and 8% at 20 ([mount_contact_gate log](../mount_contact_gate/mount_contact_gate_log.md), Nov 19 2026). The timestep and the ball inertia of the simulation cost nothing ([mount_ball_contact log](../mount_ball_contact/mount_ball_contact_log.md), Nov 20 2026). The gate of `-CGate` moved from level 7 to level 8 in 6000 iterations (`cg1b`). A cold start lost the mount in stage 5, after the gate had climbed to level 8 in the stages 1 to 3 (`cg2-cold`).

Two parts of the training do not see the contact:

- The critic gets the ball radius, mass and sliding friction (`ball_privileged`), but not the stiffness, damping, torsional and rolling friction of the drawn contact. Across the draw (damping 10 to 40 at the full contact) the same state has a different value, so the advantage estimates get noisy.
- The actor sees 5 control steps (0.1 s). At stiffness 5000 the contact oscillates at about 11 Hz (√5000 = 70.7 rad/s), a period of 0.09 s. A damping ratio shows in the decay over 2 to 3 periods (0.2 to 0.3 s). With 0.1 s the actor cannot tell a ball of damping 20 from a ball of damping 40.

The task chain `Ball-MountMin-Curriculum-…` cannot take these changes: its task ID is at the wandb limit of 128 characters at `-CGate`, and its factory sits on about 12 bases (S6 allows 2). Decision of the user (Nov 21 2026): branch off a new family with a new name. It starts from the first mount: the config of the `MountMin-Clip` task and the checkpoint `mm1-min-clip` (the first real mount, a cold start; [mount_lineage](../mount_lineage/mount_lineage.md)). The first task of the family has everything of `-CGate`.

## Design

### Family

New module `src/mjlab_piplus/tasks/ball_mount_min/piplus_mount_cfg.py` (same package as the chain, so no function moves to `common/`). One factory:

`piplus_mount_env_cfg(play: bool = False, contact_critic: bool = False, actor_history: int = 5, gate_from_stage: int = 0) -> ManagerBasedRlEnvCfg`

- Base: `piplus_ball_mountmin_env_cfg(bounded_actions=True)`, the factory of `MountMin-Clip`. The factory then applies, in one place, every change that the chain made from `MountMin-Clip` to `-CGate`: the flags of the `-BlindOnBall-…` family that the curriculum uses, the staged curriculum (`-FullThigh-Ramp-Excess`), `-NoTap`, `-LegGap`, `-ActFit`, `-ComCenter`, `-RobotFit`, `-KinLatch`, `-Contact`, `-Camera`, `-CGate`. It imports the functions of these modules (rewards, observations, events, curricula, the robot spec builders); it does not call their factories. The base chain of the new family is `MountMin-Clip` and its bases.
- The flag defaults give the `-CGate` config (S5: the defaults reproduce the oldest behavior of the family).

| Task | Flags | Log group |
|---|---|---|
| `Mjlab-Piplus-Mount-Rebase` | none (equals `-CGate`) | `piplus_mount_rebase` |
| `Mjlab-Piplus-Mount-Rebase-Critic` | `contact_critic=True` | `piplus_mount_rebase_critic` |
| `Mjlab-Piplus-Mount-Rebase-Critic-History` | `contact_critic=True, actor_history=15` | `piplus_mount_rebase_critic_history` |

**Proof of equality.** A test builds `Mount-Rebase` and `-CGate` (training and play config) and compares them: the keys and order of every manager (observations, actions, rewards, events, terminations, curricula), the function and the parameters of every term, the sim settings, the robot and ball entity configs (actuators, and the MuJoCo XML of the compiled robot and ball specs), and the runner config except `experiment_name`. A 40-iteration run of each task from the same seed and checkpoint gives the same rewards (smoke check).

**`contact_critic`.** Critic term `ball_contact` ([B, 4]): stiffness (−`solref[0]`), damping (−`solref[1]`), torsional friction and rolling friction of the ball geom of each env, as the curriculum term `contact` sets them. It is appended after `curriculum_stage`: critic input 88 → 92, the order of the old inputs stays. The empirical normalizer of the runner scales the values.

**`actor_history`.** History of the actor group in control steps. Decision of the user (Nov 21 2026): the family may use more than the 5 steps of S8. The 5 steps have no measured basis: commit `f378275` (Sep 30 2026, `ball_small` v4) set them, with the reason that the history lets the policy infer the ball motion from its own dynamics ([ball_small](../ball_small/ball_small.md)); no experiment compared history lengths; the AGENTS.md rewrite `88bb30b` (Nov 6 2026) made the value a rule. `-History` uses 15 steps (0.3 s, 2 to 3 contact periods):

| Term | Size per step | 5 steps | 15 steps |
|---|---|---|---|
| `joint_pos` | 20 | 100 | 300 |
| `joint_vel` | 20 | 100 | 300 |
| `projected_gravity` | 3 | 15 | 45 |
| `base_ang_vel` | 3 | 15 | 45 |
| `actions` | 20 | 100 | 300 |
| `ball_pos` | 3 | 15 | 45 |
| total | 69 | 345 | 1035 |

**`gate_from_stage`.** Parameter of the curriculum function `contact_gate` (default 0: the behavior of `-CGate`). Below this stage the gate stays at level 0. `cg2-cold` showed the reason: the gate climbs in the easy stages 1 to 3 and the policy then meets the later stages on a hard contact. The parameter changes the fingerprint of `-CGate` (new key in the params, same behavior); the baseline update states this. The runs set it from the command line.

### Warm start from `mm1-min-clip`

Checkpoint `logs/rsl_rl/piplus_ball_mountmin_clip/2026-10-10_13-29-54_mm1-min-clip/model_5999.pt` (actor 345 inputs, critic 87). The stage curriculum starts at stage 0, the mount stage, which has the reward set of `mm1`.

- Critic: 87 → 92 with `scripts/make_padded_init.py` (zero-weight columns at the end: `curriculum_stage`, then the 4 contact values). The `bl3` note in AGENTS.md: a fresh critic wrecked a warm-started actor.
- Actor (`-History`): the history is flattened per term, oldest step first ([deploy_mount](../deploy_mount/deploy_mount.md)). The 10 new steps of each term go before the 5 old steps of the term. A new mode of `scripts/make_padded_init.py` (`--actor-history 5 15`) inserts zero-weight columns there and copies the normalizer mean and variance of the oldest old step to the new steps. A test checks that the padded actor gives the same actions as the source.
- The actor inputs of `mm1` differ in meaning from the family's: before the latch, `mm1` saw the true ball position plus noise, the family sees the camera estimate; `mm1` never had the latch. The sizes and the order are the same. The curriculum brings the latch in stage 7, as in `cur4`.

### Runs

4096 envs (decision of Nov 21 2026), seed 42, `--env.curriculum.contact.params.gate-from-stage 8`, `--env.curriculum.stage.params.late-threshold 0.3` (stages 6 and 7; `cur4b` and `cur4c` used 0.3, `cur4` stalled at 0.4).

| Run | Task | Budget | Question |
|---|---|---|---|
| `ci1` | `Mount-Rebase-Critic-History` | 20000 iterations (about 25 h) | Does a policy with contact information reach the full contact? |
| `ci2` | `Mount-Rebase-Critic` | same | Ablation, only if `ci1` works: does the critic alone do it? |

**Go / no-go checks for `ci1`** (stop the run when a check fails):

1. Stage 0 → 1 by iteration 2000 (`mm1` already mounts; `cur4` cold: 4566).
2. Stage 8 by iteration 15000 (`cur4` cold: stage 8 at about 21600, with two resumes).
3. In stage 8: the gate above level 8 within 3000 iterations of reaching it (`cg1b`: level 8 after 6000 iterations from level 7).

**Success.** On the play config at the fixed simulation contact (damping 20, `eval_simcontact.py` of the mount_contact_gate log): at least 50% success (`cg1b`: 8%). On the full drawn contact: at least 50% (`cg1b`: 29%).

### Rules

- S6: the new family derives from one family (`MountMin`, through its `Clip` config); its base chain is the chain of `MountMin` (`mountmin` → `mountbalance` → `mount` → `small`, 4 levels), not the 12 of `-CGate`.
- S8: see `actor_history`.
- The chain `Ball-MountMin-Curriculum-…` gets no new suffix. Its tasks and runs stay as they are.

### Deploy

`-Critic` does not change the actor: the export (`scripts/export_mount.py`) and the robot node stay as for `kl1`. `-History` changes the actor input to 1035 values: the node keeps 15 steps per term instead of 5.

**Not changed.** The contact draw, the gate levels and thresholds, the number of envs.
