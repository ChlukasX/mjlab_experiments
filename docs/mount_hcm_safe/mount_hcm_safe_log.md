# mount_hcm_safe run log

## Checks before `hs1-cold` (Dec 1 2026)

`tests/test_mount_rebase.py`: the flags of `-HcmSafe` and `test_hcm_falling_is_the_rule_of_the_hcm` (limits at 20° and 30°, direction, scale, past 40°) pass. `sw2` `model_82945` of mount_slow_swing on `-HcmSafe` (play config, the HCM rule at scale 1), command of the mount_slow_swing probe with `--task Mjlab-Piplus-Mount-Rebase-HcmSafe`: success 0%. C1 69 tasks, 0 problems. C2 0 differences after `--update-baseline` (only the new task). C3 3296 checkpoints, 0 problems.

Smoke run `hs0-smoke` (64 envs, tensorboard, 5 iterations, cold): stage 0, `lag_range` 0-3 physics steps, `hcm_scale` 3.

```
uv run train Mjlab-Piplus-Mount-Rebase-HcmSafe --env.scene.num-envs 64 --env.scene.env-spacing 1.0 --agent.logger tensorboard --agent.run-name hs0-smoke --agent.max-iterations 5 --agent.seed 42
```

## `hs1-cold`

**Run.** Cold start, 60000 iterations at most, 4096 envs, seed 42 (decision of the user, Dec 1 2026). Started Dec 1 2026 14:03 in the tmux session `train-hs1-cold` (server `tmux -L mjlab`). Code: branch `feat/mount-load-latch`, uncommitted. About 6 s per iteration at the start.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs1-cold --num-envs 4096 --env.scene.env-spacing 1.0 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 60000 --agent.seed 42
```

**Outcome:** stopped Dec 1 2026 at about iteration 600 (stage 0) for the resume with the faster step code (section Step speed), decision of the user; last checkpoint `model_550`. About 4.7 s per iteration (collection 4.7 s). Wandb `g1w8dw0d`.

## Step speed (Dec 1 2026)

`hs1-cold` took about 5 s per iteration, 4.7 s of it data collection (64 steps of 4096 envs), 0.37 s learning, on a GPU shared with a training job of another user. A profile of the env step (1024 envs) showed: the physics is not the cost; the time goes to the observation and reward functions, and most of it to points where the CPU waits for the queued GPU work (29 per step). The solver iterations did not change the speed (100 / 50, 20 / 10, 5 / 5: 6.8, 6.5, 6.9 s collection at 1024 envs).

Changes (branch `chore/mount-step-speed`, uncommitted; the results are the same, bit for bit):

- `common/ball_stance.py::const_tensor`: constant tensors made once per device instead of `torch.tensor(...)` per call (`sole_tilt`, `sole_level_tilt`, `sole_clearance`, `kinematic_ball_pos`, the camera model).
- `common/ball_stance.py::ball_geom_id`: the ball geom id as a Python int, cached on the env, instead of an index tensor (`ball_radii`, `ball_contact_obs`, `ball_floor_obs`, the contact curriculum); the same for the ids of `ball_privileged_obs`.
- `common/ball_stance.py::body_index`: the body ids of an entity config as a cached index tensor instead of the Python list (`foot_on_ball`, `sole_tilt`, `sole_level_tilt`, `sole_clearance`, `kinematic_ball_pos`, `foot_to_ball_top`, `foot_lift`, `foot_ball_dist_obs`).
- `piplus_ball_mount_camera_cfg::camera_ball_estimate`: masked writes of the pending detections instead of `nonzero()`.

Check of equality: at each step of a 150-step rollout (256 envs, `-HcmSafe`, random actions, with episode resets) the old functions (copies of the files before the change) and the new functions ran on the same env state: equal in all 150 steps for the 14 stateless functions above and for `camera_ball_estimate` (its state and the CUDA random state restored between the two calls; output and state compared). A comparison of whole rollouts is not possible: two runs of the old code already differ (the contact solver of the GPU is not deterministic).

Result: waits per step 29 → 6 (left: 3 in mjlab, 3 that set how many random numbers a reset draws). Step time at 1024 envs on cl05 (shared GPU): about 58 ms → 40 ms. Training at 4096 envs on cl06 (RTX 5090, shared with another job at 32% in both measurements): collection 4.28 s → 3.32 s per iteration.

Checks: `uv run pytest` 232 passed. C1 69 tasks, 0 problems. C2: the fingerprints of 62 tasks changed (the source of the shared helpers; the key order is unchanged), new baseline. C3 3316 checkpoints, 0 problems.

`hs1-cold` runs on with the code it loaded at its start; a resume uses the new code (the same results).

## `hs1b`

**Run.** Resume of `hs1-cold` `model_550` with the step code of section Step speed (the same results), up to iteration 60000 (59450 more). The curriculum state restarts at stage 0, where `hs1-cold` was. Started Dec 1 2026 15:00 in the tmux session `train-hs1b` (server `tmux -L mjlab`). Code: branch `chore/mount-step-speed`, uncommitted.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs1b --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-12-01_14-03-33_hs1-cold --agent.load-checkpoint model_550.pt --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 59450 --agent.seed 42
```

Speed on cl05 (GPU at 99% with the job of another user): collection 3.8-5.0 s per iteration (mean about 4.4 s; `hs1-cold` 4.7 s). The gain is smaller than on cl06 (22%), where the GPU was less loaded.

**Outcome:** stopped Dec 2 2026 at iteration 19750 (`model_19750`), decision of the user. Wandb `wex1xyn9`. The run never left stage 0: `support_on_ball` 0 and stance share 0 for all 19200 iterations. The policy parked in a hover: the right sole level over the ball top (`foot_to_ball_top` 1.1-1.2 per episode), the weight on the floor foot (`com_over_ball` 0.13-0.19), nearly all episodes time out. `hcm_fall` 0.02-0.14 per log interval, `ball_escaped` at most 0.05.

## Checks after `hs1b` (Dec 2 2026)

**HCM scale.** `sw2` `model_82945`, task `-SlowMount` (no HCM termination), contact of the simulation, 512 envs; the HCM rule (`piplus_mount_cfg::hcm_falling`, 2 control steps) evaluated at each scale on the same rollout. Success 57%.

| Scale | Successful envs where the rule fires | Of these, before latch + 0.5 s | Failed envs where the rule fires |
|---|---|---|---|
| 1 | 98% | 93% | 100% |
| 2 | 1% | 0% | 48% |
| 3 | 0% | 0% | 39% |
| 5 | 0% | 0% | 31% |
| 12 | 0% | 0% | 23% |

Reading: the scale 3 of training does not stop a mount of `sw2`. The gyro peak and the tilt peak of a mount do not occur at the same step. The probe is an untracked wrapper around `scripts/eval_policy.py`; full text:

<!-- STE-deviation: verbatim code -->
```python
import runpy, sys
import torch
from mjlab.rl import RslRlVecEnvWrapper
from mjlab_piplus.tasks.ball_mount_min.piplus_mount_cfg import HCM_HOLD_STEPS, hcm_falling

SCALES = (1, 2, 3, 4, 5, 6, 8, 12)
st = {}
orig = RslRlVecEnvWrapper.step

def step(self, action):
    out = orig(self, action)
    u = self.unwrapped
    if not st:
        n, d = u.num_envs, u.device
        st.update(k=0, done=torch.zeros(n, dtype=torch.bool, device=d),
                  latch=torch.full((n,), -1, device=d),
                  run={s: torch.zeros(n, device=d) for s in SCALES},
                  first={s: torch.full((n,), -1, device=d) for s in SCALES})
    live = ~st["done"]
    lat = getattr(u, "_on_ball_latch", None)
    if lat is not None:
        st["latch"][live & lat & (st["latch"] < 0)] = st["k"]
    for s in SCALES:
        f = hcm_falling(u, float(s)) & live
        st["run"][s] = torch.where(f, st["run"][s] + 1, torch.zeros_like(st["run"][s]))
        hit = (st["run"][s] >= HCM_HOLD_STEPS) & (st["first"][s] < 0)
        st["first"][s][hit] = st["k"]
    st["done"] |= out[2].bool()
    st["k"] += 1
    return out

RslRlVecEnvWrapper.step = step
sys.argv = ["eval_policy.py"] + sys.argv[1:]
g = runpy.run_path("scripts/eval_policy.py", run_name="__main__")
ok = g["success"]
lat = st["latch"]
for s in SCALES:
    f = st["first"][s] >= 0
    pre = f & ((lat < 0) | (st["first"][s] <= lat + 25))
    print(s, f[ok].float().mean(), pre[ok].float().mean(), f[~ok].float().mean())
```

```
uv run python <wrapper>.py --task Mjlab-Piplus-Mount-Rebase-SlowMount --checkpoint logs/rsl_rl/piplus_mount_rebase_slowmount/2026-11-30_17-56-08_sw2/model_82945.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 --ball-foot 5000 20 0.01 0.01 --ball-foot-mu 0.4
```

**Leg damping.** The same `sw2` checkpoint and contact, `--leg-dynamics <damping> 0.3 0.02`:

| Damping (N m s/rad) | 0.05 | 0.2 | 0.35 | 0.5 | 0.65 |
|---|---|---|---|---|---|
| Success | 43% | 35% | 25% | 15% | 8% |

## `hs2-damp015`

**Run.** Cold start of `-HcmSafe` with the leg damping 0-0.15 (the range of `-LoadLatch`). Started Dec 2 2026 11:15. Wandb `2jv0h94l`. Smoke run `hs0-smoke-damp` (64 envs, 3 iterations, tensorboard): `params/env.yaml` has the damping range (0.0, 0.15).

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs2-damp015 --num-envs 4096 --env.scene.env-spacing 1.0 --env.events.leg-damping.params.ranges '(0.0, 0.15)' --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 60000 --agent.seed 42
```

**Outcome:** stopped Dec 2 2026 at iteration 5850 (`model_5850`). The same hover as `hs1b`: `support_on_ball` 0, `com_over_ball` 0.16-0.26, `ball_escaped` 0 in all iterations. The damping range is not the cause.

## Ablations `hs3-nohcm` and `hs4-loadlatch`

Comparison of the cold starts with `cg2-cold` (mount_contact_gate log, `-CGate`, 8192 envs): `cg2` put the weight on the ball at about iteration 2000 (`com_over_ball` 1.28, `support_on_ball` 1.82).

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs3-nohcm --num-envs 4096 --env.scene.env-spacing 1.0 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 60000 --agent.seed 42 --env.curriculum.hcm-scale.params.start 1e6
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-LoadLatch --name hs4-loadlatch --num-envs 4096 --env.scene.env-spacing 1.0 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 60000 --agent.seed 42
```

`hs3-nohcm`: the HCM rule off by the scale (smoke run `hs0-smoke-nohcm`: `hcm_scale` 1e6). Wandb `ma2jlrdg`. `hs4-loadlatch`: `-LoadLatch` (no HCM termination, the narrow dynamics). Wandb `z2cqwy39`. Started Dec 2 2026 17:43.

**Outcome:** stopped Dec 3 2026 at iteration 11550 (`hs3`) and 11700 (`hs4`). Both hovered: `support_on_ball` 0 in all iterations, `com_over_ball` 0.10-0.18 (`hs3`) and 0.19-0.32 (`hs4`). The HCM rule and the wide dynamics are not the cause.

## Bisection `hs5-history` and `hs6-contactcurr`

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-Critic-History --name hs5-history --num-envs 4096 --env.scene.env-spacing 1.0 --agent.max-iterations 60000 --agent.seed 42
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-ContactCurr --name hs6-contactcurr --num-envs 4096 --env.scene.env-spacing 1.0 --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 60000 --agent.seed 42
```

Started Dec 3 2026 10:16. Wandb `ar566wcj` (`hs5`), `c50xhe30` (`hs6`). `-Critic-History` uses `contact_gate` (as `cg2`), so it has no contact overrides.

**Outcome:** stopped Dec 3 2026 at iteration 5050 (both). Both hovered: `support_on_ball` 0, `com_over_ball` 0.11-0.14 (`hs5`) and 0.15-0.21 (`hs6`). The ball-floor contact, the accelerometer, and the load latch are not the cause.

## Controls `hs7-rebase-4k` and `hs8-rebase-8k`

`-Mount-Rebase` (equal to `-CGate`) on the current code, 4096 and 8192 envs.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase --name hs7-rebase-4k --num-envs 4096 --env.scene.env-spacing 1.0 --agent.max-iterations 20000 --agent.seed 42
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase --name hs8-rebase-8k --num-envs 8192 --env.scene.env-spacing 1.0 --agent.max-iterations 20000 --agent.seed 42
```

Started Dec 3 2026 17:13. Wandb `dsec3yzb` (`hs7`), `fwepyvzq` (`hs8`).

**Outcome:** stopped Dec 4 2026 at iteration 10950 (`hs7`, stage 3, stance share 0.48) and 10700 (`hs8`, stage 4). Both mounted: `support_on_ball` above 0.1 at about iteration 1800 (`hs7`) and 2000 (`hs8`), 1.74 and 1.83 at iteration 2000-2200.

**Bisection result.** The env count and the code since Nov 20 are not the cause. The hover starts with `-Critic-History`: actor history 15 (actor input 345 to 1035) or the 4 contact critic inputs. A cold start of `-Mount-Rebase-Critic` would separate the two; it did not run. Decision of the user (Dec 4 2026): no cold start with history 15; a mount policy with history 5 first, then a warm start with history 15 (option C).

## Warm start from `hs7`: the padded init (Dec 4 2026)

A copy of `hs7` `model_10950` padded with `scripts/make_padded_init.py` (actor history 5 to 15, accelerometer appended, critic 88 to 95) fell within about 1 s on `-HcmSafe`. Checks:

- The padded actor gives the same actions as the source on the newest 5 steps: largest difference 2e-6 over 60 steps on `-Critic-History`.
- Deterministic rollouts without learning (training config, 256 envs, 500 steps), falls per env: source on `-Mount-Rebase` 0.43, padded copy on `-Critic-History` 0.49. The environment is not the cause.
- The PPO update is the cause. Mean episode length after 20 iterations (64 envs, tensorboard, warm start):

| Copy | Task | Mean episode length |
|---|---|---|
| Source `hs7` `model_10950` | `-Mount-Rebase` | 343 |
| History 5 to 15, critic padded (old script) | `-Critic-History` | 39-50 |
| Same, Adam state cleared | `-Critic-History` | 102 |
| Same, Adam state cleared, critic normalizer of the new inputs from the env | `-Critic-History` | 458 |
| Full copy (history, accelerometer, critic), both fixes | `-HcmSafe` | 146 |

Reading: the padded columns had zero Adam moments under the old step count, so their first steps were too large. The new critic inputs are raw contact parameters (stiffness about 6300) with a normalizer of mean 0, variance 1, which a long run no longer updates. The copies of this table were made with untracked helpers. The fix in `scripts/make_padded_init.py`: `--critic-norm MEAN STD` and `--reset-optimizer`. The `ci1` warm start (mount_contact_info log) likely had the same problem: it relearned to stand in about 1400 iterations.

## `hs9-warm-hs7`

**Init copy.** `logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-04_00-00-10_init-from-hs7-10950/model_10950.pt`. The critic normalizer values are the drawn contact ranges (ball-contact stiffness, damping, torsional and rolling friction; foot-ball sliding friction, ball-floor damping and sliding friction).

```
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_mount_rebase/2026-12-03_17-13-29_hs7-rebase-4k/model_10950.pt logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-04_00-00-10_init-from-hs7-10950/step1.pt 95 --actor-history 5 15 --actor-term-dims 20,20,3,3,20,3 --critic-norm 6250,20,0.0125,0.0125,0.7,80,0.7 2165,10,0.0043,0.0043,0.17,35,0.17
uv run python scripts/make_padded_init.py logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-04_00-00-10_init-from-hs7-10950/step1.pt logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-04_00-00-10_init-from-hs7-10950/model_10950.pt 95 --actor-append 15 -1.3,2.1,9.6 5.9,3.6,8.1 --reset-optimizer
```

Smoke run `hs0-smoke-hs9` (64 envs, 40 iterations, tensorboard): mean episode length 91, `support_on_ball` 0.09.

**Run.** Warm start, iteration 10950 to 60000. Started Dec 4 2026 15:56. Wandb `w0vow6io`.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs9-warm-hs7 --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-12-04_00-00-10_init-from-hs7-10950 --agent.load-checkpoint model_10950.pt --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 49050 --agent.seed 42
```

**Outcome:** stopped Dec 5 2026 at iteration 34350 (`model_34350`). Stage 1 at about 11450, stage 2 at about 11950. Stage 2 (threshold 0.5) for 22000 iterations: stance share 0.33 until about 20000, then 0.45 at 34000. The contact curriculum went to level 7.3 in the same time.

## `hs9b`

**Run.** Resume of `hs9` `model_34300` with the contact curriculum held at level 0 (`advance-share 1.1`; smoke run `hs0-smoke-hs9b`: level 0). The stage curriculum restarts at stage 0. Started Dec 5 2026 15:07. Wandb `jy84komw`.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs9b --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-12-04_15-56-18_hs9-warm-hs7 --agent.load-checkpoint model_34300.pt --env.curriculum.contact.params.advance-share 1.1 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 25700 --agent.seed 42
```

**Outcome:** finished Dec 7 2026 (`model_59999`). Stage 2 at 35100, stage 4 at 37600, stage 8 (final) at 40900. `hcm_scale` 1 from about 44900. At 59800: stance share 0.71, `single_leg_stance` 8.8 per episode, `hcm_fall` 3.2 and `base_too_low` 0.4 per log interval.

**Evaluation** of `model_59999`: play config (HCM rule at scale 1), size 5 ball, 512 envs. Base command:

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Mount-Rebase-HcmSafe --checkpoint logs/rsl_rl/piplus_mount_rebase_hcmsafe/2026-12-05_15-07-09_hs9b/model_59999.pt --ball-radius 0.11 --ball-mass 0.41 --num-envs 512 <contact> <condition>
```

`<contact>`: simulation contact `--ball-foot 5000 20 0.01 0.01 --ball-foot-mu 0.4`, or the trained contact `--contact-level 0`. The trained-contact runs of this table used an untracked wrapper with the same effect as `--contact-level 0`; `--contact-level 0` gives the base value again (98%).

| Condition | Simulation contact | Trained contact (level 0) | `sw2` (simulation contact) |
|---|---|---|---|
| Base (`--load-probe`) | 0% | 98% | 57% (HCM rule at scale 1: 0%) |
| Latency 0 ms (`--latency-steps 0 0`) | 0% | 94% | 0% |
| Latency 5 ms (`--latency-steps 1 1`) | 2% | 99% | 1% |
| Leg damping 0.8 (`--leg-dynamics 0.8 0.3 0.02`) | 0% | 98% | 1% |
| Bit-Bots legs (`--leg-dynamics 0.8 0 0.01316`) | 0% | 97% | 0% |

Load probe, trained contact: successful mounts peak at gyro 3.2/3.9/4.7 rad/s (p5/median/p95) and base tilt 35/42/43°; tilt above 40° in 79% of the mounts (the rule acts on roll and pitch separately). Both feet more than 1 cm above the floor before the latch in 100% of the envs, for 3 steps or more in 86%. Simulation contact: failed mounts peak at gyro 4.5 rad/s median at a tilt of 28° median; the HCM rule stops them.

Reading: at the trained contact the policy meets the HCM rule, latency 0-25 ms, and damping 0.8. The contact of the simulation is the open gap. The mount is still a short jump.

## `hs9c`

**Run.** Resume of `hs9b` `model_59999` with the contact curriculum on (the rule of `hs9`). Started Dec 7 2026 14:10. Wandb `xwgpqdwo`.

```
bash scripts/train.sh Mjlab-Piplus-Mount-Rebase-HcmSafe --name hs9c --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-12-05_15-07-09_hs9b --agent.load-checkpoint model_59999.pt --env.curriculum.contact.params.advance-share 0.4 --env.curriculum.contact.params.down-factor 0.6 --env.curriculum.contact.params.hold-iters 500 --agent.max-iterations 15000 --agent.seed 42
```

**Outcome:** stopped Dec 8 2026 at iteration 69100 (`model_69100`), decision of the user. The contact level went from 0 to 9 by iteration 62000, while the stage curriculum restarted from stage 0: the stance share of the early stages opened the contact gate. After that the policy degraded at each new stage. At iteration 69099: stage 7, contact level 9, stance share 0.39, `single_leg_stance` 1.1 per episode, `hcm_fall` 22 and `base_too_low` 14 per log interval, mean reward 30, mean episode length 123 (`hs9b` at its end: about 400 and 600). The experiment ends here (decision of the user, Dec 8 2026).
