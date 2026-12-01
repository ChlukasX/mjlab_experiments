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

**Outcome:** running. Wandb `wex1xyn9`.
