# locomotion_sprout run log

## Checks before `spr1` (Dec 3 2026)

`uv run pytest` passed. C1 and C2: 0 problems (only the two new tasks added to the baseline, the Pi Plus fingerprints unchanged). CPU smoke run of both tasks (16 envs, tensorboard, 40 iterations for `Locomotion-Velocity`): the loop runs, no overflow with `njmax` 600.

```
CUDA_VISIBLE_DEVICES="" uv run train Mjlab-Sprout-Locomotion-Velocity --env.scene.num-envs 16 --agent.logger tensorboard --agent.run-name spr0-smoke-fix --agent.max-iterations 40
```

## `spr1`

**Run.** Cold start, 20000 iterations at most, 4096 envs. Started Dec 4 2026 10:42 in the tmux session `train-spr1`. Code: commit `e2b1ee9` (`njmax` 600, `nconmax` 150).

```
bash scripts/train.sh Mjlab-Sprout-Locomotion-Velocity --name spr1
```

**Outcome:** stopped by an error at iteration 6. Wandb `1af6is32`. The log shows `nefc overflow - please increase njmax to 668` 4 times, then `check_nan` raised a `ValueError` on NaN values in the actor observations. At 16 envs the largest value was 418, at 4096 envs one env needed 668. Fix: `njmax` 1500 and `nconmax` 300 (commit `7118863`). GPU smoke run `spr2-smoke` (4096 envs, tensorboard, 30 iterations): no overflow.

```
uv run train Mjlab-Sprout-Locomotion-Velocity --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name spr2-smoke --agent.max-iterations 30
```

## `spr2`

**Run.** Cold start, 20000 iterations at most, 4096 envs. Started Dec 4 2026 12:27 in the tmux session `train-spr2`. Code: commit `7118863` (`njmax` 1500, `nconmax` 300). About 1 s per iteration.

```
bash scripts/train.sh Mjlab-Sprout-Locomotion-Velocity --name spr2
```

**Outcome:** stopped Dec 4 2026 at iteration 6333 as a test of the port, decision of the user; last checkpoint `model_6300`. Wandb `z0jvltj8`. No constraint overflow.

| Iteration | 0 | 1583 | 3167 | 6333 |
|---|---|---|---|---|
| Mean reward | −1.09 | 38.4 | 49.9 | 54.2 |
| Mean episode length (of 1000) | 14 | 981 | 996 | 991 |
| `track_lin_vel_xy_exp` (of 2.0) | 0.007 | 1.66 | 1.78 | 1.82 |
| `track_ang_vel_z_exp` (of 1.5) | 0.004 | 1.14 | 1.25 | 1.28 |
| `feet_air_time` | 0.00004 | 0.009 | 0.011 | 0.013 |
| `base_contact` terminations per logging window | 0 | 0.21 | 0.04 | 0 |
| xy velocity error (m/s) | 0.02 | 0.38 | 0.30 | 0.27 |

The Sprout walks and tracks the command with the ported task. The `feet_air_time` reward stays small (the single-stance time is short): the gait can be a shuffle. Not checked in the viewer.
