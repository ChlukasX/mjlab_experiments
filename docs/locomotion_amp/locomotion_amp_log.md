# locomotion_amp run log

## Checks before `amp1` (Dec 3 2026)

`uv run pytest` passed. C1 and C2: 0 problems (only the new task added to the baseline). CPU smoke runs (16 envs, tensorboard): `la0-smoke` (5 iterations), `la0b-smoke` (resume of `la0-smoke`, 2 iterations), `amp0-smoke` (3 iterations, with `clip_to_model`). The loop runs, the discriminator losses are logged, the checkpoints hold `discriminator_state_dict`.

```
CUDA_VISIBLE_DEVICES="" uv run train Mjlab-Piplus-Locomotion-Amp --env.scene.num-envs 16 --agent.logger tensorboard --agent.run-name amp0-smoke --agent.max-iterations 3
```

## `amp1`

**Run.** Cold start, 10000 iterations at most, 4096 envs. Started Dec 4 2026 10:42 in the tmux session `train-amp1` (server `tmux -L mjlab`). Code: commit `e2b1ee9`. Motion clips from `uv run python scripts/make_amp_motions.py`. About 1 s per iteration.

```
bash scripts/train.sh Mjlab-Piplus-Locomotion-Amp --name amp1
```

**Outcome:** stopped Dec 4 2026 at about iteration 6100, decision of the user; last checkpoint `model_6100`. Wandb `07zczlul`. The policy walks: episode length 995-1000 of 1000 steps, `track_lin_vel` 1.50 (of 2.0), `fell_over` 0.08 per logging window.

The style reward had no effect:

| Iteration | 0 | 290 | 2909 | 5818 |
|---|---|---|---|---|
| `Discriminator/policy_pred` | 0.39 | 0.003 | 0.004 | 0.005 |
| `Discriminator/accuracy_policy` | 0.92 | 1.00 | 1.00 | 1.00 |
| `Episode_Metrics/Amp/style_reward` | 0.11 | 0.024 | 0.017 | 0.14 |
| `Episode_Metrics/Amp/task_reward` | 0.12 | 37.6 | 47.6 | 48.2 |

From iteration 300 the discriminator separates the policy from the clips with an accuracy of about 1.0. The style reward is 0.03-0.3 % of the task reward, so `amp1` trains like `Locomotion-Arms` with `clip_actions`.

**Cause (feature probe, CPU, 64 envs, 300 steps of `model_6100` against all expert frames).** Gap between the means of the policy and the clips, in units of the mean standard deviation:

| Feature | Policy mean | Clip mean | Gap |
|---|---|---|---|
| `l_shoulder_roll_joint` / `r_` (rad, relative to the default pose) | 0.00 | ±0.80 | 9.8 / 9.4 |
| `l_shoulder_pitch_joint` / `r_` | 0.00 | ±1.57 | 9.3 / 9.4 |
| `l_elbow_joint` / `r_` | 0.00 | ±0.91 | 3.8 |
| `upper_arm_joint`, `ankle_pitch_joint` | 0.00 | 0.3-0.5 | 2.5-2.8 |

The task uses the default pose of `Locomotion-Arms`: all arm joints at 0. Forward kinematics: at this pose the elbow is 14 cm to the side of the shoulder at shoulder height (arms out to the side). In the clips, and in the pi_mjlab default pose, the arms hang down (elbow 11 cm below the shoulder). The `posture` reward keeps the policy at the default pose, so the arm angles alone show the discriminator which sample is from the policy. The port is not the cause: the layout test and the shoulder roll mapping (`clip_to_model`) are correct.
