# locomotion_amp: Pi Plus walking with an AMP style reward from human motion clips

Status: active (Dec 4 2026). `amp1` stopped at iteration 6100: the default pose of the task does not match the clips, so the style reward had no effect. Next: the variant with the pose of the clips (planned).
Code: commit `d6dc797` (merged into `main` in `74a3181`). Files: `src/mjlab_amp/` (AMP algorithm, robot-agnostic), `tasks/locomotion_amp/piplus_locomotion_amp_env_cfg.py`, `scripts/make_amp_motions.py`, `tests/test_locomotion_amp.py`, `tests/test_imports.py::test_amp_package_is_robot_agnostic`.
Tasks: `Mjlab-Piplus-Locomotion-Amp`.
Log: [locomotion_amp_log.md](locomotion_amp_log.md). Run ID prefix: `amp`.

## Why

AMP (Adversarial Motion Priors, Peng et al. 2021, arXiv 2104.02180) adds a style reward from a discriminator that compares the motion of the policy with reference clips. The style reward replaces hand-tuned gait rewards and gives a more human gait. The Bit-Bots project `bit-bots/pi_mjlab` (Apache-2.0) has a working AMP walk for the Pi Plus on the mjlab runner API, with Pi Plus retargets of LAFAN1 clips. The user wants AMP in this repository, in a package that a second robot can use (decision of Dec 3 2026: one robot-agnostic AMP package, the robot data in the robot package).

The question of the experiment: does the AMP style reward give a better gait than `Mjlab-Piplus-Locomotion-Arms`, with the same task rewards?

## Design

**Package `mjlab_amp`** (`src/mjlab_amp/`). The AMP code of `bit-bots/pi_mjlab` at commit `b15e3c00ef5d4df79e780cd77e3070ecca21fead`: `AmpPPO` (PPO with a discriminator loss and a gradient penalty in each mini-batch), `Discriminator`, `AMP` (policy history, replay buffer of 200 000 histories), `AmpOnPolicyRunner`, and `motion/` (clip loader, mirror and speed augmentation, resampling). Changes to the source:

- Removed: Muon optimizer, FastSAC, Hugging Face datasets, the Booster K1 CSV loader, the style weight curriculum (pi_mjlab keeps the weight constant).
- The mirror map comes from the task config (`MirrorAugmentation.index_map`, `sign_map`). The package has no robot name.
- `AmpOnPolicyRunner` checks for NaN after each env step (as `OnPolicyRunner`) and refuses multi-GPU training, because rsl-rl does not sync the discriminator across GPUs.
- rsl-rl 5.4.2 (this repository) updates the observation normalizers in `PPO.process_env_step`. rsl-rl 5.5.0 (pi_mjlab) updates them in `update`. `AmpPPO.update` does not update them again.

`mjlab_amp` must not import `mjlab_piplus` (`tests/test_imports.py::test_amp_package_is_robot_agnostic`).

**Task `Mjlab-Piplus-Locomotion-Amp`** (`piplus_locomotion_amp_env_cfg::piplus_locomotion_amp_env_cfg`). Base: `Mjlab-Piplus-Locomotion-Arms`: the robot, the actor and critic observations, the actions, the rewards, the terminations, and the events are equal. Added: the observation group `amp`, which only the discriminator reads.

| Group `amp` term | Size | Function |
|---|---|---|
| `joint_pos` | 20 | `joint_pos_rel`, joints in `CLIP_JOINT_NAMES` order |
| `joint_vel` | 20 | `joint_vel_rel` |
| `base_lin_vel` | 3 | base frame |
| `projected_gravity` | 3 | base frame |

The discriminator input is 10 frames of this group (460 values). The order of the terms must match the expert layout of `MotionLoader`.

**Runner** (`piplus_locomotion_amp_env_cfg::piplus_locomotion_amp_ppo_runner_cfg`). PPO settings of `Locomotion-Arms`, built with `env_parts::ppo_runner_cfg` (actor and critic 256-128, 24 steps per env). Discriminator 256-128, BCE loss, gradient penalty 10. Reward = (1 − w) × task reward + w × dt × style reward, w = 0.5 (pi_mjlab value). `clip_actions` 7.0 (rule S9). 10 000 iterations. Two differences to `Locomotion-Arms` besides AMP: `clip_actions` (`Locomotion-Arms` has no clip) and the iteration count.

**Motion data** (`data/motions/piplus_lafan_walk_run_v3_inplace/`, not in git; `scripts/make_amp_motions.py` downloads it at the pinned commit and checks the SHA-256 of each file). 7 LAFAN1 walk/run clips (weight 1.0) and 2 Bit-Bots walk-in-place clips (weight 0.4). Mirror and speed (±10 %, ±20 %) augmentation at load time. The clips store the 20 joints in qpos order of the arms model (`tests/test_locomotion_amp.py`). The clips were retargeted to the pi_mjlab model, which has identity frames on the shoulder roll bodies. The `piplus.xml` of this repository rotates them about the joint axis (right −0.3 rad, left +0.3 rad). `piplus_locomotion_amp_env_cfg::clip_to_model` (the `dataset_transform` of the runner) adds +0.3 rad to the right and −0.3 rad to the left shoulder roll of each clip, so the arm pose is the same (forward kinematics test in `tests/test_locomotion_amp.py`). Without it, the discriminator pulls the arms 0.3 rad from the reference pose. License of the LAFAN1 clips: CC BY-NC-ND 4.0 (non-commercial). The path is relative: start training and play in the repository root (as for `data/mount_states/`).

**Not ported** (add when the first run shows the need): the reset from motion states (`reset_from_pose_pool` of pi_mjlab), the gait clock, the symmetry loss, the pi_mjlab velocity task rewards.

**Known limit:** the actor reads `base_lin_vel` (inherited from `Locomotion-Arms`). The robot has no such sensor (rule S8). The task is a simulation comparison, not a deploy candidate.

## Result

`amp1` (stopped at iteration 6100) walks: episode length 995-1000 of 1000 steps, `track_lin_vel` 1.50 of 2.0. The style reward had no effect: from iteration 300 the discriminator separates the policy from the clips with an accuracy of about 1.0, and the style reward is 0.03-0.3 % of the task reward. Cause: the default pose of `Locomotion-Arms` has all arm joints at 0 (arms out to the side, elbow at shoulder height). In the clips the arms hang down (shoulder pitch and roll differ by 1.6 and 0.8 rad). The `posture` reward keeps the policy at the default pose. Details and the feature probe: [locomotion_amp_log.md](locomotion_amp_log.md).

## Next steps

- New variant `Mjlab-Piplus-Locomotion-Amp-Pose` (planned, not approved): the default pose of pi_mjlab (`HOME_KEYFRAME` of `pi_mjlab/robots/piplus/piplus_constants.py`: r shoulder pitch −1.6361, roll −1.0965, upper arm −0.4169, elbow −1.0214, hip pitch 0.4815, hip roll −0.1121, thigh −0.1040, calf 0.7871, ankle pitch 0.2166, ankle roll 0.1468; mirrored for the left side) as start pose and action offset. Before the run, repeat the feature probe on a short run: the gaps must be small and the discriminator must not win at once.
- When the style reward acts: remove the gait terms (`posture`, `feet_air_time`) one by one.

## Re-run

    uv run python scripts/make_amp_motions.py
    bash scripts/train.sh Mjlab-Piplus-Locomotion-Amp --name amp1

Run ID: `amp1` (wandb `07zczlul`). Commit: `e2b1ee9`.
