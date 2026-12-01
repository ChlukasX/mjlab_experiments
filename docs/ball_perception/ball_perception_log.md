# ball_perception run log

Design: [ball_perception.md](ball_perception.md). Run ID prefix `bp`. Task `Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera`, log group `piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera`.

All checks below used one-off scripts (not kept). Each section quotes the full text. Robot model of the Bit-Bots stack: `bitbots_mujoco_sim/xml/pi_plus.xml` of `bitbots_main` (branch `feature/balance_ball_rl`, commit `0f71d9567`).

## Ball in the image at the start pose (Nov 17 2026)

Start pose of the mount spawn (home pose, base at the floor, ball 0.19 m + r ahead of the base and 0.0815 m to the right) in the Bit-Bots robot model, head yaw on the ball. Of the ball surface points along 400 random directions, the about 200 on the camera side: share that lies in the ZED Mini image (672 × 376 px) and that no visual mesh hides (`mj_ray`, camera body excluded). Positive pitch looks down.

```
uv run python cam_visibility.py ~/bit-bots/bitbots_main/src/bitbots_simulation/bitbots_mujoco_sim/xml/pi_plus.xml
```

| Head pitch | Ball centre below the optical axis, r 0.083 / 0.11 m | Points in the image and not hidden, r 0.083 / 0.11 m |
|---|---|---|
| 0.0 rad | 70.5° / 67.0° | 0 / 0% |
| 0.5 rad | 42.1° / 38.3° | 0 / 12% |
| 0.8 rad | 23.7° / 19.7° | 67 / 79% |
| 1.01 rad (limit) | 10.3° / 6.1° | 100 / 100% |

<details><summary>cam_visibility.py</summary>

```python
"""One-off: can the ZED Mini (stack sim model) see the ball at the mount start pose?"""
import math, sys
import mujoco, numpy as np

XML = sys.argv[1]
FX, W, H, CX, CY = 362.6533508300781, 672, 376, 329.59454345703125, 182.3579864501953
spec = mujoco.MjSpec.from_file(XML)
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], group=0)
ball = spec.worldbody.add_body(name="ball", pos=[0, 0, 0.11])
ball.add_freejoint()
ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.11], group=2)
m = spec.compile(); d = mujoco.MjData(m)
HOME = {"r_hip_pitch_joint": .5, "l_hip_pitch_joint": -.5, "r_calf_joint": 1., "l_calf_joint": -1.,
        "r_ankle_pitch_joint": .5, "l_ankle_pitch_joint": -.5}
cam = m.camera("head_camera").id
bgeom = m.geom("ball").id
def setup(r, yaw, pitch, dx=0.0, dy=0.0):
    d.qpos[:] = 0; d.qpos[3] = 1
    for j, v in HOME.items(): d.qpos[m.jnt_qposadr[m.joint(j).id]] = v
    d.qpos[m.jnt_qposadr[m.joint("head_yaw_joint").id]] = yaw
    d.qpos[m.jnt_qposadr[m.joint("head_pitch_joint").id]] = pitch
    d.qpos[2] = 0.39
    m.geom_size[bgeom, 0] = r
    bq = m.jnt_qposadr[m.body("ball").jntadr[0]]
    d.qpos[bq:bq + 3] = [0.19 + r + dx, -0.0815 + dy, r]
    mujoco.mj_forward(m, d)
    # stand on the floor: shift base so lowest geom point (approx: ankle roll link z - 0.05) is at 0
    low = min(d.xpos[m.body(f"{s}_ankle_roll_link").id][2] for s in "rl") - 0.05
    d.qpos[2] -= low; mujoco.mj_forward(m, d)
def view(r):
    p, R = d.cam_xpos[cam], d.cam_xmat[cam].reshape(3, 3)  # cam looks along -z, x right, y up
    c = d.xpos[m.body("ball").id]
    # visible share: rays to points on the ball hemisphere facing the camera
    rng = np.random.default_rng(0); pts = rng.normal(size=(400, 3)); pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    tocam = (p - c) / np.linalg.norm(p - c); pts = pts[pts @ tocam > 0.1]
    seen = inimg = 0; px_all = []
    gid = np.zeros(1, np.int32)
    for q in c + r * pts:
        lc = R.T @ (q - p)
        if lc[2] >= 0: continue
        u = CX + FX * lc[0] / -lc[2]; v = CY - FX * lc[1] / -lc[2]
        if not (0 <= u < W and 0 <= v < H): continue
        inimg += 1
        vec = q - p
        group = np.array([0, 0, 1, 0, 0, 0], np.uint8)  # visual meshes + ball
        mujoco.mj_ray(m, d, p, vec / np.linalg.norm(vec), group, 1, m.body("camera_link").id, gid)
        if gid[0] == bgeom: seen += 1; px_all.append((u, v))
    lc = R.T @ (c - p); ang = math.degrees(math.atan2(-lc[1], -lc[2]))
    return len(pts), inimg, seen, ang, p, c
for r in (0.083, 0.11):
    setup(r, 0, 0)
    p = d.cam_xpos[cam]; c = d.xpos[m.body("ball").id]
    print(f"ball r {r}: camera at z {p[2]:.3f} m, ball centre {np.round(c - p, 3)} rel. camera")
    for pitch in (0.0, 0.5, 0.8, 1.01, -1.23):
        setup(r, math.atan2(-0.0815, 0.19 + r), pitch)
        n, inimg, seen, ang, p, c = view(r)
        print(f"  head pitch {pitch:+.2f}: ball centre {ang:+6.1f} deg off optical axis (vertical); "
              f"rim points in image {inimg}/{n}, of those unoccluded {seen}")
print("--- first hit, head pitch 1.01, r 0.11, ray to ball centre")
setup(0.11, math.atan2(-0.0815, 0.30), 1.01)
p = d.cam_xpos[cam]; c = d.xpos[m.body("ball").id]; v = (c - p) / np.linalg.norm(c - p)
for excl in (-1, m.body("camera_link").id):
    gid = np.zeros(1, np.int32); dist = mujoco.mj_ray(m, d, p, v, np.array([0, 0, 1, 0, 0, 0], np.uint8), 1, excl, gid)
    print(" exclude", excl, "hit", m.geom(gid[0]).name or f"geom {gid[0]} body {m.body(m.geom_bodyid[gid[0]]).name}", round(dist, 3))
```

</details>

## Ball in the image during the mount (Nov 17 2026)

`record_mount.py` records 32 mounts of `kl1-kinlatch` `model_38200` on the `-KinLatch` play config (seed 0, 2 s: root pose, joint angles, ball position, latch). `replay_visibility.py` replays them in the Bit-Bots robot model. The head aims at the true ball within the head mover limits, without a speed limit (best case). Visible share: of the ball points along 300 random directions that face the camera, the share in the image and not hidden by a visual mesh.

```
uv run python record_mount.py Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt kl1_mount.npz
uv run python replay_visibility.py ~/bit-bots/bitbots_main/src/bitbots_simulation/bitbots_mujoco_sim/xml/pi_plus.xml kl1_mount.npz
```

- Latch at 0.22 to 0.24 s (median 0.24 s).
- Before the latch: at least 50% of the ball visible in 100% of the steps of every mount; the last sighting is 0.02 s (one step) before the latch in every mount.
- Median visible share: 100% at 0.0 to 0.2 s, 55% at 0.3 s, 30% at 0.4 s, 15 to 24% from 0.5 s on (the support foot on the ball and the body hide it).

<details><summary>record_mount.py</summary>

```python
"""One-off: record kl1 mount rollouts (root pose, joints, ball, latch) for a camera visibility replay."""
import sys
from dataclasses import asdict
import numpy as np, torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import mjlab_piplus  # noqa: F401
task, ckpt, out = sys.argv[1:4]
cfg = load_env_cfg(task, play=True); cfg.scene.num_envs = 32; cfg.seed = 0; cfg.episode_length_s = 20.0
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=load_rl_cfg(task).clip_actions)
u = env.unwrapped
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(load_rl_cfg(task)), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
robot, ball = u.scene["robot"], u.scene["ball"]
o = u.scene.env_origins
rec = {k: [] for k in ("root", "q", "ball", "latch", "radius")}
obs = env.get_observations()
from mjlab_piplus.common.ball_stance import ball_radii
from mjlab.managers.scene_entity_config import SceneEntityCfg
for t in range(100):  # 2 s
    rec["root"].append(torch.cat([robot.data.root_link_pos_w - o, robot.data.root_link_quat_w], -1).cpu().numpy())
    rec["q"].append(robot.data.joint_pos.cpu().numpy())
    rec["ball"].append((ball.data.root_link_pos_w - o).cpu().numpy())
    rec["latch"].append(getattr(u, "_on_ball_latch", torch.zeros(u.num_envs, dtype=bool)).cpu().numpy())
    with torch.no_grad():
        obs, *_ = env.step(policy(obs))
np.savez(out, **{k: np.stack(v) for k, v in rec.items() if v}, names=np.array(robot.joint_names),
         radius=ball_radii(u, SceneEntityCfg("ball"), None).cpu().numpy())
print("saved", out)
```

</details>

<details><summary>replay_visibility.py</summary>

```python
"""One-off: replay recorded kl1 mounts in the Bit-Bots sim model; head aims at the ball (clamped to
the head mover limits, no speed limit: best case); share of the ball the ZED Mini sees, per step."""
import math, sys
import mujoco, numpy as np
XML, NPZ = sys.argv[1:3]
FX, W, H, CX, CY = 362.6533508300781, 672, 376, 329.59454345703125, 182.3579864501953
YAW_LIM, PITCH_LIM = (-1.23, 1.23), (-1.23, 1.01)
rec = np.load(NPZ)
spec = mujoco.MjSpec.from_file(XML)
b = spec.worldbody.add_body(name="ball"); b.add_freejoint()
b.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.11], group=2)
m = spec.compile(); d = mujoco.MjData(m)
cam, bgeom, camb = m.camera("head_camera").id, m.geom("ball").id, m.body("camera_link").id
qadr = {n: m.jnt_qposadr[m.joint(str(n)).id] for n in rec["names"]}
hy, hp = m.jnt_qposadr[m.joint("head_yaw_joint").id], m.jnt_qposadr[m.joint("head_pitch_joint").id]
bq = m.jnt_qposadr[m.body("ball").jntadr[0]]
rng = np.random.default_rng(0); dirs = rng.normal(size=(300, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
grp = np.array([0, 0, 1, 0, 0, 0], np.uint8); gid = np.zeros(1, np.int32)

def cam_ball(c):
    return d.cam_xmat[cam].reshape(3, 3).T @ (c - d.cam_xpos[cam])

def visible(c, r):
    p = d.cam_xpos[cam]; R = d.cam_xmat[cam].reshape(3, 3)
    tocam = (p - c) / np.linalg.norm(p - c); pts = c + r * dirs[dirs @ tocam > 0.2]
    ok = 0
    for q in pts:
        lc = R.T @ (q - p)
        if lc[2] >= 0: continue
        u, v = CX + FX * lc[0] / -lc[2], CY - FX * lc[1] / -lc[2]
        if not (0 <= u < W and 0 <= v < H): continue
        vec = (q - p) / np.linalg.norm(q - p)
        mujoco.mj_ray(m, d, p, vec, grp, 1, camb, gid)
        ok += gid[0] == bgeom
    return ok / len(pts)

T, N = rec["latch"].shape
share = np.zeros((T, N)); yaw = pitch = 0.0
for e in range(N):
    m.geom_size[bgeom, 0] = rec["radius"][e]
    yaw, pitch = 0.0, 0.9
    for t in range(T):
        d.qpos[:] = 0
        d.qpos[0:7] = rec["root"][t, e]
        for i, n in enumerate(rec["names"]): d.qpos[qadr[n]] = rec["q"][t, e, i]
        d.qpos[bq:bq + 3] = rec["ball"][t, e]; d.qpos[bq + 3] = 1
        c = rec["ball"][t, e]
        for _ in range(4):  # aim the optical axis (-z) at the ball centre
            d.qpos[hy], d.qpos[hp] = yaw, pitch
            mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
            lc = cam_ball(c)
            yaw = float(np.clip(yaw + math.atan2(-lc[0], -lc[2]), *YAW_LIM))
            pitch = float(np.clip(pitch + math.atan2(-lc[1], -lc[2]), *PITCH_LIM))
        d.qpos[hy], d.qpos[hp] = yaw, pitch
        mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        share[t, e] = visible(c, rec["radius"][e])
latch = rec["latch"]; dt = 0.02
t_latch = np.array([np.argmax(latch[:, e]) if latch[:, e].any() else T for e in range(N)])
print(f"latch at (median) {np.median(t_latch) * dt:.2f} s, range {t_latch.min() * dt:.2f}-{t_latch.max() * dt:.2f} s")
for th in (0.5, 0.2):
    last = [max([t for t in range(t_latch[e]) if share[t, e] >= th], default=-1) for e in range(N)]
    pre = [np.mean(share[: t_latch[e], e] >= th) for e in range(N)]
    gap = [(t_latch[e] - l) * dt for e, l in enumerate(last)]
    print(f"visible >= {th:.0%}: share of pre-latch steps median {np.median(pre):.0%}; last sighting "
          f"before the latch: median {np.median(gap):.2f} s, max {max(gap):.2f} s; "
          f"never seen pre-latch: {sum(l < 0 for l in last)}/{N}")
print("median visible share by time:", " ".join(f"{t * dt:.1f}s:{np.median(share[t]):.0%}" for t in range(0, 40, 4)))
```

</details>

## Check of the camera model (Nov 17 2026)

`kl1-kinlatch` `model_38200` on the play config of this task (full contact of `-Contact`), 256 envs, seed 0, 0.8 s.

```
uv run python camera_check.py Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt
```

- Estimate error before the latch (3D distance to the true ball centre): median 0.9 cm, p90 1.4 cm, maximum 1.8 cm.
- A new estimate in 21.7% of the steps before the latch (one frame each 5 steps is 20%; the first estimate of an episode counts once).
- Share of the ray points that hit the ball: 100% before the latch (steps 0 to 9), 75% at step 14, 36% at step 19, 1% at step 29 (all latched). The first call of the term is the shape probe of the observation manager before the first reset; the script skips it.
- Head pitch before the latch: at the limit 1.01 rad (median).

<details><summary>camera_check.py</summary>

```python
"""One-off: kl1 on the -Contact-Camera play config, 256 envs, 0.8 s: camera estimate error and
updates before the latch, share of the ray points that hit the ball."""
import sys
from dataclasses import asdict

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_piplus  # noqa: F401
from mjlab_piplus.tasks.ball_mount_min import piplus_ball_mount_camera_cfg as cam

HITS = []  # per call: share of points hitting the ball [B], latch [B]
_first_hits = cam._first_hits


def spy(env, st, origin, points):
    g = _first_hits(env, st, origin, points)
    HITS.append(((g == st.ball_geom).float().mean(-1), env._on_ball_latch.clone()))
    return g


cam._first_hits = spy
task, ckpt = sys.argv[1:3]
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = 256, 0, 20.0
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=load_rl_cfg(task).clip_actions)
u = env.unwrapped
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(load_rl_cfg(task)), device="cuda:0")
runner.load(ckpt, load_cfg={"actor": True}, strict=True, map_location="cuda:0")
policy = runner.get_inference_policy(device="cuda:0")
obs = env.get_observations()
errs, changed, prev = [], [], None
for t in range(40):
    pre = ~u._on_ball_latch
    est = u._camera.est_w
    if pre.any():
        errs.append((est - u.scene["ball"].data.root_link_pos_w).norm(dim=-1)[pre])
        if prev is not None:
            changed.append(((est - prev).norm(dim=-1) > 0)[pre].float().mean())
    prev = est.clone()
    with torch.no_grad():
        obs, *_ = env.step(policy(obs))
e = torch.cat(errs)
print(f"estimate error before the latch (m): median {e.median():.4f}, p90 {e.quantile(0.9):.4f}, max {e.max():.4f}")
print(f"share of pre-latch steps with a new estimate: {torch.stack(changed).mean():.3f} (one frame per 5 steps: 0.2)")
print(f"latched at 0.8 s: {u._on_ball_latch.float().mean():.2f}")
# HITS[0] is the shape probe of the observation manager before the first reset; HITS[1] the reset.
for t in (1, 5, 10, 15, 20, 30):
    hit, latch = HITS[t]
    pre = f"{hit[~latch].mean():.2f}" if (~latch).any() else "-"
    print(f"step {t - 1}: points on the ball {hit.mean():.2f} (before the latch {pre}), latched {latch.float().mean():.2f}")
```

</details>

## Evaluation of `kl1-kinlatch` (Nov 17 2026)

`scripts/eval_policy.py --num-envs 512 --seed 0`, mount spawn, `kl1-kinlatch` `model_38200`, play config of this task. The row "f = 0" used a copy of `scripts/eval_policy.py` (one-off, not kept) with these lines before `if args.ball_obs_bias is not None:`, run with `CONTACT_F0=1`:

```python
import os
if os.environ.get("CONTACT_F0"):
    cfg.curriculum["contact"].params["ramp_iters"] = 1e12  # one-off: f stays 0 (trained contact)
```

| Contact of `-Contact` | Success | Survived |
|---|---|---|
| full draw (f = 1, the play config) | 0% | 0% |
| f = 0 (start of the ramp) | 89% | 93% |

```
uv run python scripts/eval_policy.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0
CONTACT_F0=1 uv run python eval_contactf0.py --task Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --checkpoint logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch/2026-11-15_17-17-31_kl1-kinlatch/model_38200.pt --num-envs 512 --seed 0
```

Reading: with the camera model `kl1` holds the stance 2 points less often than on `-Contact` at f = 0 ([mount_ball_contact log](../mount_ball_contact/mount_ball_contact_log.md)). The contact of the simulation, not the camera model, takes `kl1` to 0%.

## `bp0-smoke`

Smoke run, 40 iterations (38200 → 38240), warm start from `kl1-kinlatch` `model_38200`, 64 environments, tensorboard (no wandb). Init copy: `logs/rsl_rl/piplus_ball_mountmin_curriculum_fullthigh_ramp_excess_notap_leggap_actfit_comcenter_robotfit_kinlatch_contact_camera/2026-11-17_00-00-00_init-from-kl1-38200/model_38200.pt` (byte-identical to the protected checkpoint). Run directory `2026-11-17_14-32-46_bp0-smoke`. Code: branch `feat/mount-ball-contact`, uncommitted.

```
uv run train Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --env.scene.num-envs 64 --agent.logger tensorboard --agent.run-name bp0-smoke --agent.max-iterations 40 --agent.resume True --agent.load-run 2026-11-17_00-00-00_init-from-kl1-38200 --agent.load-checkpoint model_38200.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50
```

**Outcome:** the loop runs, no error. `Curriculum/stage/stage` 8. `Curriculum/contact/contact_ramp` 0.026 at the last iteration (40 of 1500). Last iteration: mean reward 180.6, episode length 528.

## `bp1-camera`

Warm start from `kl1-kinlatch` `model_38200` with the recipe of `kl1`, 3000 iterations (38200 → 41200; the contact ramp takes 1500), seed 42, 4096 envs. Wandb `ov7j6ec8`, run directory `2026-11-17_14-50-08_bp1-camera`, started Nov 17 2026 14:50 in the tmux session `mjlab-train-bp1` (the command ran inside the session, without `--tmux`). Code: branch `feat/mount-ball-contact`, uncommitted (the diff is in the run directory, `git/`). The GPU was not shared: about 4.2 s per iteration.

**Outcome:** stopped at iteration 38728 (Nov 17 2026 15:29), last checkpoint `model_38700`. Not a training failure: the systemd user manager exited at logout (linger was off) and stopped the tmux session. Contact ramp at 0.35. Stance recovered within 50 iterations of the warm start (`single_leg_stance` 6.8 at 38400), then fell with the ramp (5.6 at 38700; `base_too_low` 2.9 → 4.4 per episode block). Continued in `bp1b-camera`.

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --name bp1-camera --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-17_00-00-00_init-from-kl1-38200 --agent.load-checkpoint model_38200.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.rewards.early-end.weight -50 --agent.max-iterations 3000 --agent.seed 42
```

## `bp1b-camera`

Resume of `bp1-camera` from `model_38700`, 2500 iterations (38700 → 41200), seed 42, 4096 envs. The curriculum term `contact` starts its ramp at the first call of each process, so the resume ramps the contact from 0 again. The ramp is 1000 iterations (`--env.curriculum.contact.params.ramp-iters 1000`), so the full contact comes at 39700, as in `bp1`. Wandb `zohceg32`, run directory `2026-11-18_12-42-00_bp1b-camera`, started Nov 18 2026 12:42 in the tmux session `train-bp1b-camera` (server `tmux -L mjlab`), linger on. Code: same as `bp1` (no change in `src/`). About 4.7 s per iteration.

**Outcome:** finished Nov 18 2026 15:44 (41200 iterations, last checkpoint `model_41199`). The stance collapsed with the contact ramp and did not recover. `single_leg_stance` per episode block: 7.29 at 38800 (ramp 0.10), 6.09 at 39000 (0.30), 3.13 at 39300 (0.60), 0.23 at 39700 (1.00), 0.54 at 41199. `base_too_low` terminations: 2.7 → 38.2 at 39700 → 26.0 at the end. Mean episode length 700 → 93 → 158 steps. The camera input was on from the start and the stance held at ramp 0.10, so the drop follows the contact, not the camera. `model_41199` does not hold a stance; the best checkpoint by stance is near `model_38800` (ramp 0.10, contact not the target).

```
bash scripts/train.sh Mjlab-Piplus-Ball-MountMin-Curriculum-FullThigh-Ramp-Excess-NoTap-LegGap-ActFit-ComCenter-RobotFit-KinLatch-Contact-Camera --name bp1b-camera --num-envs 4096 --env.scene.env-spacing 1.0 --agent.resume True --agent.load-run 2026-11-17_14-50-08_bp1-camera --agent.load-checkpoint model_38700.pt --env.curriculum.stage.params.start_stage 8 --env.curriculum.com-gate.params.start-level 5 --env.curriculum.com-gate.params.skip-ramp True --env.curriculum.contact.params.ramp-iters 1000 --env.rewards.early-end.weight -50 --agent.max-iterations 2500 --agent.seed 42
```
