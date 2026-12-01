"""`-Camera` task: the actor's ball input before the latch from a model of the robot's camera
pipeline (docs/ball_perception).

Base: `piplus_ball_mount_contact_env_cfg` (the `-Contact` task). The observation terms and their
sizes, the actions, the rewards, the robot model and the network are the same, so the actor and
critic of a `-Contact` or `-KinLatch` run load.

Before the on-ball latch, every earlier task gives the actor the true ball position plus a
per-episode error and a per-step noise. The robot gets the ball from its camera pipeline (Bit-Bots
stack): ZED Mini image, ball detection, inverse perspective mapping (IPM) onto the plane at the
ball centre height, `bitbots_ball_filter` (odom frame; a detection replaces the state, without a
detection the state is held), and the node transforms the state into the base frame each step.
The head mover tracks the estimate (`TRACK_BALL`). This task models that chain:

- Head: yaw and pitch turn the camera to the current estimate at HEAD_SPEED at most, within the
  head mover limits. At the episode start the head aims at the ball: the prepare phase of the node
  (3 s blend, 1 s hold) tracks it.
- Camera: pose from the head_yaw_link pose, the head angles and the URDF offsets; the ZED Mini
  intrinsics of the simulation (672 x 376 px).
- Detection at CAMERA_RATE_HZ, with a random phase per episode: of BALL_RAYS points of the ball,
  the share in the image and not hidden by a robot geom (rays) must reach MIN_VISIBLE; then a
  detection with DETECT_PROB. The pixel centre is the centroid of the visible points (an image
  edge or a leg shifts it) plus PIXEL_NOISE.
- IPM: back-projection with the camera orientation plus a per-episode error (head encoders, IMU)
  onto the plane at the ball centre height plus a per-episode error.
- Latency per episode in LATENCY_RANGE. The estimate takes a detection when it arrives and holds
  otherwise. No odometry error: before the latch the support foot of the odometry (the lower
  foot) stands on the floor.

After the latch the kinematic ball estimate of `-KinLatch` is unchanged. Its per-step noise
(KIN_STEP_NOISE, the uniform noise of the base term) acts with the observation corruption only.
The term has no noise config, so the camera estimate gets no other per-step noise. The head is not
part of the robot model (its joints are commented out in piplus.xml): its pose is computed, its
motion does not act on the dynamics.
"""

import math
from types import SimpleNamespace

import mujoco_warp as mjwarp
import torch
import warp as wp

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, quat_from_euler_xyz

from mjlab_piplus.common.ball_stance import ball_radii, const_tensor
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_contact_cfg import (
    piplus_ball_mount_contact_env_cfg,
)
from mjlab_piplus.tasks.ball_mount_min.piplus_ball_mount_kinlatch_cfg import (
    ball_pos_sole_gap_latch,
)

CAMERA_RATE_HZ = 10.0  # detections per second
IMAGE_SIZE = (672, 376)  # px, bitbots_mujoco_sim camera.py (ZED Mini)
FOCAL = 362.6533508300781  # px, fx = fy
PRINCIPAL = (329.59454345703125, 182.3579864501953)  # px, cx, cy
HEAD_PITCH_JOINT = (0.0, 0.0, 0.0275)  # m, head_pitch_joint origin in head_yaw_link (URDF)
# m, left optical centre in head_pitch_link: camera_joint (0.048925, 0.0053519, 0.058472) plus
# camera_joint_left_uncalibrated (0.03, 0.024, 0) (URDF; the simulation camera sits there too).
CAMERA_OFFSET = (0.078925, 0.0293519, 0.058472)
HEAD_YAW_LIMIT = 1.23  # rad, head mover max_yaw
HEAD_PITCH_LIMIT = (-1.23, 1.01)  # rad, head mover max_pitch; positive pitch looks down
HEAD_SPEED = 3.0  # rad/s
BALL_RAYS = 13  # ball centre and 12 points at RIM_FRACTION of the radius around it
RIM_FRACTION = 0.8
MIN_VISIBLE = 0.3  # share of the ball points needed for a detection
DETECT_PROB = 0.95  # detection probability of a visible ball
PIXEL_NOISE = 2.0  # px, standard deviation of the detected centre, per detection
CAMERA_ROT_ERROR = 0.02  # rad per axis, per episode: head encoder and IMU error of the IPM
IPM_HEIGHT_ERROR = 0.005  # m per episode: IPM plane height (ball_diameter / 2) against the ball
LATENCY_RANGE = (0.05, 0.15)  # s per episode, image to filter estimate
KIN_STEP_NOISE = 0.02  # m, uniform per step on the kinematic estimate (with corruption only)
PENDING = 2  # detections in flight at once
assert LATENCY_RANGE[1] < PENDING / CAMERA_RATE_HZ, "PENDING too small for the latency"
# Every geom group except 2 (the visual meshes): robot collision geoms (3), ball and floor (0).
NOT_VISUAL = wp.types.vector(length=6, dtype=float)(-1, -1, 0, -1, -1, -1)


def rot_z(a: torch.Tensor) -> torch.Tensor:
    """[B, 3, 3] rotation about z by `a` (rad)."""
    c, s, z, o = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], -1).view(-1, 3, 3)


def rot_y(a: torch.Tensor) -> torch.Tensor:
    """[B, 3, 3] rotation about y by `a` (rad)."""
    c, s, z, o = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, z, s, z, o, z, -s, z, c], -1).view(-1, 3, 3)


def camera_pose(
    head_pose_w: torch.Tensor, yaw: torch.Tensor, pitch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Camera position [B, 3] and orientation [B, 3, 3] in the world. `head_pose_w`: [B, 7]
    head_yaw_link pose at head angle 0. Columns of the orientation: forward, left, up."""
    r_head = matrix_from_quat(head_pose_w[:, 3:7])
    rot = r_head @ rot_z(yaw) @ rot_y(pitch)
    dev = str(head_pose_w.device)
    joint = const_tensor(HEAD_PITCH_JOINT, dev)
    pos = head_pose_w[:, :3] + r_head @ joint + rot @ const_tensor(CAMERA_OFFSET, dev)
    return pos, rot


def head_target(head_pose_w: torch.Tensor, target_w: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Head yaw and pitch [B] (rad) that point the head_pitch_link x axis at `target_w` [B, 3],
    clamped to the head mover limits."""
    r_head = matrix_from_quat(head_pose_w[:, 3:7])
    joint = head_pose_w[:, :3] + r_head @ const_tensor(HEAD_PITCH_JOINT, str(head_pose_w.device))
    v = (r_head.transpose(1, 2) @ (target_w - joint).unsqueeze(-1)).squeeze(-1)
    yaw = torch.atan2(v[:, 1], v[:, 0]).clamp(-HEAD_YAW_LIMIT, HEAD_YAW_LIMIT)
    pitch = torch.atan2(-v[:, 2], v[:, :2].norm(dim=-1)).clamp(*HEAD_PITCH_LIMIT)
    return yaw, pitch


def to_pixels(
    pos: torch.Tensor, rot: torch.Tensor, points: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pixel coordinates u, v and depth [B, N] of world `points` [B, N, 3] in a pinhole camera at
    `pos` [B, 3] with orientation `rot` [B, 3, 3] (columns forward, left, up)."""
    local = ((points - pos.unsqueeze(1)) @ rot).unbind(-1)  # forward, left, up
    depth = local[0]
    safe = depth.clamp_min(1e-6)
    u = PRINCIPAL[0] - FOCAL * local[1] / safe
    v = PRINCIPAL[1] - FOCAL * local[2] / safe
    return u, v, depth


def ipm(
    pos: torch.Tensor, rot: torch.Tensor, u: torch.Tensor, v: torch.Tensor, height: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Point [B, 3] where the ray of pixel (u, v) [B] meets the plane z = `height` [B], and [B]
    bool: the ray points down (else the point is the camera position)."""
    local = torch.stack(
        [torch.ones_like(u), (PRINCIPAL[0] - u) / FOCAL, (PRINCIPAL[1] - v) / FOCAL], -1
    )
    ray = (rot @ local.unsqueeze(-1)).squeeze(-1)
    down = ray[:, 2] < -1e-6
    t = torch.where(down, (height - pos[:, 2]) / ray[:, 2].clamp(max=-1e-6), torch.zeros_like(u))
    return pos + t.unsqueeze(-1) * ray, down


def _state(env, asset_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> SimpleNamespace:
    """Per-env camera state, made at the first call."""
    st = getattr(env, "_camera", None)
    if st is not None:
        return st
    n, dev = env.num_envs, env.device
    robot, ball = env.scene[asset_cfg.name], env.scene[ball_cfg.name]
    head_pitch = int(robot.indexing.body_ids[robot.body_names.index("head_pitch_link")])
    with wp.ScopedDevice(env.sim.wp_device):
        rays = SimpleNamespace(
            pnt=wp.zeros((n, BALL_RAYS), dtype=wp.vec3),
            vec=wp.zeros((n, BALL_RAYS), dtype=wp.vec3),
            dist=wp.zeros((n, BALL_RAYS), dtype=float),
            geomid=wp.zeros((n, BALL_RAYS), dtype=int),
            normal=wp.zeros((n, BALL_RAYS), dtype=wp.vec3),
            exclude=wp.array([head_pitch] * BALL_RAYS, dtype=int),
        )
    st = SimpleNamespace(
        head=robot.body_names.index("head_yaw_link"),
        ball_geom=int(ball.indexing.geom_ids[ball.geom_names.index("ball_geom")]),
        period=round(1.0 / (CAMERA_RATE_HZ * env.step_dt)),
        rays=rays,
        yaw=torch.zeros(n, device=dev),
        pitch=torch.zeros(n, device=dev),
        est_w=torch.zeros(n, 3, device=dev),
        latency=torch.zeros(n, dtype=torch.long, device=dev),
        phase=torch.zeros(n, dtype=torch.long, device=dev),
        rot_err=torch.eye(3, device=dev).repeat(n, 1, 1),
        ipm_err=torch.zeros(n, device=dev),
        pend_val=torch.zeros(n, PENDING, 3, device=dev),
        pend_due=torch.zeros(n, PENDING, dtype=torch.long, device=dev),
        pending=torch.zeros(n, PENDING, dtype=torch.bool, device=dev),
    )
    env._camera = st
    return st


def _first_hits(
    env, st: SimpleNamespace, origin: torch.Tensor, points: torch.Tensor
) -> torch.Tensor:
    """[B, N] id of the first geom (not visual, not the head) on the ray from `origin` [B, 3] to
    each of `points` [B, N, 3]; -1 for none."""
    r = st.rays
    vec = points - origin.unsqueeze(1)
    wp.to_torch(r.pnt).copy_(origin.unsqueeze(1).expand_as(vec))
    wp.to_torch(r.vec).copy_(vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-9))
    # On the torch stream: the kernel reads the copies above, torch reads its output below.
    # Only on CUDA: the torch stream is a CUDA stream, and a CPU env would launch on cuda:0.
    stream = wp.stream_from_torch() if env.sim.wp_device.is_cuda else None
    with wp.ScopedDevice(env.sim.wp_device), wp.ScopedStream(stream):
        mjwarp.rays(
            env.sim.wp_model,
            env.sim.wp_data,
            r.pnt,
            r.vec,
            NOT_VISUAL,
            True,
            r.exclude,
            r.dist,
            r.geomid,
            r.normal,
        )
    return wp.to_torch(r.geomid).clone()


def _detect(
    env,
    st: SimpleNamespace,
    pos: torch.Tensor,
    rot: torch.Tensor,
    ball_w: torch.Tensor,
    radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One camera frame for every env: the IPM point [B, 3] of the detected centre, [B] bool
    detected, and [B] bool the point is valid (the pixel ray points down)."""
    n = env.num_envs
    los = ball_w - pos
    los = los / los.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    up = torch.zeros_like(los)
    up[:, 2] = 1.0
    side = torch.linalg.cross(los, up)
    side = side / side.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    other = torch.linalg.cross(los, side)
    a = torch.arange(BALL_RAYS - 1, device=env.device) * (2 * math.pi / (BALL_RAYS - 1))
    ring = (
        torch.cos(a)[None, :, None] * side[:, None] + torch.sin(a)[None, :, None] * other[:, None]
    )
    points = torch.cat(
        [ball_w.unsqueeze(1), ball_w.unsqueeze(1) + RIM_FRACTION * radius[:, None, None] * ring], 1
    )
    u, v, depth = to_pixels(pos, rot, points)
    in_image = (depth > 0) & (u >= 0) & (u < IMAGE_SIZE[0]) & (v >= 0) & (v < IMAGE_SIZE[1])
    visible = in_image & (_first_hits(env, st, pos, points) == st.ball_geom)
    share = visible.float().mean(-1)
    w = visible.float()
    seen = w.sum(-1) > 0
    uc = torch.where(seen, (u * w).sum(-1) / w.sum(-1).clamp_min(1), u[:, 0])
    vc = torch.where(seen, (v * w).sum(-1) / w.sum(-1).clamp_min(1), v[:, 0])
    uc = uc + torch.randn(n, device=env.device) * PIXEL_NOISE
    vc = vc + torch.randn(n, device=env.device) * PIXEL_NOISE
    point, valid = ipm(pos, rot @ st.rot_err, uc, vc, radius + st.ipm_err)
    lucky = torch.rand(n, device=env.device) < DETECT_PROB
    return point, valid & (share >= MIN_VISIBLE) & lucky, valid


def camera_ball_estimate(env, asset_cfg: SceneEntityCfg, ball_cfg: SceneEntityCfg) -> torch.Tensor:
    """[B, 3] ball centre in the base frame (m) as the ball filter of the robot gives it: the IPM
    point of the last detection that has arrived (module docstring). Call once per step."""
    st = _state(env, asset_cfg, ball_cfg)
    robot = env.scene[asset_cfg.name]
    ball_w = env.scene[ball_cfg.name].data.root_link_pos_w
    radius = ball_radii(env, ball_cfg, None)
    head_w = robot.data.body_link_pose_w[:, st.head]
    t = env.episode_length_buf.long()
    fresh = t == 0
    n_fresh = int(fresh.sum())
    if n_fresh:
        dev = env.device
        lat = LATENCY_RANGE[0] + torch.rand(n_fresh, device=dev) * (
            LATENCY_RANGE[1] - LATENCY_RANGE[0]
        )
        st.latency[fresh] = (lat / env.step_dt).round().long()
        st.phase[fresh] = torch.randint(st.period, (n_fresh,), device=dev)
        e = (torch.rand(n_fresh, 3, device=dev) * 2 - 1) * CAMERA_ROT_ERROR
        st.rot_err[fresh] = matrix_from_quat(quat_from_euler_xyz(e[:, 0], e[:, 1], e[:, 2]))
        st.ipm_err[fresh] = (torch.rand(n_fresh, device=dev) * 2 - 1) * IPM_HEIGHT_ERROR
        st.pending[fresh] = False
    # The head turns to the estimate; a fresh episode starts with the head on the ball.
    target = torch.where(fresh.unsqueeze(-1), ball_w, st.est_w)
    yaw_t, pitch_t = head_target(head_w, target)
    step = HEAD_SPEED * env.step_dt
    st.yaw = torch.where(fresh, yaw_t, st.yaw + (yaw_t - st.yaw).clamp(-step, step))
    st.pitch = torch.where(fresh, pitch_t, st.pitch + (pitch_t - st.pitch).clamp(-step, step))
    pos, rot = camera_pose(head_w, st.yaw, st.pitch)
    point, detected, valid = _detect(env, st, pos, rot, ball_w, radius)
    # A fresh episode starts from the last detection of the prepare phase.
    st.est_w = torch.where((fresh & valid).unsqueeze(-1), point, st.est_w)
    st.est_w = torch.where((fresh & ~valid).unsqueeze(-1), ball_w, st.est_w)
    frame = (t + st.phase) % st.period == 0
    new = frame & detected & ~fresh
    slot = ((t + st.phase) // st.period) % PENDING
    # Masked writes, not nonzero(): nonzero waits for the queued GPU work.
    ar = torch.arange(env.num_envs, device=env.device)
    st.pend_val[ar, slot] = torch.where(new.unsqueeze(-1), point, st.pend_val[ar, slot])
    st.pend_due[ar, slot] = torch.where(new, t + st.latency, st.pend_due[ar, slot])
    st.pending[ar, slot] = st.pending[ar, slot] | new
    due = st.pending & (st.pend_due <= t.unsqueeze(-1))
    for s in range(PENDING):
        st.est_w = torch.where(due[:, s].unsqueeze(-1), st.pend_val[:, s], st.est_w)
    st.pending &= ~due
    return quat_apply_inverse(robot.data.root_link_quat_w, st.est_w - robot.data.root_link_pos_w)


def ball_pos_camera(
    env,
    asset_cfg: SceneEntityCfg,
    ball_cfg: SceneEntityCfg,
    height_threshold: float,
    bias: tuple[float, float, float],
    max_tilt: float,
    kinematic: SceneEntityCfg,
    kin_bias: float,
    gap: float,
    gap_error: float,
    step_noise: float = 0.0,
) -> torch.Tensor:
    """`ball_pos_sole_gap_latch` with `camera_ball_estimate` before the latch. The kinematic
    estimate after the latch gets `step_noise`, or KIN_STEP_NOISE (m, uniform) while the actor
    observations are corrupted. `bias` acts only on the replaced estimate before the latch."""
    corrupt = env.cfg.observations["actor"].enable_corruption
    noise = step_noise or (KIN_STEP_NOISE if corrupt else 0.0)
    out = ball_pos_sole_gap_latch(
        env,
        asset_cfg,
        ball_cfg,
        height_threshold,
        bias,
        max_tilt,
        kinematic,
        kin_bias,
        gap,
        gap_error,
        step_noise=noise,
    )
    camera = camera_ball_estimate(env, asset_cfg, ball_cfg)
    latched = env._on_ball_latch & env._blind_episode
    return torch.where(latched.unsqueeze(-1), out, camera)


def piplus_ball_mount_camera_env_cfg(play: bool = False, **kwargs) -> ManagerBasedRlEnvCfg:
    """`-Contact` task with the actor term `ball_pos` from `ball_pos_camera` and without its noise
    config. `kwargs` go to `piplus_ball_mount_contact_env_cfg`."""
    cfg = piplus_ball_mount_contact_env_cfg(play=play, **kwargs)
    term = cfg.observations["actor"].terms["ball_pos"]
    term.func = ball_pos_camera
    term.noise = None
    return cfg
