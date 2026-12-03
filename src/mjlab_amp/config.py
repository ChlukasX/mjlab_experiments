"""Runner, algorithm, and discriminator configs for AMP (from bit-bots/pi_mjlab, Apache-2.0)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class AmpDiscriminatorCfg:
    """Configuration for the AMP discriminator."""

    hidden_layer_sizes: tuple[int, ...] = (256, 128)
    """Hidden layer sizes of the discriminator MLP."""
    reward_scale: float = 1.0
    """Scale of the style reward."""
    reward_clamp_epsilon: float = 1.0e-4
    """Epsilon for reward clamping."""
    loss_type: Literal["hinge", "bce", "wasserstein"] = "bce"
    """Discriminator loss."""
    loss_fn_kwargs: dict = field(default_factory=dict)
    """Extra kwargs of the loss (``eta`` for wasserstein)."""
    use_minibatch_std: bool = True
    """Append the minibatch standard deviation to the last hidden layer."""
    empirical_normalization: bool = True
    """Normalize the AMP observations inside the discriminator."""


@dataclass
class AmpPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPO with a discriminator update in each mini-batch."""

    class_name: str = "mjlab_amp.amp_ppo:AmpPPO"


@dataclass
class AmpOnPolicyRunnerCfg(RslRlOnPolicyRunnerCfg):
    """On-policy runner config with the AMP motion dataset and style reward.

    The robot task supplies every robot-specific value: ``dataset_root``,
    ``dataset_weights``, and the mirror map in ``dataset_augmentations``.
    """

    dataset_root: str = ""
    """Local motion file or directory of ``.pkl`` clips."""
    discriminator: AmpDiscriminatorCfg = field(default_factory=AmpDiscriminatorCfg)
    style_reward_weight: float = 0.5
    """reward = (1 - w) * task reward + w * dt * style reward."""
    amp_replay_buffer_size: int = 200_000
    """Size of the replay buffer of policy AMP histories."""
    amp_replay_insert_size: int = 1_000
    """Samples inserted per rollout once the replay buffer is full."""
    num_amp_obs_steps: int = 10
    """Frames per discriminator sample."""
    speed_factor: float = 1.0
    """Playback speed of the motion data (>1 faster)."""
    dataset_weights: list[float] | None = None
    """Sampling weight per clip in sorted file order. None: equal weights."""
    dataset_augmentations: list[dict[str, object]] | None = None
    """Clip augmentations, for example ``{"name": "mirror", "index_map": ..., "sign_map": ...}``
    and ``{"name": "speed", "percent": 10.0}``."""
    dataset_transform: str | None = None
    """Optional ``module.path:function`` that remaps each clip onto the robot's joints."""
    algorithm: AmpPpoAlgorithmCfg = field(default_factory=AmpPpoAlgorithmCfg)
    obs_groups: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: {"actor": ("actor",), "critic": ("critic",), "amp": ("amp",)}
    )
