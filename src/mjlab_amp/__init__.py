"""Adversarial Motion Priors (AMP) for mjlab, robot-agnostic.

Ported from bit-bots/pi_mjlab (Apache-2.0, see LICENSE in this directory), commit
b15e3c00ef5d4df79e780cd77e3070ecca21fead. Changes: Muon optimizer, FastSAC, Hugging Face
datasets, the Booster K1 CSV loader, and the style weight curriculum are removed; the mirror
map comes from the task config; the second observation normalizer update in AmpPPO.update is
removed (rsl-rl 5.4.2 updates the normalizers per env step).

A robot task uses AMP with:
- an observation group ``amp`` with the terms ``joint_pos`` (with ``asset_cfg``), ``joint_vel``
  and optionally ``base_lin_vel``, ``base_ang_vel``, ``projected_gravity``, in this order;
- ``runner_cls=AmpOnPolicyRunner`` and an ``AmpOnPolicyRunnerCfg`` with the motion data.
"""

from mjlab_amp.config import AmpDiscriminatorCfg, AmpOnPolicyRunnerCfg, AmpPpoAlgorithmCfg
from mjlab_amp.runner import AmpOnPolicyRunner

__all__ = [
    "AmpDiscriminatorCfg",
    "AmpOnPolicyRunner",
    "AmpOnPolicyRunnerCfg",
    "AmpPpoAlgorithmCfg",
]
