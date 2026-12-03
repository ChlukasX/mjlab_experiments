"""AMP on-policy runner (from bit-bots/pi_mjlab, Apache-2.0).

The rollout loop is the loop of ``rsl_rl.runners.OnPolicyRunner.learn`` (rsl-rl 5.4.2) with
the style reward added to the task reward at each step.
"""

from __future__ import annotations

import os
import time

import torch
from rsl_rl.utils import check_nan
from tensordict import TensorDict

from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

AMP_STYLE_REWARD_KEY = "Episode_Metrics/Amp/style_reward"
AMP_TASK_REWARD_KEY = "Episode_Metrics/Amp/task_reward"
AMP_STYLE_TASK_RATIO_KEY = "Episode_Metrics/Amp/style_task_ratio"


class AmpOnPolicyRunner(MjlabOnPolicyRunner):
    """On-policy runner that mixes the discriminator style reward into the task reward."""

    env: RslRlVecEnvWrapper

    def __init__(
        self,
        env: RslRlVecEnvWrapper,
        train_cfg: dict,
        log_dir: str | None = None,
        device: str = "cpu",
    ) -> None:
        if not train_cfg["obs_groups"].get("amp"):
            raise ValueError("The AMP runner needs an 'amp' observation group.")
        # The rsl-rl logger reads this key.
        train_cfg["algorithm"].setdefault("rnd_cfg", None)
        super().__init__(env, train_cfg, log_dir, device)
        if self.is_distributed:
            # ponytail: rsl-rl syncs only actor, critic and RND across GPUs; the discriminator
            # would drift. Override reduce/broadcast_parameters in AmpPPO to allow multi-GPU.
            raise NotImplementedError("AMP training supports one GPU only.")
        self.style_reward_weight = float(train_cfg["style_reward_weight"])
        self.amp_group_names = list(train_cfg["obs_groups"]["amp"])
        self._style_sum = torch.zeros(self.env.num_envs, device=self.device)
        self._task_sum = torch.zeros(self.env.num_envs, device=self.device)

    def _get_amp_obs(self, obs: TensorDict) -> torch.Tensor:
        return torch.cat([obs[group] for group in self.amp_group_names], dim=-1)

    def _style_reward_scale(self) -> float:
        """Scale the style reward like the env scales its rewards (by dt or not)."""
        env = self.env.unwrapped
        return env.step_dt if env.cfg.scale_rewards_by_dt else 1.0

    def _collect_step(
        self, obs: TensorDict, amp_obs: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """One env step; returns (obs, amp_obs, mixed rewards, dones, extras)."""
        actions = self.alg.act(obs)
        self.alg.act_amp(amp_obs)
        obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
        if self.cfg.get("check_for_nan", True):
            check_nan(obs, rewards, dones)
        obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)

        next_amp_obs = self._get_amp_obs(obs)
        history = self.alg.process_amp_step(next_amp_obs, dones)
        w = self.style_reward_weight
        task_rewards = (1.0 - w) * rewards
        style_rewards = (
            w * self._style_reward_scale() * self.alg.predict_style_reward(history).view_as(rewards)
        )
        rewards = task_rewards + style_rewards
        self._log_episode_sums(extras, dones, task_rewards, style_rewards)

        self.alg.process_env_step(obs, rewards, dones, extras)
        return obs, next_amp_obs, rewards, dones, extras

    def _log_episode_sums(
        self,
        extras: dict,
        dones: torch.Tensor,
        task_rewards: torch.Tensor,
        style_rewards: torch.Tensor,
    ) -> None:
        """Log the mean episode sums of the task and style rewards of the finished episodes."""
        if self.logger.log_dir is None:
            return
        self._task_sum.add_(task_rewards.view(-1))
        self._style_sum.add_(style_rewards.view(-1))
        done_ids = (dones > 0).nonzero(as_tuple=False).flatten()
        if done_ids.numel() == 0:
            return
        log = dict(extras.get("log") or {})
        mean_style = self._style_sum[done_ids].mean()
        mean_task = self._task_sum[done_ids].mean()
        log[AMP_STYLE_REWARD_KEY] = mean_style
        log[AMP_TASK_REWARD_KEY] = mean_task
        log[AMP_STYLE_TASK_RATIO_KEY] = mean_style / (mean_task.abs() + 1.0e-8)
        self._style_sum[done_ids] = 0.0
        self._task_sum[done_ids] = 0.0
        extras["log"] = log

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run the learning loop for the specified number of iterations."""
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )

        obs = self.env.get_observations().to(self.device)
        amp_obs = self._get_amp_obs(obs)
        self.alg.reset_amp_history(amp_obs)
        self.alg.train_mode()

        self.logger.init_logging_writer()

        start_it = self.current_learning_iteration
        total_it = start_it + num_learning_iterations
        for it in range(start_it, total_it):
            start = time.time()
            with torch.inference_mode():
                for _ in range(self.cfg["num_steps_per_env"]):
                    obs, amp_obs, rewards, dones, extras = self._collect_step(obs, amp_obs)
                    self.logger.process_env_step(rewards, dones, extras, None)
                stop = time.time()
                collect_time = stop - start
                start = stop
                self.alg.compute_returns(obs)

            update = self.alg.update()
            stop = time.time()
            learn_time = stop - start
            self.current_learning_iteration = it

            self.logger.log(
                it=it,
                start_it=start_it,
                total_it=total_it,
                collect_time=collect_time,
                learn_time=learn_time,
                loss_dict=dict(update["loss"]),
                learning_rate=self.alg.learning_rate,
                action_std=self.alg.get_policy().output_std,
                rnd_weight=None,
            )
            if self.logger.writer is not None:
                for name, value in update["extra"].items():
                    self.logger.writer.add_scalar(f"Discriminator/{name}", value, it)
                if it % self.cfg["save_interval"] == 0:
                    self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))

        if self.logger.writer is not None:
            self.save(
                os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt")
            )
            self.logger.stop_logging_writer()
