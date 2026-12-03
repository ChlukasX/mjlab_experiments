from mjlab.tasks.registry import register_mjlab_task

from mjlab_amp import AmpOnPolicyRunner

from .piplus_locomotion_amp_env_cfg import (
    TASK_ID,
    piplus_locomotion_amp_env_cfg,
    piplus_locomotion_amp_ppo_runner_cfg,
)

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=piplus_locomotion_amp_env_cfg(),
    play_env_cfg=piplus_locomotion_amp_env_cfg(play=True),
    rl_cfg=piplus_locomotion_amp_ppo_runner_cfg(),
    runner_cls=AmpOnPolicyRunner,
)
