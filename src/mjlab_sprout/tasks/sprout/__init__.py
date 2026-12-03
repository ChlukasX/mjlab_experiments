from mjlab.tasks.registry import register_mjlab_task

from .sprout_env_cfg import (
    LOCOMOTION_ITERATIONS,
    UPRIGHT_ITERATIONS,
    sprout_locomotion_env_cfg,
    sprout_ppo_runner_cfg,
    sprout_upright_env_cfg,
)

# Task suffix -> (env factory, iterations).
VARIANTS = {
    "Stand-Upright": (sprout_upright_env_cfg, UPRIGHT_ITERATIONS),
    "Locomotion-Velocity": (sprout_locomotion_env_cfg, LOCOMOTION_ITERATIONS),
}

for suffix, (factory, iterations) in VARIANTS.items():
    task_id = f"Mjlab-Sprout-{suffix}"
    register_mjlab_task(
        task_id=task_id,
        env_cfg=factory(),
        play_env_cfg=factory(play=True),
        rl_cfg=sprout_ppo_runner_cfg(task_id, iterations),
    )
