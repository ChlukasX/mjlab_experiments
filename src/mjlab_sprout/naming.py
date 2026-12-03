"""Log group of a Sprout task (rule S11; same rule as ``mjlab_piplus.naming``)."""

TASK_PREFIX = "Mjlab-Sprout-"


def log_group(task_id: str) -> str:
    """Return the log group (`experiment_name`) of a task: `sprout_` + the lowercase ID."""
    if not task_id.startswith(TASK_PREFIX):
        raise ValueError(f"not a Sprout task: {task_id}")
    return "sprout_" + task_id.removeprefix(TASK_PREFIX).replace("-", "_").lower()
