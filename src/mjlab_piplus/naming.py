"""Names derived from a task ID (see AGENTS.md, section Naming convention)."""

TASK_PREFIX = "Mjlab-Piplus-"
# Task ID prefix -> log group prefix, one per robot package (mjlab_piplus, mjlab_sprout).
LOG_GROUP_PREFIXES = {TASK_PREFIX: "piplus_", "Mjlab-Sprout-": "sprout_"}
TASK_PREFIXES = tuple(LOG_GROUP_PREFIXES)

# Tasks whose runner config logs into the log group of another task.
# Ball-Small-Turf continues Ball-Small on turf. This is the only known exception.
LOG_GROUP_ALIASES = {
    "Mjlab-Piplus-Ball-Small-Turf": "piplus_ball_small",
}


def log_group(task_id: str) -> str:
    """Return the log group (`experiment_name`) of a task: `piplus_` (or `sprout_`) + the ID."""
    if task_id in LOG_GROUP_ALIASES:
        return LOG_GROUP_ALIASES[task_id]
    for prefix, group in LOG_GROUP_PREFIXES.items():
        if task_id.startswith(prefix):
            return group + task_id.removeprefix(prefix).replace("-", "_").lower()
    raise ValueError(f"not a task ID of this repository (prefixes {TASK_PREFIXES}): {task_id!r}")
