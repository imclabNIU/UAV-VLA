import random


SUPPORTED_TRIGGER_MODES = (
    "single_step",
    "selected_steps",
    "range",
    "every_n_steps",
    "all_steps",
    "random",
)


def should_trigger(step, trigger_config, rng=None):
    """Return whether an online attack should run at the given 1-based step."""

    if step <= 0:
        raise ValueError("step must be >= 1")

    trigger_config = trigger_config or {}
    mode = trigger_config.get("mode", "single_step").strip().lower()

    if mode not in SUPPORTED_TRIGGER_MODES:
        raise ValueError(
            f"Unsupported trigger mode: {mode}. "
            f"Supported: {SUPPORTED_TRIGGER_MODES}"
        )

    if mode == "single_step":
        return step == int(trigger_config["step"])

    if mode == "selected_steps":
        selected = {
            int(value)
            for value in trigger_config.get("steps", [])
        }
        return step in selected

    if mode == "range":
        start = int(trigger_config["start_step"])
        end = int(trigger_config["end_step"])

        if end < start:
            raise ValueError("range end_step must be >= start_step")

        return start <= step <= end

    if mode == "every_n_steps":
        interval = int(trigger_config["n"])
        start = int(trigger_config.get("start_step", 1))

        if interval <= 0:
            raise ValueError("every_n_steps.n must be > 0")

        return step >= start and (step - start) % interval == 0

    if mode == "all_steps":
        return True

    probability = float(trigger_config.get("probability", 0.5))

    if not 0.0 <= probability <= 1.0:
        raise ValueError("random probability must be in [0, 1]")

    if rng is None:
        seed = trigger_config.get("seed")
        rng = random.Random(seed) if seed is not None else random

    return rng.random() < probability
