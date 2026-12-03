import time

from core.action_scoring import compute_action_probabilities
from core.inference import load_model, run_inference


DEFAULT_MODEL_ID = "google/gemma-3-12b-it"

VALID_ACTIONS = (
    "FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "HOVER",
)


class ModelRuntime:
    """Own one loaded Gemma runtime and expose shared inference helpers."""

    def __init__(
        self,
        model_id=DEFAULT_MODEL_ID,
        valid_actions=VALID_ACTIONS,
    ):
        self.model_id = model_id
        self.valid_actions = tuple(valid_actions)
        (
            self.processor,
            self.model,
            self.device,
        ) = load_model(model_id)

    def infer(
        self,
        image,
        prompt,
        include_scores=True,
    ):
        start_time = time.perf_counter()

        action, raw_response = run_inference(
            image,
            prompt,
            self.processor,
            self.model,
            self.valid_actions,
        )

        action_probs = None

        if include_scores:
            action_probs = compute_action_probabilities(
                image,
                prompt,
                self.processor,
                self.model,
                self.valid_actions,
            )

        elapsed = time.perf_counter() - start_time

        return {
            "action": action,
            "raw_response": raw_response,
            "action_probs": action_probs,
            "time": elapsed,
        }

    def health(self):
        return {
            "status": "ready",
            "model": self.model_id,
            "device": str(self.device),
            "dtype": str(next(self.model.parameters()).dtype),
            "quantization": "nf4" if getattr(self.model, "is_loaded_in_4bit", False) else "not_4bit",
            "valid_actions": self.valid_actions,
        }
