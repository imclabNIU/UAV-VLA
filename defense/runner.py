from defense.methods.preprocessing import apply_defense
from defense.methods.feature_fusion import run_multiview_feature_fusion
from core.inference import run_inference
from core.action_scoring import compute_action_probabilities


SUPPORTED_DEFENSES = (
    "none",
    "jpeg",
    "bit_depth",
    "gaussian_blur",
    "v2",
    "v2_uniform",
)


def normalize_defense_method(method):
    method = method.strip().lower()

    aliases = {
        "blur": "gaussian_blur",
        "bitwidth": "bit_depth",
        "bit_width": "bit_depth",
        "bitdepth": "bit_depth",
        "v2_similarity": "v2",
        "uniform_weights": "v2_uniform",
    }

    method = aliases.get(method, method)

    if method not in SUPPORTED_DEFENSES:
        raise ValueError(
            f"Unsupported defense method: {method}. "
            f"Supported: {SUPPORTED_DEFENSES}"
        )

    return method


def build_v2_view_configs(defense_config):
    views = defense_config.get("views", {})

    return (
        {
            "name": "original",
            "method": "none",
            "kwargs": {},
        },
        {
            "name": "bit_depth",
            "method": "bit_depth",
            "kwargs": {
                "bits": views.get("bit_depth", {}).get("bits", 5),
            },
        },
        {
            "name": "gaussian_blur",
            "method": "gaussian_blur",
            "kwargs": {
                "radius": views.get("gaussian_blur", {}).get("radius", 1.0),
            },
        },
        {
            "name": "jpeg",
            "method": "jpeg",
            "kwargs": {
                "quality": views.get("jpeg", {}).get("quality", 75),
            },
        },
    )


def run_defense(
    image,
    prompt,
    processor,
    model,
    valid_actions,
    defense_config,
):
    """Run one configured defense and return a normalized result."""

    method = normalize_defense_method(
        defense_config.get(
            "method",
            defense_config.get("defense_method", "none"),
        )
    )

    if method in ("v2", "v2_uniform"):
        # "v2" remains similarity-weighted by default for compatibility.
        # "v2_uniform" always selects arithmetic mean of K features.
        weighting = ("uniform" if method == "v2_uniform"
                     else str(defense_config.get("weighting", "similarity")).lower())
        result = run_multiview_feature_fusion(
            image=image,
            prompt=prompt,
            processor=processor,
            model=model,
            valid_actions=valid_actions,
            view_configs=build_v2_view_configs(defense_config),
            beta=float(defense_config.get("beta", 10.0)),
            weighting=weighting,
        )

        return {
            "method": method,
            "action": result["action"],
            "raw_response": result["raw_response"],
            "action_probs": result["action_probs"],
            "details": {
                "weights": result["weights"],
                "reliability_scores": result["reliability_scores"],
                "similarity_matrix": result["similarity_matrix"],
                "feature_shape": result["feature_shape"],
                "projector_hook_calls": result["projector_hook_calls"],
                "views": result["views"],
                "beta": result["beta"],
                "weighting": result["weighting"],
            },
        }

    preprocessing_kwargs = {}

    if method == "jpeg":
        preprocessing_kwargs["quality"] = int(
            defense_config.get("quality", 75)
        )
    elif method == "bit_depth":
        preprocessing_kwargs["bits"] = int(
            defense_config.get("bits", 5)
        )
    elif method == "gaussian_blur":
        preprocessing_kwargs["radius"] = float(
            defense_config.get("radius", 1.0)
        )

    defended_image = apply_defense(
        image,
        method=method,
        **preprocessing_kwargs,
    )

    action, raw_response = run_inference(
        defended_image,
        prompt,
        processor,
        model,
        valid_actions,
    )

    action_probs = compute_action_probabilities(
        defended_image,
        prompt,
        processor,
        model,
        valid_actions,
    )

    return {
        "method": method,
        "action": action,
        "raw_response": raw_response,
        "action_probs": action_probs,
        "details": {
            "parameters": preprocessing_kwargs,
        },
    }
