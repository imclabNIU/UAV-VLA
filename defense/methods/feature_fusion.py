from contextlib import contextmanager

import torch
import torch.nn.functional as F

from PIL import Image

from core.inference import (
    build_messages,
    run_inference,
)

from core.action_scoring import (
    compute_action_probabilities,
)

from defense.methods.preprocessing import (
    apply_defense,
)


# ============================================================
# Default multi-view configuration
# ============================================================

DEFAULT_VIEW_CONFIGS = (
    {
        "name": "original",
        "method": "none",
        "kwargs": {},
    },
    {
        "name": "bit_depth",
        "method": "bit_depth",
        "kwargs": {
            "bits": 5,
        },
    },
    {
        "name": "gaussian_blur",
        "method": "gaussian_blur",
        "kwargs": {
            "radius": 1.0,
        },
    },
    {
        "name": "jpeg",
        "method": "jpeg",
        "kwargs": {
            "quality": 75,
        },
    },
)


# ============================================================
# Build image views
# ============================================================

def build_multiview_images(
    image: Image.Image,
    view_configs=None,
):
    """
    Build multiple semantic-preserving views from the same image.

    Returns:
        dict:
            {
                "original": PIL.Image,
                "bit_depth": PIL.Image,
                ...
            }
    """

    if view_configs is None:
        view_configs = DEFAULT_VIEW_CONFIGS

    views = {}

    for config in view_configs:

        name = config["name"]
        method = config["method"]
        kwargs = config.get(
            "kwargs",
            {},
        )

        views[name] = apply_defense(
            image,
            method=method,
            **kwargs,
        )

    return views


# ============================================================
# Prepare one image for Gemma
# ============================================================

def prepare_inputs(
    image,
    prompt,
    processor,
    model,
):
    """
    Prepare multimodal input using the same chat-template path
    used by the current VLA-UAV inference code.
    """

    messages = build_messages(
        image,
        prompt,
        processor,
    )

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    return inputs


# ============================================================
# Extract projected visual features
# ============================================================

def extract_projected_visual_features(
    image,
    prompt,
    processor,
    model,
):
    """
    Extract Gemma 3 visual representation AFTER the multimodal
    projector and BEFORE it is inserted into the language-model
    token stream.

    This is the h_i used by V2.

    Shape is typically:

        [num_images_or_crops, visual_tokens, hidden_size]

    depending on processor / pan-and-scan behavior.
    """

    inputs = prepare_inputs(
        image=image,
        prompt=prompt,
        processor=processor,
        model=model,
    )

    if "pixel_values" not in inputs:

        raise RuntimeError(
            "No pixel_values found in processor output."
        )

    pixel_values = inputs[
        "pixel_values"
    ]

    with torch.inference_mode():

        vision_outputs = (
            model.model.get_image_features(
                pixel_values=pixel_values,
                return_dict=True,
            )
        )

        features = (
            vision_outputs.pooler_output
        )

    return features.detach()


# ============================================================
# Feature -> one vector for reliability estimation
# ============================================================

def pool_feature_vector(
    feature: torch.Tensor,
):
    """
    Convert projected visual tokens to one normalized vector.

    IMPORTANT:
        This pooled vector is ONLY used to estimate
        view reliability.

        The actual feature fusion still operates on the
        complete projected visual feature tensor.
    """

    if feature.ndim < 2:

        raise ValueError(
            f"Unexpected feature shape: "
            f"{tuple(feature.shape)}"
        )

    hidden_size = feature.shape[-1]

    flattened = feature.float().reshape(
        -1,
        hidden_size,
    )

    pooled = flattened.mean(
        dim=0,
    )

    pooled = F.normalize(
        pooled,
        p=2,
        dim=0,
    )

    return pooled


# ============================================================
# Compute reliability weights
# ============================================================

def compute_consensus_weights(
    feature_dict,
    beta=10.0,
):
    """
    Reliability is determined from agreement with the other
    views.

    For view i:

        r_i =
            1 / (K - 1)
            * sum_{j != i} cosine(h_i, h_j)

    Then:

        w_i = softmax(beta * r_i)

    A view that strongly disagrees with the others receives
    a smaller weight.

    Args:
        feature_dict:
            {
                "original": tensor,
                "bit_depth": tensor,
                ...
            }

        beta:
            Softmax temperature multiplier.

            Larger beta:
                stronger preference for consensus views.

            Smaller beta:
                more uniform weighting.

    Returns:
        weights:
            Tensor [K]

        reliability_scores:
            Tensor [K]

        similarity_matrix:
            Tensor [K, K]

        names:
            list[str]
    """

    names = list(
        feature_dict.keys()
    )

    if len(names) == 0:

        raise ValueError(
            "feature_dict is empty."
        )

    vectors = []

    for name in names:

        vector = pool_feature_vector(
            feature_dict[name]
        )

        vectors.append(
            vector
        )

    vectors = torch.stack(
        vectors,
        dim=0,
    )

    # Already normalized, therefore matrix multiplication
    # gives cosine similarity.
    similarity_matrix = (
        vectors @ vectors.T
    )

    num_views = len(names)

    if num_views == 1:

        reliability_scores = torch.ones(
            1,
            device=vectors.device,
        )

        weights = torch.ones(
            1,
            device=vectors.device,
        )

        return (
            weights,
            reliability_scores,
            similarity_matrix,
            names,
        )

    # Remove self-similarity (= 1).
    reliability_scores = (
        similarity_matrix.sum(
            dim=1
        )
        - similarity_matrix.diag()
    ) / (
        num_views - 1
    )

    weights = torch.softmax(
        beta * reliability_scores,
        dim=0,
    )

    return (
        weights,
        reliability_scores,
        similarity_matrix,
        names,
    )


# ============================================================
# Weighted feature fusion
# ============================================================

def fuse_features(
    feature_dict,
    weights,
    names,
):
    """
    Perform:

        h_fused = sum_i w_i * h_i

    The COMPLETE projected visual representation is fused.
    """

    reference_shape = (
        feature_dict[
            names[0]
        ].shape
    )

    for name in names:

        current_shape = (
            feature_dict[
                name
            ].shape
        )

        if current_shape != reference_shape:

            raise RuntimeError(
                "All multi-view features must have "
                "the same shape. "
                f"{names[0]}={reference_shape}, "
                f"{name}={current_shape}"
            )

    stacked = torch.stack(
        [
            feature_dict[name]
            for name in names
        ],
        dim=0,
    )

    weight_shape = [
        len(names)
    ] + [
        1
        for _ in range(
            stacked.ndim - 1
        )
    ]

    weights = weights.to(
        device=stacked.device,
        dtype=stacked.dtype,
    )

    weights = weights.view(
        *weight_shape
    )

    fused = (
        stacked
        * weights
    ).sum(
        dim=0
    )

    return fused


# ============================================================
# Temporarily replace Gemma projected visual features
# ============================================================

@contextmanager
def override_projected_visual_features(
    model,
    fused_features,
):
    """
    Temporarily replace the output of Gemma 3's
    multi_modal_projector.

    Normal Gemma path:

        image
          ↓
        vision_tower
          ↓
        multi_modal_projector
          ↓
        image_features
          ↓
        language model

    V2 path:

        image
          ↓
        vision_tower
          ↓
        multi_modal_projector
          ↓
        [REPLACE WITH h_fused]
          ↓
        language model

    The hook is removed automatically after inference.
    """

    projector = (
        model.model.multi_modal_projector
    )

    hook_state = {
        "calls": 0,
    }

    def hook(
        module,
        inputs,
        output,
    ):

        if output.shape != fused_features.shape:

            raise RuntimeError(
                "Fused feature shape mismatch. "
                f"Expected {tuple(output.shape)}, "
                f"got {tuple(fused_features.shape)}"
            )

        hook_state["calls"] += 1

        replacement = fused_features.to(
            device=output.device,
            dtype=output.dtype,
        )

        return replacement

    handle = projector.register_forward_hook(
        hook
    )

    try:

        yield hook_state

    finally:

        handle.remove()


# ============================================================
# Main V2 defense
# ============================================================

def run_multiview_feature_fusion(
    image,
    prompt,
    processor,
    model,
    valid_actions,
    view_configs=None,
    beta=10.0,
    weighting="similarity",
):
    """
    V2: Multi-view Weighted Feature Fusion.

    Steps:

        1. Generate multiple transformed views.
        2. Extract projected visual features h_i.
        3. Compute pairwise cosine similarity.
        4. Estimate reliability weights.
        5. Fuse complete visual feature tensors.
        6. Replace Gemma's original projected visual feature.
        7. Continue normal Gemma inference.
        8. Compute candidate-action probabilities.

    Returns:
        dict containing:
            action
            raw_response
            action_probs
            weights
            reliability_scores
            similarity_matrix
            feature_shape
    """

    # --------------------------------------------------------
    # Build multiple views
    # --------------------------------------------------------

    views = build_multiview_images(
        image=image,
        view_configs=view_configs,
    )

    # --------------------------------------------------------
    # Extract model-aware visual representations
    # --------------------------------------------------------

    feature_dict = {}

    for name, view_image in views.items():

        feature_dict[name] = (
            extract_projected_visual_features(
                image=view_image,
                prompt=prompt,
                processor=processor,
                model=model,
            )
        )

    # --------------------------------------------------------
    # Weight policy: the original similarity path is unchanged.
    # Uniform uses exactly one / number_of_views for each full
    # projected visual feature tensor, with no similarity scoring.
    # --------------------------------------------------------
    weighting = str(weighting).strip().lower()
    if weighting not in ("similarity", "uniform"):
        raise ValueError("weighting must be 'similarity' or 'uniform'")
    if weighting == "similarity":
        (weights, reliability_scores, similarity_matrix, names) = (
            compute_consensus_weights(feature_dict=feature_dict, beta=beta)
        )
    else:
        names = list(feature_dict)
        if not names:
            raise ValueError("No visual features to fuse")
        first = feature_dict[names[0]]
        weights = torch.full(
            (len(names),), 1.0 / len(names),
            device=first.device, dtype=torch.float32,
        )
        reliability_scores = None
        similarity_matrix = None

    # --------------------------------------------------------
    # Weighted feature fusion
    # --------------------------------------------------------

    fused_features = fuse_features(
        feature_dict=feature_dict,
        weights=weights,
        names=names,
    )

    # --------------------------------------------------------
    # Run normal Gemma with repaired visual representation
    # --------------------------------------------------------

    with override_projected_visual_features(
        model=model,
        fused_features=fused_features,
    ) as hook_state:

        action, raw_response = (
            run_inference(
                image,
                prompt,
                processor,
                model,
                valid_actions,
            )
        )

        action_probs = (
            compute_action_probabilities(
                image,
                prompt,
                processor,
                model,
                valid_actions,
            )
        )

    # --------------------------------------------------------
    # Convert debug information to JSON-friendly form
    # --------------------------------------------------------

    weight_dict = {}

    reliability_dict = {}

    for index, name in enumerate(names):

        weight_dict[name] = float(
            weights[index].item()
        )

        if reliability_scores is not None:
            reliability_dict[name] = float(reliability_scores[index].item())

    similarity_dict = {}

    if similarity_matrix is not None:
        for i, name_i in enumerate(names):
            similarity_dict[name_i] = {}
            for j, name_j in enumerate(names):
                similarity_dict[name_i][name_j] = float(similarity_matrix[i, j].item())

    return {
        "action": action,
        "raw_response": raw_response,
        "action_probs": action_probs,

        "weights": weight_dict,

        "reliability_scores": (
            reliability_dict
        ),

        "similarity_matrix": (
            similarity_dict
        ),

        "feature_shape": list(
            fused_features.shape
        ),

        "projector_hook_calls": (
            hook_state["calls"]
        ),

        "views": names,

        "beta": beta if weighting == "similarity" else None,
        "weighting": weighting,
    }