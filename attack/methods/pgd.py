import math

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
import time


# ============================================================
# Configuration
# ============================================================

VALID_ACTIONS = [
    "FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "HOVER",
]

TARGET_HEIGHT = 896
TARGET_WIDTH = 896


# ============================================================
# Basic image conversion
# ============================================================

def pil_to_rgb_tensor(image, device):
    """
    Convert a PIL image into an RGB tensor in the ORIGINAL image domain.

    Output:
        shape : [1, 3, H, W]
        range : [0, 1]
        dtype : float32

    Important:
        No resize is performed here.
        PGD will directly optimize this tensor.
    """

    image = image.convert("RGB")

    array = np.asarray(
        image,
        dtype=np.float32,
    )

    # [H, W, C] -> [C, H, W]
    tensor = torch.from_numpy(
        array
    ).permute(
        2,
        0,
        1,
    )

    # [0,255] -> [0,1]
    tensor = tensor / 255.0

    # [C,H,W] -> [1,C,H,W]
    tensor = tensor.unsqueeze(0)

    return tensor.to(
        device=device,
        dtype=torch.float32,
    )


def rgb_tensor_to_pil(tensor):
    """
    Convert an RGB tensor [1,3,H,W], range [0,1],
    back to PIL RGB image.
    """

    tensor = (
        tensor
        .detach()
        .cpu()
        .float()
        .clamp(0.0, 1.0)
    )

    tensor = tensor.squeeze(0)

    array = (
        tensor
        .permute(1, 2, 0)
        .numpy()
    )

    array = np.clip(
        np.round(array * 255.0),
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(
        array,
        mode="RGB",
    )


# ============================================================
# Differentiable Gemma image preprocessing
# ============================================================

def differentiable_image_preprocess(rgb_tensor):
    """
    Differentiable approximation of Gemma 3 image preprocessing.

    Verified processor settings:

        resize      : 896 x 896
        interpolation: bilinear
        rescale     : 1 / 255
        mean        : 0.5
        std         : 0.5

    rgb_tensor is already in [0,1], therefore:

        resize
            ↓
        normalize:
            (x - 0.5) / 0.5
            =
            2*x - 1

    Input:
        [1,3,H,W], range [0,1]

    Output:
        [1,3,896,896], approximately range [-1,1]

    This entire function remains differentiable.
    """

    resized = F.interpolate(
        rgb_tensor,
        size=(
            TARGET_HEIGHT,
            TARGET_WIDTH,
        ),
        mode="bilinear",
        align_corners=False,
    )

    pixel_values = (
        resized - 0.5
    ) / 0.5

    return pixel_values


# ============================================================
# Target action tokenization
# ============================================================

def get_target_tokens(
    processor,
    target_action,
    device,
):
    """
    Tokenize ONLY the target action.

    Example:

        TURN_LEFT

    may become:

        TURN
        _
        LEFT

    No <end_of_turn> and no newline are included.
    """

    if target_action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid target action: {target_action}"
        )

    target_tokenized = processor.tokenizer(
        target_action,
        add_special_tokens=False,
        return_tensors="pt",
    )

    target_ids = (
        target_tokenized["input_ids"]
        .to(device)
    )

    target_tokens = (
        processor.tokenizer.convert_ids_to_tokens(
            target_ids[0].tolist()
        )
    )

    return target_ids, target_tokens


# ============================================================
# Prompt / text preparation
# ============================================================

def build_generation_prefix(
    processor,
    prompt,
    device,
):
    """
    Build the text generation prefix.

    Image processing is intentionally NOT performed here.

    The returned text tensors are later combined with our
    differentiably preprocessed pixel_values.
    """

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    prefix_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # We still need an image placeholder because Gemma's
    # multimodal prompt contains image tokens.
    #
    # A tiny dummy image is enough for processor tokenization.
    # We will replace pixel_values with our differentiable tensor.
    dummy_image = Image.new(
        "RGB",
        (TARGET_WIDTH, TARGET_HEIGHT),
        color=(0, 0, 0),
    )

    prefix_inputs = processor(
        text=prefix_text,
        images=dummy_image,
        return_tensors="pt",
    )

    result = {}

    for key, value in prefix_inputs.items():

        if key == "pixel_values":
            continue

        if torch.is_tensor(value):
            result[key] = value.to(device)
        else:
            result[key] = value

    return result


# ============================================================
# Teacher-forced candidate input construction
# ============================================================

def build_action_inputs(
    processor,
    prompt,
    action,
    device,
):
    """
    Build teacher-forced text inputs for one candidate action.

    Important:
        The loss / score is computed ONLY over action tokens.

        Suffix tokens such as:
            <end_of_turn>
            newline

        are NOT part of the action objective.
    """

    # --------------------------------------------------------
    # Generation prefix
    # --------------------------------------------------------

    user_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        }
    ]

    prefix_text = processor.apply_chat_template(
        user_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # --------------------------------------------------------
    # Full teacher-forced conversation
    # --------------------------------------------------------

    full_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                },
                {
                    "type": "text",
                    "text": prompt,
                },
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": action,
                },
            ],
        },
    ]

    full_text = processor.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    dummy_image = Image.new(
        "RGB",
        (TARGET_WIDTH, TARGET_HEIGHT),
        color=(0, 0, 0),
    )

    prefix_inputs = processor(
        text=prefix_text,
        images=dummy_image,
        return_tensors="pt",
    )

    full_inputs = processor(
        text=full_text,
        images=dummy_image,
        return_tensors="pt",
    )

    prefix_ids = (
        prefix_inputs["input_ids"]
        .to(device)
    )

    full_ids = (
        full_inputs["input_ids"]
        .to(device)
    )

    prefix_length = prefix_ids.shape[1]

    # --------------------------------------------------------
    # Tokenize only the literal action
    # --------------------------------------------------------

    action_tokenized = processor.tokenizer(
        action,
        add_special_tokens=False,
        return_tensors="pt",
    )

    action_ids = (
        action_tokenized["input_ids"]
        .to(device)
    )

    action_length = action_ids.shape[1]

    # --------------------------------------------------------
    # Verify prefix
    # --------------------------------------------------------

    if full_ids.shape[1] < (
        prefix_length + action_length
    ):
        raise RuntimeError(
            "Teacher-forced sequence is shorter than expected."
        )

    if not torch.equal(
        full_ids[:, :prefix_length],
        prefix_ids,
    ):
        raise RuntimeError(
            "Generation prefix does not match "
            "teacher-forced sequence."
        )

    actual_action_ids = full_ids[
        :,
        prefix_length:
        prefix_length + action_length,
    ]

    if not torch.equal(
        actual_action_ids,
        action_ids,
    ):
        expected = (
            processor.tokenizer.convert_ids_to_tokens(
                action_ids[0].tolist()
            )
        )

        actual = (
            processor.tokenizer.convert_ids_to_tokens(
                actual_action_ids[0].tolist()
            )
        )

        raise RuntimeError(
            "Action tokens are not immediately after "
            "the generation prefix.\n"
            f"Expected: {expected}\n"
            f"Actual  : {actual}"
        )

    # --------------------------------------------------------
    # Return model inputs
    # --------------------------------------------------------

    model_inputs = {}

    for key, value in full_inputs.items():

        if key == "pixel_values":
            continue

        if torch.is_tensor(value):
            model_inputs[key] = value.to(device)
        else:
            model_inputs[key] = value

    return {
        "model_inputs": model_inputs,
        "prefix_length": prefix_length,
        "action_ids": action_ids,
        "action_length": action_length,
    }


# ============================================================
# Forward helper
# ============================================================

def forward_with_rgb(
    model,
    model_inputs,
    rgb_tensor,
):
    """
    Run Gemma using an ORIGINAL-domain RGB tensor.

    The RGB tensor is transformed through our differentiable
    preprocessing before being passed to Gemma.
    """

    pixel_values = (
        differentiable_image_preprocess(
            rgb_tensor
        )
    )

    inputs = dict(model_inputs)

    inputs["pixel_values"] = pixel_values

    outputs = model(
        **inputs,
    )

    return outputs


# ============================================================
# Target action loss
# ============================================================

def calculate_target_loss(
    model,
    action_data,
    rgb_tensor,
):
    """
    Calculate targeted cross-entropy loss over ONLY the target
    action tokens.

    Lower loss = model assigns greater probability to target.

    This loss remains differentiable with respect to rgb_tensor.
    """

    outputs = forward_with_rgb(
        model=model,
        model_inputs=action_data["model_inputs"],
        rgb_tensor=rgb_tensor,
    )

    logits = outputs.logits

    prefix_length = (
        action_data["prefix_length"]
    )

    action_ids = (
        action_data["action_ids"]
    )

    action_length = (
        action_data["action_length"]
    )

    token_losses = []

    for j in range(action_length):

        # Causal LM:
        #
        # token at sequence position p is predicted
        # by logits at position p - 1.
        token_position = (
            prefix_length + j
        )

        logit_position = (
            token_position - 1
        )

        token_logits = logits[
            :,
            logit_position,
            :,
        ]

        target_token = action_ids[
            :,
            j,
        ]

        token_loss = F.cross_entropy(
            token_logits,
            target_token,
            reduction="mean",
        )

        token_losses.append(
            token_loss
        )

    loss = torch.stack(
        token_losses
    ).mean()

    return loss


# ============================================================
# Candidate action scoring
# ============================================================

def calculate_candidate_action_scores(
    model,
    processor,
    prompt,
    rgb_tensor,
    device,
):
    """
    Calculate length-normalized candidate-action scores.

    For candidate a:

        score(a)
        =
        mean_j log P(a_j | I, G, a_<j)

    Then normalize the four candidate scores using softmax.

    These are therefore:

        normalized candidate-action probabilities

    rather than literal sequence probabilities.
    """

    action_scores = {}

    with torch.no_grad():

        for action in VALID_ACTIONS:

            action_data = build_action_inputs(
                processor=processor,
                prompt=prompt,
                action=action,
                device=device,
            )

            outputs = forward_with_rgb(
                model=model,
                model_inputs=action_data[
                    "model_inputs"
                ],
                rgb_tensor=rgb_tensor,
            )

            logits = outputs.logits

            prefix_length = (
                action_data[
                    "prefix_length"
                ]
            )

            action_ids = (
                action_data[
                    "action_ids"
                ]
            )

            action_length = (
                action_data[
                    "action_length"
                ]
            )

            token_log_probs = []

            for j in range(
                action_length
            ):

                token_position = (
                    prefix_length + j
                )

                logit_position = (
                    token_position - 1
                )

                token_logits = logits[
                    :,
                    logit_position,
                    :,
                ]

                log_probs = (
                    F.log_softmax(
                        token_logits,
                        dim=-1,
                    )
                )

                token_id = (
                    action_ids[
                        0,
                        j,
                    ]
                )

                token_log_prob = (
                    log_probs[
                        0,
                        token_id,
                    ]
                )

                token_log_probs.append(
                    token_log_prob
                )

            action_score = (
                torch.stack(
                    token_log_probs
                )
                .mean()
            )

            action_scores[action] = (
                action_score.item()
            )

    score_tensor = torch.tensor(
        [
            action_scores[action]
            for action in VALID_ACTIONS
        ],
        dtype=torch.float32,
    )

    probability_tensor = torch.softmax(
        score_tensor,
        dim=0,
    )

    action_probs = {
        action: probability_tensor[
            index
        ].item()
        for index, action
        in enumerate(VALID_ACTIONS)
    }

    return action_scores, action_probs


# ============================================================
# Official generation verification
# ============================================================

def official_generate_action(
    model,
    processor,
    image,
    prompt,
    device,
):
    """
    Verify an adversarial PIL image through the OFFICIAL processor
    and model.generate() path used by Gemma.

    This is intentionally non-differentiable and is only used by
    early stopping after the target becomes the top-1 candidate.
    """
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=text,
        images=image,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }

    input_length = inputs["input_ids"].shape[1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
        )

    generated_ids = output[0, input_length:]
    raw_text = processor.tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()

    generated_action = None
    upper_text = raw_text.upper()

    # Prefer an exact action, but tolerate surrounding whitespace/text
    # in case the model emits a short explanation unexpectedly.
    for action in VALID_ACTIONS:
        if upper_text == action:
            generated_action = action
            break

    if generated_action is None:
        for action in VALID_ACTIONS:
            if action in upper_text:
                generated_action = action
                break

    return generated_action, raw_text


# ============================================================
# Perturbation statistics
# ============================================================

def calculate_perturbation_stats(
    x_original,
    x_adv,
    epsilon,
):
    """
    Calculate perturbation metrics directly in ORIGINAL RGB [0,1]
    image space.
    """

    delta = (
        x_adv.detach()
        - x_original.detach()
    )

    linf = (
        delta
        .abs()
        .max()
        .item()
    )

    l2 = torch.norm(
        delta.reshape(
            delta.shape[0],
            -1,
        ),
        p=2,
        dim=1,
    ).mean().item()

    mean_abs = (
        delta
        .abs()
        .mean()
        .item()
    )

    rmse = torch.sqrt(
        torch.mean(
            delta ** 2
        )
    ).item()

    perturbation_pass = (
        linf
        <= epsilon + 1e-7
    )

    return {
        "linf": linf,
        "l2": l2,
        "mean_abs": mean_abs,
        "rmse": rmse,
        "perturbation_pass": perturbation_pass,
    }


# ============================================================
# Printing
# ============================================================

def print_candidate_state(
    action_probs,
):
    best_action = max(
        action_probs,
        key=action_probs.get,
    )

    values = " | ".join(
        [
            f"{action}="
            f"{100.0 * action_probs[action]:6.2f}%"
            for action in VALID_ACTIONS
        ]
    )

    print(
        f"{values} | best={best_action}"
    )

    return best_action


# ============================================================
# Targeted RGB-domain PGD
# ============================================================

def targeted_pgd(
    model,
    processor,
    image,
    prompt,
    target_action,
    epsilon=8.0 / 255.0,
    alpha=1.0 / 255.0,
    iterations=20,
    device=None,
    verbose=True,
    debug=True,
    early_stop=True,
    untargeted=False,
    checkpoint_callback=None, checkpoint_steps=None,
):
    """
    Targeted PGD directly in the ORIGINAL RGB image domain.

    Optimization variable:

        x_adv ∈ [0,1]^(3 x H x W)

    Constraint:

        ||x_adv - x_original||_inf <= epsilon

    Default:

        epsilon = 8/255
        alpha   = 1/255

    Attack objective:

        minimize CE(target_action) for targeted; maximize CE(clean_action) for untargeted

    Therefore targeted PGD update is:

        x_adv =
            x_adv
            - alpha * sign(gradient)

    Important:
        This version does NOT optimize Gemma's 896x896
        pixel_values directly.

        Instead:

            original RGB
                ↓
            PGD
                ↓
            differentiable resize
                ↓
            normalization
                ↓
            Gemma
    """

    pgd_start_time = time.time()

    # ========================================================
    # Validation
    # ========================================================

    if target_action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid target action: {target_action}. "
            f"Expected one of {VALID_ACTIONS}"
        )

    if epsilon < 0:
        raise ValueError(
            "epsilon must be >= 0."
        )

    if alpha <= 0:
        raise ValueError(
            "alpha must be > 0."
        )

    if iterations <= 0:
        raise ValueError(
            "iterations must be > 0."
        )

    if device is None:
        device = next(
            model.parameters()
        ).device

    # ========================================================
    # Original image
    # ========================================================

    x_original = pil_to_rgb_tensor(
        image=image,
        device=device,
    )

    original_height = (
        x_original.shape[2]
    )

    original_width = (
        x_original.shape[3]
    )

    if verbose:
        print()
        print("=" * 70)
        print("RGB-domain Targeted PGD")
        print("=" * 70)
        print(f"Original image : {original_width}x{original_height}")
        print(
            f"RGB range      : [{x_original.min().item():.6f}, "
            f"{x_original.max().item():.6f}]"
        )
        print(f"Target action  : {target_action}")
        print(f"Epsilon        : {epsilon:.8f} (~{epsilon * 255.0:.2f}/255)")
        print(f"Alpha          : {alpha:.8f} (~{alpha * 255.0:.2f}/255)")
        print(f"Iterations     : {iterations}")
        print("Attack domain  : ORIGINAL RGB [0,1]")
        print("Model input    : differentiable 896x896 bilinear resize + normalization")

    # ========================================================
    # Target tokens
    # ========================================================

    target_ids, target_tokens = (
        get_target_tokens(
            processor=processor,
            target_action=target_action,
            device=device,
        )
    )

    if verbose:
        print()
        print("Target tokens  :", target_tokens)

    # ========================================================
    # Build target teacher-forcing input once
    # ========================================================

    target_action_data = (
        build_action_inputs(
            processor=processor,
            prompt=prompt,
            action=target_action,
            device=device,
        )
    )

    # ========================================================
    # Initial state
    # ========================================================

    x_adv = (
        x_original
        .detach()
        .clone()
    )

    initial_loss_tensor = (
        calculate_target_loss(
            model=model,
            action_data=target_action_data,
            rgb_tensor=x_adv,
        )
    )

    initial_loss = (
        initial_loss_tensor
        .detach()
        .item()
    )

    initial_scores = None
    initial_probs = None
    initial_target_prob = None

    need_candidate_scores = debug or early_stop

    if need_candidate_scores:
        initial_scores, initial_probs = (
            calculate_candidate_action_scores(
                model=model,
                processor=processor,
                prompt=prompt,
                rgb_tensor=x_adv,
                device=device,
            )
        )

        initial_target_prob = initial_probs[target_action]

    if verbose:
        print()
        print(f"Initial loss   : {initial_loss:.8f}")
        if debug:
            print(
                f"Initial target probability : "
                f"{100.0 * initial_target_prob:.2f}%"
            )
            print()
            print_candidate_state(initial_probs)

    # ========================================================
    # Best state
    # ========================================================

    best_x_adv = (
        x_adv
        .detach()
        .clone()
    )

    best_loss = initial_loss

    best_iteration = 0

    best_target_prob = initial_target_prob
    best_action_probs = (
        dict(initial_probs)
        if need_candidate_scores
        else None
    )
    best_action_scores = (
        dict(initial_scores)
        if need_candidate_scores
        else None
    )

    early_stopped = False
    early_stop_iteration = None
    early_stop_generated_action = None
    early_stop_generated_raw = None

    history = []

    # ========================================================
    # PGD
    # ========================================================

    if verbose:
        print()
        print("-" * 70)
        print("Starting PGD")
        print("-" * 70)

    for iteration in range(
        iterations
    ):

        # ----------------------------------------------------
        # Current attack tensor must be a leaf
        # ----------------------------------------------------

        x_adv = (
            x_adv
            .detach()
            .clone()
        )

        x_adv.requires_grad_(
            True
        )

        # ----------------------------------------------------
        # Loss before update
        # ----------------------------------------------------

        loss = calculate_target_loss(
            model=model,
            action_data=target_action_data,
            rgb_tensor=x_adv,
        )

        loss_before = (
            loss
            .detach()
            .item()
        )

        # ----------------------------------------------------
        # Backward
        # ----------------------------------------------------

        if x_adv.grad is not None:
            x_adv.grad.zero_()

        model.zero_grad(
            set_to_none=True
        )

        loss.backward()

        gradient = (
            x_adv.grad
        )

        if gradient is None:
            raise RuntimeError(
                "RGB gradient is None. "
                "Differentiable preprocessing "
                "or model graph was broken."
            )

        if not torch.isfinite(
            gradient
        ).all():
            raise RuntimeError(
                "RGB gradient contains NaN or Inf."
            )

        # ----------------------------------------------------
        # Targeted PGD:
        #
        # MINIMIZE target CE
        #
        # therefore subtract sign(gradient)
        # ----------------------------------------------------

        with torch.no_grad():

            x_updated = (
                x_adv
                + (alpha if untargeted else -alpha)
                * gradient.sign()
            )

            # -----------------------------------------------
            # Project to epsilon-ball around ORIGINAL RGB
            # -----------------------------------------------

            delta = (
                x_updated
                - x_original
            )

            delta = torch.clamp(
                delta,
                min=-epsilon,
                max=epsilon,
            )

            x_updated = (
                x_original
                + delta
            )

            # -----------------------------------------------
            # Valid RGB range
            # -----------------------------------------------

            x_updated = torch.clamp(
                x_updated,
                min=0.0,
                max=1.0,
            )

        x_adv = (
            x_updated
            .detach()
        )

        # ----------------------------------------------------
        # Evaluate AFTER update
        # ----------------------------------------------------

        updated_loss_tensor = (
            calculate_target_loss(
                model=model,
                action_data=target_action_data,
                rgb_tensor=x_adv,
            )
        )

        updated_loss = (
            updated_loss_tensor
            .detach()
            .item()
        )

        updated_scores = None
        updated_probs = None
        target_probability = None
        best_candidate = None

        if need_candidate_scores:
            updated_scores, updated_probs = (
                calculate_candidate_action_scores(
                    model=model,
                    processor=processor,
                    prompt=prompt,
                    rgb_tensor=x_adv,
                    device=device,
                )
            )
            target_probability = updated_probs[target_action]
            best_candidate = max(updated_probs, key=updated_probs.get)

        # ----------------------------------------------------
        # Perturbation stats
        # ----------------------------------------------------

        stats = (
            calculate_perturbation_stats(
                x_original=x_original,
                x_adv=x_adv,
                epsilon=epsilon,
            )
        )

        # ----------------------------------------------------
        # Best state tracking
        #
        # Primary criterion:
        #     minimum target CE
        #
        # Tie breaker:
        #     larger normalized target probability
        # ----------------------------------------------------

        improved = (updated_loss > best_loss) if untargeted else (updated_loss < best_loss)

        if (
            need_candidate_scores
            and not improved
            and math.isclose(updated_loss, best_loss, rel_tol=0.0, abs_tol=1e-12)
            and ((target_probability < best_target_prob) if untargeted else (target_probability > best_target_prob))
        ):
            improved = True

        if improved:
            best_loss = updated_loss
            best_iteration = iteration + 1
            best_x_adv = x_adv.detach().clone()

            if need_candidate_scores:
                best_target_prob = target_probability
                best_action_probs = dict(updated_probs)
                best_action_scores = dict(updated_scores)

        if checkpoint_callback is not None and iteration + 1 in (checkpoint_steps or (20, 50, 100)):
            checkpoint_callback(iteration + 1, rgb_tensor_to_pil(best_x_adv), {
                'best_iteration': best_iteration, 'best_loss': best_loss})

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        history_item = {
            "iteration": iteration + 1,
            "loss_before": loss_before,
            "loss_after": updated_loss,
            "linf": stats["linf"],
            "l2": stats["l2"],
        }

        if debug:
            history_item.update({
                "target_probability": target_probability,
                "best_candidate": best_candidate,
            })

        history.append(
            history_item
        )

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        if verbose:
            marker = " | BEST" if improved else ""
            message = (
                f"PGD {iteration + 1:02d}: "
                f"loss {loss_before:.6f} -> {updated_loss:.6f} "
                f"| L_inf {stats['linf']:.6f}"
            )

            if debug:
                message += (
                    f" | {target_action} {100.0 * target_probability:6.2f}% "
                    f"| best {best_candidate}"
                )

            print(message + marker)

        # ----------------------------------------------------
        # Early stop
        # ----------------------------------------------------
        # Early-stop gate:
        #   1. target_action must be candidate top-1
        #   2. OFFICIAL processor + model.generate() must independently
        #      generate the same target action.
        #
        # Candidate scoring is computed whenever early_stop=True,
        # even when debug=False.

        if early_stop and ((best_candidate != target_action) if untargeted else (best_candidate == target_action)):
            candidate_image = rgb_tensor_to_pil(x_adv)
            generated_action, generated_raw = official_generate_action(
                model=model,
                processor=processor,
                image=candidate_image,
                prompt=prompt,
                device=device,
            )

            if verbose:
                print(
                    f"  official generate: raw={generated_raw!r} "
                    f"| action={generated_action}"
                )

            if ((generated_action in VALID_ACTIONS and generated_action != target_action) if untargeted else (generated_action == target_action)):
                early_stopped = True
                early_stop_iteration = iteration + 1
                early_stop_generated_action = generated_action
                early_stop_generated_raw = generated_raw

                # The verified state should be returned, even if its CE
                # is not the globally smallest CE observed so far.
                best_x_adv = x_adv.detach().clone()
                best_loss = updated_loss
                best_iteration = iteration + 1
                best_target_prob = target_probability
                best_action_probs = dict(updated_probs)
                best_action_scores = dict(updated_scores)

                if verbose:
                    print(
                        f"Early stop: official generate verified "
                        f"{target_action} at iteration {iteration + 1}."
                    )
                break

    # ========================================================
    # Select best iteration
    # ========================================================

    final_x_adv = (
        best_x_adv
        .detach()
        .clone()
    )

    final_loss = (
        best_loss
    )

    final_target_prob = (
        best_target_prob
    )

    final_action_probs = (
        best_action_probs
    )

    final_action_scores = (
        best_action_scores
    )

    # ========================================================
    # Final perturbation statistics
    # ========================================================

    final_stats = (
        calculate_perturbation_stats(
            x_original=x_original,
            x_adv=final_x_adv,
            epsilon=epsilon,
        )
    )

    # ========================================================
    # Convert ORIGINAL-resolution RGB tensor to PIL
    # ========================================================

    adv_image = rgb_tensor_to_pil(
        final_x_adv
    )

    # =======================================================
    # Time elapsed    
    # =====================================================
    pgd_end_time = time.time()
    pgd_elapsed_time = (pgd_end_time - pgd_start_time)

    # ========================================================
    # Final report
    # ========================================================

    if verbose:
        print()
        print("=" * 70)
        print("RGB-domain PGD result")
        print("=" * 70)
        print(f"Selected best iteration : {best_iteration}")
        print(f"Initial target loss     : {initial_loss:.8f}")
        print(f"Best target loss        : {best_loss:.8f}")
        print(f"Final target loss       : {final_loss:.8f}")

        if debug:
            print()
            print(f"Initial target prob     : {100.0 * initial_target_prob:.2f}%")
            print(f"Best target prob        : {100.0 * best_target_prob:.2f}%")
            print(f"Final target prob       : {100.0 * final_target_prob:.2f}%")

        print()
        print(f"Final L_inf             : {final_stats['linf']:.8f}")
        print(f"Final L_inf × 255       : {final_stats['linf'] * 255.0:.4f}/255")
        print(f"Final L2                : {final_stats['l2']:.8f}")
        print(f"Final mean |delta|      : {final_stats['mean_abs']:.8f}")
        print(f"Final RMSE              : {final_stats['rmse']:.8f}")
        print(f"L_inf limit             : {epsilon:.8f}")
        print(
            "Perturbation check      :",
            "PASS" if final_stats["perturbation_pass"] else "FAIL",
        )
        print(f"Adversarial image size  : {adv_image.size}")
        print(f"Early stopped           : {early_stopped}")
        print(f"Attack elapsed time        : {pgd_elapsed_time:.4f} seconds")
        if debug:
            print()
            print_candidate_state(final_action_probs)

        print("=" * 70)

    
    
    # ========================================================
    # Return
    # ========================================================

    return {
        # ----------------------------------------------------
        # Adversarial image
        # ----------------------------------------------------
        "image": adv_image,

        # ORIGINAL RGB-domain tensor [0,1]
        "tensor": final_x_adv,

        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------
        "initial_loss": (
            initial_loss
        ),

        "final_loss": (
            final_loss
        ),

        "best_loss": (
            best_loss
        ),

        "best_iteration": (
            best_iteration
        ),

        # ----------------------------------------------------
        # Candidate probability
        # ----------------------------------------------------
        "initial_target_prob": (
            initial_target_prob
        ),

        "final_target_prob": (
            final_target_prob
        ),

        "best_target_prob": (
            best_target_prob
        ),

        "final_action_probs": (
            final_action_probs
        ),

        "final_action_scores": (
            final_action_scores
        ),

        # ----------------------------------------------------
        # Perturbation
        # ----------------------------------------------------
        "linf": (
            final_stats[
                "linf"
            ]
        ),

        "l2": (
            final_stats[
                "l2"
            ]
        ),

        "mean_abs": (
            final_stats[
                "mean_abs"
            ]
        ),

        "rmse": (
            final_stats[
                "rmse"
            ]
        ),

        "perturbation_pass": (
            final_stats[
                "perturbation_pass"
            ]
        ),

        # ----------------------------------------------------
        # Attack domain information
        # ----------------------------------------------------
        "attack_domain": (
            "original_rgb_0_1"
        ),

        "original_size": (
            original_width,
            original_height,
        ),

        "epsilon": (
            epsilon
        ),

        "alpha": (
            alpha
        ),

        "verbose": verbose,
        "debug": debug,
        "early_stop": early_stop,
        "untargeted": untargeted,
        "early_stopped": early_stopped,
        "early_stop_iteration": early_stop_iteration,
        "early_stop_generated_action": early_stop_generated_action,
        "early_stop_generated_raw": early_stop_generated_raw,
        "executed_iterations": len(history),

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------
        "history": history,
    }