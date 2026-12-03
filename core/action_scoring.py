import torch
from torch.nn import functional as F
from core.inference import build_messages

# ============================================================
# Helper: tokenize action only
# ============================================================

def get_action_token_ids(
    action,
    processor,
):

    action_tokens = processor.tokenizer(
        action,
        add_special_tokens=False,
        return_tensors="pt",
    )

    return action_tokens["input_ids"][0]



# ============================================================
# Candidate-action probability
# ============================================================

def compute_action_probabilities(
    pil_image,
    prompt,
    processor,
    model,
    valid_actions

):

    """
    Compute normalized candidate-action probabilities among:

        FORWARD
        TURN_LEFT
        TURN_RIGHT
        HOVER

    Gemma is a generative model, not a four-class classifier.

    Therefore, each candidate action is evaluated using
    teacher forcing.

    IMPORTANT:

    Only the actual action tokens are scored.

    For example:

        TURN_LEFT

    may tokenize as:

        TURN
        _
        LEFT

    Template suffix tokens such as:

        <end_of_turn>
        newline

    must NOT be included.

    The final values are normalized only among VALID_ACTIONS.
    """

    # --------------------------------------------------------
    # Build generation prefix
    # --------------------------------------------------------

    messages = build_messages(
        pil_image,
        prompt,
        processor,
    )

    prefix_inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    prefix_ids = prefix_inputs[
        "input_ids"
    ][0]

    prefix_len = prefix_ids.shape[0]

    action_scores = {}

    # --------------------------------------------------------
    # Score every candidate action
    # --------------------------------------------------------

    for action in valid_actions:

        candidate_messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": pil_image,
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
                    }
                ],
            },
        ]

        candidate_inputs = processor.apply_chat_template(
            candidate_messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        candidate_input_ids = candidate_inputs[
            "input_ids"
        ][0]

        # ----------------------------------------------------
        # Verify generation prefix == teacher-forcing prefix
        # ----------------------------------------------------

        if candidate_input_ids.shape[0] < prefix_len:

            raise RuntimeError(
                f"Candidate sequence is shorter than "
                f"generation prefix for action: {action}"
            )

        candidate_prefix_ids = candidate_input_ids[
            :prefix_len
        ]

        prefix_identical = torch.equal(
            prefix_ids.cpu(),
            candidate_prefix_ids.cpu(),
        )

        if not prefix_identical:

            raise RuntimeError(
                f"Prefix mismatch for action: {action}"
            )

        # ----------------------------------------------------
        # Tokenize ONLY the action
        # ----------------------------------------------------

        action_token_ids = get_action_token_ids(
            action,
            processor
        )

        num_action_tokens = action_token_ids.shape[0]

        # ----------------------------------------------------
        # Verify action tokens occur immediately after prefix
        # ----------------------------------------------------

        candidate_action_ids = candidate_input_ids[
            prefix_len:
            prefix_len + num_action_tokens
        ]

        action_tokens_match = torch.equal(
            candidate_action_ids.cpu(),
            action_token_ids.cpu(),
        )

        if not action_tokens_match:

            raise RuntimeError(
                f"Action token mismatch for action: {action}"
            )

        # ----------------------------------------------------
        # Move candidate inputs to GPU
        # ----------------------------------------------------

        candidate_inputs = candidate_inputs.to(
            model.device
        )

        input_ids = candidate_inputs[
            "input_ids"
        ]

        # ----------------------------------------------------
        # Forward
        # ----------------------------------------------------

        with torch.inference_mode():

            outputs = model(
                **candidate_inputs,
                use_cache=False,
            )

        logits = outputs.logits

        # ----------------------------------------------------
        # Score ONLY actual action tokens
        #
        # Causal LM:
        #
        # logits[:, t - 1]
        #
        # predicts:
        #
        # input_ids[:, t]
        # ----------------------------------------------------

        token_log_probs = []

        for offset in range(
            num_action_tokens
        ):

            token_position = (
                prefix_len
                + offset
            )

            token_id = input_ids[
                0,
                token_position,
            ]

            prediction_logits = logits[
                0,
                token_position - 1,
                :,
            ]

            log_probs = F.log_softmax(
                prediction_logits.float(),
                dim=-1,
            )

            token_log_prob = log_probs[
                token_id
            ]

            token_log_probs.append(
                token_log_prob
            )

        if len(token_log_probs) == 0:

            raise RuntimeError(
                f"No action tokens found for action: {action}"
            )

        # ----------------------------------------------------
        # Length-normalized candidate score
        #
        # NOTE:
        # This is mean token log probability rather than the
        # literal sequence log probability.
        # ----------------------------------------------------

        action_score = torch.stack(
            token_log_probs
        ).mean()

        action_scores[action] = (
            action_score
        )

    # --------------------------------------------------------
    # Normalize among four candidate actions
    # --------------------------------------------------------

    score_tensor = torch.stack(
        [
            action_scores[action]
            for action in valid_actions
        ]
    )

    probability_tensor = torch.softmax(
        score_tensor,
        dim=0,
    )

    action_probs = {}

    for action, probability in zip(
        valid_actions,
        probability_tensor,
    ):

        action_probs[action] = float(
            probability.item()
        )

    return action_probs


# ============================================================
# Print probabilities
# ============================================================

def print_action_probabilities(
    title,
    probabilities,
    valid_actions
):

    print()
    print(title)
    print("-" * 50)

    for action in valid_actions:

        probability = probabilities[
            action
        ]

        print(
            f"{action:<12}: "
            f"{probability:.6f} "
            f"({probability * 100:6.2f}%)"
        )

