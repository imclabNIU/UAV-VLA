from transformers import (
    AutoProcessor,
    Gemma3ForConditionalGeneration,
    BitsAndBytesConfig,
)

import torch
import time
import os 

# ============================================================
# Model loading
# ============================================================

def load_model(model_id):
    print("=" * 70)
    print("VLA-UAV Adversarial Attack Server")
    print("=" * 70)

    print("\nLoading processor...")

    processor = AutoProcessor.from_pretrained(
        model_id
    )

    print("Loading Gemma 3-12B...")

    start = time.time()

    precision = os.environ.get("VLA_MODEL_PRECISION", "nf4").strip().lower()
    if precision not in ("bf16", "nf4"):
        raise ValueError("VLA_MODEL_PRECISION must be bf16 or nf4")
    load_kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "cuda:0",
    }
    if precision == "nf4":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    print(f"Selected model precision: {precision.upper()}")
    model = Gemma3ForConditionalGeneration.from_pretrained(model_id, **load_kwargs)

    model.eval()

    # We only need gradients with respect to the image.
    # Model parameter gradients are unnecessary.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    device = next(model.parameters()).device

    print(
        f"Model loaded in "
        f"{time.time() - start:.1f} seconds"
    )

    print(
        "GPU:",
        torch.cuda.get_device_name(0),
    )

    print(
        "Model dtype:",
        next(model.parameters()).dtype,
    )

    print("=" * 70)

    return processor, model, device

# ============================================================
# Helper: build multimodal messages
# ============================================================

def build_messages(
    pil_image,
    prompt,
    processor
):

    return [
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
        }
    ]


# ============================================================
# Normal inference
# ============================================================

def run_inference(
    pil_image,
    prompt,
    processor,
    model,
    valid_actions
):

    messages = build_messages(
        pil_image,
        prompt,
        processor
    )

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=10,
            do_sample=False,
        )

    input_len = inputs["input_ids"].shape[-1]

    generated_tokens = output[0][input_len:]

    response = processor.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    response = response.strip().upper()

    action = None

    for candidate in valid_actions:

        if candidate in response:
            action = candidate
            break

    if action is None:
        action = "HOVER"

    return action, response
