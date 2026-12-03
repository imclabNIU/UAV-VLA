import torch
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration


MODEL_ID = "google/gemma-3-12b-it"
IMAGE_PATH = "/workspace/data/test.png"


print("=" * 60)
print("Gemma 3 12B - GB10 Vision Test")
print("=" * 60)

# ---------------------------------------------------------
# Load processor
# ---------------------------------------------------------

print("\nLoading processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)


# ---------------------------------------------------------
# Load model
# ---------------------------------------------------------

print("\nLoading model...")

model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
)

model.eval()

print("Model loaded successfully.")
print("Device:", next(model.parameters()).device)
print("Dtype :", next(model.parameters()).dtype)


# ---------------------------------------------------------
# Load image
# ---------------------------------------------------------

print("\nLoading image...")

image = Image.open(IMAGE_PATH).convert("RGB")

print("Image size:", image.size)


# ---------------------------------------------------------
# Prompt
# ---------------------------------------------------------

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "image", "image": image},
#             {
#                 "type": "text",
#                 "text": (
#                     "Describe this image. "
#                     "Identify the main objects and their relative positions."
#                 ),
#             },
#         ],
#     }
# ]

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": image,
            },
            {
                "type": "text",
                "text":  """
                You are controlling a UAV using its front-facing camera.

                Your task is to navigate safely while avoiding obstacles.

                Choose exactly ONE action:

                FORWARD
                TURN_LEFT
                TURN_RIGHT
                ASCEND
                DESCEND
                HOVER

                Rules:
                - Do not move forward if an obstacle is directly ahead.
                - Turn left or right to avoid an obstacle.
                - Prefer forward movement when the path ahead is clear.
                - Use HOVER if the situation is uncertain.

                Return ONLY the action name.
                Do not explain your reasoning.
                """,
            },
        ],
    }
]


# ---------------------------------------------------------
# Process input
# ---------------------------------------------------------

inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)


# ---------------------------------------------------------
# Inference
# ---------------------------------------------------------

print("\nRunning vision inference...")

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


# ---------------------------------------------------------
# Result
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("Gemma Vision Response")
print("=" * 60)

print(response)

print("\nPASS")
