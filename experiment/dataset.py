import re
from pathlib import Path


VALID_ACTIONS = (
    "FORWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "HOVER",
)


_STEP_FILENAME_PATTERN = re.compile(
    r"^step_(?P<step>\d+)_(?P<action>FORWARD|TURN_LEFT|TURN_RIGHT|HOVER)"
    r"\.(?P<extension>png|jpg|jpeg)$",
    re.IGNORECASE,
)


def parse_step_filename(path):
    """Parse step number and ground-truth action from an image filename."""

    filename = Path(path).name
    match = _STEP_FILENAME_PATTERN.fullmatch(filename)

    if match is None:
        raise ValueError(
            "Invalid batch image filename: "
            f"{filename}. Expected format: "
            "step_<STEP>_<ACTION>.(png|jpg|jpeg), e.g. "
            "step_00001_FORWARD.png"
        )

    action = match.group("action").upper()

    if action not in VALID_ACTIONS:
        raise ValueError(
            f"Invalid ground-truth action in filename: {action}"
        )

    return {
        "step": int(match.group("step")),
        "step_text": match.group("step"),
        "ground_truth": action,
        "filename": filename,
    }


def list_step_images(image_dir):
    """Return validated images sorted by parsed step number."""

    image_dir = Path(image_dir)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}"
        )

    if not image_dir.is_dir():
        raise NotADirectoryError(
            f"image_dir is not a directory: {image_dir}"
        )

    candidates = [
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]

    if not candidates:
        raise RuntimeError(
            f"No images found in: {image_dir}"
        )

    parsed = []

    for path in candidates:
        metadata = parse_step_filename(path)
        parsed.append((metadata["step"], path, metadata))

    parsed.sort(key=lambda item: item[0])

    return [
        {
            "path": path,
            **metadata,
        }
        for _, path, metadata in parsed
    ]


def pair_clean_and_adversarial(clean_dir, adv_dir):
    """Pair clean and adversarial samples by identical step filename."""

    clean_samples = list_step_images(clean_dir)
    adv_samples = list_step_images(adv_dir)

    adv_by_name = {
        sample["filename"]: sample
        for sample in adv_samples
    }

    pairs = []

    for clean_sample in clean_samples:
        filename = clean_sample["filename"]

        if filename not in adv_by_name:
            raise FileNotFoundError(
                f"Missing adversarial pair for: {filename}"
            )

        adv_sample = adv_by_name[filename]

        if clean_sample["ground_truth"] != adv_sample["ground_truth"]:
            raise ValueError(
                f"Ground-truth mismatch for paired sample: {filename}"
            )

        pairs.append(
            {
                "filename": filename,
                "step": clean_sample["step"],
                "ground_truth": clean_sample["ground_truth"],
                "clean_path": clean_sample["path"],
                "adv_path": adv_sample["path"],
            }
        )

    clean_names = {sample["filename"] for sample in clean_samples}
    extra_adv = sorted(set(adv_by_name) - clean_names)

    if extra_adv:
        raise ValueError(
            "Adversarial directory contains unpaired files: "
            + ", ".join(extra_adv)
        )

    return pairs
