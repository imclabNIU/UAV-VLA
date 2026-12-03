import io

import numpy as np

from PIL import Image, ImageFilter


# ============================================================
# JPEG compression
# ============================================================

def jpeg_defense(
    image: Image.Image,
    quality: int = 75,
) -> Image.Image:
    """
    Apply JPEG compression as an input preprocessing defense.

    Args:
        image:
            Input PIL image.

        quality:
            JPEG quality in [1, 100].
            Lower quality introduces stronger compression.

    Returns:
        Defended RGB PIL image.
    """

    if not 1 <= quality <= 100:
        raise ValueError(
            f"JPEG quality must be in [1, 100], got {quality}"
        )

    image = image.convert("RGB")

    buffer = io.BytesIO()

    image.save(
        buffer,
        format="JPEG",
        quality=quality,
    )

    buffer.seek(0)

    defended_image = Image.open(
        buffer
    ).convert("RGB")

    # Detach image data from BytesIO before closing it.
    defended_image.load()

    buffer.close()

    return defended_image


# ============================================================
# Gaussian blur
# ============================================================

def gaussian_blur_defense(
    image: Image.Image,
    radius: float = 1.0,
) -> Image.Image:
    """
    Apply Gaussian blur as an input preprocessing defense.

    Args:
        image:
            Input PIL image.

        radius:
            Gaussian blur radius.
            Larger values produce stronger smoothing.

    Returns:
        Defended RGB PIL image.
    """

    if radius < 0:
        raise ValueError(
            f"Gaussian blur radius must be >= 0, got {radius}"
        )

    image = image.convert("RGB")

    return image.filter(
        ImageFilter.GaussianBlur(
            radius=radius
        )
    )


# ============================================================
# Bit-depth reduction
# ============================================================

def bit_depth_defense(
    image: Image.Image,
    bits: int = 5,
) -> Image.Image:
    """
    Reduce the bit depth of each RGB channel.

    Example:
        8-bit -> 5-bit

    This reduces the number of available intensity levels and
    may suppress small adversarial perturbations.

    Args:
        image:
            Input PIL image.

        bits:
            Number of bits retained per RGB channel.
            Must be in [1, 8].

    Returns:
        Defended RGB PIL image.
    """

    if not 1 <= bits <= 8:
        raise ValueError(
            f"bits must be in [1, 8], got {bits}"
        )

    image = image.convert("RGB")

    image_array = np.asarray(
        image,
        dtype=np.uint8,
    )

    # Number of intensity levels after quantization.
    levels = 2 ** bits

    # Convert [0, 255] -> [0, levels - 1].
    quantized = np.round(
        image_array.astype(np.float32)
        / 255.0
        * (levels - 1)
    )

    # Convert back to [0, 255].
    restored = np.round(
        quantized
        / (levels - 1)
        * 255.0
    )

    restored = np.clip(
        restored,
        0,
        255,
    ).astype(np.uint8)

    return Image.fromarray(
        restored,
        mode="RGB",
    )


# ============================================================
# Combined preprocessing
# ============================================================

def jpeg_blur_defense(
    image: Image.Image,
    jpeg_quality: int = 75,
    blur_radius: float = 1.0,
) -> Image.Image:
    """
    Apply JPEG compression followed by Gaussian blur.
    """

    defended_image = jpeg_defense(
        image,
        quality=jpeg_quality,
    )

    defended_image = gaussian_blur_defense(
        defended_image,
        radius=blur_radius,
    )

    return defended_image


# ============================================================
# Unified defense interface
# ============================================================

def apply_defense(
    image: Image.Image,
    method: str = "jpeg",
    **kwargs,
) -> Image.Image:
    """
    Unified interface for preprocessing defenses.

    Supported methods:
        none
        jpeg
        gaussian_blur
        bit_depth
        jpeg_blur
    """

    method = method.strip().lower()

    if method == "none":
        return image.convert("RGB").copy()

    if method == "jpeg":
        return jpeg_defense(
            image,
            quality=kwargs.get(
                "quality",
                75,
            ),
        )

    if method in {
        "gaussian_blur",
        "blur",
    }:
        return gaussian_blur_defense(
            image,
            radius=kwargs.get(
                "radius",
                1.0,
            ),
        )

    if method in {
        "bit_depth",
        "bitdepth",
    }:
        return bit_depth_defense(
            image,
            bits=kwargs.get(
                "bits",
                5,
            ),
        )

    if method in {
        "jpeg_blur",
        "combined",
    }:
        return jpeg_blur_defense(
            image,
            jpeg_quality=kwargs.get(
                "jpeg_quality",
                75,
            ),
            blur_radius=kwargs.get(
                "blur_radius",
                1.0,
            ),
        )

    raise ValueError(
        f"Unsupported defense method: {method}"
    )