"""Build the three-channel representation used for two-frame inference."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import cv2
import numpy as np

ThirdChannel = Literal["delta", "dupl"]
SUPPORTED_GAINS = (1, 2, 4, 8)


def read_grayscale_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read image: {image_path}")
    return image


def compose_pair(
    first: np.ndarray,
    second: np.ndarray,
    third_channel: ThirdChannel = "delta",
    gain: int = 1,
) -> np.ndarray:
    """Return BGR data encoding first=R, second=G, and selected third channel.

    ``delta`` stores the absolute frame difference in B; ``dupl`` stores the
    second frame in B. ``gain`` scales the B channel, saturating at 255.
    """
    if gain not in SUPPORTED_GAINS:
        raise ValueError(f"Unsupported third-channel gain: {gain}")
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("Both input images must be grayscale or single-channel")
    if first.shape != second.shape:
        raise ValueError(
            f"Input image dimensions must match: {first.shape} != {second.shape}"
        )
    if first.dtype != np.uint8 or second.dtype != np.uint8:
        raise ValueError("Input images must use 8-bit grayscale pixels")

    if third_channel == "delta":
        third = cv2.absdiff(first, second)
    elif third_channel == "dupl":
        third = second
    else:
        raise ValueError(f"Unsupported third channel: {third_channel}")
    if gain != 1:
        third = np.clip(third.astype(np.uint16) * gain, 0, 255).astype(np.uint8)
    return np.stack((third, second, first), axis=2)


def compose_pair_paths(
    first_path: Path,
    second_path: Path,
    third_channel: ThirdChannel = "delta",
    gain: int = 1,
) -> np.ndarray:
    return compose_pair(
        read_grayscale_image(first_path),
        read_grayscale_image(second_path),
        third_channel,
        gain,
    )
