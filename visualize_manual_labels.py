"""Overlay manually asserted Star/RSO YOLO labels on a SET 1 image."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


CLASS_NAMES = {0: "star", 1: "RSO"}
CLASS_COLORS = {0: (0, 255, 255), 1: (255, 180, 0)}


def draw_box_label(
    image: cv2.typing.MatLike,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness=1)
    cv2.putText(
        image,
        label,
        (x1, max(12, y1 - 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_x_label(
    image: cv2.typing.MatLike,
    center: tuple[int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x, y = center
    cv2.line(image, (x - 5, y - 5), (x + 5, y + 5), color, thickness=2)
    cv2.line(image, (x - 5, y + 5), (x + 5, y - 5), color, thickness=2)
    cv2.putText(
        image,
        label,
        (x + 7, max(12, y - 3)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        color,
        1,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "image",
        type=Path,
        help="Image path, or a filename to find under DUST/SET 1.",
    )
    parser.add_argument("--dust-root", type=Path, default=Path(__file__).resolve().parent.parent / "DUST")
    parser.add_argument("--labels", type=Path, default=None, help="Override the paired YOLO label file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG; defaults to example/<image-stem>_labels.png.",
    )
    return parser.parse_args()


def resolve_image(image_arg: Path, dust_root: Path) -> Path:
    if image_arg.is_file():
        return image_arg.resolve()
    matches = list((dust_root / "SET 1").glob(f"*/Images/{image_arg.name}"))
    if not matches:
        raise FileNotFoundError(f"Image not found: {image_arg}")
    if len(matches) > 1:
        raise ValueError(f"Image filename is ambiguous; pass a full path: {image_arg.name}")
    return matches[0]


def paired_label_path(image_path: Path) -> Path:
    if image_path.parent.name != "Images":
        raise ValueError("Automatic label lookup requires an image inside its session's Images folder.")
    return image_path.parent.parent / "RSO_Annotations" / "YOLO" / f"{image_path.stem}.txt"


def main() -> None:
    args = parse_args()
    image_path = resolve_image(args.image, args.dust_root)
    label_path = args.labels or paired_label_path(image_path)
    if not label_path.is_file():
        raise FileNotFoundError(f"Manual YOLO labels not found: {label_path}")

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise OSError(f"Could not read image: {image_path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]

    drawn = 0
    for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected class and four normalized box values")
        class_value, *coordinates = fields
        class_id = int(class_value)
        if class_id not in CLASS_NAMES:
            if class_id in (2, 3):
                continue
            raise ValueError(f"{label_path}:{line_number}: unsupported class ID {class_id}")

        x_center, y_center, box_width, box_height = map(float, coordinates)
        x1 = max(0, round((x_center - box_width / 2) * width))
        y1 = max(0, round((y_center - box_height / 2) * height))
        x2 = min(width - 1, round((x_center + box_width / 2) * width))
        y2 = min(height - 1, round((y_center + box_height / 2) * height))
        draw_box_label(
            image,
            (x1, y1, x2, y2),
            CLASS_NAMES[class_id],
            CLASS_COLORS[class_id],
        )
        drawn += 1

    output_path = args.output or Path.cwd() / "example" / f"{image_path.stem}_labels.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not write labeled image: {output_path}")
    print(f"Drew {drawn} Star/RSO labels from {label_path}")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
