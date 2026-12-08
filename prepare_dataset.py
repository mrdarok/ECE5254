"""Prepare DUST's native YOLO annotations for YOLOX.

The source dataset is left untouched. The generated directory contains
train/val image folders and COCO JSON annotations.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Iterable

from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dust-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--protocol",
        choices=("set1_cv", "combined_cv"),
        default="set1_cv",
        help="CV pool: remaining SET 1 sessions, or remaining SET 1 plus SET 2.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=0,
        help="Zero-based test fold index.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--holdout-count",
        type=int,
        default=2,
        help="Number of SET 1 sessions reserved as the external test set.",
    )
    parser.add_argument("--seed", type=int, default=5424)
    return parser.parse_args()


def find_pairs(dust_root: Path) -> list[tuple[Path, Path, str]]:
    pairs: list[tuple[Path, Path, str]] = []
    for set_name in ("SET 1", "SET 2"):
        dataset_set = dust_root / set_name
        for session in sorted(path for path in dataset_set.iterdir() if path.is_dir()):
            image_dir = session / "Images"
            label_dir = session / "RSO_Annotations" / "YOLO"
            if not image_dir.is_dir() or not label_dir.is_dir():
                continue
            session_key = f"{set_name}__{session.name}"
            for label_path in sorted(label_dir.glob("*.txt")):
                image_path = next(
                    (
                        image_dir / f"{label_path.stem}{extension}"
                        for extension in IMAGE_EXTENSIONS
                        if (image_dir / f"{label_path.stem}{extension}").is_file()
                    ),
                    None,
                )
                if image_path is not None:
                    pairs.append((image_path, label_path, session_key))
    return pairs


def read_boxes(label_path: Path, width: int, height: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for line_number, line in enumerate(label_path.read_text().splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label_path}:{line_number}: expected 5 YOLO fields")
        _, x_center, y_center, box_width, box_height = map(float, fields)
        pixel_width = box_width * width
        pixel_height = box_height * height
        x_min = (x_center * width) - (pixel_width / 2)
        y_min = (y_center * height) - (pixel_height / 2)
        boxes.append([x_min, y_min, pixel_width, pixel_height])
    return boxes


def make_coco(
    pairs: Iterable[tuple[Path, Path, str]],
    split: str,
    output: Path,
) -> None:
    image_output = output / split
    image_output.mkdir(parents=True, exist_ok=True)
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    annotation_id = 1

    for image_id, (image_path, label_path, session) in enumerate(pairs, 1):
        destination_name = f"{session}__{image_path.name}"
        destination = image_output / destination_name
        shutil.copy2(image_path, destination)
        with Image.open(image_path) as image:
            width, height = image.size
        images.append(
            {
                "id": image_id,
                "file_name": destination_name,
                "width": width,
                "height": height,
            }
        )
        for box in read_boxes(label_path, width, height):
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": box,
                    "area": box[2] * box[3],
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    annotation_output = output / "annotations"
    annotation_output.mkdir(parents=True, exist_ok=True)
    (annotation_output / f"instances_{split}.json").write_text(
        json.dumps(
            {
                "images": images,
                "annotations": annotations,
                "categories": [{"id": 1, "name": "rso"}],
            },
            indent=2,
        )
    )


def split_by_session(
    pairs: list[tuple[Path, Path, str]],
    fold: int,
    folds: int,
    seed: int,
    protocol: str,
    holdout_count: int,
) -> tuple[
    list[tuple[Path, Path, str]],
    list[tuple[Path, Path, str]],
    list[tuple[Path, Path, str]],
    list[str],
]:
    set1_sessions = sorted(
        {session for _, _, session in pairs if session.startswith("SET 1__")}
    )
    set2_sessions = sorted(
        {session for _, _, session in pairs if session.startswith("SET 2__")}
    )
    if not 1 <= holdout_count < len(set1_sessions):
        raise ValueError(
            f"--holdout-count must be between 1 and {len(set1_sessions) - 1}"
        )
    rng = random.Random(seed)
    holdout_sessions = set(rng.sample(set1_sessions, holdout_count))
    remaining_set1 = [session for session in set1_sessions if session not in holdout_sessions]
    sessions = remaining_set1 + (
        set2_sessions if protocol == "combined_cv" else []
    )
    if folds == 0:
        if fold != 0:
            raise ValueError("--fold must be 0 when --folds=0")
        val_sessions: set[str] = set()
    else:
        if folds < 2:
            raise ValueError("--folds must be 0 or at least 2")
        if folds > len(sessions):
            raise ValueError(
                f"--folds={folds} exceeds available sessions ({len(sessions)})"
            )
        if not 0 <= fold < folds:
            raise ValueError(f"--fold must be between 0 and {folds - 1}")

        shuffled_sessions = sessions[:]
        rng.shuffle(shuffled_sessions)
        val_sessions = set(shuffled_sessions[fold::folds])
        if not val_sessions:
            raise ValueError("The selected fold has no test sessions")

    pool_sessions = set(sessions)
    train_pairs = [
        pair for pair in pairs if pair[2] in pool_sessions and pair[2] not in val_sessions
    ]
    val_pairs = [pair for pair in pairs if pair[2] in val_sessions]
    external_pairs = [pair for pair in pairs if pair[2] in holdout_sessions]
    return train_pairs, val_pairs, external_pairs, sorted(holdout_sessions)


def main() -> None:
    args = parse_args()
    if args.holdout_count < 1:
        raise ValueError("--holdout-count must be at least 1")
    if args.folds == 0:
        existing_validation = (
            args.output / "val",
            args.output / "annotations" / "instances_val.json",
        )
        if any(path.exists() for path in existing_validation):
            raise FileExistsError(
                f"Output already contains validation data: {args.output}. "
                "Choose a fresh --output directory for --folds=0."
            )
    pairs = find_pairs(args.dust_root)
    if not pairs:
        raise FileNotFoundError(f"No DUST image/label pairs found below {args.dust_root}")
    train_pairs, val_pairs, external_pairs, holdout_sessions = split_by_session(
        pairs, args.fold, args.folds, args.seed, args.protocol, args.holdout_count
    )
    make_coco(train_pairs, "train", args.output)
    if args.folds > 0:
        make_coco(val_pairs, "val", args.output)
    make_coco(external_pairs, "test", args.output)
    train_sessions = {session for _, _, session in train_pairs}
    val_sessions = {session for _, _, session in val_pairs}
    split_manifest = {
        "fold": args.fold,
        "folds": args.folds,
        "protocol": args.protocol,
        "seed": args.seed,
        "train_sessions": sorted(train_sessions),
        "test_sessions": sorted(val_sessions),
        "external_holdout_sessions": holdout_sessions,
    }
    (args.output / "split.json").parent.mkdir(parents=True, exist_ok=True)
    (args.output / "split.json").write_text(json.dumps(split_manifest, indent=2))
    if args.folds == 0:
        print(
            f"Prepared {len(train_pairs)} training images from {len(train_sessions)} "
            f"sessions (no validation split); external test: "
            f"{len(holdout_sessions)} sessions"
        )
        print(f"External test sessions: {', '.join(holdout_sessions)}")
    else:
        print(
            f"Prepared {len(train_pairs)} training and {len(val_pairs)} validation images "
            f"from {len(train_sessions)} and {len(val_sessions)} independent sessions "
            f"(fold {args.fold}/{args.folds - 1}); "
            f"external test: {len(holdout_sessions)} sessions"
        )
        print(f"Validation sessions: {', '.join(sorted(val_sessions))}")


if __name__ == "__main__":
    main()
