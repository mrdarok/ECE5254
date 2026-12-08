"""Prepare Star/RSO detection datasets from DUST catalogue matches and labels.

Stars use 15x15-pixel boxes centered on the measured Corr-file coordinates.
Images without a matching Corr file are excluded because their star labels are
incomplete. Select single frames or sliding, one-second frame pairs with --mode.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2

from pair_input import SUPPORTED_GAINS, ThirdChannel, compose_pair, read_grayscale_image


STAR_BOX_SIZE = 15.0
TARGET_CLASSES = ("all", "star", "rso")


@dataclass
class FrameRecord:
    image_id: int
    file_name: str
    source_path: Path
    width: int
    height: int
    session: str
    timestamp: datetime | None
    annotations: list[dict[str, object]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dust-root", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mode", choices=("1frame", "2frame"), default="2frame")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--third-channel",
        choices=("delta", "dupl"),
        default="dupl",
        help="B channel for two-frame data: frame difference or duplicate second frame.",
    )
    parser.add_argument(
        "--gain",
        type=int,
        choices=SUPPORTED_GAINS,
        default=1,
        help="Integer gain applied to the B channel, saturating at 255.",
    )
    parser.add_argument(
        "--target-class",
        choices=TARGET_CLASSES,
        default="rso",
        help="Keep both classes, or train a single-class detector.",
    )
    parser.add_argument("--seed", type=int, default=43)
    return parser.parse_args()


def read_rso_boxes(label_path: Path, width: int, height: int) -> list[list[float]]:
    boxes: list[list[float]] = []
    for line in label_path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 5:
            continue
        _, x_center, y_center, box_width, box_height = map(float, fields)
        pixel_width = box_width * width
        pixel_height = box_height * height
        x1 = x_center * width - pixel_width / 2
        y1 = y_center * height - pixel_height / 2
        boxes.append([x1, y1, x1 + pixel_width, y1 + pixel_height])
    return boxes


def read_corr_boxes(corr_path: Path, width: int, height: int) -> list[dict[str, object]]:
    required_columns = {"field_x", "field_y", "match_weight", "index_id", "field_id"}
    half_size = STAR_BOX_SIZE / 2
    annotations: list[dict[str, object]] = []
    with corr_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_columns = required_columns - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"{corr_path}: missing Corr columns: {', '.join(sorted(missing_columns))}"
            )
        for line_number, row in enumerate(reader, 2):
            try:
                center_x = float(row["field_x"])
                center_y = float(row["field_y"])
                match_weight = float(row["match_weight"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{corr_path}:{line_number}: invalid numeric value") from error
            if not all(math.isfinite(value) for value in (center_x, center_y, match_weight)):
                raise ValueError(f"{corr_path}:{line_number}: coordinates and match weight must be finite")
            if not 0 <= center_x < width or not 0 <= center_y < height:
                raise ValueError(
                    f"{corr_path}:{line_number}: star centroid is outside the {width}x{height} image"
                )
            if not 0 <= match_weight <= 1:
                raise ValueError(f"{corr_path}:{line_number}: match_weight must be between 0 and 1")

            x1 = max(0.0, center_x - half_size)
            y1 = max(0.0, center_y - half_size)
            x2 = min(float(width), center_x + half_size)
            y2 = min(float(height), center_y + half_size)
            annotations.append({
                "category_id": 0,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "area": (x2 - x1) * (y2 - y1),
                "iscrowd": 0,
                "attributes": {
                    "source": "corr_catalogue_match",
                    "match_weight": match_weight,
                    "index_id": row["index_id"],
                    "field_id": row["field_id"],
                },
            })
    return annotations


def count_corr_rows(corr_path: Path) -> int:
    with corr_path.open(newline="", encoding="utf-8-sig") as csv_file:
        return sum(1 for _ in csv.DictReader(csv_file))


def write_yolo_labels(
    label_path: Path,
    annotations: list[dict[str, object]],
    width: int,
    height: int,
) -> None:
    lines: list[str] = []
    for annotation in annotations:
        category_id = int(annotation["category_id"])
        if category_id not in (0, 1):
            raise ValueError(f"Unsupported class ID {category_id} in generated annotation")
        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("Generated annotation must have a four-value bbox")
        x, y, box_width, box_height = (float(value) for value in bbox)
        x_center = (x + box_width / 2) / width
        y_center = (y + box_height / 2) / height
        lines.append(
            f"{category_id} {x_center:.8f} {y_center:.8f} "
            f"{box_width / width:.8f} {box_height / height:.8f}"
        )
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def frame_timestamp(image_path: Path) -> datetime:
    match = re.search(r"(\d{8}_\d{6})", image_path.stem)
    if match is None:
        raise ValueError(f"Could not find a YYYYMMDD_HHMMSS timestamp in {image_path.name}")
    return datetime.strptime(match.group(1), "%Y%m%d_%H%M%S")


def require_frame_timestamp(frame: FrameRecord) -> datetime:
    if frame.timestamp is None:
        raise ValueError(f"Frame timestamp missing for {frame.file_name}")
    return frame.timestamp


def make_split(
    pairs: list[tuple[Path, Path | None, Path | None, str]],
    split: str,
    output: Path,
    mode: str,
    third_channel: ThirdChannel = "delta",
    gain: int = 1,
    target_class: str = "all",
    allow_empty: bool = False,
) -> dict[str, object]:
    if gain not in SUPPORTED_GAINS:
        raise ValueError(f"Unsupported third-channel gain: {gain}")
    if target_class not in TARGET_CLASSES:
        raise ValueError(f"Unsupported target class: {target_class}")
    if mode == "1frame" and gain != 1:
        raise ValueError("--gain can only be used with --mode 2frame")

    image_output = output / split
    image_output.mkdir(parents=True, exist_ok=True)
    yolo_label_output = output / "labels" / split
    images: list[dict[str, object]] = []
    annotations: list[dict[str, object]] = []
    annotation_id = 1
    frames: list[FrameRecord] = []

    for image_id, (image_path, label_path, corr_path, session_key) in enumerate(pairs, 1):
        destination_name = f"{session_key}__{image_path.name}"
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(image_path)
        height, width = image.shape[:2]

        rso_boxes = (
            read_rso_boxes(label_path, width, height)
            if label_path is not None
            else []
        )
        frame_annotations: list[dict[str, object]] = [
            {
                "image_id": image_id,
                "category_id": 1,
                "bbox": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2] - box[0]),
                    float(box[3] - box[1]),
                ],
                "area": float((box[2] - box[0]) * (box[3] - box[1])),
                "iscrowd": 0,
            }
            for box in rso_boxes
        ]
        if corr_path is not None and target_class != "rso":
            frame_annotations.extend(
                {
                    "image_id": image_id,
                    **annotation,
                }
                for annotation in read_corr_boxes(corr_path, width, height)
            )
        if target_class != "all":
            source_category_id = 0 if target_class == "star" else 1
            frame_annotations = [
                {**annotation, "category_id": 0}
                for annotation in frame_annotations
                if int(annotation["category_id"]) == source_category_id
            ]
        frame = FrameRecord(
            image_id=image_id,
            file_name=destination_name,
            source_path=image_path,
            width=width,
            height=height,
            session=session_key,
            timestamp=frame_timestamp(image_path) if mode == "2frame" else None,
            annotations=frame_annotations,
        )
        for annotation in frame_annotations:
            if mode == "1frame":
                annotations.append({"id": annotation_id, **annotation})
            annotation_id += 1
        frames.append(frame)

    annotation_output = output / "annotations"
    annotation_output.mkdir(parents=True, exist_ok=True)
    categories = (
        [{"id": 0, "name": "star"}, {"id": 1, "name": "rso"}]
        if target_class == "all"
        else [{"id": 0, "name": target_class}]
    )

    def class_counts(items: list[dict[str, object]]) -> tuple[int, int]:
        if target_class == "all":
            return (
                sum(int(item["category_id"]) == 0 for item in items),
                sum(int(item["category_id"]) == 1 for item in items),
            )
        if target_class == "star":
            return len(items), 0
        return 0, len(items)

    if mode == "1frame":
        for frame in frames:
            shutil.copy2(
                frame.source_path,
                image_output / frame.file_name,
            )
            images.append({
                "id": frame.image_id,
                "file_name": frame.file_name,
                "width": frame.width,
                "height": frame.height,
            })
            write_yolo_labels(
                yolo_label_output / f"{Path(frame.file_name).stem}.txt",
                frame.annotations,
                frame.width,
                frame.height,
            )
        (annotation_output / f"instances_{split}.json").write_text(
            json.dumps({
                "images": images,
                "annotations": annotations,
                "categories": categories,
            }, indent=2)
        )
        star_count, rso_count = class_counts(annotations)
        return {
            "images": len(images),
            "annotations": len(annotations),
            "stars": star_count,
            "rsos": rso_count,
        }

    grouped_frames: dict[str, list[FrameRecord]] = {}
    for frame in frames:
        grouped_frames.setdefault(frame.session, []).append(frame)

    frame_pairs: list[tuple[FrameRecord, FrameRecord]] = []
    for session_key, session_frames in sorted(grouped_frames.items()):
        session_frames.sort(key=require_frame_timestamp)
        timestamps = [require_frame_timestamp(item) for item in session_frames]
        if len(timestamps) != len(set(timestamps)):
            raise ValueError(f"Duplicate frame timestamps in session {session_key}")
        for first, second in zip(session_frames, session_frames[1:]):
            if (
                require_frame_timestamp(second) - require_frame_timestamp(first)
                == timedelta(seconds=1)
            ):
                frame_pairs.append((first, second))

    if not frame_pairs and (frames or not allow_empty):
        raise ValueError(f"No consecutive one-second frame pairs found in {split}")

    used_frames = {
        frame.file_name: frame
        for frame_pair in frame_pairs
        for frame in frame_pair
    }
    image_ids: dict[str, int] = {}
    pair_images: list[dict[str, object]] = []
    for new_id, (file_name, frame) in enumerate(sorted(used_frames.items()), 1):
        image_ids[file_name] = new_id
        shutil.copy2(frame.source_path, image_output / file_name)
        pair_images.append({
            "id": new_id,
            "file_name": file_name,
            "width": frame.width,
            "height": frame.height,
            "session": frame.session,
            "timestamp": require_frame_timestamp(frame).isoformat(),
        })

    pair_records: list[dict[str, object]] = []
    pair_annotations: list[dict[str, object]] = []
    pair_detection_images: list[dict[str, object]] = []
    pair_annotation_id = 1
    for pair_id, (first, second) in enumerate(frame_pairs, 1):
        gain_suffix = f"_g{gain}" if gain != 1 else ""
        pair_name = (
            f"{second.session}__{first.source_path.stem}__{second.source_path.stem}_"
            f"{third_channel}{gain_suffix}_pair.png"
        )
        pair_image = compose_pair(
            read_grayscale_image(first.source_path),
            read_grayscale_image(second.source_path),
            third_channel,
            gain,
        )
        pair_output_path = image_output / pair_name
        if not cv2.imwrite(str(pair_output_path), pair_image):
            raise OSError(f"Could not write paired image: {pair_output_path}")
        pair_detection_images.append({
            "id": pair_id,
            "file_name": pair_name,
            "width": second.width,
            "height": second.height,
            "session": second.session,
            "timestamp": require_frame_timestamp(second).isoformat(),
            "first_frame": first.file_name,
            "second_frame": second.file_name,
        })
        write_yolo_labels(
            yolo_label_output / f"{Path(pair_name).stem}.txt",
            second.annotations,
            second.width,
            second.height,
        )
        for annotation in second.annotations:
            pair_annotation = {
                key: value for key, value in annotation.items() if key != "image_id"
            }
            pair_annotations.append({
                "id": pair_annotation_id,
                "image_id": pair_id,
                **pair_annotation,
            })
            pair_annotation_id += 1
        pair_records.append({
            "id": pair_id,
            "session": second.session,
            "first_image_id": image_ids[first.file_name],
            "second_image_id": image_ids[second.file_name],
            "target_frame": "second",
            "annotations": [
                {key: value for key, value in annotation.items() if key != "image_id"}
                for annotation in second.annotations
            ],
        })

    (annotation_output / f"instances_{split}.json").write_text(
        json.dumps({
            "images": pair_detection_images,
            "annotations": pair_annotations,
            "categories": categories,
        }, indent=2)
    )
    target_annotation_count = sum(
        len(second.annotations) for _, second in frame_pairs
    )
    (annotation_output / f"pairs_{split}.json").write_text(
        json.dumps({
            "mode": "2frame",
            "third_channel": third_channel,
            "third_channel_gain": gain,
            "target_class": target_class,
            "sampling": "sliding",
            "frame_gap_seconds": 1,
            "images": pair_images,
            "pairs": pair_records,
            "categories": categories,
        }, indent=2)
    )
    star_count, rso_count = class_counts(pair_annotations)
    return {
        "frames": len(pair_images),
        "pairs": len(pair_records),
        "annotations": target_annotation_count,
        "stars": star_count,
        "rsos": rso_count,
    }


def default_output_path(
    dataset: Path,
    mode: str,
    third_channel: ThirdChannel,
    gain: int = 1,
    target_class: str = "all",
) -> Path:
    project_dir = Path(__file__).resolve().parent
    if mode == "1frame":
        suffix = "" if target_class == "all" else f"_{target_class}"
        return project_dir / f"data_1frame{suffix}"

    full_match = re.fullmatch(r"(set\d+)_full", dataset.name, re.IGNORECASE)
    match = re.search(r"(set\d+).*fold(\d+)$", dataset.name, re.IGNORECASE)
    gain_tag = f"_g{gain}" if gain != 1 else ""
    class_tag = f"_{target_class}" if target_class != "all" else ""
    if full_match is not None:
        dataset_name = (
            f"{full_match.group(1)}_{third_channel}{gain_tag}{class_tag}_full"
        )
    elif match is not None:
        dataset_name = (
            f"{match.group(1)}_{third_channel}{gain_tag}{class_tag}_fold{match.group(2)}"
        )
    else:
        dataset_name = f"{dataset.name}_{third_channel}{gain_tag}{class_tag}"
    return project_dir / "dataset_2frame" / dataset_name


def main() -> None:
    args = parse_args()
    if args.mode == "1frame" and (
        args.third_channel != "delta" or args.gain != 1
    ):
        raise ValueError("--third-channel and --gain can only be used with --mode 2frame")

    manifest = json.loads((args.dataset / "split.json").read_text())
    train_sessions = set(manifest["train_sessions"])
    test_sessions = set(manifest["test_sessions"])
    holdout_sessions = set(manifest["external_holdout_sessions"])

    session_pairs: dict[
        str, list[tuple[Path, Path | None, Path | None, str]]
    ] = {
        "train": [],
        "val": [],
        "test": [],
    }
    coverage = {
        split: {
            "images_without_corr": 0,
            "corr_files_without_image": 0,
            "corr_rows_without_image": 0,
            "corr_images_without_rso_label": 0,
            "images_without_rso_label": 0,
        }
        for split in session_pairs
    }
    for set_name in ("SET 1", "SET 2"):
        dataset_set = args.dust_root / set_name
        for session_dir in sorted(path for path in dataset_set.iterdir() if path.is_dir()):
            session_key = f"{set_name}__{session_dir.name}"
            if session_key not in train_sessions | test_sessions | holdout_sessions:
                continue
            image_dir = session_dir / "Images"
            label_dir = session_dir / "RSO_Annotations" / "YOLO"
            corr_dir = session_dir / "Corr"
            if not image_dir.is_dir():
                continue
            if session_key in train_sessions:
                split = "train"
            elif session_key in test_sessions:
                split = "val"
            else:
                split = "test"

            corr_paths = sorted(corr_dir.glob("*.csv")) if corr_dir.is_dir() else []
            corr_stems = {path.stem for path in corr_paths}
            image_paths = sorted(
                path for path in image_dir.iterdir()
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            image_by_stem = {path.stem: path for path in image_paths}
            corr_by_stem = {path.stem: path for path in corr_paths}
            coverage[split]["images_without_corr"] += sum(
                image_path.stem not in corr_stems for image_path in image_paths
            )
            for corr_path in corr_paths:
                if corr_path.stem not in image_by_stem:
                    coverage[split]["corr_files_without_image"] += 1
                    coverage[split]["corr_rows_without_image"] += count_corr_rows(corr_path)

            if args.target_class == "rso":
                for image_path in image_paths:
                    label_path = label_dir / f"{image_path.stem}.txt"
                    if not label_path.is_file():
                        label_path = None
                        coverage[split]["images_without_rso_label"] += 1
                        if image_path.stem in corr_stems:
                            coverage[split]["corr_images_without_rso_label"] += 1
                    corr_path = corr_by_stem.get(image_path.stem)
                    session_pairs[split].append(
                        (image_path, label_path, corr_path, session_key)
                    )
            else:
                for corr_path in corr_paths:
                    image_path = image_by_stem.get(corr_path.stem)
                    if image_path is None:
                        continue
                    label_path = label_dir / f"{corr_path.stem}.txt"
                    if not label_path.is_file():
                        label_path = None
                        coverage[split]["corr_images_without_rso_label"] += 1
                        coverage[split]["images_without_rso_label"] += 1
                    session_pairs[split].append(
                        (image_path, label_path, corr_path, session_key)
                    )

    output = args.output or default_output_path(
        args.dataset,
        args.mode,
        args.third_channel,
        args.gain,
        args.target_class,
    )
    output.mkdir(parents=True, exist_ok=True)
    counts = {
        split: make_split(
            pairs,
            split,
            output,
            args.mode,
            args.third_channel,
            args.gain,
            args.target_class,
            allow_empty=manifest["folds"] == 0 and split == "val",
        )
        for split, pairs in session_pairs.items()
    }
    summary = {
        "seed": args.seed,
        "source_dataset": str(args.dataset),
        "source_split": {
            "fold": manifest["fold"],
            "folds": manifest["folds"],
            "train_sessions": sorted(train_sessions),
            "test_sessions": sorted(test_sessions),
            "external_holdout_sessions": sorted(holdout_sessions),
        },
        "mode": args.mode,
        "target_class": args.target_class,
        "pair_channels": {
            "R": "first_frame",
            "G": "second_frame",
            "B": (
                "absolute_pixel_difference"
                if args.third_channel == "delta"
                else "second_frame"
            ),
        } if args.mode == "2frame" else None,
        "third_channel": args.third_channel if args.mode == "2frame" else None,
        "third_channel_gain": args.gain if args.mode == "2frame" else None,
        "star_label_method": (
            "Corr field_x/field_y centroid with clipped 15x15-pixel YOLO box"
        ),
        "star_match_weight_policy": (
            "All Corr rows retained; original match_weight preserved in COCO attributes"
        ),
        "missing_corr_policy": (
            "Exclude images without Corr for star-containing targets; include all "
            "images for RSO-only targets"
        ),
        "missing_rso_label_policy": "Treat missing RSO YOLO file as no RSO boxes",
        "annotation_coverage": coverage,
        "counts": counts,
    }
    if args.mode == "2frame":
        summary.update({
            "pair_sampling": "sliding consecutive one-second frames within each session and split",
            "pair_target_frame": "second",
        })
    (output / "classifier_manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
