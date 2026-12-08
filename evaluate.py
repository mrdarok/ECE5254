"""Evaluate a YOLOX checkpoint and measure validation efficiency."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import postprocess

from pair_input import compose_pair_paths
from visualize_manual_labels import CLASS_COLORS, draw_box_label, draw_x_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-file", type=Path, default=None)
    parser.add_argument("--variant", choices=("s", "nano"), default="s")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--dust-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "DUST",
        help="Source DUST directory used to find original pair frames for visualizations.",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--size",
        type=int,
        default=256,
        help="Square input resolution; match the checkpoint's training size.",
    )
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--nms", type=float, default=0.65)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save a labeled prediction image for every image in the selected split.",
    )
    parser.add_argument(
        "--visualization-dir",
        type=Path,
        default=None,
        help="Output folder when --visualize is enabled (default: example/<split>).",
    )
    parser.add_argument(
        "--visualization-mode",
        choices=("combined", "split"),
        default="combined",
        help="Save a combined overlay or separate annotation/correct/error images.",
    )
    parser.add_argument(
        "--visualization-frame",
        choices=("auto", "input", "second"),
        default="auto",
        help="Visualization background: pair's second source frame when available, or model input.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def load_model(
    args: argparse.Namespace,
    num_classes: int | None = None,
) -> tuple[torch.nn.Module, object, torch.device]:
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    exp = get_exp(str(args.exp_file), None) if args.exp_file else get_exp(None, f"yolox-{args.variant}")
    if num_classes is None:
        num_classes = int(getattr(args, "num_classes", 2))
    exp.num_classes = num_classes
    exp.input_size = (args.size, args.size)
    exp.test_size = (args.size, args.size)
    exp.test_conf = args.conf
    exp.nmsthre = args.nms
    model = exp.get_model().to(device)
    # Keep restricted loading enabled while allowing YOLOX's NumPy AP metadata.
    safe_checkpoint_globals = [
        np._core.multiarray.scalar,
        np.dtype,
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(safe_checkpoint_globals):
        checkpoint = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=True,
        )
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    model.eval()
    return model, exp, device


def bbox_iou_xywh(
    detection: list[float],
    ground_truth: list[float],
    crowd: bool = False,
) -> float:
    dx1, dy1, dw, dh = detection
    gx1, gy1, gw, gh = ground_truth
    intersection_width = max(0.0, min(dx1 + dw, gx1 + gw) - max(dx1, gx1))
    intersection_height = max(0.0, min(dy1 + dh, gy1 + gh) - max(dy1, gy1))
    intersection = intersection_width * intersection_height
    detection_area = max(0.0, dw) * max(0.0, dh)
    if crowd:
        return intersection / detection_area if detection_area else 0.0
    ground_truth_area = max(0.0, gw) * max(0.0, gh)
    union = detection_area + ground_truth_area - intersection
    return intersection / union if union else 0.0


def match_category_predictions(
    predictions: list[dict[str, int | float | list[float]]],
    annotations: list[dict[str, object]],
    category_id: int,
    iou_threshold: float = 0.5,
) -> tuple[set[int], set[int], list[dict[str, object]]]:
    """Return matched prediction indices, false-positive indices, and missed annotations."""
    ground_truth = [
        annotation
        for annotation in annotations
        if int(annotation["category_id"]) == category_id
        and not annotation.get("ignore", 0)
        and not annotation.get("iscrowd", 0)
    ]
    crowd_boxes = [
        [float(value) for value in annotation["bbox"]]
        for annotation in annotations
        if int(annotation["category_id"]) == category_id
        and (annotation.get("ignore", 0) or annotation.get("iscrowd", 0))
    ]
    matched_ground_truth = [False] * len(ground_truth)
    matched_predictions: set[int] = set()
    false_positives: set[int] = set()
    ordered_predictions = sorted(
        (
            (index, prediction)
            for index, prediction in enumerate(predictions)
            if int(prediction["category_id"]) == category_id
        ),
        key=lambda item: float(item[1]["score"]),
        reverse=True,
    )

    for prediction_index, prediction in ordered_predictions:
        detection_box = [float(value) for value in prediction["bbox"]]
        best_index = -1
        best_iou = iou_threshold
        for index, annotation in enumerate(ground_truth):
            if matched_ground_truth[index]:
                continue
            ground_truth_box = [float(value) for value in annotation["bbox"]]
            overlap = bbox_iou_xywh(detection_box, ground_truth_box)
            if overlap >= best_iou:
                best_index = index
                best_iou = overlap

        if best_index >= 0:
            matched_ground_truth[best_index] = True
            matched_predictions.add(prediction_index)
        elif not any(
            bbox_iou_xywh(detection_box, crowd_box, crowd=True) >= iou_threshold
            for crowd_box in crowd_boxes
        ):
            false_positives.add(prediction_index)

    missed_annotations = [
        annotation
        for index, annotation in enumerate(ground_truth)
        if not matched_ground_truth[index]
    ]
    return matched_predictions, false_positives, missed_annotations


def calculate_per_class_precision_recall(
    coco: COCO,
    predictions: list[dict[str, int | float | list[float]]],
    image_ids: list[int],
    category_ids: list[int],
    category_names: dict[int, str],
    iou_threshold: float = 0.5,
) -> dict[str, dict[str, int | float | None]]:
    """Measure one-to-one class matches for predictions surviving --conf/NMS."""
    metrics: dict[str, dict[str, int | float | None]] = {}
    predictions_by_image_category: dict[
        tuple[int, int],
        list[dict[str, int | float | list[float]]],
    ] = {}
    for prediction in predictions:
        key = (int(prediction["image_id"]), int(prediction["category_id"]))
        predictions_by_image_category.setdefault(key, []).append(prediction)

    for category_id in category_ids:
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        ground_truth_count = 0

        for image_id in image_ids:
            annotations = coco.loadAnns(
                coco.getAnnIds(imgIds=[image_id], catIds=[category_id])
            )
            image_predictions = sorted(
                predictions_by_image_category.get((image_id, category_id), []),
                key=lambda prediction: float(prediction["score"]),
                reverse=True,
            )
            matched, unmatched, missed = match_category_predictions(
                image_predictions,
                annotations,
                category_id,
                iou_threshold,
            )
            true_positives += len(matched)
            false_positives += len(unmatched)
            false_negatives += len(missed)
            ground_truth_count += len(matched) + len(missed)

        prediction_count = true_positives + false_positives
        class_name = category_names[category_id]
        if class_name == "rso":
            class_name = "RSO"
        precision: float | None = None
        if prediction_count:
            precision = true_positives / prediction_count
        elif ground_truth_count:
            precision = 0.0
        recall = true_positives / ground_truth_count if ground_truth_count else None
        metrics[class_name] = {
            "precision_iou50": precision,
            "recall_iou50": recall,
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
        }
    return metrics


def peak_process_rss_bytes(process: psutil.Process) -> int:
    memory_info = process.memory_info()
    return int(getattr(memory_info, "peak_wset", memory_info.rss))


def load_visualization_background(
    input_image: np.ndarray,
    image_info: dict[str, object],
    image_dir: Path,
    dust_root: Path,
    frame_source: str = "auto",
) -> np.ndarray:
    second_frame = image_info.get("second_frame")
    if frame_source == "input" or (frame_source == "auto" and second_frame is None):
        return input_image.copy()
    if not isinstance(second_frame, str) or not second_frame:
        raise ValueError(
            "--visualization-frame second requires a COCO image with second_frame metadata"
        )

    source_path = image_dir / second_frame
    if not source_path.is_file():
        source_path = image_dir / Path(second_frame).name
    if not source_path.is_file():
        session = image_info.get("session")
        if not isinstance(session, str) or "__" not in session:
            raise FileNotFoundError(
                f"Could not locate second frame {second_frame} in {image_dir}"
            )
        set_name, session_name = session.split("__", 1)
        source_name = Path(second_frame).name
        prefix = f"{session}__"
        if source_name.startswith(prefix):
            source_name = source_name[len(prefix):]
        source_path = dust_root / set_name / session_name / "Images" / source_name

    source_image = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
    if source_image is None:
        raise FileNotFoundError(f"Could not read second source frame: {source_path}")
    if source_image.shape[:2] != input_image.shape[:2]:
        raise ValueError(
            f"Second source frame dimensions {source_image.shape[:2]} do not match "
            f"model input image dimensions {input_image.shape[:2]}: {source_path}"
        )
    if source_image.ndim == 2:
        return cv2.cvtColor(source_image, cv2.COLOR_GRAY2BGR)
    if source_image.shape[2] == 4:
        return cv2.cvtColor(source_image, cv2.COLOR_BGRA2BGR)
    return source_image


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    if args.size <= 0 or args.size % 32:
        raise ValueError("--size must be a positive multiple of 32")
    process = psutil.Process()
    peak_host_rss = peak_process_rss_bytes(process)
    annotation_file = args.dataset / "annotations" / f"instances_{args.split}.json"
    image_dir = args.dataset / args.split
    if not image_dir.is_dir():
        legacy_image_dir = args.dataset / "images" / args.split
        if legacy_image_dir.is_dir():
            image_dir = legacy_image_dir
    coco = COCO(str(annotation_file))
    category_ids = sorted(coco.getCatIds())
    if not category_ids:
        raise ValueError(f"No object categories found in {annotation_file}")
    model, exp, device = load_model(args, num_classes=len(category_ids))
    transform = ValTransform(legacy=False)
    image_ids = coco.getImgIds()
    predictions: list[dict[str, int | float | list[float]]] = []
    latencies: list[float] = []
    use_cuda = device.type == "cuda"
    category_names = {
        int(category["id"]): str(category["name"]).lower()
        for category in coco.loadCats(category_ids)
    }
    peak_host_rss = max(peak_host_rss, peak_process_rss_bytes(process))
    visualization_dir = args.visualization_dir
    if args.visualize:
        visualization_dir = visualization_dir or Path.cwd() / "example" / args.split
        visualization_dir.mkdir(parents=True, exist_ok=True)

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)

    for index, image_id in enumerate(image_ids):
        image_info = coco.loadImgs([image_id])[0]
        image = cv2.imread(str(image_dir / image_info["file_name"]), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(image_dir / image_info["file_name"])
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        display_image = None
        if args.visualize:
            display_image = load_visualization_background(
                image,
                image_info,
                image_dir,
                getattr(args, "dust_root", Path(__file__).resolve().parent.parent / "DUST"),
                getattr(args, "visualization_frame", "auto"),
            )
        image_predictions: list[dict[str, int | float | list[float]]] = []
        transformed_image, _ = transform(image, None, exp.test_size)
        tensor = torch.from_numpy(transformed_image).unsqueeze(0).float().to(device)
        peak_host_rss = max(peak_host_rss, peak_process_rss_bytes(process))

        with torch.inference_mode():
            if index < args.warmup:
                output = model(tensor)
                if use_cuda:
                    torch.cuda.synchronize(device)
            else:
                if use_cuda:
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                output = model(tensor)
                if use_cuda:
                    torch.cuda.synchronize(device)
                latencies.append((time.perf_counter() - start) * 1000)
            detections = postprocess(output, exp.num_classes, args.conf, args.nms)[0]
        peak_host_rss = max(peak_host_rss, peak_process_rss_bytes(process))

        if detections is not None:
            detections = detections.detach().cpu().numpy()
            scale = min(exp.test_size[0] / image_info["height"], exp.test_size[1] / image_info["width"])
            boxes = detections[:, :4] / scale
            scores = detections[:, 4] * detections[:, 5]
            for box, score, class_id in zip(boxes, scores, detections[:, 6].astype(int)):
                if class_id >= len(category_ids):
                    raise ValueError(f"Model class index {class_id} has no COCO category")
                x1, y1, x2, y2 = box
                category_id = category_ids[class_id]
                prediction = {
                    "image_id": int(image_id),
                    "category_id": int(category_id),
                    "bbox": [
                        float(x1),
                        float(y1),
                        float(x2 - x1),
                        float(y2 - y1),
                    ],
                    "score": float(score),
                }
                predictions.append(prediction)
                image_predictions.append(prediction)

        if display_image is not None and visualization_dir is not None:
            annotations = coco.loadAnns(coco.getAnnIds(imgIds=[image_id]))
            matched_prediction_indices: set[int] = set()
            false_positive_indices: set[int] = set()
            missed_annotations: list[dict[str, object]] = []
            for category_id in category_ids:
                category_matches, category_false_positives, category_missed = (
                    match_category_predictions(image_predictions, annotations, category_id)
                )
                matched_prediction_indices.update(category_matches)
                false_positive_indices.update(category_false_positives)
                missed_annotations.extend(category_missed)

            def class_label(category_id: int) -> str:
                class_name = category_names[category_id]
                return "RSO" if class_name == "rso" else class_name

            def draw_prediction(
                target: cv2.typing.MatLike,
                prediction: dict[str, int | float | list[float]],
                label: str,
                color: tuple[int, int, int],
                as_x: bool = False,
            ) -> None:
                x, y, box_width, box_height = (
                    float(value) for value in prediction["bbox"]
                )
                if as_x:
                    draw_x_label(
                        target,
                        (
                            round(x + box_width / 2),
                            round(y + box_height / 2),
                        ),
                        label,
                        color,
                    )
                else:
                    draw_box_label(
                        target,
                        (
                            max(0, round(x)),
                            max(0, round(y)),
                            min(image_info["width"] - 1, round(x + box_width)),
                            min(image_info["height"] - 1, round(y + box_height)),
                        ),
                        label,
                        color,
                    )

            if getattr(args, "visualization_mode", "combined") == "split":
                annotation_image = display_image.copy()
                correct_image = display_image.copy()
                error_image = display_image.copy()
                for annotation in annotations:
                    category_id = int(annotation["category_id"])
                    if category_id not in category_names:
                        continue
                    class_name = class_label(category_id)
                    color = CLASS_COLORS[0] if class_name == "star" else CLASS_COLORS[1]
                    x, y, box_width, box_height = (
                        float(value) for value in annotation["bbox"]
                    )
                    draw_box_label(
                        annotation_image,
                        (
                            max(0, round(x)),
                            max(0, round(y)),
                            min(image_info["width"] - 1, round(x + box_width)),
                            min(image_info["height"] - 1, round(y + box_height)),
                        ),
                        class_name,
                        color,
                    )

                for prediction_index, prediction in enumerate(image_predictions):
                    category_id = int(prediction["category_id"])
                    class_name = class_label(category_id)
                    color = CLASS_COLORS[0] if class_name == "star" else CLASS_COLORS[1]
                    if prediction_index in matched_prediction_indices:
                        draw_prediction(correct_image, prediction, class_name, color)
                    elif prediction_index in false_positive_indices:
                        draw_prediction(
                            error_image,
                            prediction,
                            f"X {class_name}",
                            color,
                            as_x=True,
                        )

                for annotation in missed_annotations:
                    category_id = int(annotation["category_id"])
                    class_name = class_label(category_id)
                    x, y, box_width, box_height = (
                        float(value) for value in annotation["bbox"]
                    )
                    draw_box_label(
                        error_image,
                        (
                            max(0, round(x)),
                            max(0, round(y)),
                            min(image_info["width"] - 1, round(x + box_width)),
                            min(image_info["height"] - 1, round(y + box_height)),
                        ),
                        f"missed {class_name}",
                        (0, 0, 255),
                    )

                output_name = Path(image_info["file_name"]).name
                split_images = {
                    "annotations": annotation_image,
                    "correct_detections": correct_image,
                    "false_and_missed": error_image,
                }
                for directory_name, output in split_images.items():
                    output_directory = visualization_dir / directory_name
                    output_directory.mkdir(parents=True, exist_ok=True)
                    output_image = output_directory / output_name
                    if not cv2.imwrite(str(output_image), output):
                        raise OSError(f"Could not write visualization: {output_image}")
            else:
                for prediction_index, prediction in enumerate(image_predictions):
                    category_id = int(prediction["category_id"])
                    class_name = class_label(category_id)
                    color = CLASS_COLORS[0] if class_name == "star" else CLASS_COLORS[1]
                    draw_prediction(
                        display_image,
                        prediction,
                        f"X {class_name}"
                        if prediction_index in false_positive_indices
                        else class_name,
                        color,
                        as_x=prediction_index in false_positive_indices,
                    )

                for annotation in missed_annotations:
                    category_id = int(annotation["category_id"])
                    class_name = class_label(category_id)
                    x, y, box_width, box_height = (
                        float(value) for value in annotation["bbox"]
                    )
                    draw_box_label(
                        display_image,
                        (
                            max(0, round(x)),
                            max(0, round(y)),
                            min(image_info["width"] - 1, round(x + box_width)),
                            min(image_info["height"] - 1, round(y + box_height)),
                        ),
                        f"missed {class_name}",
                        (0, 0, 255),
                    )

                output_image = visualization_dir / Path(image_info["file_name"]).name
                if not cv2.imwrite(str(output_image), display_image):
                    raise OSError(f"Could not write visualization: {output_image}")

    if not latencies:
        raise ValueError("--warmup must be smaller than the validation image count")
    result: dict[str, object] = {
        "device": str(device),
        "variant": args.variant,
        "input_size": f"{args.size}x{args.size}",
        "parameters": float(sum(parameter.numel() for parameter in model.parameters())),
        "parameter_mb_fp32": float(
            sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()) / 1024**2
        ),
        "images_evaluated": float(len(image_ids)),
        "latency_ms_mean": float(np.mean(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "throughput_fps": float(1000 / np.mean(latencies)),
    }
    if use_cuda:
        result["peak_cuda_memory_mb"] = float(torch.cuda.max_memory_allocated(device) / 1024**2)

    prediction_file = args.dataset / f"predictions_{args.split}.json"
    prediction_file.write_text(json.dumps(predictions))
    if predictions:
        coco_results = coco.loadRes(str(prediction_file))
    else:
        coco_results = COCO()
        coco_results.dataset = {
            "images": coco.dataset["images"],
            "categories": coco.dataset["categories"],
            "annotations": [],
        }
        coco_results.createIndex()
    evaluator = COCOeval(coco, coco_results, "bbox")
    evaluator.params.imgIds = image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    result["map50_95"] = float(evaluator.stats[0])
    result["map50"] = float(evaluator.stats[1])
    result["recall_100"] = float(evaluator.stats[8])
    result["precision_recall_operating_point"] = {
        "confidence_threshold": float(args.conf),
        "iou_threshold": 0.5,
    }
    result["per_class_precision_recall"] = calculate_per_class_precision_recall(
        coco,
        predictions,
        image_ids,
        category_ids,
        category_names,
    )
    peak_host_rss = max(peak_host_rss, peak_process_rss_bytes(process))
    result["peak_host_ram_mb"] = float(peak_host_rss / 1024**2)
    if not use_cuda:
        result["peak_process_memory_mb"] = result["peak_host_ram_mb"]
    if args.visualize and visualization_dir is not None:
        result["visualization_dir"] = str(visualization_dir.resolve())
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def predict_pair(args: argparse.Namespace) -> dict[str, object]:
    """Run a two-frame Star/RSO prediction on one sequential image pair."""
    for image_path in (args.first_image, args.second_image):
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

    image = compose_pair_paths(
        args.first_image,
        args.second_image,
        args.third_channel,
        args.gain,
    )
    class_names = (
        ("star", "RSO")
        if args.target_class == "all"
        else (("star",) if args.target_class == "star" else ("RSO",))
    )
    height, width = image.shape[:2]
    model_args = argparse.Namespace(
        exp_file=None,
        variant=args.variant,
        checkpoint=args.checkpoint,
        device=args.device,
        conf=args.conf,
        nms=args.nms,
        size=args.size,
        num_classes=len(class_names),
    )
    model, exp, device = load_model(model_args)
    transformed_image, _ = ValTransform(legacy=False)(image, None, exp.test_size)
    tensor = torch.from_numpy(transformed_image).unsqueeze(0).float().to(device)
    with torch.inference_mode():
        output = model(tensor)
        detections = postprocess(output, exp.num_classes, args.conf, args.nms)[0]

    results: list[dict[str, object]] = []
    if detections is not None:
        detections = detections.detach().cpu().numpy()
        scale = min(exp.test_size[0] / height, exp.test_size[1] / width)
        for detection in detections:
            class_id = int(detection[6])
            if class_id >= len(class_names):
                raise ValueError(f"Unsupported model class index: {class_id}")
            x1, y1, x2, y2 = detection[:4] / scale
            results.append({
                "class": class_names[class_id],
                "confidence": float(detection[4] * detection[5]),
                "bbox": [
                    max(0.0, float(x1)),
                    max(0.0, float(y1)),
                    min(float(width), float(x2)),
                    min(float(height), float(y2)),
                ],
            })

    result: dict[str, object] = {
        "variant": args.variant,
        "first_image": str(args.first_image),
        "second_image": str(args.second_image),
        "channels": {
            "R": "first_image",
            "G": "second_image",
            "B": (
                "absolute_pixel_difference"
                if args.third_channel == "delta"
                else "second_image"
            ),
        },
        "third_channel": args.third_channel,
        "third_channel_gain": args.gain,
        "target_class": args.target_class,
        "bbox_format": "xyxy",
        "detections": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    evaluate(parse_args())
