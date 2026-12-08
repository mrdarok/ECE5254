"""Export validation metrics and logged training losses for epoch checkpoints."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


FLOAT_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
CHECKPOINT_PATTERN = re.compile(r"^epoch_(\d+)_ckpt\.pth$")
START_EPOCH_PATTERN = re.compile(r"---> start train epoch(\d+)")
ITERATION_EPOCH_PATTERN = re.compile(r"\bepoch:\s*(\d+)/\d+")
LOSS_NAMES = ("total_loss", "iou_loss", "l1_loss", "conf_loss", "cls_loss")
LOSS_PATTERNS = {
    name: re.compile(rf"\b{name}:\s*({FLOAT_PATTERN})")
    for name in LOSS_NAMES
}
AP50_PATTERN = re.compile(
    rf"Average Precision\s+\(AP\)\s+@\[\s*IoU=0\.50\s+\|\s*"
    rf"area=\s*all\s*\|\s*maxDets=100\s*\]\s*=\s*({FLOAT_PATTERN})"
)
RECALL_100_PATTERN = re.compile(
    rf"Average Recall\s+\(AR\)\s+@\[\s*IoU=0\.50:0\.95\s+\|\s*"
    rf"area=\s*all\s*\|\s*maxDets=\s*100\s*\]\s*=\s*({FLOAT_PATTERN})"
)


def parse_training_log(
    log_path: Path,
) -> tuple[dict[int, dict[str, float]], dict[int, list[dict[str, float]]]]:
    """Read AP50/AR100 validation results and logged loss samples by epoch."""
    metrics_by_epoch: dict[int, dict[str, float]] = {}
    losses_by_epoch: dict[int, list[dict[str, float]]] = {}
    current_epoch: int | None = None

    with log_path.open(encoding="utf-8", errors="replace") as log_file:
        for line_number, line in enumerate(log_file, start=1):
            start_match = START_EPOCH_PATTERN.search(line)
            if start_match:
                current_epoch = int(start_match.group(1))

            iteration_match = ITERATION_EPOCH_PATTERN.search(line)
            if iteration_match and "total_loss:" in line:
                current_epoch = int(iteration_match.group(1))
                losses: dict[str, float] = {}
                for name, pattern in LOSS_PATTERNS.items():
                    match = pattern.search(line)
                    if not match:
                        raise ValueError(
                            f"{log_path}:{line_number}: missing {name} in training log"
                        )
                    losses[name] = float(match.group(1))
                losses_by_epoch.setdefault(current_epoch, []).append(losses)

            if current_epoch is None:
                continue

            ap50_match = AP50_PATTERN.search(line)
            if ap50_match:
                metrics_by_epoch.setdefault(current_epoch, {})["ap50"] = float(
                    ap50_match.group(1)
                )

            recall_match = RECALL_100_PATTERN.search(line)
            if recall_match:
                metrics_by_epoch.setdefault(current_epoch, {})["recall_100"] = float(
                    recall_match.group(1)
                )

    return metrics_by_epoch, losses_by_epoch


def export_metrics(directory: Path, output_path: Path | None = None) -> Path:
    """Write one CSV row per epoch checkpoint in *directory*."""
    if not directory.is_dir():
        raise NotADirectoryError(f"Checkpoint directory does not exist: {directory}")

    checkpoints: dict[int, Path] = {}
    for path in directory.iterdir():
        match = CHECKPOINT_PATTERN.fullmatch(path.name)
        if match and path.is_file():
            checkpoints[int(match.group(1))] = path
    if not checkpoints:
        raise FileNotFoundError(
            f"No epoch_*_ckpt.pth files found in {directory}"
        )

    log_path = directory / "train_log.txt"
    if not log_path.is_file():
        raise FileNotFoundError(
            f"Expected training log alongside checkpoints: {log_path}"
        )

    metrics_by_epoch, losses_by_epoch = parse_training_log(log_path)
    rows: list[dict[str, int | float | str]] = []
    for epoch in sorted(checkpoints):
        metrics = metrics_by_epoch.get(epoch, {})
        losses = losses_by_epoch.get(epoch, [])
        missing_metrics = [
            name for name in ("ap50", "recall_100") if name not in metrics
        ]
        if missing_metrics:
            print(
                f"Warning: missing {', '.join(missing_metrics)} for epoch {epoch}; "
                "writing NA",
                file=sys.stderr,
            )
        if not losses:
            print(
                f"Warning: no logged training losses for epoch {epoch}; writing NA",
                file=sys.stderr,
            )

        row: dict[str, int | float | str] = {
            "epoch": epoch,
            "ap50": metrics.get("ap50", "NA"),
            "recall_100": metrics.get("recall_100", "NA"),
        }
        for name in LOSS_NAMES:
            row[f"mean_{name}"] = (
                sum(sample[name] for sample in losses) / len(losses)
                if losses
                else "NA"
            )
        rows.append(row)

    destination = output_path or directory / "epoch_metrics.csv"
    columns = [
        "epoch",
        "ap50",
        "recall_100",
        *(f"mean_{name}" for name in LOSS_NAMES),
    ]
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export AP50, recall@100, and per-epoch mean logged losses for "
            "epoch_*_ckpt.pth checkpoints."
        )
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Directory containing epoch_*_ckpt.pth files and train_log.txt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path (default: <directory>/epoch_metrics.csv)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = export_metrics(args.directory, args.output)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
