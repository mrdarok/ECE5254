"""Top-level YOLOX runner for S and Nano variants."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from evaluate import evaluate, predict_pair
from pair_input import SUPPORTED_GAINS


def write_experiment(
    dataset: Path,
    variant: str,
    output: Path,
    epochs: int,
    size: int,
    no_validation: bool = False,
) -> Path:
    training_annotations = json.loads(
        (dataset / "annotations" / "instances_train.json").read_text()
    )
    categories = training_annotations.get("categories", [])
    category_ids = sorted(int(category["id"]) for category in categories)
    if category_ids != list(range(len(category_ids))):
        raise ValueError(
            "Training categories must use contiguous IDs starting at 0"
        )
    if not category_ids:
        raise ValueError("Training annotations contain no categories")
    if not any(
        int(annotation["category_id"]) in category_ids
        for annotation in training_annotations.get("annotations", [])
    ):
        raise ValueError("Training annotations contain no labeled objects")

    base_module = "yolox_nano" if variant == "nano" else "yolox_s"
    output.mkdir(parents=True, exist_ok=True)
    exp_file = output / f"dust_{variant}.py"
    experiment_lines = [
        f"from yolox.exp.default.{base_module} import Exp as BaseExp",
        "",
        "class Exp(BaseExp):",
        "    def __init__(self):",
        "        super().__init__()",
        "        import yolox.layers",
        "        from pycocotools.cocoeval import COCOeval",
        "        yolox.layers.COCOeval_opt = COCOeval",
        f"        self.num_classes = {len(category_ids)}",
        f"        self.data_dir = r'{dataset.resolve()}'",
        "        self.train_ann = 'instances_train.json'",
        "        self.val_ann = 'instances_val.json'",
        "        self.test_ann = 'instances_test.json'",
        f"        self.input_size = ({size}, {size})",
        f"        self.test_size = ({size}, {size})",
        f"        self.max_epoch = {epochs}",
        f"        self.eval_interval = {epochs + 1 if no_validation else 1}",
        "        self.multiscale_range = 0",
        f"        self.random_size = ({size // 32}, {size // 32})",
        "        self.hsv_prob = 0.0",
        "        self.enable_mixup = False",
        f"        self.output_dir = r'{output.resolve()}'",
        "        self.exp_name = 'dust_" + variant + "'",
        "",
        "    def get_dataset(self, cache=False, cache_type='ram'):",
        "        from yolox.data import COCODataset, TrainTransform",
        "        return COCODataset(data_dir=self.data_dir,",
        "            json_file=self.train_ann, name='train',",
        "            img_size=self.input_size,",
        "            preproc=TrainTransform(max_labels=120, flip_prob=self.flip_prob,",
        "                                   hsv_prob=self.hsv_prob),",
        "            cache=cache, cache_type=cache_type)",
        "",
        "    def get_eval_dataset(self, **kwargs):",
        "        from yolox.data import COCODataset, ValTransform",
        "        return COCODataset(data_dir=self.data_dir,",
        "            json_file=self.val_ann, name='val',",
        "            img_size=self.test_size, preproc=ValTransform(legacy=False))",
        "",
    ]
    if no_validation:
        experiment_lines.extend(
            [
                "    def get_evaluator(self, batch_size, is_distributed, "
                "testdev=False, legacy=False):",
                "        return None",
                "",
                "    def get_trainer(self, args):",
                "        from yolox.core import Trainer",
                "        class TrainingOnlyTrainer(Trainer):",
                "            def before_epoch(self):",
                "                super().before_epoch()",
                "                self.exp.eval_interval = self.max_epoch + 1",
                "        return TrainingOnlyTrainer(self, args)",
                "",
            ]
        )
    exp_file.write_text("\n".join(experiment_lines))
    return exp_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("DUST YOLOX runner")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--variant", choices=("s", "nano"), required=True)
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument(
        "--no-validation",
        action="store_true",
        help="Skip validation and checkpoint selection during training.",
    )
    train.add_argument(
        "--size",
        type=int,
        default=256,
        help="Square YOLOX/YOLOX-Nano input resolution; use 640 or 768 for larger experiments.",
    )
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--devices", type=int, default=1)
    train.add_argument("--fp16", action="store_true")

    predict = subparsers.add_parser("predict")
    predict.add_argument("--variant", choices=("s", "nano"), required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--first-image", type=Path, required=True)
    predict.add_argument("--second-image", type=Path, required=True)
    predict.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    predict.add_argument("--conf", type=float, default=0.25)
    predict.add_argument("--nms", type=float, default=0.65)
    predict.add_argument("--size", type=int, default=256)
    predict.add_argument(
        "--third-channel",
        choices=("delta", "dupl"),
        default="delta",
        help="B channel: frame difference or duplicate second frame.",
    )
    predict.add_argument(
        "--gain",
        type=int,
        choices=SUPPORTED_GAINS,
        default=1,
        help="Integer gain applied to the B channel, saturating at 255.",
    )
    predict.add_argument(
        "--target-class",
        choices=("all", "star", "rso"),
        default="all",
        help="Class set the checkpoint was trained for; use star or rso for a single-class model.",
    )
    predict.add_argument("--output", type=Path, default=None)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--variant", choices=("s", "nano"), required=True)
    evaluate_parser.add_argument("--checkpoint", type=Path, required=True)
    evaluate_parser.add_argument("--dataset", type=Path, required=True)
    evaluate_parser.add_argument("--split", choices=("val", "test"), default="val")
    evaluate_parser.add_argument(
        "--dust-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "DUST",
    )
    evaluate_parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    evaluate_parser.add_argument("--size", type=int, default=256)
    evaluate_parser.add_argument("--conf", type=float, default=0.001)
    evaluate_parser.add_argument("--nms", type=float, default=0.65)
    evaluate_parser.add_argument("--warmup", type=int, default=10)
    evaluate_parser.add_argument("--visualize", action="store_true")
    evaluate_parser.add_argument("--visualization-dir", type=Path, default=None)
    evaluate_parser.add_argument(
        "--visualization-mode",
        choices=("combined", "split"),
        default="combined",
    )
    evaluate_parser.add_argument(
        "--visualization-frame",
        choices=("auto", "input", "second"),
        default="auto",
    )
    evaluate_parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def get_training_environment() -> dict[str, str]:
    environment = os.environ.copy()
    virtual_scripts = Path(__file__).resolve().parent / ".venv" / "Scripts"
    environment["PATH"] = str(virtual_scripts) + os.pathsep + environment.get("PATH", "")

    vs_dev_cmd = Path(
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional"
        r"\Common7\Tools\VsDevCmd.bat"
    )
    if not vs_dev_cmd.is_file():
        return environment

    command = [
        os.environ.get("COMSPEC", "cmd.exe"),
        "/d",
        "/s",
        "/c",
        f'call "{vs_dev_cmd}" -no_logo -arch=x64 -host_arch=x64 && set',
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )
    for line in completed.stdout.splitlines():
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name:
            environment[name] = value
    environment["PATH"] = str(virtual_scripts) + os.pathsep + environment.get("PATH", "")
    return environment


def main() -> None:
    args = parse_args()
    if args.command in ("train", "predict", "evaluate"):
        size = args.size
        if size <= 0 or size % 32:
            raise ValueError("--size must be a positive multiple of 32")
    if args.command == "train":
        exp_file = write_experiment(
            args.dataset,
            args.variant,
            args.output,
            args.epochs,
            args.size,
            no_validation=args.no_validation,
        )
        command = [
            sys.executable,
            "-m",
            "yolox.tools.train",
            "-f",
            str(exp_file),
            "-n",
            f"yolox-{args.variant}",
            "-b",
            str(args.batch_size),
            "-d",
            str(args.devices),
            "-expn",
            f"dust_{args.variant}",
            "-o",
        ]
        if args.fp16:
            command.append("--fp16")
        environment = os.environ.copy()
        virtual_scripts = Path(__file__).resolve().parent / ".venv" / "Scripts"
        environment["PATH"] = str(virtual_scripts) + os.pathsep + environment.get("PATH", "")
        raise SystemExit(
            subprocess.run(
                command,
                cwd=Path(__file__).resolve().parent,
                env=environment,
            ).returncode
        )

    if args.command == "predict":
        predict_pair(args)
        return

    evaluation_args = argparse.Namespace(
        exp_file=None,
        variant=args.variant,
        checkpoint=args.checkpoint,
        dataset=args.dataset,
        split=args.split,
        dust_root=args.dust_root,
        device=args.device,
        size=args.size,
        conf=args.conf,
        nms=args.nms,
        warmup=args.warmup,
        output=args.output,
        visualize=args.visualize,
        visualization_dir=args.visualization_dir,
        visualization_mode=args.visualization_mode,
        visualization_frame=args.visualization_frame,
    )
    evaluate(evaluation_args)


if __name__ == "__main__":
    main()
