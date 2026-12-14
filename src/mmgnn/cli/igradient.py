#!/usr/bin/env python3

import argparse
import coloredlogs
import json
import logging
from pathlib import Path

import torch

from mmgnn.explain.gradients import run_igradient
from mmgnn.explain.utils import load_subject_ids, prepare_graphs_for_explanation
from mmgnn.utils.utils import (
    get_dataset_config_help,
    get_model_config_help,
    resolve_normalization_dir,
)

LOGGER = logging.getLogger(__name__)


def argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate integrated gradients for given subjects for a given embedding dimension."
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--dataset_config",
        type=str,
        required=True,
        help="Path to the dataset configuration JSON file.\n%s" % get_dataset_config_help(),
    )
    parser.add_argument(
        "--model_config",
        type=str,
        required=True,
        help="Path to the GAE configuration JSON file.\n%s" % get_model_config_help(),
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the saved GAE checkpoint (.pt file).",
    )
    parser.add_argument(
        "--subjects_file",
        type=str,
        required=True,
        help="Path to a text file listing subject IDs to calculate integrated gradients for (one per line).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where integrated gradients will be saved.",
    )
    parser.add_argument(
        "--dimensions",
        type=str,
        nargs="+",
        required=True,
        help=(
            "List of embedding dimensions to calculate integrated gradients for."
        )
    )
    parser.add_argument(
        "--ig_steps",
        type=int,
        default=32,
        help=(
            "Number of steps to use for integrated gradients."
        )
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help=(
            "Directory containing normalization_stats.json. "
            "If omitted and normalization is enabled, the directory next to the "
            "checkpoint or its parent is used when that file is present; otherwise "
            "the training run directory (two levels above the checkpoint) is used."
        ),
    )
    parser.add_argument(
        "--refit_normalizer",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, will refit the normalizer on the current subjects.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="If set, will print detailed IGradient progress.",
    )
    return parser


def _parse_dimensions(raw: list[str]) -> list[int]:
    tokens: list[str] = []
    for item in raw:
        tokens.extend(part.strip() for part in item.split(",") if part.strip())
    if not tokens:
        raise ValueError("Unable to parse dimensions from input, please use --dimensions 1,2,3,...")
    dims = [int(token) for token in tokens]
    if any(d < 0 for d in dims):
        raise ValueError("Dimensions must be non-negative")
    return dims


def main() -> None:
    parser = argparser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
        coloredlogs.install(level=logging.INFO)

    if args.ig_steps < 2:
        raise ValueError("Integrated gradients steps must be at least 2")

    with Path(args.dataset_config).open("r", encoding="utf-8") as f:
        dataset_config = json.load(f)
    with Path(args.model_config).open("r", encoding="utf-8") as f:
        model_config = json.load(f)

    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    subjects_file = Path(args.subjects_file)
    if not subjects_file.exists():
        raise FileNotFoundError(f"Subjects file not found: {subjects_file}")

    output_dir = Path(args.output_dir)
    dimensions = _parse_dimensions(args.dimensions)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_config.get("normalize_data", True):
        checkpoint_dir = resolve_normalization_dir(checkpoint_path, args.checkpoint_dir)
    else:
        checkpoint_dir = (
            Path(args.checkpoint_dir)
            if args.checkpoint_dir is not None
            else checkpoint_path.parent.parent
        )

    subject_ids = load_subject_ids(subjects_file)
    LOGGER.info("Loaded %d subject IDs from %s", len(subject_ids), subjects_file)

    # Load the graphs
    LOGGER.info("Preparing graphs for IGradient analysis.")
    dataset_kwargs, validated_model_config, graphs = prepare_graphs_for_explanation(
        dataset_config=dataset_config,
        model_config=model_config,
        checkpoint_dir=checkpoint_dir,
        subject_ids=subject_ids,
        refit_normalizer=bool(args.refit_normalizer),
    )

    with open(output_dir / "dataset_config.json", "w", encoding="utf-8") as f:
        json.dump(dataset_kwargs, f, indent=4)
    with open(output_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(validated_model_config, f, indent=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(output_dir / "igradient_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "dimensions": dimensions,
            "ig_steps": int(args.ig_steps),
            "refit_normalizer": bool(args.refit_normalizer),
            "subjects_file": str(subjects_file),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_dir": str(checkpoint_dir),
            "num_subjects": len(subject_ids),
        }, f, indent=4)

    # Run the IGradient analysis
    LOGGER.info("Running IGradient analysis.")
    summaries, metadata = run_igradient(
        graphs=graphs,
        checkpoint_path=checkpoint_path,
        validated_model_config=validated_model_config,
        dimensions=dimensions,
        output_dir=output_dir,
        ig_steps=args.ig_steps,
        device=device,
        average_over_targets=True
    )
    LOGGER.info("Saved integrated gradients for %d subjects (%d dimensions) to %s",
                len(subject_ids), len(dimensions), output_dir)


if __name__ == "__main__":
    main()
