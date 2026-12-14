#!/usr/bin/env python3
"""Compute the uncertainties of a trained VGAE checkpoint for a set of subjects."""

import argparse
import coloredlogs
import json
import logging
from pathlib import Path

import numpy as np
import torch

from mmgnn.data import BrainGraphDataset, NormalizationStats
from mmgnn.inference.uncertainty import estimate_uncertainties
from mmgnn.models.utils import build_encoder, build_model
from mmgnn.training.features import FeatureSelector
from mmgnn.utils.utils import (
    get_dataset_config_help,
    get_model_config_help,
    infer_gae_presence_decoder_type,
    overlay_checkpoint_architecture,
    resolve_normalization_dir,
    validate_dataset_config,
    validate_model_config,
)
from mmgnn.explain.utils import select_graphs


LOGGER = logging.getLogger(__name__)


def argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute the uncertainties of a trained VGAE checkpoint.",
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
        help=(
            "Path to the GAE configuration JSON file. "
            "\nNote: for uncertainty estimation, this config must include `node_feature_keys` and `edge_feature_keys`."
            "\n%s"
            % get_model_config_help()
        ),
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the saved VGAE checkpoint (.pt file).",
    )
    parser.add_argument(
        "--subjects_file",
        type=str,
        required=True,
        help="Path to a text file listing subject IDs to estimate uncertainties for (one per line).",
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
        "--output_dir",
        type=str,
        required=True,
        help="Directory where uncertainty outputs will be saved.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=50,
        help=(
            "Number of samples to draw for uncertainty estimation during Monte Carlo dropout sampling."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="If set, will print detailed uncertainty estimation progress.",
    )
    return parser


def main() -> None:
    parser = argparser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
        coloredlogs.install(level=logging.INFO)

    with Path(args.dataset_config).open("r", encoding="utf-8") as f:
        dataset_config = json.load(f)
    with Path(args.model_config).open("r", encoding="utf-8") as f:
        model_config = json.load(f)

    dataset_kwargs = validate_dataset_config(dataset_config)
    model_config = validate_model_config(model_config)

    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    subjects_file = Path(args.subjects_file)
    if not subjects_file.exists():
        raise FileNotFoundError(f"Subjects file not found: {subjects_file}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(subjects_file, "r", encoding="utf-8") as f:
        subject_ids = [line.strip() for line in f if line.strip()]
    if not subject_ids:
        raise ValueError(f"No subject IDs found in {subjects_file}")
    LOGGER.info("Loaded %d subject IDs from %s", len(subject_ids), subjects_file)

    if args.num_samples < 2:
        raise ValueError("Number of drawn samples must be at least 2 for uncertainty estimation")

    with open(output_dir / "dataset_config.json", "w", encoding="utf-8") as f:
        json.dump(dataset_kwargs, f, indent=4)
    with open(output_dir / "model_config.json", "w", encoding="utf-8") as f:
        json.dump(model_config, f, indent=4)

    LOGGER.info("Loading the dataset...")
    dataset = BrainGraphDataset(**dataset_kwargs)

    feature_selector = FeatureSelector(
        dataset=dataset,
        node_feature_keys=model_config["node_feature_keys"],
        edge_feature_keys=model_config.get("edge_feature_keys"),
    )
    dataset = feature_selector.subset_dataset()

    graphs = select_graphs(dataset, subject_ids)
    normalizer = None
    if model_config["normalize_data"]:
        if args.refit_normalizer:
            LOGGER.info("Refitting normalization statistics on current subjects.")
            normalizer = NormalizationStats().fit(
                graphs,
                normalize_nodes=model_config["normalize_nodes"],
                normalize_edges=model_config["normalize_edges"],
                normalize_edge_weights=model_config["normalize_edge_weights"]
            )
            graphs = [normalizer.transform(graph) for graph in graphs]
            normalizer.save(output_dir / "normalization_stats.json")
        else:
            checkpoint_dir = resolve_normalization_dir(checkpoint_path, args.checkpoint_dir)
            normalizer_path = checkpoint_dir / "normalization_stats.json"
            normalizer = NormalizationStats.load(normalizer_path)
            graphs = [normalizer.transform(graph) for graph in graphs]
            LOGGER.info("Applied normalization statistics from %s", normalizer_path)

    resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the model from the checkpoint.
    sample_graph = graphs[0]
    num_node_features = sample_graph.x.size(-1)
    sample_edge_attr = getattr(sample_graph, "edge_attr", None)
    num_edge_features = sample_edge_attr.size(-1) if sample_edge_attr is not None else 0

    inferred_presence_decoder_type = infer_gae_presence_decoder_type(checkpoint_path, device=resolved_device)

    checkpoint = torch.load(checkpoint_path, map_location=resolved_device, weights_only=False)
    gae_model_config = overlay_checkpoint_architecture(
        model_config,
        checkpoint.get("model_config") if isinstance(checkpoint.get("model_config"), dict) else None,
    )
    gae_model_config["edge_presence_decoder_type"] = inferred_presence_decoder_type

    # Some sanity checks that model is a VGAE
    if gae_model_config["model_type"] != "vgae":
        raise ValueError("Model type must be vgae for uncertainty estimation")
    if float(gae_model_config["dropout"]) <= 0:
        raise ValueError("Dropout must be > 0 for uncertainty estimation")

    encoder = build_encoder(
        num_node_features=num_node_features,
        num_edge_features=num_edge_features,
        model_config=gae_model_config,
    )
    model = build_model(
        encoder=encoder,
        num_node_features=num_node_features,
        num_edge_features=num_edge_features,
        model_config=gae_model_config,
    ).to(resolved_device)

    model.load_state_dict(checkpoint["model_state_dict"])
    LOGGER.info("Loaded checkpoint from %s", checkpoint_path)

    # Compute the uncertainties.
    epistemic_by_sub, aleatoric_by_sub, sub_ids = estimate_uncertainties(
        model=model,
        graphs=graphs,
        device=resolved_device,
        batch_size=model_config["batch_size"],
        num_samples=args.num_samples
    )

    # Save the subject IDs used for uncertainty estimation.
    with open(output_dir / "subject_ids.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sub_ids))

    # Save the uncertainties.
    for sub_id in sub_ids:
        sub_dir = output_dir / "subjects" / sub_id
        sub_dir.mkdir(parents=True, exist_ok=True)
        ep = epistemic_by_sub[sub_id]
        al = aleatoric_by_sub[sub_id]
        assert ep.shape == al.shape, "Epistemic and aleatoric uncertainties must have the same shape"
        np.save(sub_dir / "epistemic.npy", ep)
        np.save(sub_dir / "aleatoric.npy", al)

        summary = {
            "subject_id": sub_id,
            "node_embedding_shape": ep.shape,
            "num_nodes": int(ep.shape[0]),
            "embedding_dim": int(ep.shape[1]) if ep.ndim == 2 else 0,
            "has_uncertainty": True,
            "epistemic_shape": list(ep.shape),
            "aleatoric_shape": list(al.shape),
        }
        with open(sub_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4)

    ep_m = np.stack([epistemic_by_sub[sub_id] for sub_id in sub_ids], axis=0).mean(axis=0)
    al_m = np.stack([aleatoric_by_sub[sub_id] for sub_id in sub_ids], axis=0).mean(axis=0)
    np.save(output_dir / "epistemic_mean.npy", ep_m)
    np.save(output_dir / "aleatoric_mean.npy", al_m)

    summary = {
        "subject_ids": sub_ids,
        "epistemic_def": "Population variance of mu across encoder-dropout passes.",
        "aleatoric_def": "Mean of exp(logvar) across encoder-dropout passes.",
        "epistemic_mean_shape": list(ep_m.shape),
        "aleatoric_mean_shape": list(al_m.shape),
        "checkpoint_path": str(checkpoint_path),
        "subjects_file": str(subjects_file),
        "refit_normalizer": bool(args.refit_normalizer),
        "num_subjects": len(sub_ids),
        "num_samples": args.num_samples,
        "model_type": str(gae_model_config.get("model_type", "vgae")),
        "dropout": float(gae_model_config["dropout"]),
        "normalize_data": model_config["normalize_data"],
        "device": str(resolved_device),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    LOGGER.info("Saved uncertainty estimates for %d subjects (dim=%d) to %s",
        len(sub_ids),
        ep_m.shape[1],
        output_dir,
    )


if __name__ == "__main__":
    main()
