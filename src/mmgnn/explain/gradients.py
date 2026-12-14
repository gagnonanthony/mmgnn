"""Code for computing integrated gradients on input features."""

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Any

from captum.attr import IntegratedGradients
import numpy as np
import pandas as pd
import torch
from torch_geometric.explain import Explainer, CaptumExplainer
from torch_geometric.data import Batch, Data
from tqdm import tqdm

from mmgnn.explain.latent_head import LatentDimMeanHead
from mmgnn.explain.utils import load_frozen_gae


def build_node_edge_explainer(
    *,
    latent_head: LatentDimMeanHead,
    ig_steps: int = 32
) -> Explainer:
    """Build a graph-level node/edge explainer for mean latent IG.

    Args:
        latent_head: Mean latent head (scalar graph score).
        ig_steps: The number of steps to use for integrated gradients.

    Returns:
        An explainer object that can be used to explain the model.
    """
    if ig_steps < 2:
        raise ValueError(f"Integrated gradients requires at least 2 steps, got {ig_steps}")
    return Explainer(
        model=latent_head,
        algorithm=CaptumExplainer("IntegratedGradients", n_steps=ig_steps),
        explanation_type="model",
        model_config={
            "mode": "regression",
            "task_level": "graph",
            "return_type": "raw"
        },
        node_mask_type="attributes",
        edge_mask_type="object"
    )


def attribute_nodes_and_edges(
    model: torch.nn.Module,
    graph: Data,
    *,
    dim: int,
    ig_steps: int = 32,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """
    Attribute node features and edge objects for one latent dimension.

    Uses a single IG call on mean_i z[i, dim], which matches averaging
    per-node IG maps (signed_mean_over_targets).

    Args:
        model: The model to explain.
        graph: The graph to explain.
        dim: The latent dimension to explain.
        ig_steps: The number of steps to use for integrated gradients.
        device: The device to use for the explainer.

    Returns:
        Dict with ``node_feature_ig`` ``[1, N, F]``, ``edge_object_ig`` ``[1, E]``,
        and ``dim`` (leading 1 keeps the saver target axis).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval() # Set to evaluation mode

    x = graph.x
    edge_index = graph.edge_index
    edge_attr = getattr(graph, "edge_attr", None)

    # Some validation checks
    if x is None or edge_index is None:
        raise ValueError("Graph must have node features and edge indices")
    if x.ndim != 2:
        raise ValueError(f"Node features must be 2D [N, F], got {tuple(x.shape)}")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(f"Edge index must be 2D [2, E], got {tuple(edge_index.shape)}")

    x = x.to(device)
    edge_index = edge_index.to(device)
    if edge_attr is not None:
        edge_attr = edge_attr.to(device)

    # GINE models expect edge attribtues
    if getattr(model.encoder, "edge_dim", None) not in (None, 0) and edge_attr is None:
        raise ValueError("GINE models expect edge attributes, but none were provided")

    # Build the head and explainer
    head = LatentDimMeanHead(model, dim=dim)
    explainer = build_node_edge_explainer(latent_head=head, ig_steps=ig_steps)

    # Set some sizes
    n_nodes = int(x.size(0))
    n_edges = int(edge_index.size(1))
    n_features = int(x.size(1))

    explanation = explainer(
        x,
        edge_index,
        edge_attr=edge_attr
    )
    node_mask = explanation.node_mask
    edge_mask = explanation.edge_mask

    if node_mask is None or edge_mask is None:
        raise RuntimeError("Explainer returned None masks for node or edge")

    # Removing accidental batch dimensions
    if node_mask.dim() == 3 and node_mask.size(0) == 1:
        node_mask = node_mask.squeeze(0)
    if edge_mask.dim() == 2 and edge_mask.size(0) == 1:
        edge_mask = edge_mask.squeeze(0).reshape(-1)
    if edge_mask.dim() > 1:
        edge_mask = edge_mask.reshape(-1)
    if tuple(node_mask.shape) != (n_nodes, n_features):
        raise RuntimeError(
            f"Node mask has unexpected shape {tuple(node_mask.shape)}, "
            f"expected ({n_nodes}, {n_features})"
        )
    if edge_mask.numel() != n_edges:
        raise RuntimeError(
            f"Edge mask has unexpected length {edge_mask.numel()}, expected {n_edges}"
        )

    # Unsqueeze target axis for saver compatibility (mean-over-targets is a no-op).
    node_feature_ig = node_mask.detach().cpu().unsqueeze(0)  # [1, N, F]
    edge_object_ig = edge_mask.detach().cpu().unsqueeze(0)   # [1, E]

    return {
        "node_feature_ig": node_feature_ig,
        "edge_object_ig": edge_object_ig,
        "dim": dim
    }


class _EdgeAttrCaptumModel(torch.nn.Module):
    """Captum wrapper: edge_attr in → mean latent score (scalar or per-step batch)."""

    def __init__(
        self,
        head: LatentDimMeanHead,
        x: torch.Tensor,
        edge_index: torch.Tensor
    ) -> None:
        super().__init__()
        self.head = head
        self.register_buffer("x", x.detach())
        self.register_buffer("edge_index", edge_index.detach())

    def forward(self, edge_attr: torch.Tensor) -> torch.Tensor:
        # Captum IG expands interpolations on dim 0 → [B, E, F_edge] (B often == n_steps).
        if edge_attr.dim() == 2:
            return self.head(self.x, self.edge_index, edge_attr=edge_attr)
        if edge_attr.dim() != 3:
            raise ValueError(
                f"Edge attributes must be [E, F_edge] or [B, E, F_edge], got {tuple(edge_attr.shape)}"
            )
        data_list = [
            Data(x=self.x, edge_index=self.edge_index, edge_attr=edge_attr[i])
            for i in range(edge_attr.size(0))
        ]
        batch = Batch.from_data_list(data_list)
        return self.head(
            batch.x,
            batch.edge_index,
            edge_attr=batch.edge_attr,
            batch=batch.batch,
        )


def attribute_edge_attr_ig(
    model: torch.nn.Module,
    graph: Data,
    *,
    dim: int,
    ig_steps: int = 32,
    device: torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """
    Attribute edge attributes for one latent dimension.

    Uses a single IG call on mean_i z[i, dim] (no per-node target loop).

    Args:
        model: The model to explain.
        graph: The graph to explain.
        dim: The latent dimension to explain.
        ig_steps: The number of steps to use for integrated gradients.
        device: The device to use for the explainer.

    Returns:
        Dict with ``edge_attr_ig`` ``[1, E, F_edge]`` and ``dim``.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval() # Set to evaluation mode

    x = graph.x
    edge_index = graph.edge_index
    edge_attr = getattr(graph, "edge_attr", None)

    # Some validation checks
    if x is None or edge_index is None or edge_attr is None:
        raise ValueError("Graph must have node features, edge indices, and edge attributes")
    if x.ndim != 2:
        raise ValueError(f"Node features must be 2D [N, F], got {tuple(x.shape)}")
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(f"Edge index must be 2D [2, E], got {tuple(edge_index.shape)}")
    if edge_attr.ndim != 2:
        raise ValueError(f"Edge attributes must be 2D [E, F_edge], got {tuple(edge_attr.shape)}")
    if int(edge_attr.size(0)) != int(edge_index.size(1)):
        raise ValueError(f"Edge attributes must have length E, got {edge_attr.size(0)}")
    if ig_steps < 2:
        raise ValueError(f"Integrated gradients requires at least 2 steps, got {ig_steps}")

    x = x.to(device)
    edge_index = edge_index.to(device)
    edge_attr = edge_attr.to(device)

    # Build the head and explainer
    head = LatentDimMeanHead(model, dim=dim)
    captum_model = _EdgeAttrCaptumModel(head, x, edge_index).to(device)
    ig = IntegratedGradients(captum_model)

    # Set inputs and baselines
    inputs = edge_attr.unsqueeze(0)      # Shape [1, E, F_edge]
    baselines = torch.zeros_like(inputs) # Shape [1, E, F_edge] and cohort mean after z-score.

    attribution = ig.attribute(
        inputs,
        baselines=baselines,
        n_steps=ig_steps
    )
    attribution = attribution.squeeze(0).detach()  # Shape [E, F_edge]
    if attribution.shape != edge_attr.shape:
        raise RuntimeError(
            f"Attribution has unexpected shape {tuple(attribution.shape)}, "
            f"expected {tuple(edge_attr.shape)}"
        )

    edge_attr_ig = attribution.cpu().unsqueeze(0)  # [1, E, F_edge]
    return {
        "edge_attr_ig": edge_attr_ig,
        "dim": dim
    }


def _save_subject_ig_artifacts(
    subject_dir: Path,
    *,
    dim: int,
    node_feature_ig: torch.Tensor, # [N, N, F_node] CPU
    edge_object_ig: torch.Tensor,  # [N, E] CPU
    edge_attr_ig: torch.Tensor,    # [N, E, F_edge] CPU
    node_keys: list[str],
    edge_keys: list[str],
    average_over_targets: bool = True,
) -> dict[str, Any]:
    """
    Save the integrated gradients for a subject.

    Args:
        subject_dir: The directory to save the results.
        dim: The dimension to save.
        node_feature_ig: The node feature integrated gradients.
        edge_object_ig: The edge object integrated gradients.
        edge_attr_ig: The edge attribute integrated gradients.
        node_keys: The node keys.
        edge_keys: The edge keys.
        average_over_targets: Whether to average over targets.

    Returns:
        A dictionary containing the summarized integrated gradients.
    """
    if node_feature_ig.ndim != 3:
        raise ValueError(f"Node feature integrated gradients must have 3 dimensions, got {node_feature_ig.ndim}")
    n_targets, n_nodes, n_node_feat = node_feature_ig.shape
    if edge_object_ig.shape != (n_targets, edge_object_ig.shape[1]):
        raise ValueError(f"Edge object integrated gradients must have shape ({n_targets}, E), got {edge_object_ig.shape}")
    if edge_attr_ig.ndim != 3 or edge_attr_ig.shape[0] != n_targets:
        raise ValueError(f"Edge attribute integrated gradients must have shape ({n_targets}, E, F_edge), got {edge_attr_ig.shape}")
    if len(node_keys) != n_node_feat:
        raise ValueError(f"Node keys must have length {n_node_feat}, got {len(node_keys)}")
    f_edge = int(edge_attr_ig.shape[-1])
    if len(edge_keys) != f_edge:
        raise ValueError(f"Edge keys must have length {edge_attr_ig.shape[2]}, got {len(edge_keys)}")

    if not average_over_targets:
        raise NotImplementedError("Per subject attribution not implemented yet")

    if len(edge_keys) != f_edge:
        raise ValueError(f"Edge keys must have length {f_edge}, got {len(edge_keys)}")

    # Average over targets
    node_map = node_feature_ig.mean(dim=0).numpy() # Shape [N, F_node]
    edge_map = edge_object_ig.mean(dim=0).numpy() # Shape [E]
    edge_attr_map = edge_attr_ig.mean(dim=0).numpy() # Shape [E, F_edge]
    reduction = "signed_mean_over_targets"

    dim_dir = subject_dir / f"dim_{dim:02d}"
    dim_dir.mkdir(parents=True, exist_ok=True)

    # Save maps
    np.save(dim_dir / "node_feature_ig_mean.npy", node_map.astype(np.float32))
    np.save(dim_dir / "edge_object_ig_mean.npy", edge_map.astype(np.float32))
    np.save(dim_dir / "edge_attr_ig_mean.npy", edge_attr_map.astype(np.float32))

    # metadata
    metadata = {
        "dim": dim,
        "reduction": reduction,
        "attribution_objective": "mean_latent_dim",
        "full_shapes": {
            "node_feature_ig": list(node_feature_ig.shape),
            "edge_object_ig": list(edge_object_ig.shape),
            "edge_attr_ig": list(edge_attr_ig.shape)
        },
        "saved_shapes": {
            "node_feature_ig": list(node_map.shape),
            "edge_object_ig": list(edge_map.shape),
            "edge_attr_ig": list(edge_attr_map.shape)
        },
        "node_feature_keys": list(node_keys),
        "edge_feature_keys": list(edge_keys),
    }

    _write_json(dim_dir / "metadata.json", metadata)

    # Mean over regions
    node_channel_vec = node_map.mean(axis=0)
    edge_channel_vec = edge_attr_map.mean(axis=0)
    edge_object_scalar = float(edge_map.mean())

    return {
        "dim": dim,
        "dim_dir": str(dim_dir.relative_to(subject_dir)),
        "reduction": reduction,
        "node_channel_importance": node_channel_vec,
        "edge_channel_importance": edge_channel_vec,
        "edge_object_importance": edge_object_scalar,
        "metadata_path": str(dim_dir / "metadata.json"),
    }


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=4)


def _aggregate_channel_importance(
    *,
    dimensions: Sequence[int],
    cohort_node_channel: Mapping[int, Sequence[np.ndarray]],
    cohort_edge_channel: Mapping[int, Sequence[np.ndarray]],
    cohort_edge_object: Mapping[int, Sequence[float]],
    node_keys: Sequence[str],
    edge_keys: Sequence[str],
    output_csv: Path,
) -> pd.DataFrame:
    """
    Aggregate channel importance across dimensions.

    Args:
        dimensions: The dimensions to aggregate.
        cohort_node_channel: The node channel importance for each dimension.
        cohort_edge_channel: The edge channel importance for each dimension.
        cohort_edge_object: The edge object importance for each dimension.
        node_keys: The node keys.
        edge_keys: The edge keys.
        output_csv: The path to save the aggregated channel importance.

    Returns:
        A DataFrame containing the aggregated channel importance.
    """
    rows: list[dict[str, Any]] = []
    for d in dimensions:
        node_list = list(cohort_node_channel[d])
        edge_list = list(cohort_edge_channel[d])
        edge_object_list = list(cohort_edge_object[d])
        if not node_list:
            raise ValueError(f"No node importance vectors for dimension {d}")

        node_stack = np.stack(node_list, axis=0)
        edge_stack = np.stack(edge_list, axis=0)
        node_mean = node_stack.mean(axis=0)
        edge_mean = edge_stack.mean(axis=0)
        edge_object_mean = float(np.mean(edge_object_list))

        if len(node_keys) != node_mean.shape[0]:
            raise ValueError(f"Node keys must have length {node_mean.shape[0]}, got {len(node_keys)}")
        if len(edge_keys) != edge_mean.shape[0]:
            raise ValueError(f"Edge keys must have length {edge_mean.shape[0]}, got {len(edge_keys)}")
        row: dict[str, Any] = {
            "dim": int(d),
            "num_subjects": int(node_stack.shape[0]),
            "edge_object_importance": edge_object_mean,
        }
        for key, value in zip(node_keys, node_mean):
            row[f"node_{key}"] = float(value)
        for key, value in zip(edge_keys, edge_mean):
            row[f"edge_{key}"] = float(value)
        rows.append(row)
    
    table = pd.DataFrame(rows).sort_values("dim").reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_csv, index=False)

    return table


def run_igradient(
    *,
    graphs: list[Data],
    checkpoint_path: Path,
    validated_model_config: Mapping[str, Any],
    dimensions: Sequence[int],
    output_dir: Path,
    ig_steps: int = 32,
    device: torch.device | None = None,
    average_over_targets: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Run integrated gradients for a list of graphs.

    Args:
        graphs: The list of graphs to explain.
        checkpoint_path: The path to the checkpoint file.
        validated_model_config: The validated model config.
        dimensions: The dimensions to explain.
        output_dir: The directory to save the results.
        ig_steps: The number of steps to use for integrated gradients.
        device: The device to use for the explainer.
        average_over_targets: Whether to average over targets.

    Returns:
        A tuple containing the subject summaries and metadata.
    """
    # Some checks
    if not graphs:
        raise ValueError("No graphs provided")
    if ig_steps < 2:
        raise ValueError(f"Integrated gradients requires at least 2 steps, got {ig_steps}")
    if not dimensions:
        raise ValueError("No dimensions provided")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, inferred_presence_decoder_type, checkpoint_meta = load_frozen_gae(
        checkpoint_path=checkpoint_path,
        model_config=validated_model_config,
        sample_graph=graphs[0],
        device=device
    )
    hidden = int(model.encoder.hidden_dim)
    for d in dimensions:
        if type(d) is not int or d < 0 or d >= hidden:
            raise ValueError(f"Dimension {d} is out of range for hidden dimension {hidden}")


    node_keys = list(validated_model_config["node_feature_keys"])
    edge_keys = list(validated_model_config["edge_feature_keys"] or [])
    if not edge_keys:
        sample_ea = getattr(graphs[0], "edge_attr", None)
        if sample_ea is None:
            raise ValueError("No edge attributes found in sample graph")
        f_edge = int(sample_ea.shape[-1])
        edge_keys = [f"edge_attr_{k}" for k in range(f_edge)]

    summaries: list[dict] = []
    dimensions = sorted(set(dimensions))
    cohort_node_channel: dict[int, list[np.ndarray]] = {d: [] for d in dimensions}
    cohort_edge_channel: dict[int, list[np.ndarray]] = {d: [] for d in dimensions}
    cohort_edge_object: dict[int, list[float]] = {d: [] for d in dimensions}
    output_dir.mkdir(parents=True, exist_ok=True)

    for graph in tqdm(graphs, desc="Running integrated gradients"):
        subject_id = str(graph.subject_id)
        subject_dir = output_dir / "subjects" / subject_id
        subject_dir.mkdir(parents=True, exist_ok=True)

        dim_summaries = []
        for dim in dimensions:
            node_edge = attribute_nodes_and_edges(
                model, graph, dim=dim, ig_steps=ig_steps, device=device
            )
            edge_attr_out = attribute_edge_attr_ig(
                model, graph, dim=dim, ig_steps=ig_steps, device=device
            )
            saved = _save_subject_ig_artifacts(
                subject_dir,
                dim=dim,
                node_feature_ig=node_edge["node_feature_ig"],
                edge_object_ig=node_edge["edge_object_ig"],
                edge_attr_ig=edge_attr_out["edge_attr_ig"],
                node_keys=node_keys,
                edge_keys=edge_keys,
                average_over_targets=average_over_targets
            )
            dim_summaries.append({
                "dim": dim,
                "dim_dir": saved["dim_dir"],
                "reduction": saved["reduction"],
                "edge_object_importance": saved["edge_object_importance"],
            })
            cohort_node_channel[dim].append(np.asarray(saved["node_channel_importance"], dtype=np.float32))
            cohort_edge_channel[dim].append(np.asarray(saved["edge_channel_importance"], dtype=np.float32))
            cohort_edge_object[dim].append(float(saved["edge_object_importance"]))

        _write_json(subject_dir / "dims.json", {"dimensions": list(dimensions)})
        summary = {"subject_id": subject_id, "dimensions": dim_summaries}
        _write_json(subject_dir / "summary.json", summary)
        summaries.append(summary)

    importance_table = _aggregate_channel_importance(
        dimensions=dimensions,
        cohort_node_channel=cohort_node_channel,
        cohort_edge_channel=cohort_edge_channel,
        cohort_edge_object=cohort_edge_object,
        node_keys=node_keys,
        edge_keys=edge_keys,
        output_csv=output_dir / "channel_importance.csv"
    )
    metadata = {
        "checkpoint_path": str(checkpoint_path),
        "dimensions": list(dimensions),
        "ig_steps": ig_steps,
        "num_subjects": len(summaries),
        "device": str(device),
        "average_over_targets": average_over_targets,
        "reduction": "signed_mean_over_targets",  # match saver
        "attribution_objective": "mean_latent_dim",
        "method": {
            "node_edge": "torch_geometric.explain.CaptumExplainer(IntegratedGradients)",
            "edge_attr": "captum.attr.IntegratedGradients",
        },
        "node_feature_keys": node_keys,
        "edge_feature_keys": edge_keys,
        "edge_presence_decoder_type": inferred_presence_decoder_type,
    }
    metadata.update(checkpoint_meta)
    _write_json(output_dir / "igradient_metadata.json", metadata)
    _write_json(output_dir / "subject_summaries.json", summaries)
    return summaries, metadata