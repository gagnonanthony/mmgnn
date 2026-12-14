"""Unit tests for mmgnn.explain.gradients."""

from pathlib import Path
from typing import Any
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.explain import Explainer

from mmgnn.cli.igradient import _parse_dimensions
from mmgnn.explain.gradients import (
    _EdgeAttrCaptumModel,
    _aggregate_channel_importance,
    _save_subject_ig_artifacts,
    attribute_edge_attr_ig,
    attribute_nodes_and_edges,
    build_node_edge_explainer,
    run_igradient,
)
from mmgnn.explain.latent_head import LatentDimMeanHead
from mmgnn.models.utils import build_encoder, build_model
from tests.explain.helpers import LATENT_DIM, NUM_NODES, SUBJECT_ID, make_graph

NODE_KEYS = ["feat0"]
EDGE_KEYS = ["ea0", "ea1"]
DEVICE = torch.device("cpu")
IG_STEPS = 2


def ig_model_config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "hidden_dim": LATENT_DIM,
        "num_heads": 4,
        "num_layers": 1,
        "conv_type": "gine",
        "act_func": "relu",
        "norm_type": "batch",
        "dropout": 0.0,
        "edge_dropout": 0.0,
        "residual": False,
        "model_type": "gae",
        "edge_presence_decoder_type": "inner_product",
        "edge_attr_decoder_type": "mlp",
        "decode_node_features": True,
        "node_feature_keys": list(NODE_KEYS),
        "edge_feature_keys": list(EDGE_KEYS),
        "normalize_data": False,
    }
    config.update(overrides)
    return config


def build_tiny_gae(graph: Data) -> torch.nn.Module:
    cfg = ig_model_config()
    encoder = build_encoder(
        num_node_features=int(graph.x.size(-1)),
        num_edge_features=int(graph.edge_attr.size(-1)),
        model_config=cfg,
    )
    model = build_model(
        encoder=encoder,
        num_node_features=int(graph.x.size(-1)),
        num_edge_features=int(graph.edge_attr.size(-1)),
        model_config=cfg,
    )
    model.eval()
    return model


def write_checkpoint(path: Path, graph: Data) -> None:
    torch.manual_seed(0)
    model = build_tiny_gae(graph)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "model_type": "gae",
                "edge_presence_decoder_type": "inner_product",
            },
        },
        path,
    )


def _synthetic_ig_tensors(
    *,
    n: int = NUM_NODES,
    e: int = 8,
    f_node: int = 1,
    f_edge: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    node_feature_ig = torch.arange(n * n * f_node, dtype=torch.float32).reshape(n, n, f_node)
    edge_object_ig = torch.arange(n * e, dtype=torch.float32).reshape(n, e)
    edge_attr_ig = torch.arange(n * e * f_edge, dtype=torch.float32).reshape(n, e, f_edge)
    return node_feature_ig, edge_object_ig, edge_attr_ig


# ---------------------------------------------------------------------------
# build_node_edge_explainer
# ---------------------------------------------------------------------------


def test_explainer_rejects_ig_steps_lt_2():
    graph = make_graph()
    torch.manual_seed(0)
    head = LatentDimMeanHead(build_tiny_gae(graph), dim=0)
    for steps in (0, 1):
        with pytest.raises(ValueError, match="at least 2"):
            build_node_edge_explainer(latent_head=head, ig_steps=steps)


def test_explainer_builds():
    graph = make_graph()
    torch.manual_seed(0)
    head = LatentDimMeanHead(build_tiny_gae(graph), dim=0)
    explainer = build_node_edge_explainer(latent_head=head, ig_steps=IG_STEPS)
    assert isinstance(explainer, Explainer)
    assert explainer.algorithm is not None
    assert explainer.model_config.task_level.value == "graph"


# ---------------------------------------------------------------------------
# attribute_nodes_and_edges
# ---------------------------------------------------------------------------


def test_node_edge_shapes():
    graph = make_graph()
    torch.manual_seed(0)
    model = build_tiny_gae(graph)
    n_nodes = int(graph.x.size(0))
    n_features = int(graph.x.size(1))
    n_edges = int(graph.edge_index.size(1))

    out = attribute_nodes_and_edges(
        model, graph, dim=0, ig_steps=IG_STEPS, device=DEVICE
    )

    assert out["dim"] == 0
    assert out["node_feature_ig"].shape == (1, n_nodes, n_features)
    assert out["edge_object_ig"].shape == (1, n_edges)
    assert torch.isfinite(out["node_feature_ig"]).all()
    assert torch.isfinite(out["edge_object_ig"]).all()


def test_node_edge_missing_x_raises():
    graph = make_graph()
    graph.x = None
    torch.manual_seed(0)
    model = build_tiny_gae(make_graph())
    with pytest.raises(ValueError, match="node features"):
        attribute_nodes_and_edges(model, graph, dim=0, ig_steps=IG_STEPS, device=DEVICE)


def test_node_edge_gine_requires_edge_attr():
    graph = make_graph()
    torch.manual_seed(0)
    model = build_tiny_gae(graph)
    graph.edge_attr = None
    with pytest.raises(ValueError, match="edge attributes"):
        attribute_nodes_and_edges(model, graph, dim=0, ig_steps=IG_STEPS, device=DEVICE)


# ---------------------------------------------------------------------------
# attribute_edge_attr_ig
# ---------------------------------------------------------------------------


def test_edge_attr_shapes():
    graph = make_graph()
    torch.manual_seed(0)
    model = build_tiny_gae(graph)
    n_edges = int(graph.edge_index.size(1))
    f_edge = int(graph.edge_attr.size(1))

    out = attribute_edge_attr_ig(
        model, graph, dim=0, ig_steps=IG_STEPS, device=DEVICE
    )

    assert out["dim"] == 0
    assert out["edge_attr_ig"].shape == (1, n_edges, f_edge)
    assert torch.isfinite(out["edge_attr_ig"]).all()


def test_edge_attr_missing_raises():
    graph = make_graph()
    graph.edge_attr = None
    torch.manual_seed(0)
    model = build_tiny_gae(make_graph())
    with pytest.raises(ValueError, match="edge attributes"):
        attribute_edge_attr_ig(model, graph, dim=0, ig_steps=IG_STEPS, device=DEVICE)


def test_edge_attr_rejects_ig_steps_lt_2():
    graph = make_graph()
    torch.manual_seed(0)
    model = build_tiny_gae(graph)
    with pytest.raises(ValueError, match="at least 2"):
        attribute_edge_attr_ig(model, graph, dim=0, ig_steps=1, device=DEVICE)


def test_edge_attr_captum_model_batched_steps():
    graph = make_graph()
    torch.manual_seed(0)
    model = build_tiny_gae(graph)
    head = LatentDimMeanHead(model, dim=0)
    captum_model = _EdgeAttrCaptumModel(head, graph.x, graph.edge_index)
    batched = graph.edge_attr.unsqueeze(0).expand(IG_STEPS, -1, -1).contiguous()
    out = captum_model(batched)
    assert out.shape == (IG_STEPS,)
    assert torch.isfinite(out).all()
    single = captum_model(graph.edge_attr)
    assert single.shape == (1,)


# ---------------------------------------------------------------------------
# _save_subject_ig_artifacts
# ---------------------------------------------------------------------------


def test_save_writes_npy_and_metadata(tmp_path: Path):
    node_feature_ig, edge_object_ig, edge_attr_ig = _synthetic_ig_tensors()
    subject_dir = tmp_path / "subjects" / SUBJECT_ID
    subject_dir.mkdir(parents=True)

    _save_subject_ig_artifacts(
        subject_dir,
        dim=0,
        node_feature_ig=node_feature_ig,
        edge_object_ig=edge_object_ig,
        edge_attr_ig=edge_attr_ig,
        node_keys=NODE_KEYS,
        edge_keys=EDGE_KEYS,
    )

    dim_dir = subject_dir / "dim_00"
    node_map = np.load(dim_dir / "node_feature_ig_mean.npy")
    edge_map = np.load(dim_dir / "edge_object_ig_mean.npy")
    edge_attr_map = np.load(dim_dir / "edge_attr_ig_mean.npy")
    with (dim_dir / "metadata.json").open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)

    assert node_map.shape == (NUM_NODES, 1)
    assert edge_map.shape == (8,)
    assert edge_attr_map.shape == (8, 2)
    assert metadata["reduction"] == "signed_mean_over_targets"
    assert metadata["dim"] == 0


def test_save_channel_vectors(tmp_path: Path):
    node_feature_ig, edge_object_ig, edge_attr_ig = _synthetic_ig_tensors()
    subject_dir = tmp_path / "subjects" / SUBJECT_ID
    subject_dir.mkdir(parents=True)

    saved = _save_subject_ig_artifacts(
        subject_dir,
        dim=0,
        node_feature_ig=node_feature_ig,
        edge_object_ig=edge_object_ig,
        edge_attr_ig=edge_attr_ig,
        node_keys=NODE_KEYS,
        edge_keys=EDGE_KEYS,
    )

    node_map = node_feature_ig.mean(dim=0).numpy()
    edge_attr_map = edge_attr_ig.mean(dim=0).numpy()
    np.testing.assert_allclose(saved["node_channel_importance"], node_map.mean(axis=0))
    np.testing.assert_allclose(saved["edge_channel_importance"], edge_attr_map.mean(axis=0))
    assert len(saved["node_channel_importance"]) == len(NODE_KEYS)
    assert len(saved["edge_channel_importance"]) == len(EDGE_KEYS)


def test_save_key_length_mismatch_raises(tmp_path: Path):
    node_feature_ig, edge_object_ig, edge_attr_ig = _synthetic_ig_tensors()
    subject_dir = tmp_path / "subjects" / SUBJECT_ID
    subject_dir.mkdir(parents=True)

    with pytest.raises(ValueError, match="Node keys"):
        _save_subject_ig_artifacts(
            subject_dir,
            dim=0,
            node_feature_ig=node_feature_ig,
            edge_object_ig=edge_object_ig,
            edge_attr_ig=edge_attr_ig,
            node_keys=["a", "b"],
            edge_keys=EDGE_KEYS,
        )

    with pytest.raises(ValueError, match="Edge keys"):
        _save_subject_ig_artifacts(
            subject_dir,
            dim=0,
            node_feature_ig=node_feature_ig,
            edge_object_ig=edge_object_ig,
            edge_attr_ig=edge_attr_ig,
            node_keys=NODE_KEYS,
            edge_keys=["only_one"],
        )


def test_save_average_over_targets_false_raises(tmp_path: Path):
    node_feature_ig, edge_object_ig, edge_attr_ig = _synthetic_ig_tensors()
    subject_dir = tmp_path / "subjects" / SUBJECT_ID
    subject_dir.mkdir(parents=True)

    with pytest.raises(NotImplementedError):
        _save_subject_ig_artifacts(
            subject_dir,
            dim=0,
            node_feature_ig=node_feature_ig,
            edge_object_ig=edge_object_ig,
            edge_attr_ig=edge_attr_ig,
            node_keys=NODE_KEYS,
            edge_keys=EDGE_KEYS,
            average_over_targets=False,
        )


# ---------------------------------------------------------------------------
# _aggregate_channel_importance
# ---------------------------------------------------------------------------


def test_aggregate_writes_csv(tmp_path: Path):
    output_csv = tmp_path / "channel_importance.csv"
    table = _aggregate_channel_importance(
        dimensions=[1, 0],
        cohort_node_channel={
            0: [np.array([1.0], dtype=np.float32)],
            1: [np.array([3.0], dtype=np.float32)],
        },
        cohort_edge_channel={
            0: [np.array([0.5, 1.5], dtype=np.float32)],
            1: [np.array([2.5, 3.5], dtype=np.float32)],
        },
        cohort_edge_object={0: [0.25], 1: [0.75]},
        node_keys=NODE_KEYS,
        edge_keys=EDGE_KEYS,
        output_csv=output_csv,
    )

    assert output_csv.is_file()
    assert list(table["dim"]) == [0, 1]
    for col in (
        "dim",
        "num_subjects",
        "edge_object_importance",
        "node_feat0",
        "edge_ea0",
        "edge_ea1",
    ):
        assert col in table.columns
    assert table.loc[0, "node_feat0"] == pytest.approx(1.0)
    assert table.loc[0, "edge_ea0"] == pytest.approx(0.5)
    assert table.loc[0, "edge_object_importance"] == pytest.approx(0.25)
    assert table.loc[1, "node_feat0"] == pytest.approx(3.0)
    loaded = pd.read_csv(output_csv)
    assert list(loaded["dim"]) == [0, 1]


def test_aggregate_empty_dim_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="No node importance"):
        _aggregate_channel_importance(
            dimensions=[0],
            cohort_node_channel={0: []},
            cohort_edge_channel={0: []},
            cohort_edge_object={0: []},
            node_keys=NODE_KEYS,
            edge_keys=EDGE_KEYS,
            output_csv=tmp_path / "out.csv",
        )


# ---------------------------------------------------------------------------
# run_igradient
# ---------------------------------------------------------------------------


def test_run_empty_graphs_raises(tmp_path: Path):
    with pytest.raises(ValueError, match="No graphs"):
        run_igradient(
            graphs=[],
            checkpoint_path=tmp_path / "ckpt.pt",
            validated_model_config=ig_model_config(),
            dimensions=[0],
            output_dir=tmp_path / "out",
            ig_steps=IG_STEPS,
            device=DEVICE,
        )


def test_run_bad_dimension_raises(tmp_path: Path):
    graph = make_graph()
    checkpoint_path = tmp_path / "ckpt.pt"
    write_checkpoint(checkpoint_path, graph)

    with pytest.raises(ValueError, match="out of range"):
        run_igradient(
            graphs=[graph],
            checkpoint_path=checkpoint_path,
            validated_model_config=ig_model_config(),
            dimensions=[LATENT_DIM],
            output_dir=tmp_path / "out",
            ig_steps=IG_STEPS,
            device=DEVICE,
        )


def test_run_happy_path(tmp_path: Path):
    graph = make_graph(subject_id=SUBJECT_ID)
    checkpoint_path = tmp_path / "ckpt.pt"
    output_dir = tmp_path / "out"
    write_checkpoint(checkpoint_path, graph)

    summaries, metadata = run_igradient(
        graphs=[graph],
        checkpoint_path=checkpoint_path,
        validated_model_config=ig_model_config(),
        dimensions=[0],
        output_dir=output_dir,
        ig_steps=IG_STEPS,
        device=DEVICE,
    )

    assert len(summaries) == 1
    assert summaries[0]["subject_id"] == SUBJECT_ID
    subject_dir = output_dir / "subjects" / SUBJECT_ID
    dim_dir = subject_dir / "dim_00"
    assert (dim_dir / "node_feature_ig_mean.npy").is_file()
    assert (dim_dir / "edge_object_ig_mean.npy").is_file()
    assert (dim_dir / "edge_attr_ig_mean.npy").is_file()
    assert (dim_dir / "metadata.json").is_file()
    assert (subject_dir / "dims.json").is_file()
    assert (subject_dir / "summary.json").is_file()
    assert (output_dir / "channel_importance.csv").is_file()
    assert (output_dir / "igradient_metadata.json").is_file()
    assert (output_dir / "subject_summaries.json").is_file()

    assert metadata["reduction"] == "signed_mean_over_targets"
    assert metadata["attribution_objective"] == "mean_latent_dim"
    assert "method" in metadata
    assert metadata["node_feature_keys"] == NODE_KEYS
    assert metadata["edge_feature_keys"] == EDGE_KEYS
    assert metadata["dimensions"] == [0]

    table = pd.read_csv(output_dir / "channel_importance.csv")
    assert len(table) == 1
    assert int(table.loc[0, "dim"]) == 0


def test_run_empty_edge_keys_synthesizes(tmp_path: Path):
    graph = make_graph(subject_id=SUBJECT_ID)
    checkpoint_path = tmp_path / "ckpt.pt"
    output_dir = tmp_path / "out"
    write_checkpoint(checkpoint_path, graph)

    summaries, metadata = run_igradient(
        graphs=[graph],
        checkpoint_path=checkpoint_path,
        validated_model_config=ig_model_config(edge_feature_keys=[]),
        dimensions=[0],
        output_dir=output_dir,
        ig_steps=IG_STEPS,
        device=DEVICE,
    )

    assert len(summaries) == 1
    assert metadata["edge_feature_keys"] == ["edge_attr_0", "edge_attr_1"]
    table = pd.read_csv(output_dir / "channel_importance.csv")
    assert "edge_edge_attr_0" in table.columns
    assert "edge_edge_attr_1" in table.columns


# ---------------------------------------------------------------------------
# CLI dimension parser
# ---------------------------------------------------------------------------


def test_parse_dimensions_comma_and_space():
    assert _parse_dimensions(["0,1", "2"]) == [0, 1, 2]
    assert _parse_dimensions(["0", "1", "2"]) == [0, 1, 2]
    assert _parse_dimensions(["0, 1,2"]) == [0, 1, 2]


def test_parse_dimensions_rejects_negative():
    with pytest.raises(ValueError, match="non-negative"):
        _parse_dimensions(["-1"])


def test_parse_dimensions_empty_raises():
    with pytest.raises(ValueError):
        _parse_dimensions([",", " "])
