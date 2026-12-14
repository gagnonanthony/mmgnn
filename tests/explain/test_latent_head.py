"""Test utilities for the latent head module."""

import torch
import pytest

from torch_geometric.data import Batch

from mmgnn.explain.latent_head import LatentDimHead, LatentDimMeanHead
from tests.explain.helpers import (
    EncodeStub,
    EncodeStatsStub,
    make_graph,
    make_z,
    LATENT_DIM,
    NUM_NODES,
    FakeEncoder,
)


def test_forward_shape():
    """Test that the forward pass returns a 1D tensor of the correct shape."""
    graph = make_graph()
    model = EncodeStub(make_z())
    head = LatentDimHead(model, dim=0)
    z = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    assert z.shape == (NUM_NODES,)
    assert z.dtype == torch.float32


def test_forward_matches_encode_column():
    """Test that the forward pass matches the specified latent dimension."""
    graph = make_graph()
    model = EncodeStub(make_z())
    for dim in range(LATENT_DIM):
        head = LatentDimHead(model, dim=dim)
        z = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
        assert z.shape == (NUM_NODES,)
        assert z.dtype == torch.float32
        assert torch.equal(z, make_z()[:, dim])


def test_invalid_dim_raises():
    """Test that an invalid dimension raises a ValueError."""
    model = EncodeStub(make_z())
    head = LatentDimHead(model, dim=0)
    with pytest.raises(ValueError):
        head.set_dim(dim=-1)
    with pytest.raises(ValueError):
        head.set_dim(dim=True)
    with pytest.raises(ValueError):
        head.set_dim(dim=LATENT_DIM)
    with pytest.raises(ValueError):
        LatentDimHead(model, dim=LATENT_DIM)
    with pytest.raises(ValueError):
        LatentDimHead(model, dim=-1)
    with pytest.raises(ValueError):
        LatentDimHead(model, dim=True)


def test_set_dim_changes_column():
    """Test that setting the dimension changes the column returned."""
    graph = make_graph()
    z_full = make_z()
    model = EncodeStub(z_full)
    head = LatentDimHead(model, dim=0)
    z0 = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    assert torch.equal(z0, z_full[:, 0])
    head.set_dim(dim=1)
    z1 = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    assert torch.equal(z1, z_full[:, 1])


def test_vgae_uses_encode_stats():
    """Test that the latent head uses the encode_stats method of the model."""
    graph = make_graph()
    z_full = make_z()
    model = EncodeStatsStub(z_full)
    head = LatentDimHead(model, dim=0)
    za = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    zb = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    assert torch.equal(za, z_full[:, 0])
    assert torch.equal(za, zb)
    assert not torch.equal(za, (z_full + 999.0)[:, 0])


def test_edge_attr_forwarded():
    """Test that the edge attributes are forwarded to the model."""
    graph = make_graph()
    model = EncodeStub(make_z(), require_edge_attr=True)
    head = LatentDimHead(model, dim=0)
    with pytest.raises(ValueError):
        head(graph.x, graph.edge_index)
    z = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    assert model.last_edge_attr is graph.edge_attr
    assert z.shape == (NUM_NODES,)


def test_rejects_non_2d_latent():
    """Test that the latent head rejects non-2D latent spaces."""
    class BadEncode(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = FakeEncoder(LATENT_DIM)
        def encode(self, x, edge_index, edge_attr=None, batch=None):
            return torch.zeros(NUM_NODES) # 1D

    graph = make_graph()
    head = LatentDimHead(BadEncode(), dim=0)
    with pytest.raises(ValueError, match="2D"):
        head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)


def test_mean_head_scalar_without_batch():
    graph = make_graph()
    z_full = make_z()
    model = EncodeStub(z_full)
    head = LatentDimMeanHead(model, dim=0)
    out = head(graph.x, graph.edge_index, edge_attr=graph.edge_attr)
    assert out.shape == (1,)
    assert torch.isclose(out[0], z_full[:, 0].mean())


def test_mean_head_per_graph_with_batch():
    g0 = make_graph(subject_id="sub-001")
    g1 = make_graph(subject_id="sub-002")
    z0 = make_z()
    z1 = make_z() + 1.0
    # EncodeStub returns a fixed z regardless of input; use one stub per call via Batch
    # by concatenating latents through a custom encoder.
    class BatchedEncodeStub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = FakeEncoder(LATENT_DIM)
            self.register_buffer("z", torch.cat([z0, z1], dim=0))

        def encode(self, x, edge_index, edge_attr=None, batch=None):
            return self.z

    batch = Batch.from_data_list([g0, g1])
    head = LatentDimMeanHead(BatchedEncodeStub(), dim=0)
    out = head(batch.x, batch.edge_index, edge_attr=batch.edge_attr, batch=batch.batch)
    assert out.shape == (2,)
    assert torch.allclose(out[0], z0[:, 0].mean())
    assert torch.allclose(out[1], z1[:, 0].mean())
