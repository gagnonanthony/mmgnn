"""Test the uncertainty estimation functionality."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from mmgnn.inference.uncertainty import estimate_uncertainties, enable_encoder_dropout
from tests.explain.helpers import NUM_NODES, make_graph

LATENT_DIM = 3
DEVICE = torch.device("cpu")


# Fake graph
class ScheduledVGAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Define a single dropout pass for testing.
        self.encoder = nn.Sequential(nn.Dropout(0.5))
        self.calls = 0

    def encode_stats(self, x, edge_index, edge_attr=None, batch=None):
        value = 0.0 if self.calls % 2 == 0 else 2.0
        self.calls += 1
        mu = torch.full((x.size(0), LATENT_DIM), value, device=x.device)
        logvar = torch.full((x.size(0), LATENT_DIM), -2.0, device=x.device)
        return mu, logvar

class NoDropoutVGAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Linear(1, 1)

    def encode_stats(self, x, edge_index, edge_attr=None, batch=None):
        mu = torch.zeros(x.size(0), LATENT_DIM, device=x.device)
        return mu, torch.zeros_like(mu)

class SplitDropout(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(0.5))
        self.decoder = nn.Dropout(0.5)


# Test for uncertainty estimation.
class TestEstimateUncertainties:
    def test_uncertainty_estimates(self):
        graphs = [
            make_graph(subject_id="sub-001"),
            make_graph(subject_id="sub-002"),
        ]
        for batch_size in (1, 2):
            epistemic, aleatoric, sub_ids = estimate_uncertainties(
                ScheduledVGAE(),
                graphs,
                device=DEVICE,
                batch_size=batch_size,
                num_samples=2
            )

            assert sub_ids == ["sub-001", "sub-002"]
            for sub in sub_ids:
                assert epistemic[sub].shape == (NUM_NODES, LATENT_DIM)
                assert aleatoric[sub].shape == (NUM_NODES, LATENT_DIM)
                assert epistemic[sub].dtype == np.float64
                assert aleatoric[sub].dtype == np.float64
                np.testing.assert_allclose(epistemic[sub], 1.0)
                np.testing.assert_allclose(aleatoric[sub], np.exp(-2.0))

    def test_num_samples_below_two_raises(self):
        with pytest.raises(ValueError, match="num_samples must be at least 2"):
            estimate_uncertainties(
                ScheduledVGAE(),
                [make_graph()],
                device=DEVICE,
                batch_size=1,
                num_samples=1,
            )

    def test_empty_graphs_raises(self):
        with pytest.raises(ValueError, match="graphs must be provided"):
            estimate_uncertainties(
                ScheduledVGAE(),
                [],
                device=DEVICE,
                batch_size=1,
                num_samples=2,
            )

    def test_missing_encode_stats_raises(self):
        with pytest.raises(ValueError, match="encode_stats"):
            estimate_uncertainties(
                nn.Module(),
                [make_graph()],
                device=DEVICE,
                batch_size=1,
                num_samples=2,
            )

    def test_encoder_without_dropout_raises(self):
        with pytest.raises(ValueError, match="No dropout modules"):
            estimate_uncertainties(
                NoDropoutVGAE(),
                [make_graph()],
                device=DEVICE,
                batch_size=1,
                num_samples=2,
            )

    def test_enable_encoder_dropout_leaves_decoder_in_eval(self):
        model = SplitDropout()
        model.train()
        assert enable_encoder_dropout(model) == 1
        assert model.training is False
        assert model.decoder.training is False
        assert model.encoder[0].training is True
