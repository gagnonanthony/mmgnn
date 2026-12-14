"""Utilities for integraded gradient explanation methods"""

import torch
import torch.nn as nn
from torch_geometric.utils import scatter


def _validate_dim(model: nn.Module, dim: int) -> None:
    """
    Validate the dimension of the latent space is
    within the range of the model's latent space.
    """
    hidden = int(model.encoder.hidden_dim)
    if type(dim) is not int or dim < 0 or dim >= hidden:
        raise ValueError(f"Dimension {dim} is out of range for model with hidden dimension {hidden}")


class LatentDimHead(nn.Module):
    def __init__(self, model: nn.Module, *, dim: int) -> None:
        """
        Return a specified latent dimension from a model's encoder.

        Args:
            model: The model to extract the latent dimension from.
            dim: The dimension of the latent space to extract.
        """
        super().__init__()
        _validate_dim(model, dim)
        self.model = model
        self.dim = dim

    def set_dim(self, dim: int) -> None:
        """
        Set the dimension of the latent space to extract.

        Args:
            dim: The dimension of the latent space to extract.
        """
        _validate_dim(self.model, dim)
        self.dim = dim

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass through the latent dimension head.

        Args:
            x: The input features.
            edge_index: The edge indices.
            edge_attr: The edge attributes.
            batch: The batch indices.
            **kwargs: Additional arguments to pass to the model's encode method.

        Returns:
            The latent dimension of the model. A 1D tensor of shape `(N,)`.
        """
        self.model.eval()

        if hasattr(self.model, "encode_stats"):
            z, _logvar = self.model.encode_stats(
                x,
                edge_index,
                edge_attr=edge_attr,
                batch=batch
            )
        else:
            z = self.model.encode(
                x,
                edge_index,
                edge_attr=edge_attr,
                batch=batch
            )

        if z.ndim != 2:
            raise ValueError(f"Latent space must be 2D, got {z.ndim}D")
    
        return z[:, self.dim]


class LatentDimMeanHead(nn.Module):
    """Return the mean of one latent column, optionally per PyG batch graph."""

    def __init__(self, model: nn.Module, *, dim: int) -> None:
        """
        Args:
            model: The model to extract the latent dimension from.
            dim: The latent column to average.
        """
        super().__init__()
        self.node_head = LatentDimHead(model, dim=dim)

    @property
    def dim(self) -> int:
        return self.node_head.dim

    def set_dim(self, dim: int) -> None:
        self.node_head.set_dim(dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        batch: torch.Tensor | None = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Args:
            x: Node features.
            edge_index: Edge indices.
            edge_attr: Optional edge attributes.
            batch: Optional batch vector; when set, return one mean per graph.

        Returns:
            Shape ``(1,)`` mean when ``batch`` is None (Captum-friendly),
            else a 1D tensor of shape ``(B,)``.
        """
        node_scores = self.node_head(
            x,
            edge_index,
            edge_attr=edge_attr,
            batch=batch,
            **kwargs
        )
        if batch is None:
            # Captum/PyG graph-level IG expects a 1-element tensor, not a 0-dim scalar.
            return node_scores.mean().reshape(1)
        return scatter(node_scores, batch, dim=0, reduce="mean")
