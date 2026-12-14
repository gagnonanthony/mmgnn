"""Uncertainty estimation utilities."""


import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from mmgnn.utils.utils import _batch_subject_ids


def enable_encoder_dropout(model: nn.Module) -> int:
    """
    Enable dropout in the encoder of a VGAE model.

    Args:
        model: The VGAE model to enable dropout in.

    Returns:
        The number of dropout modules that were enabled.
    """
    model.eval()

    # Walk through the modules and enable train for dropout modules.
    num_enabled = 0
    for module in model.encoder.modules():
        if isinstance(module, nn.Dropout):
            module.train()
            num_enabled += 1

    return num_enabled


@torch.no_grad()
def estimate_uncertainties(
    model: nn.Module,
    graphs: list[Data],
    *,
    device: torch.device,
    batch_size: int,
    num_samples: int
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[str]]:
    """
    Estimate the uncertainties of a trained model

    Args:
        model: The trained model to estimate uncertainties for.
        graphs: The graphs to estimate uncertainties for.
        device: The device to run the model on.
        batch_size: The batch size to use for the model.
        num_samples: The number of Monte Carlo dropout samples to draw.

    Returns:
        A tuple containing the uncertainties for the graphs.
    """
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    if not graphs:
        raise ValueError("graphs must be provided")
    if not hasattr(model, "encode_stats"):
        raise ValueError("model must have an encode_stats method. Use the VGAE model.")

    # Enable dropout in the encoder.
    num_enabled = enable_encoder_dropout(model)
    if num_enabled == 0:
        raise ValueError("No dropout modules found in the encoder, make sure to train with dropout enabled.")

    # Load the graphs into a dataloader.
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    epistemic_by_subject: dict[str, np.ndarray] = {}
    aleatoric_by_subject: dict[str, np.ndarray] = {}
    subject_ids: list[str] = []

    # Iterate over the batches.
    for batch in tqdm(loader, desc=f"Estimating uncertainties (batch size: {batch_size})"):
        batch = batch.to(device)
        batch_subject_ids = _batch_subject_ids(batch)
        encode_kwargs = {
            "edge_attr": getattr(batch, "edge_attr", None),
            "batch": getattr(batch, "batch", None),
        }

        # Compute the uncertainties for the batch
        sum_mu = None
        sum_mu_sq = None
        sum_var = None
        for _ in range(num_samples):
            mu, logvar = model.encode_stats(batch.x, batch.edge_index, **encode_kwargs)
            mu64 = mu.detach().double() # Casting to float64
            if sum_mu is None: # First iteration, initialize the sums.
                sum_mu = torch.zeros_like(mu64)
                sum_mu_sq = torch.zeros_like(mu64)
                sum_var = torch.zeros_like(mu64)
            sum_mu += mu64 # Accumulate the means.
            sum_mu_sq += mu64**2 # Accumulate the means squared.
            sum_var += logvar.detach().double().exp() # Accumulate the variances.

        scale = float(num_samples)
        mean_mu = sum_mu / scale
        # Compute the epistemic uncertainty: E = 1/N * sum(mu^2) - mean(mu)^2
        epistemic = (sum_mu_sq / scale - mean_mu.square()).clamp_min(0.0) 
        # Compute the aleatoric uncertainty: A = 1/N * sum(var)
        aleatoric = sum_var / scale

        # If the batch has no batch index.
        if getattr(batch, "batch", None) is None:
            if len(batch_subject_ids) != 1:
                raise RuntimeError("Expected a single subject, but got multiple")
            subject_id = batch_subject_ids[0]
            epistemic_by_subject[subject_id] = epistemic.cpu().numpy()
            aleatoric_by_subject[subject_id] = aleatoric.cpu().numpy()
            subject_ids.append(subject_id)
            continue

        batch_vector = batch.batch.detach().cpu()
        unique_batch_ids = sorted(int(v) for v in batch_vector.unique())
        if len(unique_batch_ids) != len(batch_subject_ids):
            raise RuntimeError("Batch size does not match the number of subjects in batch.")
        
        for batch_index, subject_id in zip(unique_batch_ids, batch_subject_ids):
            node_mask = batch_vector == batch_index
            epistemic_by_subject[subject_id] = epistemic[node_mask].detach().cpu().numpy()
            aleatoric_by_subject[subject_id] = aleatoric[node_mask].detach().cpu().numpy()
            subject_ids.append(subject_id)

    return epistemic_by_subject, aleatoric_by_subject, subject_ids
