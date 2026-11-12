"""
Connectome visualization utilities.

This module loads node embeddings from inference outputs and renders cortical
surface maps and subcortical structure maps via yabplot.
"""

from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import yabplot as yab

from mmgnn.inference.embeddings import load_subject_node_embeddings
from mmgnn.viz.custom_atlas import (
    builtin_subcortical_region_names,
    cortical_region_names,
    parcellation_region_names,
    resolve_atlas_argument,
)


AggregateMode = Literal["mean_abs", "mean_signed"]


def build_subject_node_embeddings(
    *,
    data_dir: Path,
    subject_id: str,
) -> np.ndarray:
    """Return node embeddings with shape (num_nodes, embedding_dim)."""
    return load_subject_node_embeddings(data_dir, subject_id)


def build_group_node_embeddings(
    *,
    data_dir: Path,
    subject_ids: list[str],
    aggregate: AggregateMode = "mean_signed",
) -> np.ndarray:
    """Average node embeddings across subjects, returning shape (num_nodes, embedding_dim)."""
    embeddings = [load_subject_node_embeddings(data_dir, subject_id) for subject_id in subject_ids]
    node_counts = {array.shape[0] for array in embeddings}
    if len(node_counts) != 1:
        raise ValueError(f"Inconsistent node counts across subjects: {sorted(node_counts)}")

    embedding_dims = {array.shape[1] for array in embeddings}
    if len(embedding_dims) != 1:
        raise ValueError(f"Inconsistent embedding dimensions across subjects: {sorted(embedding_dims)}")

    return _aggregate(embeddings, aggregate)


def _embedding_surface_path(output_path: Path, dim: int) -> Path:
    if output_path.suffix.lower() in {".png", ".pdf", ".svg", ".jpg", ".jpeg"}:
        return output_path.with_name(f"{output_path.stem}_dim{dim+1:02d}{output_path.suffix}")
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path / f"embedding_dim_{dim+1:02d}.png"


def _subcortical_companion_path(output_path: Path) -> Path:
    suffix = output_path.suffix or ".png"
    return output_path.with_name(f"{output_path.stem}_subcortical{suffix}")


def plot_node_embedding_surfaces(
    *,
    node_embeddings: np.ndarray,
    atlas: str,
    output_path: Path,
    title_prefix: str | None = None,
    views: list[str] | None = None,
    cmap: str = "viridis",
    subcortical_atlas: str | None = None,
) -> list[Path]:
    """Render one cortical figure per embedding dimension, plus a subcortical figure when available."""
    if node_embeddings.ndim != 2:
        raise ValueError(f"node_embeddings must be 2D (num_nodes, dim); got shape {node_embeddings.shape}")

    saved_paths: list[Path] = []
    for dim in range(node_embeddings.shape[1]):
        dim_path = _embedding_surface_path(output_path, dim)
        title = f"{title_prefix} (dim {dim})" if title_prefix else f"embedding dim {dim}"
        saved_paths.extend(
            plot_node_scores_surface(
                node_scores=node_embeddings[:, dim],
                atlas=atlas,
                output_path=dim_path,
                title=title,
                views=views,
                cmap=cmap,
                subcortical_atlas=subcortical_atlas,
            )
        )
    return saved_paths


def load_subject_ids(subjects_file: Path) -> list[str]:
    """Load subject IDs from newline-delimited text file."""
    with open(subjects_file, "r", encoding="utf-8") as handle:
        subject_ids = [line.strip() for line in handle if line.strip()]
    if not subject_ids:
        raise ValueError(f"No subject IDs found in {subjects_file}")
    return subject_ids


def _aggregate(values: list[np.ndarray], mode: AggregateMode) -> np.ndarray:
    stacked = np.stack(values, axis=0)
    if mode == "mean_abs":
        return np.mean(np.abs(stacked), axis=0)
    if mode == "mean_signed":
        return np.mean(stacked, axis=0)
    raise ValueError(f"Unsupported aggregate mode: {mode}")


def plot_node_scores_surface(
    *,
    node_scores: np.ndarray,
    atlas: str,
    output_path: Path,
    title: str | None = None,
    views: list[str] | None = None,
    cmap: str = "viridis",
    subcortical_atlas: str | None = None,
) -> list[Path]:
    """Render parcel-level node scores on the cortex and, when available, subcortical structures.

    With ``subcortical_atlas`` omitted, a custom atlas keeps full TSV node order. Cortical
    names are painted with ``plot_cortical`` and, when custom volume meshes exist, the same
    scores are painted with ``plot_subcortical``. Passing a built-in subcortical atlas name
    such as ``brainnetome_sc`` instead expects scores ordered as cortical regions followed
    by that atlas's regions.
    """
    views = views or ["left_lateral", "left_medial", "right_lateral", "right_medial", "anterior", "superior"]
    resolved_atlas = resolve_atlas_argument(atlas, mesh_subcortical=subcortical_atlas is None)
    vminmax = _score_limits(node_scores)

    if subcortical_atlas is None:
        region_names = parcellation_region_names(resolved_atlas)
        if len(node_scores) != len(region_names):
            raise ValueError(
                f"node_scores length ({len(node_scores)}) does not match atlas regions "
                f"({len(region_names)})."
            )
        surface_data = {
            name: float(score) for name, score in zip(region_names, node_scores, strict=True)
        }
        cortical_data = surface_data
        subcortical_data = surface_data
        subcortical_kwargs = resolved_atlas.subcortical_plot_kwargs()
    else:
        cortical_names = cortical_region_names(resolved_atlas)
        subcortical_names = builtin_subcortical_region_names(subcortical_atlas)
        if not subcortical_names:
            raise ValueError(f"No subcortical regions found for atlas {subcortical_atlas!r}.")
        expected = len(cortical_names) + len(subcortical_names)
        if len(node_scores) != expected:
            raise ValueError(
                f"node_scores length ({len(node_scores)}) does not match cortical regions "
                f"({len(cortical_names)}) plus {subcortical_atlas} regions ({len(subcortical_names)})."
            )
        cortical_scores = node_scores[: len(cortical_names)]
        subcortical_scores = node_scores[len(cortical_names) :]
        cortical_data = {
            name: float(score) for name, score in zip(cortical_names, cortical_scores, strict=True)
        }
        subcortical_data = {
            name: float(score) for name, score in zip(subcortical_names, subcortical_scores, strict=True)
        }
        subcortical_kwargs = {"atlas": subcortical_atlas}

    _save_region_figure(
        plot_fn=yab.plot_cortical,
        data=cortical_data,
        output_path=output_path,
        title=title,
        views=views,
        cmap=cmap,
        vminmax=vminmax,
        plot_kwargs=resolved_atlas.cortical_plot_kwargs(),
    )
    saved_paths = [output_path]
    if subcortical_kwargs is not None:
        subcortical_path = _subcortical_companion_path(output_path)
        subcortical_title = f"{title} subcortical" if title else "subcortical"
        _save_region_figure(
            plot_fn=yab.plot_subcortical,
            data=subcortical_data,
            output_path=subcortical_path,
            title=subcortical_title,
            views=views,
            cmap=cmap,
            vminmax=vminmax,
            plot_kwargs=subcortical_kwargs,
        )
        saved_paths.append(subcortical_path)
    return saved_paths


def _score_limits(node_scores: np.ndarray) -> list[float]:
    finite = np.asarray(node_scores)[np.isfinite(node_scores)]
    if finite.size == 0:
        return [0.0, 1.0]
    return [float(finite.min()), float(finite.max())]


def _save_region_figure(
    *,
    plot_fn,
    data: dict[str, float],
    output_path: Path,
    title: str | None,
    views: list[str],
    cmap: str,
    vminmax: list[float],
    plot_kwargs: dict[str, str],
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6), dpi=200)
    plot_fn(
        data=data,
        ax=ax,
        views=views,
        cmap=cmap,
        vminmax=vminmax,
        **plot_kwargs,
    )
    if title:
        ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
