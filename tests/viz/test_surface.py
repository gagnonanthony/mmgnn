"""Unit tests for mmgnn.viz.surface (yabplot plotting stubbed)."""

from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from mmgnn.viz.custom_atlas import ResolvedAtlas
from mmgnn.viz.surface import (
    _embedding_surface_path,
    build_group_node_embeddings,
    build_subject_node_embeddings,
    load_subject_ids,
    load_subject_node_embeddings,
    plot_node_embedding_surfaces,
    plot_node_scores_surface,
)


def _write_embeddings(data_dir: Path, subject_id: str, arr: np.ndarray) -> None:
    subject_dir = data_dir / "subjects" / subject_id
    subject_dir.mkdir(parents=True, exist_ok=True)
    np.save(subject_dir / "node_embeddings.npy", arr)


class TestEmbeddingsIO:
    def test_round_trip(self, tmp_path: Path):
        arr = np.arange(12, dtype=np.float32).reshape(4, 3)
        _write_embeddings(tmp_path, "sub-001", arr)
        loaded = load_subject_node_embeddings(tmp_path, "sub-001")
        np.testing.assert_array_equal(loaded, arr)
        np.testing.assert_array_equal(
            build_subject_node_embeddings(data_dir=tmp_path, subject_id="sub-001"),
            arr,
        )

    def test_missing_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="Node embeddings not found"):
            load_subject_node_embeddings(tmp_path, "missing")

    def test_non_2d_raises(self, tmp_path: Path):
        _write_embeddings(tmp_path, "sub-001", np.arange(3, dtype=np.float32))
        with pytest.raises(ValueError, match="shape"):
            load_subject_node_embeddings(tmp_path, "sub-001")


class TestGroupAggregate:
    def test_mean_signed_and_abs(self, tmp_path: Path):
        a = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float32)
        b = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
        _write_embeddings(tmp_path, "sub-001", a)
        _write_embeddings(tmp_path, "sub-002", b)

        signed = build_group_node_embeddings(
            data_dir=tmp_path, subject_ids=["sub-001", "sub-002"], aggregate="mean_signed"
        )
        np.testing.assert_allclose(signed, (a + b) / 2.0)

        abs_mean = build_group_node_embeddings(
            data_dir=tmp_path, subject_ids=["sub-001", "sub-002"], aggregate="mean_abs"
        )
        np.testing.assert_allclose(abs_mean, (np.abs(a) + np.abs(b)) / 2.0)

    def test_inconsistent_shapes_raise(self, tmp_path: Path):
        _write_embeddings(tmp_path, "sub-001", np.ones((4, 2), dtype=np.float32))
        _write_embeddings(tmp_path, "sub-002", np.ones((3, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="Inconsistent node counts"):
            build_group_node_embeddings(
                data_dir=tmp_path, subject_ids=["sub-001", "sub-002"]
            )

        _write_embeddings(tmp_path, "sub-002", np.ones((4, 3), dtype=np.float32))
        with pytest.raises(ValueError, match="Inconsistent embedding dimensions"):
            build_group_node_embeddings(
                data_dir=tmp_path, subject_ids=["sub-001", "sub-002"]
            )


class TestEmbeddingSurfacePath:
    def test_file_suffix(self, tmp_path: Path):
        out = tmp_path / "map.png"
        assert _embedding_surface_path(out, 2) == tmp_path / "map_dim03.png"

    def test_directory(self, tmp_path: Path):
        out = tmp_path / "maps"
        assert _embedding_surface_path(out, 1) == out / "embedding_dim_02.png"
        assert out.is_dir()


class TestLoadSubjectIds:
    def test_skips_blanks(self, tmp_path: Path):
        path = tmp_path / "subjects.txt"
        path.write_text("sub-001\n\n  sub-002  \n", encoding="utf-8")
        assert load_subject_ids(path) == ["sub-001", "sub-002"]

    def test_empty_raises(self, tmp_path: Path):
        path = tmp_path / "subjects.txt"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(ValueError, match="No subject IDs"):
            load_subject_ids(path)


class TestPlotting:
    def test_score_length_mismatch(self, tmp_path: Path):
        with patch("yabplot.data.get_atlas_regions", return_value=["a", "b"]):
            with pytest.raises(ValueError, match="does not match atlas regions"):
                plot_node_scores_surface(
                    node_scores=np.array([1.0]),
                    atlas="schaefer",
                    output_path=tmp_path / "out.png",
                )

    def test_builtin_cortical_atlas_skips_subcortical(self, tmp_path: Path):
        embeddings = np.ones((3, 2), dtype=np.float32)
        out = tmp_path / "surfaces"
        with (
            patch("yabplot.data.get_atlas_regions", return_value=["r0", "r1", "r2"]),
            patch("mmgnn.viz.surface.yab.plot_cortical") as plot_cortical,
            patch("mmgnn.viz.surface.yab.plot_subcortical") as plot_subcortical,
        ):
            paths = plot_node_embedding_surfaces(
                node_embeddings=embeddings,
                atlas="schaefer",
                output_path=out,
                title_prefix="test",
            )

        assert len(paths) == 2
        assert plot_cortical.call_count == 2
        plot_subcortical.assert_not_called()
        for path in paths:
            assert path.is_file()
            assert "subcortical" not in path.name

    def test_custom_meshes_plot_full_score_dict(self, tmp_path: Path):
        atlas_dir = tmp_path / "atlas"
        mesh_dir = atlas_dir / "yabplot" / "subcortical"
        mesh_dir.mkdir(parents=True)
        (mesh_dir / "Thalamus_L.vtk").write_bytes(b"vtk")
        resolved = ResolvedAtlas(custom_atlas_dir=atlas_dir)
        scores = np.array([1.0, 4.0, 9.0])
        out = tmp_path / "dim.png"
        with (
            patch("mmgnn.viz.surface.resolve_atlas_argument", return_value=resolved) as resolve,
            patch(
                "mmgnn.viz.surface.parcellation_region_names",
                return_value=["A", "B", "Thalamus_L"],
            ),
            patch("mmgnn.viz.surface.yab.plot_cortical") as plot_cortical,
            patch("mmgnn.viz.surface.yab.plot_subcortical") as plot_subcortical,
        ):
            paths = plot_node_scores_surface(
                node_scores=scores,
                atlas=str(atlas_dir),
                output_path=out,
                title="scores",
            )

        resolve.assert_called_once_with(str(atlas_dir), mesh_subcortical=True)
        expected = {"A": 1.0, "B": 4.0, "Thalamus_L": 9.0}
        assert plot_cortical.call_args.kwargs["data"] == expected
        assert plot_subcortical.call_args.kwargs["data"] == expected
        assert plot_subcortical.call_args.kwargs["custom_atlas_path"] == str(mesh_dir)
        assert plot_cortical.call_args.kwargs["vminmax"] == [1.0, 9.0]
        assert plot_subcortical.call_args.kwargs["vminmax"] == [1.0, 9.0]
        assert paths == [out, out.with_name("dim_subcortical.png")]
        assert paths[1].is_file()

    def test_brainnetome_sc_splits_scores(self, tmp_path: Path):
        atlas_dir = tmp_path / "atlas"
        cortical = atlas_dir / "yabplot" / "cortical"
        cortical.mkdir(parents=True)
        (cortical / "atlas.txt").write_text(
            "1  CortexA  10  20  30  0\n2  CortexB  1  2  3  0\n",
            encoding="utf-8",
        )
        resolved = ResolvedAtlas(custom_atlas_dir=atlas_dir)
        scores = np.array([1.0, 2.0, 10.0, 20.0])
        out = tmp_path / "map_dim01.png"
        with (
            patch("mmgnn.viz.surface.resolve_atlas_argument", return_value=resolved) as resolve,
            patch(
                "mmgnn.viz.surface.builtin_subcortical_region_names",
                return_value=["mAmyg_L", "mAmyg_R"],
            ) as subcortical_names,
            patch("mmgnn.viz.surface.yab.plot_cortical") as plot_cortical,
            patch("mmgnn.viz.surface.yab.plot_subcortical") as plot_subcortical,
        ):
            paths = plot_node_scores_surface(
                node_scores=scores,
                atlas=str(atlas_dir),
                output_path=out,
                subcortical_atlas="brainnetome_sc",
            )

        resolve.assert_called_once_with(str(atlas_dir), mesh_subcortical=False)
        subcortical_names.assert_called_once_with("brainnetome_sc")
        assert plot_cortical.call_args.kwargs["data"] == {"CortexA": 1.0, "CortexB": 2.0}
        assert plot_cortical.call_args.kwargs["custom_atlas_path"] == str(cortical)
        assert plot_subcortical.call_args.kwargs["atlas"] == "brainnetome_sc"
        assert "custom_atlas_path" not in plot_subcortical.call_args.kwargs
        assert plot_subcortical.call_args.kwargs["data"] == {"mAmyg_L": 10.0, "mAmyg_R": 20.0}
        assert plot_cortical.call_args.kwargs["vminmax"] == [1.0, 20.0]
        assert plot_subcortical.call_args.kwargs["vminmax"] == [1.0, 20.0]
        assert paths == [out, out.with_name("map_dim01_subcortical.png")]
        assert paths[1].is_file()

    def test_brainnetome_length_mismatch(self, tmp_path: Path):
        atlas_dir = tmp_path / "atlas"
        cortical = atlas_dir / "yabplot" / "cortical"
        cortical.mkdir(parents=True)
        (cortical / "atlas.txt").write_text("1  CortexA  1  2  3  0\n", encoding="utf-8")
        resolved = ResolvedAtlas(custom_atlas_dir=atlas_dir)
        with (
            patch("mmgnn.viz.surface.resolve_atlas_argument", return_value=resolved),
            patch(
                "mmgnn.viz.surface.builtin_subcortical_region_names",
                return_value=["mAmyg_L", "mAmyg_R"],
            ),
            pytest.raises(ValueError, match=r"plus brainnetome_sc regions \(2\)"),
        ):
            plot_node_scores_surface(
                node_scores=np.array([1.0, 2.0]),
                atlas=str(atlas_dir),
                output_path=tmp_path / "out.png",
                subcortical_atlas="brainnetome_sc",
            )
