"""Unit tests for mmgnn.viz.custom_atlas helpers (no full CIFTI pipeline)."""

from pathlib import Path

import numpy as np
import pytest

from unittest.mock import patch

from mmgnn.viz.custom_atlas import (
    ResolvedAtlas,
    _atlas_name_from_dlabel,
    _clean_region_name,
    _cortical_output_dir,
    _cortical_region_ids,
    _find_dlabel_file,
    _find_label_tsv,
    _prepare_subcortical_meshes,
    _read_label_tsv,
    _rgb_to_hex,
    _scatter_structure_labels,
    _write_cortical_lut_from_tsv,
    cortical_atlas_dir,
    cortical_region_names,
    resolve_atlas_argument,
    subcortical_atlas_dir,
)


class TestResolvedAtlas:
    def test_builtin_kwargs(self):
        atlas = ResolvedAtlas(builtin_name="schaefer")
        assert atlas.is_custom is False
        assert atlas.plot_kwargs() == {"atlas": "schaefer"}
        assert atlas.cortical_plot_kwargs() == {"atlas": "schaefer"}
        assert atlas.subcortical_plot_kwargs() is None

    def test_custom_kwargs(self, tmp_path: Path):
        atlas = ResolvedAtlas(custom_atlas_dir=tmp_path)
        assert atlas.is_custom is True
        with pytest.raises(ValueError, match="Built-in atlas name"):
            atlas.plot_kwargs()
        assert atlas.cortical_plot_kwargs() == {
            "custom_atlas_path": str(tmp_path / "yabplot" / "cortical")
        }
        assert atlas.subcortical_plot_kwargs() is None

    def test_custom_subcortical_kwargs(self, tmp_path: Path):
        mesh_dir = subcortical_atlas_dir(tmp_path)
        mesh_dir.mkdir(parents=True)
        (mesh_dir / "Thalamus_L.vtk").write_bytes(b"vtk")
        atlas = ResolvedAtlas(custom_atlas_dir=tmp_path)
        assert atlas.subcortical_plot_kwargs() == {"custom_atlas_path": str(mesh_dir)}

    def test_empty_raises(self):
        atlas = ResolvedAtlas()
        with pytest.raises(ValueError, match="builtin_name or custom_atlas_dir"):
            atlas.cortical_plot_kwargs()


class TestPureHelpers:
    def test_clean_region_name(self):
        assert _clean_region_name("Left / Frontal") == "Left_-_Frontal"

    def test_rgb_to_hex(self):
        assert _rgb_to_hex(255, 0, 16) == "#ff0010"

    def test_atlas_name_from_dlabel(self):
        path = Path("sub-01_atlas-Schaefer2018_den-32k.dlabel.nii")
        assert _atlas_name_from_dlabel(path) == "Schaefer2018"
        # Fallback uses parent.parent.name when no _atlas- token
        nested = Path("/data/MyAtlas/parcels/labels.dlabel.nii")
        assert _atlas_name_from_dlabel(nested) == "MyAtlas"


class TestCorticalPaths:
    def test_prefers_cortical_subdir(self, tmp_path: Path):
        cortical = tmp_path / "yabplot" / "cortical"
        cortical.mkdir(parents=True)
        assert _cortical_output_dir(tmp_path) == cortical
        assert cortical_atlas_dir(tmp_path) == cortical

    def test_legacy_yabplot_fallback(self, tmp_path: Path):
        legacy = tmp_path / "yabplot"
        legacy.mkdir()
        (legacy / "atlas.csv").write_text("1\n", encoding="utf-8")
        assert _cortical_output_dir(tmp_path) == legacy


class TestDiscovery:
    def test_find_single_dlabel(self, tmp_path: Path):
        dlabel = tmp_path / "atlas.dlabel.nii"
        dlabel.write_bytes(b"nii")
        assert _find_dlabel_file(tmp_path) == dlabel

    def test_find_dlabel_missing(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="No .dlabel.nii"):
            _find_dlabel_file(tmp_path)

    def test_find_dlabel_prefers_unique_32k(self, tmp_path: Path):
        a = tmp_path / "atlas_den-32k.dlabel.nii"
        b = tmp_path / "atlas_den-164k.dlabel.nii"
        a.write_bytes(b"a")
        b.write_bytes(b"b")
        assert _find_dlabel_file(tmp_path) == a

    def test_find_dlabel_ambiguous(self, tmp_path: Path):
        (tmp_path / "a.dlabel.nii").write_bytes(b"a")
        (tmp_path / "b.dlabel.nii").write_bytes(b"b")
        with pytest.raises(ValueError, match="Multiple .dlabel.nii"):
            _find_dlabel_file(tmp_path)

    def test_find_label_tsv_sidecar(self, tmp_path: Path):
        dlabel = tmp_path / "atlas.dlabel.nii"
        tsv = tmp_path / "atlas.tsv"
        dlabel.write_bytes(b"nii")
        tsv.write_text("index\tlabel\n", encoding="utf-8")
        assert _find_label_tsv(dlabel) == tsv

    def test_find_label_tsv_missing(self, tmp_path: Path):
        dlabel = tmp_path / "atlas.dlabel.nii"
        dlabel.write_bytes(b"nii")
        with pytest.raises(FileNotFoundError, match="Could not find label TSV"):
            _find_label_tsv(dlabel)


class TestTsvAndLut:
    def test_read_label_tsv_requires_columns(self, tmp_path: Path):
        path = tmp_path / "labels.tsv"
        path.write_text("index\tlabel\n1\tA\n", encoding="utf-8")
        with pytest.raises(ValueError, match="must contain columns"):
            _read_label_tsv(path)

    def test_write_cortical_lut(self, tmp_path: Path):
        tsv = tmp_path / "labels.tsv"
        tsv.write_text(
            "index\tlabel\tcolor_red\tcolor_green\tcolor_blue\n"
            "1\tLeft A\t10\t20\t30\n"
            "2\tRight/B\t1\t2\t3\n"
            "3\tUnused\t0\t0\t0\n",
            encoding="utf-8",
        )
        lut = tmp_path / "atlas.txt"
        vertex_labels = np.array([0, 1, 1, 2], dtype=int)
        _write_cortical_lut_from_tsv(tsv, vertex_labels, lut)
        text = lut.read_text(encoding="utf-8")
        assert "1  Left_A  10  20  30  0" in text
        assert "2  Right-B  1  2  3  0" in text
        assert "Unused" not in text

    def test_cortical_region_ids(self, tmp_path: Path):
        csv_path = tmp_path / "atlas.csv"
        np.savetxt(csv_path, np.array([0, 1, 2, 2]), fmt="%i")
        assert _cortical_region_ids(tmp_path) == {1, 2}


class TestSubcorticalMeshes:
    def test_scatter_skips_cortex_and_writes_volume_parcels(self):
        volume = np.zeros((4, 4, 4), dtype=np.int32)
        skipped = _scatter_structure_labels(
            volume,
            structure_name="CIFTI_STRUCTURE_CORTEX_LEFT",
            labels=np.array([9]),
            voxels=np.array([[1, 1, 1]]),
        )
        assert skipped is False
        assert volume[1, 1, 1] == 0

        wrote = _scatter_structure_labels(
            volume,
            structure_name="CIFTI_STRUCTURE_THALAMUS_LEFT",
            labels=np.array([7, 8]),
            voxels=np.array([[1, 0, 0], [2, 0, 0]]),
        )
        assert wrote is True
        assert volume[1, 0, 0] == 7
        assert volume[2, 0, 0] == 8
        assert volume[0, 0, 0] == 0

    def test_prepare_meshes_excludes_cortical_ids(self, tmp_path: Path):
        cortical = tmp_path / "cortical"
        cortical.mkdir()
        np.savetxt(cortical / "atlas.csv", np.array([0, 1]), fmt="%i")
        tsv = tmp_path / "labels.tsv"
        tsv.write_text(
            "index\tlabel\tcolor_red\tcolor_green\tcolor_blue\n"
            "1\tCortex\t1\t2\t3\n"
            "2\tLeft Thalamus\t4\t5\t6\n",
            encoding="utf-8",
        )
        volume = np.zeros((2, 2, 2), dtype=np.int32)
        captured: dict[str, object] = {}

        def fake_build(nii, labels, out):
            captured["labels"] = labels
            captured["nii"] = nii
            Path(out, "Left_Thalamus.vtk").write_text("vtk", encoding="utf-8")

        with (
            patch(
                "mmgnn.viz.custom_atlas._subcortical_label_volume",
                return_value=(volume, np.eye(4)),
            ),
            patch("yabplot.build_subcortical_atlas", side_effect=fake_build),
        ):
            _prepare_subcortical_meshes(
                Path("unused.dlabel.nii"),
                tsv,
                cortical,
                tmp_path / "sub",
            )

        assert captured["labels"] == {2: "Left_Thalamus"}

    def test_prepare_meshes_without_volume_skips_build(self, tmp_path: Path):
        cortical = tmp_path / "cortical"
        cortical.mkdir()
        np.savetxt(cortical / "atlas.csv", np.array([1]), fmt="%i")
        tsv = tmp_path / "labels.tsv"
        tsv.write_text(
            "index\tlabel\tcolor_red\tcolor_green\tcolor_blue\n1\tCortex\t1\t2\t3\n",
            encoding="utf-8",
        )
        subcortical = tmp_path / "sub"
        with (
            patch("mmgnn.viz.custom_atlas._subcortical_label_volume", return_value=(None, None)),
            patch("yabplot.build_subcortical_atlas") as build,
        ):
            _prepare_subcortical_meshes(Path("unused.dlabel.nii"), tsv, cortical, subcortical)

        build.assert_not_called()
        assert (subcortical / "atlas_LUT.txt").read_text(encoding="utf-8") == ""

    def test_cortical_region_names_follow_lut_order(self, tmp_path: Path):
        cortical = tmp_path / "yabplot" / "cortical"
        cortical.mkdir(parents=True)
        (cortical / "atlas.txt").write_text(
            "2  Second  1  2  3  0\n1  First  4  5  6  0\n",
            encoding="utf-8",
        )
        names = cortical_region_names(ResolvedAtlas(custom_atlas_dir=tmp_path))
        assert names == ["Second", "First"]


class TestResolveAtlasArgument:
    def test_builtin_name(self):
        resolved = resolve_atlas_argument("schaefer")
        assert resolved.builtin_name == "schaefer"
        assert resolved.custom_atlas_dir is None

    def test_directory_missing_dlabel_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="No .dlabel.nii file found"):
            resolve_atlas_argument(str(tmp_path))
