"""Experimental legacy ParaVision 2.x-3.x support (FILE_FORMAT.md §4.2, §6, §8).

All tests are synthetic and validate reconstructions without ``visu_pars``
(``reco`` and/or ``d3proc``) and experiments using ``imnd`` in place of ``method``.
"""

import numpy as np
import pytest

from brukerapi.dataset import LOAD_STAGES, Dataset
from brukerapi.exceptions import IncompleteDataset, InvalidDataset
from brukerapi.folders import Processing, Study
from test.synthetic import Verbatim, write_binary, write_jcampdx


def test_legacy_pv3_2dseq_loads_from_reco_and_d3proc_without_visu_pars(tmp_path):
    study_dir = tmp_path / "legacy_pv3"
    exp = study_dir / "11"
    proc = exp / "pdata" / "1"
    write_jcampdx(study_dir / "subject", {"SUBJECT_id": ["<legacy>"], "SUBJECT_study_nr": 1})
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_sw_version": ["<PV 3.0.1>"],
            "ACQ_dim": 2,
            "NI": 1,
            "NR": 1,
            "PULPROG": ["<msme_tomo.ppg>"],
        },
    )
    write_jcampdx(exp / "imnd", {"IMND_method": ["<MSME_TOMO>"]})
    write_jcampdx(
        proc / "reco",
        {
            "RECO_size": np.array([4, 6]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_transposition": 0,
            "RECO_map_slope": 0.5,
            "RECO_map_offset": 10.0,
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
    )
    write_jcampdx(
        proc / "d3proc",
        {
            "DATTYPE": "ip_short",
            "IM_SIX": 4,
            "IM_SIY": 6,
            "IM_SIZ": 1,
            "IM_SIT": 1,
            "PR_STA": np.zeros(16),
        },
    )
    raw = np.arange(24, dtype="<i2").reshape((4, 6, 1), order="F")
    write_binary(proc / "2dseq", raw, np.dtype("<i2"))

    study = Study(study_dir)
    assert len(study.get_processing_list()) == 1
    assert Processing.is_processing_folder(proc)

    dataset = Dataset(proc / "2dseq")
    assert dataset.pv_version == "3.0.1"
    assert dataset.numpy_dtype == np.dtype("<i2")
    assert dataset.shape_block == (4, 6)
    assert dataset.shape_frames == (1,)
    assert dataset.dim_type == ["spatial", "spatial", "frame"]
    # spec 3.4: real = stored / RECO_map_slope + RECO_map_offset
    assert np.allclose(dataset.data, raw.astype(float) / 0.5 + 10.0)
    assert np.array_equal(dataset._schema.serialize(dataset.data, dataset._schema.layouts).astype("<i2"), raw)


def test_legacy_pv2_big_endian_multi_rep_tiles_reco_map_slope(tmp_path):
    exp = tmp_path / "10"
    proc = exp / "pdata" / "1"
    write_jcampdx(exp / "acqp", {"ACQ_sw_version": ["<PV 2.1.1>"], "ACQ_dim": 2, "NI": 3, "NR": 4})
    write_jcampdx(
        proc / "reco",
        {
            "RECO_size": np.array([4, 4]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "bigEndian",
            "RECO_transposition": np.zeros(3, dtype=int),
            "RECO_map_slope": np.array([0.5, 1.0, 2.0]),
            "RECO_map_offset": np.array([0.0, 1.0, 2.0]),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
    )
    write_jcampdx(
        proc / "d3proc",
        {
            "DATTYPE": 3,
            "IM_SIX": 4,
            "IM_SIY": 4,
            "IM_SIZ": 12,
            "IM_SIT": 1,
            "PR_STA": np.array([0] * 15 + [1]),
        },
    )
    raw = np.full((4, 4, 12), 10, dtype=">i2")
    write_binary(proc / "2dseq", raw, np.dtype(">i2"))

    dataset = Dataset(proc / "2dseq")
    assert dataset.pv_version == "2.1.1"
    assert dataset.numpy_dtype == np.dtype(">i2")
    assert dataset.data.shape == (4, 4, 12)
    assert dataset.dim_type == ["spatial", "spatial", "frame"]
    for rep in range(4):
        assert np.allclose(dataset.data[:, :, rep * 3 + 0], 20.0)
        assert np.allclose(dataset.data[:, :, rep * 3 + 1], 11.0)
        assert np.allclose(dataset.data[:, :, rep * 3 + 2], 7.0)


def test_legacy_pv2_3d_transposed_2dseq_preserves_3d_shape_block(tmp_path):
    exp = tmp_path / "13"
    proc = exp / "pdata" / "1"
    write_jcampdx(exp / "acqp", {"ACQ_sw_version": ["<PV 2.1.1>"], "ACQ_dim": 3, "NI": 1, "NR": 1})
    write_jcampdx(
        proc / "reco",
        {
            "RECO_size": np.array([8, 4, 6]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "bigEndian",
            "RECO_transposition": 1,
            "RECO_map_slope": 1.0,
            "RECO_map_offset": 0.0,
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
    )
    write_jcampdx(
        proc / "d3proc",
        {
            "DATTYPE": 3,
            "IM_SIX": 4,
            "IM_SIY": 8,
            "IM_SIZ": 6,
            "IM_SIT": 1,
            "PR_STA": np.array([0] * 15 + [1]),
        },
    )
    raw = np.arange(4 * 8 * 6, dtype=">i2").reshape((4, 8, 6, 1), order="F")
    write_binary(proc / "2dseq", raw, np.dtype(">i2"))

    dataset = Dataset(proc / "2dseq")
    assert dataset.shape_block == (4, 8, 6)
    assert dataset.shape_frames == (1,)
    assert dataset.data.shape == (4, 8, 6, 1)
    assert dataset.dim_type == ["spatial", "spatial", "spatial", "frame"]
    assert np.allclose(dataset.data, raw.astype(float))


def test_legacy_d3proc_only_2dseq_loads_without_visu_pars_or_reco(tmp_path):
    proc = tmp_path / "1" / "pdata" / "1"
    write_jcampdx(
        proc / "d3proc",
        {
            "DATTYPE": 3,
            "IM_SIX": 3,
            "IM_SIY": 4,
            "IM_SIZ": 2,
            "IM_SIT": 1,
            "PR_STA": np.array([0] * 15 + [1]),
        },
    )
    raw = np.arange(24, dtype=">i2").reshape((3, 4, 2), order="F")
    write_binary(proc / "2dseq", raw, np.dtype(">i2"))

    dataset = Dataset(proc / "2dseq")
    assert dataset.pv_version == ""
    assert dataset.numpy_dtype == np.dtype(">i2")
    assert dataset.data.shape == (3, 4, 2)
    assert np.allclose(dataset.data, raw.astype(float))


def test_legacy_fid_accepts_imnd_when_method_is_absent(tmp_path):
    exp = tmp_path / "11"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_sw_version": ["<PV 3.0.1>"],
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "GO_block_size": "continuous",
            "BYTORDA": "little",
            "ACQ_dim": 2,
            "ACQ_dim_desc": Verbatim("( 2 )\nSpatial Spatial"),
            "ACQ_size": np.array([8, 2]),
            "NI": 1,
            "NR": 1,
            "ACQ_phase_factor": 1,
            "PULPROG": ["<FLASH.ppg>"],
        },
    )
    write_jcampdx(exp / "imnd", {"IMND_method": ["<FLASH_TOMO>"]})
    write_binary(exp / "fid", np.arange(16, dtype="<i4"), np.dtype("<i4"))

    dataset = Dataset(exp / "fid", load=LOAD_STAGES["properties"])
    assert "imnd" in dataset.parameters
    assert dataset["IMND_method"].value == "FLASH_TOMO"
    assert dataset.scheme_id == "CART_2D"


def test_legacy_2dseq_rejects_missing_or_empty_metadata(tmp_path):
    missing = tmp_path / "missing"
    missing.mkdir()
    (missing / "2dseq").write_bytes(b"\x00" * 16)
    with pytest.raises(IncompleteDataset, match="missing required parameter file: visu_pars"):
        Dataset(missing / "2dseq", load=LOAD_STAGES["parameters"])

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "2dseq").write_bytes(b"")
    (empty / "reco").write_bytes(b"")
    with pytest.raises(InvalidDataset, match=r"empty or incomplete reconstruction: empty 2dseq.*reco"):
        Dataset(empty / "2dseq", load=LOAD_STAGES["parameters"])
