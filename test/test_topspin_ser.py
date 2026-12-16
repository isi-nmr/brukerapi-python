"""TopSpin ``ser`` and ``pv2tsdata/<procno>/`` support (FILE_FORMAT.md §3.2, §3.5)."""

import numpy as np
import pytest

from brukerapi.dataset import Dataset
from brukerapi.exceptions import InvalidDataset, UnsupportedDatasetType
from brukerapi.folders import Folder
from test.synthetic import write_binary, write_jcampdx


def _make_padded_ser(td, outer_shape, dtype):
    words_per_kblock = 1024 // dtype.itemsize
    block_words = int(np.ceil(td / words_per_kblock)) * words_per_kblock
    stored = np.zeros((block_words, *outer_shape), dtype=dtype, order="F")
    values = np.arange(1, td * int(np.prod(outer_shape)) + 1, dtype=dtype).reshape((td, *outer_shape), order="F")
    stored[:td, ...] = values
    return stored, values


@pytest.mark.parametrize(
    ("dtypa", "bytorda", "expected_dtype"),
    [
        (None, 0, np.dtype("<i4")),
        (0, 0, np.dtype("<i4")),
        (0, 1, np.dtype(">i4")),
        (1, 0, np.dtype("<f4")),
        (1, 1, np.dtype(">f4")),
        (2, 0, np.dtype("<f8")),
        (2, 1, np.dtype(">f8")),
        ("Int", 0, np.dtype("<i4")),
        ("Float", 1, np.dtype(">f4")),
        ("Double", 0, np.dtype("<f8")),
    ],
)
def test_ser_honors_dtypa_bytorda_and_1024_byte_padding(tmp_path, dtypa, bytorda, expected_dtype):
    exp = tmp_path / "100"
    td = 300  # Not a multiple of 256 int32 words or 128 float64 words -> requires 1024-byte padding.
    acqus = {"TD": td, "BYTORDA": bytorda, "AQ_mod": 3, "SW_h": 5000.0, "GRPDLY": 67.98, "SFO1": 400.3, "NC": 0}
    if dtypa is not None:
        acqus["DTYPA"] = dtypa
    write_jcampdx(exp / "acqus", acqus)
    write_jcampdx(exp / "acqu2s", {"TD": 4})

    stored, values = _make_padded_ser(td, (4,), expected_dtype)
    write_binary(exp / "ser", stored, expected_dtype)

    dataset = Dataset(exp / "ser")

    assert dataset.numpy_dtype == expected_dtype
    assert dataset.shape_storage == stored.shape
    assert dataset.data.shape == (td // 2, 4)
    assert dataset.dim_type == ["sample", "indirect_1"]
    assert dataset.sw_hz == 5000.0
    assert np.isclose(dataset.dwell_s, 1.0 / 5000.0 / 2.0)
    assert np.isclose(dataset.group_delay, 67.98)
    expected = values[0::2, :] + 1j * values[1::2, :]
    assert np.array_equal(dataset.data, expected)
    assert np.array_equal(dataset._schema.serialize(dataset.data, dataset._schema.layouts), stored)


@pytest.mark.parametrize("dtypa", [99, "Unknown"])
def test_ser_rejects_an_explicit_unknown_dtypa(tmp_path, dtypa):
    write_jcampdx(tmp_path / "acqus", {"TD": 16, "DTYPA": dtypa, "BYTORDA": 0, "AQ_mod": 3})
    write_jcampdx(tmp_path / "acqu2s", {"TD": 2})
    dtype = np.dtype("<i4")
    stored, _ = _make_padded_ser(16, (2,), dtype)
    write_binary(tmp_path / "ser", stored, dtype)

    with pytest.raises(InvalidDataset, match="DTYPA"):
        Dataset(tmp_path / "ser")


@pytest.mark.parametrize(
    ("filename", "export_path", "id_suffix"),
    [("ser", "2", "2"), ("fid", "2", "2"), ("fid", "2/voxel/1", "2_voxel_1")],
)
def test_folder_report_keeps_pv2tsdata_exports_from_different_scans(tmp_path, filename, export_path, id_suffix):
    dtype = np.dtype("<f8")
    outer_shape = (2,) if filename == "ser" else ()
    stored, _ = _make_padded_ser(16, outer_shape, dtype)
    for scan in (10, 11):
        proc = tmp_path / str(scan) / "pv2tsdata" / export_path
        write_jcampdx(proc / "acqus", {"TD": 16, "DTYPA": 2, "BYTORDA": 0, "AQ_mod": 3, "SW_h": scan * 100.0})
        if filename == "ser":
            write_jcampdx(proc / "acqu2s", {"TD": 2})
        write_binary(proc / filename, stored, dtype)

    reports = Folder(tmp_path).to_dict(props=["sw_hz"])
    assert reports == {
        f"{filename.upper()}_10_{id_suffix}": {"sw_hz": 1000.0},
        f"{filename.upper()}_11_{id_suffix}": {"sw_hz": 1100.0},
    }


def test_pv2tsdata_3d_double_ser_and_directory_discovery(tmp_path):
    """Spec 3.2 / 3.5: PV360 3.0+ Export To TopSpin writes pv2tsdata/<procno>/ser
    as DTYPA=2 (float64) with acqu2s/acqu3s indirect dimensions and no acqp/method."""
    proc_dir = tmp_path / "19" / "pv2tsdata" / "2"
    write_jcampdx(proc_dir / "acqus", {"TD": 128, "DTYPA": 2, "BYTORDA": 0, "AQ_mod": 3, "NC": 0, "SW_h": 5000.0})
    write_jcampdx(proc_dir / "acqu2s", {"TD": 3})
    write_jcampdx(proc_dir / "acqu3s", {"TD": 2})

    dtype = np.dtype("<f8")
    stored, values = _make_padded_ser(128, (3, 2), dtype)
    write_binary(proc_dir / "ser", stored, dtype)

    # Both direct path and directory constructor load ser cleanly.
    ds = Dataset(proc_dir)
    assert ds.type == "ser"
    assert ds.numpy_dtype == dtype
    assert ds.data.shape == (64, 3, 2)
    assert ds.dim_type == ["sample", "indirect_1", "indirect_2"]
    assert np.allclose(ds.data, values[0::2, ...] + 1j * values[1::2, ...])

    folder = Folder(tmp_path / "19" / "pv2tsdata")
    discovered = folder.get_dataset_list_rec()
    assert [item.path for item in discovered] == [proc_dir / "ser"]


def test_ser_nc_scaling_applies_to_integer_payloads_and_supports_opt_out(tmp_path):
    exp = tmp_path / "10"
    write_jcampdx(exp / "acqus", {"TD": 16, "DTYPA": 0, "BYTORDA": 0, "AQ_mod": 3, "NC": -5})
    write_jcampdx(exp / "acqu2s", {"TD": 2})
    dtype = np.dtype("<i4")
    stored, values = _make_padded_ser(16, (2,), dtype)
    write_binary(exp / "ser", stored, dtype)

    scaled = Dataset(exp / "ser")
    unscaled = Dataset(exp / "ser", scale=False)

    raw_complex = values[0::2, :] + 1j * values[1::2, :]
    assert np.allclose(scaled.data, raw_complex * (2.0**-5))
    assert np.array_equal(unscaled.data, raw_complex)
    assert np.array_equal(scaled._schema.serialize(scaled.data, scaled._schema.layouts), stored)

    # Float payloads ignore NC scaling.
    flt = tmp_path / "11"
    write_jcampdx(flt / "acqus", {"TD": 16, "DTYPA": 2, "BYTORDA": 0, "AQ_mod": 3, "NC": -5})
    write_jcampdx(flt / "acqu2s", {"TD": 2})
    f_dtype = np.dtype("<f8")
    f_stored, f_values = _make_padded_ser(16, (2,), f_dtype)
    write_binary(flt / "ser", f_stored, f_dtype)
    f_ds = Dataset(flt / "ser")
    assert np.array_equal(f_ds.data, f_values[0::2, :] + 1j * f_values[1::2, :])


@pytest.mark.parametrize("parameter_file", ["acqus", "acqu"])
@pytest.mark.parametrize("padded", [True, False])
def test_topspin_1d_fid_loads_padded_and_unpadded(tmp_path, padded, parameter_file):
    exp = tmp_path / "1"
    td = 300
    write_jcampdx(exp / parameter_file, {"TD": td, "DTYPA": 0, "BYTORDA": 0, "AQ_mod": 3, "NC": -2, "SW_h": 4000.0})
    dtype = np.dtype("<i4")
    if padded:
        stored, values = _make_padded_ser(td, (), dtype)
    else:
        values = np.arange(1, td + 1, dtype=dtype)
        stored = values
    write_binary(exp / "fid", stored, dtype)

    ds = Dataset(exp / "fid")
    assert ds.type == "fid"
    assert ds.data.shape == (td // 2,)
    assert ds.dim_type == ["sample"]
    assert np.allclose(ds.data, (values[0::2] + 1j * values[1::2]) * (2.0**-2))
    assert np.array_equal(ds._schema.serialize(ds.data, ds._schema.layouts), stored)
    with pytest.raises(UnsupportedDatasetType):
        _ = ds.raw


def test_ser_real_only_qf_mode_keeps_real_values(tmp_path):
    exp = tmp_path / "qf"
    write_jcampdx(exp / "acqus", {"TD": 16, "DTYPA": 0, "BYTORDA": 0, "AQ_mod": 0, "NC": 0})
    write_jcampdx(exp / "acqu2s", {"TD": 2})
    dtype = np.dtype("<i4")
    stored, values = _make_padded_ser(16, (2,), dtype)
    write_binary(exp / "ser", stored, dtype)

    ds = Dataset(exp / "ser")
    assert not np.iscomplexobj(ds.data)
    assert ds.data.shape == (16, 2)
    assert np.array_equal(ds.data, values)
    assert np.array_equal(ds._schema.serialize(ds.data, ds._schema.layouts), stored)
