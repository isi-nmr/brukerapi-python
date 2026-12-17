"""Tests for channel-combined PV6/PV7 spectroscopy/CSI fid, PV360 float64 CSI fid,
and fid_proc.64 / fid_refscan.64 group-delay documentation."""

import zipfile
from pathlib import Path

import numpy as np
import pytest

from brukerapi.dataset import Dataset
from brukerapi.exceptions import InvalidDataset
from test.synthetic import Verbatim, write_binary, write_jcampdx


def _kblock_pad(samples, dtype):
    """Zero-pad each scan column up to a 1024-byte boundary (spec 3.1)."""
    samples = np.asarray(samples, dtype=dtype)
    if samples.ndim == 1:
        samples = samples[:, np.newaxis]
    words_per_kblock = 1024 // np.dtype(dtype).itemsize
    padded_words = int(np.ceil(samples.shape[0] / words_per_kblock)) * words_per_kblock
    padded = np.zeros((padded_words, samples.shape[1]), dtype=dtype, order="F")
    padded[: samples.shape[0], :] = samples
    return padded


@pytest.mark.parametrize("receivers", [2, 4])
def test_pv6_channel_combined_kblock_spectroscopy_fid_and_roundtrip(tmp_path, receivers):
    """Spec 3.1/3.3/10.2: PV6/PV7 job-based SVS writes raw channels to rawdata.job0
    and a channel-combined fid from RecoAddFilter/RecoFileSink."""
    points, objects, reps = 256, 1, 2
    blocks = objects * reps
    expected = np.arange(1, points * blocks + 1, dtype=np.int32).reshape(points, blocks, order="F") + 1j * (
        np.arange(1, points * blocks + 1, dtype=np.int32).reshape(points, blocks, order="F") + 1000
    )
    interleaved = np.empty((2 * points, blocks), dtype="<i4", order="F")
    interleaved[0::2, :] = expected.real.astype("<i4")
    interleaved[1::2, :] = expected.imag.astype("<i4")
    stored = _kblock_pad(interleaved, np.dtype("<i4"))

    exp = tmp_path / "4"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_sw_version": ["<PV 6.0.1>"],
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "GO_block_size": "Standard_KBlock_Format",
            "BYTORDA": "little",
            "AQ_mod": "qdig",
            "ACQ_dim": 1,
            "ACQ_dim_desc": "Spectroscopic",
            "ACQ_size": 2 * points,
            "PULPROG": "<PRESS.ppg>",
            "NI": objects,
            "NR": reps,
            "ACQ_jobs_size": 1,
        },
    )
    write_jcampdx(exp / "method", {"Method": "<Bruker:PRESS>", "PVM_DigNp": points, "PVM_EncNReceivers": receivers})
    fid_path = write_binary(exp / "fid", stored, np.dtype("<i4"))

    ds = Dataset(fid_path)
    assert ds.numpy_dtype == np.dtype("<i4")
    assert ds.channels == 1
    assert ds.data.shape == (points, objects, reps, 1)
    assert ds.dim_type == ["k_space_encode_step_0", "object", "repetition", "channel"]
    assert np.array_equal(ds.data[:, 0, :, 0], expected)
    assert ds.raw.shape == (points, blocks, 1)
    assert np.array_equal(ds.raw[:, :, 0], expected)

    # Round-trip write without rawdata.job0 or reco reloads identically.
    out_fid = tmp_path / "roundtrip" / "fid"
    out_fid.parent.mkdir()
    ds.write(out_fid)
    assert out_fid.read_bytes() == fid_path.read_bytes()
    reloaded = Dataset(out_fid)
    assert reloaded.channels == 1
    assert np.array_equal(reloaded.data, ds.data)

    # Archive read through zipfile.Path matches filesystem read.
    archive = tmp_path / "study.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in ("acqp", "method", "fid"):
            zf.write(exp / name, arcname=f"4/{name}")
    with zipfile.ZipFile(archive, "r") as zf:
        ds_zip = Dataset(zipfile.Path(zf, "4/fid"))
        assert ds_zip.channels == 1
        assert np.array_equal(ds_zip.data, ds.data)


def test_pv7_channel_combined_kblock_csi_fid_and_roundtrip(tmp_path):
    """Spec 3.1/3.3/10.2: channel-combined PV6/PV7 CSI fid with PVM_EncNReceivers > 1."""
    points, sx, sy, objects, reps, receivers = 256, 3, 2, 1, 1, 2
    blocks = sx * sy * objects * reps
    expected = np.arange(1, points * blocks + 1, dtype=np.int32).reshape(points, blocks, order="F") - 1j * np.arange(10, 10 + points * blocks, dtype=np.int32).reshape(
        points, blocks, order="F"
    )
    interleaved = np.empty((2 * points, blocks), dtype="<i4", order="F")
    interleaved[0::2, :] = expected.real.astype("<i4")
    interleaved[1::2, :] = expected.imag.astype("<i4")
    stored = _kblock_pad(interleaved, np.dtype("<i4"))

    exp = tmp_path / "8"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_sw_version": ["<PV-7.0.0>"],
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "GO_block_size": "Standard_KBlock_Format",
            "BYTORDA": "little",
            "ACQ_dim": 3,
            "ACQ_dim_desc": Verbatim("( 3 )\nSpectroscopic Spatial Spatial"),
            "ACQ_size": np.array([2 * points, sx, sy]),
            "PULPROG": "<CSI.ppg>",
            "NI": objects,
            "NR": reps,
            "ACQ_jobs_size": 1,
        },
    )
    write_jcampdx(exp / "method", {"Method": "<Bruker:CSI>", "PVM_DigNp": points, "PVM_EncNReceivers": receivers})
    fid_path = write_binary(exp / "fid", stored, np.dtype("<i4"))

    ds = Dataset(fid_path)
    assert ds.channels == 1
    assert ds.data.shape == (points, sx, sy, objects, reps, 1)
    assert ds.dim_type == ["k_space_encode_step_0", "k_space_encode_step_1", "k_space_encode_step_2", "object", "repetition", "channel"]
    assert np.array_equal(ds.data[:, :, :, 0, 0, 0], expected.reshape(points, sx, sy, order="F"))

    out_fid = tmp_path / "roundtrip" / "fid"
    out_fid.parent.mkdir()
    ds.write(out_fid)
    assert out_fid.read_bytes() == fid_path.read_bytes()


def test_pv6_small_kblock_channel_combined_csi_disambiguated_by_rawdata_job0(tmp_path):
    """When 1-channel and N-channel K-blocks both pad to 1024 bytes, a coexisting
    rawdata.job0 with ACQ_jobs_size >= 1 disambiguates channel-combined fid from
    an uncombined multi-channel fid."""
    points, sx, sy, receivers = 48, 2, 2, 2  # 96 * 4 = 384 B and 96 * 2 * 4 = 768 B both pad to 1024 B
    blocks = sx * sy
    expected = np.arange(1, points * blocks + 1, dtype=np.int32).reshape(points, blocks, order="F") + 1j * 5
    interleaved = np.empty((2 * points, blocks), dtype="<i4", order="F")
    interleaved[0::2, :] = expected.real.astype("<i4")
    interleaved[1::2, :] = expected.imag.astype("<i4")
    stored = _kblock_pad(interleaved, np.dtype("<i4"))

    exp = tmp_path / "11"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_sw_version": ["<PV 6.0.1>"],
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "GO_block_size": "Standard_KBlock_Format",
            "BYTORDA": "little",
            "ACQ_dim": 3,
            "ACQ_dim_desc": Verbatim("( 3 )\nSpectroscopic Spatial Spatial"),
            "ACQ_size": np.array([2 * points, sx, sy]),
            "PULPROG": "<CSI.ppg>",
            "NI": 1,
            "NR": 1,
            "ACQ_jobs_size": 1,
        },
    )
    write_jcampdx(exp / "method", {"Method": "<Bruker:CSI>", "PVM_DigNp": points, "PVM_EncNReceivers": receivers})
    fid_path = write_binary(exp / "fid", stored, np.dtype("<i4"))

    # Without rawdata.job0, the ambiguous K-block keeps PVM_EncNReceivers channels.
    ds_uncombined = Dataset(fid_path)
    assert ds_uncombined.channels == receivers
    assert ds_uncombined.data.shape == (points, sx, sy, 1, 1, receivers)

    # With sibling rawdata.job0, fid is recognized as channel-combined.
    write_binary(exp / "rawdata.job0", np.zeros(2 * points * receivers * blocks, dtype="<i4"), np.dtype("<i4"))
    ds_combined = Dataset(fid_path)
    assert ds_combined.channels == 1
    assert ds_combined.data.shape == (points, sx, sy, 1, 1, 1)
    assert np.array_equal(ds_combined.data[:, :, :, 0, 0, 0], expected.reshape(points, sx, sy, order="F"))


def test_pv6_continuous_channel_combined_and_uncombined_spectroscopy_fid(tmp_path):
    """Continuous-block PV6/PV7 SVS distinguishes 1-channel combined fid from
    uncombined multi-channel fid by exact byte size."""
    points, reps, receivers = 16, 3, 2
    expected_1ch = np.arange(1, points * reps + 1, dtype=np.int32).reshape(points, reps, order="F") + 1j * 2
    interleaved_1ch = np.empty((2 * points, reps), dtype="<i4", order="F")
    interleaved_1ch[0::2, :] = expected_1ch.real.astype("<i4")
    interleaved_1ch[1::2, :] = expected_1ch.imag.astype("<i4")

    acqp = {
        "ACQ_sw_version": ["<PV 6.0.1>"],
        "GO_raw_data_format": "GO_32BIT_SGN_INT",
        "GO_block_size": "continuous",
        "BYTORDA": "little",
        "ACQ_dim": 1,
        "ACQ_dim_desc": "Spectroscopic",
        "ACQ_size": 2 * points,
        "PULPROG": "<PRESS.ppg>",
        "NI": 1,
        "NR": reps,
    }
    method = {"Method": "<Bruker:PRESS>", "PVM_DigNp": points, "PVM_EncNReceivers": receivers}

    combined_dir = tmp_path / "combined"
    write_jcampdx(combined_dir / "acqp", acqp)
    write_jcampdx(combined_dir / "method", method)
    combined_fid = write_binary(combined_dir / "fid", interleaved_1ch, np.dtype("<i4"))
    ds_comb = Dataset(combined_fid)
    assert ds_comb.channels == 1
    assert ds_comb.data.shape == (points, 1, reps, 1)
    assert np.array_equal(ds_comb.data[:, 0, :, 0], expected_1ch)

    uncombined_dir = tmp_path / "uncombined"
    write_jcampdx(uncombined_dir / "acqp", acqp)
    write_jcampdx(uncombined_dir / "method", method)
    uncombined_fid = write_binary(uncombined_dir / "fid", np.arange(1, 2 * points * receivers * reps + 1, dtype="<i4"), np.dtype("<i4"))
    ds_uncomb = Dataset(uncombined_fid)
    assert ds_uncomb.channels == receivers
    assert ds_uncomb.data.shape == (points, 1, reps, receivers)

    # Truncated fid still raises InvalidDataset.
    truncated_dir = tmp_path / "truncated"
    write_jcampdx(truncated_dir / "acqp", acqp)
    write_jcampdx(truncated_dir / "method", method)
    truncated_fid = write_binary(truncated_dir / "fid", np.zeros(2 * points * reps - 2, dtype="<i4"), np.dtype("<i4"))
    with pytest.raises(InvalidDataset):
        Dataset(truncated_fid)


@pytest.mark.parametrize("bytorda", ["little", "big"])
def test_pv360_float64_csi_fid_loads_with_exact_values_and_roundtrips(tmp_path, bytorda):
    """Spec 3.1/3.3/10.2: PV360 1.1 CSI reconstruction omits FILECAST0 and writes
    64-bit IEEE float channel-combined fid via RecoTeeFilter/RecoFileSink."""
    points, sx, sy, objects, reps, receivers = 16, 4, 3, 1, 2, 2
    blocks = sx * sy * objects * reps
    endian = "<" if bytorda == "little" else ">"
    dtype = np.dtype("f8").newbyteorder(endian)

    rng = np.random.default_rng(42)
    expected = (rng.standard_normal((points, sx, sy, objects, reps, 1)) + 1j * rng.standard_normal((points, sx, sy, objects, reps, 1))) * 1e3
    flat = expected.reshape(points, blocks, order="F")
    interleaved = np.empty((2 * points, blocks), dtype=dtype, order="F")
    interleaved[0::2, :] = flat.real
    interleaved[1::2, :] = flat.imag

    exp = tmp_path / f"pv360_csi_{bytorda}"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_sw_version": ["<PV-360.1.1>"],
            "ACQ_word_size": "_32_BIT",
            "BYTORDA": bytorda,
            "ACQ_dim": 3,
            "ACQ_dim_desc": Verbatim("( 3 )\nSpectroscopic Spatial Spatial"),
            "ACQ_size": np.array([points, 1, 1]),
            "ACQ_spatial_size_0": sx,
            "ACQ_spatial_size_1": sy,
            "PULPROG": "<CSI.ppg>",
            "NI": objects,
            "NR": reps,
            "ACQ_jobs": Verbatim(f"( 1 )\n({2 * points}, 1, 8, {blocks}, 101, 7142.857, {blocks}, 1, <job0>)"),
            "ACQ_ScanPipeJobSettings": Verbatim(
                f"( 1 )\n(STORE_raw, STORE_32bit_signed, DISPLAY_each_scan, LOG_none, ACCUM_average, {blocks}, 1, 0, 0, {blocks}, {blocks}, NORMALIZE_none, PIPELINE_raw)"
            ),
        },
    )
    write_jcampdx(
        exp / "method",
        {
            "Method": "<Bruker:CSI>",
            "PVM_SpecMatrix": points,
            "PVM_Matrix": np.array([sx, sy]),
            "PVM_EncNReceivers": receivers,
        },
    )
    fid_path = write_binary(exp / "fid", interleaved, dtype)

    ds = Dataset(fid_path)
    assert ds.numpy_dtype == dtype
    assert ds.channels == 1
    assert ds.data.shape == (points, sx, sy, objects, reps, 1)
    assert ds.data.dtype == np.complex128
    assert ds.dim_type == ["k_space_encode_step_0", "k_space_encode_step_1", "k_space_encode_step_2", "object", "repetition", "channel"]
    assert np.array_equal(ds.data, expected)
    assert ds.raw.shape == (points, blocks, 1)
    assert np.array_equal(ds.raw[:, :, 0], flat)

    out_fid = tmp_path / f"roundtrip_{bytorda}" / "fid"
    out_fid.parent.mkdir()
    ds.write(out_fid)
    assert out_fid.read_bytes() == fid_path.read_bytes()
    reloaded = Dataset(out_fid)
    assert reloaded.numpy_dtype == dtype
    assert np.array_equal(reloaded.data, expected)

    # Archive read through zipfile.Path matches filesystem read.
    archive = tmp_path / f"csi_{bytorda}.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in ("acqp", "method", "fid"):
            zf.write(exp / name, arcname=f"20/{name}")
    with zipfile.ZipFile(archive, "r") as zf:
        ds_zip = Dataset(zipfile.Path(zf, "20/fid"))
        assert ds_zip.numpy_dtype == dtype
        assert ds_zip.channels == 1
        assert np.array_equal(ds_zip.data, expected)


def test_pv360_int32_and_float64_spectroscopy_fid_and_invalid_size(tmp_path):
    """PV360 SVS fid resolves int32 vs float64 from on-disk byte size, reports
    channels=1 matching the combined stream, and rejects corrupt sizes."""
    points, reps, receivers = 16, 2, 4
    acqp = {
        "ACQ_sw_version": ["<PV-360.1.1>"],
        "ACQ_word_size": "_32_BIT",
        "BYTORDA": "little",
        "ACQ_dim": 1,
        "ACQ_dim_desc": "Spectroscopic",
        "ACQ_size": 1024,
        "PULPROG": "<STEAM.ppg>",
        "NI": 1,
        "NR": reps,
        "ACQ_jobs": Verbatim(f"( 1 )\n({2 * points}, 1, 4, {reps}, 101, 5000, {reps}, 1, <job0>)"),
    }
    method = {"Method": "<Bruker:STEAM>", "PVM_SpecMatrix": points, "PVM_EncNReceivers": receivers}

    # int32 SVS fid
    i32_dir = tmp_path / "svs_i32"
    write_jcampdx(i32_dir / "acqp", acqp)
    write_jcampdx(i32_dir / "method", method)
    i32_vals = np.arange(1, 2 * points * reps + 1, dtype="<i4")
    ds_i32 = Dataset(write_binary(i32_dir / "fid", i32_vals, np.dtype("<i4")))
    assert ds_i32.numpy_dtype == np.dtype("<i4")
    assert ds_i32.channels == 1
    assert ds_i32.data.shape == (points, 1, reps, 1)
    assert ds_i32.raw.shape == (points, reps, 1)

    # float64 SVS fid
    f64_dir = tmp_path / "svs_f64"
    write_jcampdx(f64_dir / "acqp", acqp)
    write_jcampdx(f64_dir / "method", method)
    f64_vals = np.linspace(-10.5, 10.5, 2 * points * reps, dtype="<f8")
    ds_f64 = Dataset(write_binary(f64_dir / "fid", f64_vals, np.dtype("<f8")))
    assert ds_f64.numpy_dtype == np.dtype("<f8")
    assert ds_f64.channels == 1
    assert ds_f64.data.shape == (points, 1, reps, 1)
    assert ds_f64.raw.shape == (points, reps, 1)
    expected_f64 = (f64_vals[0::2] + 1j * f64_vals[1::2]).reshape((points, 1, reps, 1), order="F")
    assert np.array_equal(ds_f64.data, expected_f64)

    # Corrupt byte size still raises InvalidDataset.
    bad_dir = tmp_path / "svs_bad"
    write_jcampdx(bad_dir / "acqp", acqp)
    write_jcampdx(bad_dir / "method", method)
    write_binary(bad_dir / "fid", np.zeros(2 * points * reps + 3, dtype="<i4"), np.dtype("<i4"))
    with pytest.raises(InvalidDataset):
        Dataset(bad_dir / "fid")


def test_docs_state_fid_proc_retains_digital_filter_group_delay():
    """README.rst and compatibility.rst must not falsely claim fid_proc.64 /
    fid_refscan.64 have digital-filter group delay removed."""
    repo_root = Path(__file__).resolve().parents[1]
    readme = (repo_root / "README.rst").read_text(encoding="utf-8")
    compat = (repo_root / "docs" / "source" / "compatibility.rst").read_text(encoding="utf-8")

    assert "with group delay removed" not in readme
    assert "ACQ_RxFilterInfo[0].groupDelay" in readme

    assert "eddy-current/frequency drift and group delay" not in compat
    assert "ACQ_RxFilterInfo[0].groupDelay" in compat
