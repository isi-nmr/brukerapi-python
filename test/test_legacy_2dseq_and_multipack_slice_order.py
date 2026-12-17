"""Unit tests for legacy PV2/3 2dseq factoring/geometry and 2D multi-pack disk_reverse_slice_order.

Covers FILE_FORMAT.md §§1.3, 5.2, 5.4, 6.9, 6.11, 7.2, 7.3, 7.4, 7.10, 8, 12, 13.3:
- Default identity slope/offset for d3proc-only legacy 2dseq reconstructions.
- Legacy 2dseq multi-frame factoring (FG_ECHO, FG_SLICE, FG_MOVIE, FG_CYCLE, FG_COMPLEX).
- Legacy 2dseq slice_packages_index(), affine_of_package(), affine, and slice_distance.
- Per-package 2D disk_reverse_slice_order and array-valued VisuCoreDiskSliceOrder.
"""

import warnings

import numpy as np
import pytest

from brukerapi.dataset import LOAD_STAGES, Dataset
from brukerapi.exceptions import UnsupportedDatasetType
from test.synthetic import (
    Verbatim,
    axial_orientation,
    stacked_positions,
    write_2dseq,
    write_binary,
    write_fid,
    write_jcampdx,
)

AXIAL_GRAD = np.eye(3)
SAGITTAL_GRAD = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
CORONAL_GRAD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

SAGITTAL_VISU = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0])
CORONAL_VISU = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0])


def _write_legacy_2dseq(
    exp_dir,
    *,
    acqp=None,
    method=None,
    imnd=None,
    reco=None,
    d3proc=None,
    data,
    dtype="<i2",
):
    """Write a legacy visu_pars-less 2dseq experiment tree and return its 2dseq path."""
    proc = exp_dir / "pdata" / "1"
    proc.mkdir(parents=True, exist_ok=True)
    if acqp is not None:
        write_jcampdx(exp_dir / "acqp", acqp)
    if method is not None:
        write_jcampdx(exp_dir / "method", method)
    if imnd is not None:
        write_jcampdx(exp_dir / "imnd", imnd)
    if reco is not None:
        write_jcampdx(proc / "reco", reco)
    if d3proc is not None:
        write_jcampdx(proc / "d3proc", d3proc)
    write_binary(proc / "2dseq", data, np.dtype(dtype))
    return proc / "2dseq"


# ---------------------------------------------------------------------------
# 1. Default slope/offset for d3proc-only legacy 2dseq reconstructions
# ---------------------------------------------------------------------------


def test_d3proc_only_2dseq_defaults_slope_and_offset(tmp_path):
    raw = np.arange(24, dtype=">i2").reshape((3, 4, 2), order="F")
    path = _write_legacy_2dseq(
        tmp_path / "1",
        d3proc={
            "DATTYPE": 3,
            "IM_SIX": 3,
            "IM_SIY": 4,
            "IM_SIZ": 2,
            "IM_SIT": 1,
            "PR_STA": np.array([2.0, 3.0] + [0.0] * 13 + [1.0]),
        },
        data=raw,
        dtype=">i2",
    )

    dataset = Dataset(path)
    assert np.allclose(dataset.slope, [1.0])
    assert np.allclose(dataset.offset, [0.0])
    assert np.allclose(dataset.data, raw.astype(float))
    assert dataset.slice_packages_index() == [(0, 2)]
    report = dataset.to_dict()
    assert report["slope"] == [1.0]
    assert report["offset"] == [0.0]
    assert "affine" not in report
    assert "slice_distance" not in report
    with pytest.raises(UnsupportedDatasetType):
        _ = dataset.affine
    with pytest.raises(UnsupportedDatasetType):
        _ = dataset.slice_distance


def test_d3proc_with_acqp_and_imnd_without_reco_defaults_scale_and_uses_imnd_fov(tmp_path):
    """Mirrors PV 3.0.1 DCB120604.t61/11 when reco is absent: ACQ_fov has oversampling while IMND_fov is 25 cm."""
    raw = np.arange(16, dtype="<i2").reshape((4, 4, 1), order="F")
    path = _write_legacy_2dseq(
        tmp_path / "11",
        acqp={
            "ACQ_sw_version": ["<PV 3.0.1>"],
            "ACQ_dim": 2,
            "ACQ_dim_desc": Verbatim("( 2 )\nSpatial Spatial"),
            "NSLICES": 1,
            "NI": 1,
            "NR": 1,
            "ACQ_fov": np.array([50.0, 25.0]),
            "ACQ_slice_thick": 4.0,
            "ACQ_slice_offset": 0.0,
            "ACQ_grad_matrix": AXIAL_GRAD.reshape(1, 3, 3),
        },
        imnd={
            "IMND_dim": 2,
            "IMND_n_slices": 1,
            "IMND_fov": np.array([25.0, 25.0]),
            "IMND_slice_thick": 4.0,
        },
        d3proc={
            "DATTYPE": "ip_short",
            "IM_SIX": 4,
            "IM_SIY": 4,
            "IM_SIZ": 1,
            "IM_SIT": 1,
            "PR_STA": np.array([25.0, 25.0] + [0.0] * 14),
        },
        data=raw,
        dtype="<i2",
    )

    dataset = Dataset(path)
    assert np.allclose(dataset.slope, [1.0])
    assert np.allclose(dataset.offset, [0.0])
    assert dataset.slice_packages_index() == [(0, 1)]
    assert dataset.slice_distance == pytest.approx([4.0])
    assert np.linalg.norm(dataset.affine[:3, 0]) == pytest.approx(250.0 / 4.0)
    assert np.linalg.norm(dataset.affine[:3, 1]) == pytest.approx(250.0 / 4.0)
    assert np.linalg.norm(dataset.affine[:3, 2]) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# 2. Legacy PV2/3 multi-frame factoring
# ---------------------------------------------------------------------------


def test_legacy_2d_multislice_multirep_factors_slice_and_cycle_and_tiles_slope(tmp_path):
    """Mirrors sample.001/10 (21 slices x 170 NR): FG_SLICE inner, FG_CYCLE outer."""
    nx, ny, nslices, nrep = 4, 3, 3, 4
    raw = np.zeros((nx, ny, nslices * nrep), dtype=">i2")
    for rep in range(nrep):
        for slc in range(nslices):
            raw[:, :, rep * nslices + slc] = (rep + 1) * 10 + slc

    path = _write_legacy_2dseq(
        tmp_path / "10",
        acqp={
            "ACQ_sw_version": ["<PV 2.1.1>"],
            "ACQ_dim": 2,
            "NSLICES": nslices,
            "NI": nslices,
            "NR": nrep,
        },
        reco={
            "RECO_size": np.array([nx, ny]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "bigEndian",
            "RECO_transposition": np.zeros(nslices, dtype=int),
            "RECO_map_slope": np.array([0.5, 1.0, 2.0]),
            "RECO_map_offset": np.array([0.0, 1.0, -2.0]),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        d3proc={
            "DATTYPE": 3,
            "IM_SIX": nx,
            "IM_SIY": ny,
            "IM_SIZ": nslices * nrep,
            "IM_SIT": 1,
            "PR_STA": np.array([0.0] * 15 + [1.0]),
        },
        data=raw,
        dtype=">i2",
    )

    dataset = Dataset(path)
    assert dataset.shape == (nx, ny, nslices, nrep)
    assert dataset.dim_type == ["spatial", "spatial", "FG_SLICE", "FG_CYCLE"]
    slopes = [2.0, 1.0, 0.5]
    offsets = [0.0, 1.0, -2.0]
    for rep in range(nrep):
        for slc in range(nslices):
            expected = ((rep + 1) * 10 + slc) * slopes[slc] + offsets[slc]
            assert np.allclose(dataset.data[:, :, slc, rep], expected)
    restored = dataset._schema.serialize(dataset.data, dataset._schema.layouts).astype(">i2")
    assert np.array_equal(restored, raw)


def test_legacy_2d_multiecho_factors_echo_inner_slice_outer(tmp_path):
    """Mirrors sample.001/16 (IMND_n_echo_images=2, NSLICES=27): FG_ECHO fastest, FG_SLICE second."""
    nx, ny, necho, nslices = 4, 6, 2, 5
    # RECO_size=(6, 4) with transposition=1 -> shape_block=(4, 6)
    raw = np.zeros((nx, ny, necho * nslices), dtype=">i2")
    for slc in range(nslices):
        for echo in range(necho):
            raw[:, :, slc * necho + echo] = slc * 10 + echo + 1

    path = _write_legacy_2dseq(
        tmp_path / "16",
        acqp={
            "ACQ_sw_version": ["<PV 2.1.1>"],
            "ACQ_dim": 2,
            "NSLICES": nslices,
            "NI": necho * nslices,
            "NR": 1,
        },
        imnd={"IMND_n_slices": nslices, "IMND_n_echo_images": necho},
        reco={
            "RECO_size": np.array([ny, nx]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "bigEndian",
            "RECO_transposition": np.ones(necho * nslices, dtype=int),
            "RECO_map_slope": np.ones(necho * nslices),
            "RECO_map_offset": np.zeros(necho * nslices),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        d3proc={
            "DATTYPE": 3,
            "IM_SIX": nx,
            "IM_SIY": ny,
            "IM_SIZ": necho * nslices,
            "IM_SIT": 1,
            "PR_STA": np.array([0.0] * 15 + [1.0]),
        },
        data=raw,
        dtype=">i2",
    )

    dataset = Dataset(path)
    assert dataset.shape == (nx, ny, necho, nslices)
    assert dataset.dim_type == ["spatial", "spatial", "FG_ECHO", "FG_SLICE"]
    for slc in range(nslices):
        for echo in range(necho):
            assert np.allclose(dataset.data[:, :, echo, slc], slc * 10 + echo + 1)


@pytest.mark.parametrize(
    ("acqp_extra", "expected_fg", "expected_labels"),
    [
        # Movie inside NI (e.g. PV5.1 0.2H2/12: NSLICES=2, NI=14, NR=1, movie=7)
        ({"NSLICES": 2, "NI": 14, "NR": 1, "ACQ_n_movie_frames": 7}, (2, 7), ["FG_SLICE", "FG_MOVIE"]),
        # Movie inside NR with outer cycles (e.g. NSLICES=2, NI=2, NR=6, movie=3 -> 2 cycles)
        ({"NSLICES": 2, "NI": 2, "NR": 6, "ACQ_n_movie_frames": 3}, (2, 3, 2), ["FG_SLICE", "FG_MOVIE", "FG_CYCLE"]),
        # Multi-echo + multi-slice + multi-rep (e.g. 0.2H2/5: 2 echoes x 3 slices x 2 cycles)
        ({"NSLICES": 3, "NI": 6, "NR": 2, "ACQ_n_echo_images": 2}, (2, 3, 2), ["FG_ECHO", "FG_SLICE", "FG_CYCLE"]),
    ],
)
def test_legacy_2d_factors_movie_echo_slice_and_cycle_combinations(tmp_path, acqp_extra, expected_fg, expected_labels):
    n_frames = int(np.prod(expected_fg))
    raw = np.arange(2 * 2 * n_frames, dtype="<i2").reshape((2, 2, n_frames), order="F")
    path = _write_legacy_2dseq(
        tmp_path / "1",
        acqp={"ACQ_sw_version": ["<PV 2.1.1>"], "ACQ_dim": 2, **acqp_extra},
        reco={
            "RECO_size": np.array([2, 2]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_transposition": 0,
            "RECO_map_slope": 1.0,
            "RECO_map_offset": 0.0,
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        d3proc={"DATTYPE": "ip_short", "IM_SIX": 2, "IM_SIY": 2, "IM_SIZ": n_frames, "IM_SIT": 1},
        data=raw,
    )

    dataset = Dataset(path)
    assert dataset.shape == (2, 2, *expected_fg)
    assert dataset.dim_type == ["spatial", "spatial", *expected_labels]


def test_legacy_2d_complex_image_factors_fg_complex_and_combines_cleanly(tmp_path):
    nslices = 3
    real = np.stack([np.full((2, 3), s + 1, dtype="<i2") for s in range(nslices)], axis=2)
    imag = np.stack([np.full((2, 3), (s + 1) * 10, dtype="<i2") for s in range(nslices)], axis=2)
    stored = np.concatenate([real, imag], axis=2)

    path = _write_legacy_2dseq(
        tmp_path / "1",
        acqp={"ACQ_sw_version": ["<PV 3.0.1>"], "ACQ_dim": 2, "NSLICES": nslices, "NI": nslices, "NR": 1},
        reco={
            "RECO_size": np.array([2, 3]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_transposition": np.zeros(nslices, dtype=int),
            "RECO_map_slope": np.array([0.5, 1.0, 2.0]),
            "RECO_map_offset": np.array([0.0, 0.0, 0.0]),
            "RECO_image_type": "COMPLEX_IMAGE",
        },
        d3proc={"DATTYPE": "ip_short", "IM_SIX": 2, "IM_SIY": 3, "IM_SIZ": 2 * nslices, "IM_SIT": 1},
        data=stored,
    )

    uncombined = Dataset(path, combine_complex=False)
    assert uncombined.shape == (2, 3, nslices, 2)
    assert uncombined.dim_type == ["spatial", "spatial", "FG_SLICE", "FG_COMPLEX"]

    combined = Dataset(path, combine_complex=True)
    assert combined.shape == (2, 3, nslices)
    assert combined.dim_type == ["spatial", "spatial", "FG_SLICE"]
    for s, inv_slope in enumerate((2.0, 1.0, 0.5)):
        expected = ((s + 1) + 1j * ((s + 1) * 10)) * inv_slope
        assert np.allclose(combined.data[:, :, s], expected)
    restored = combined._schema.serialize(combined.data, combined._schema.layouts).astype("<i2")
    assert np.array_equal(restored, stored)


def test_legacy_2d_unexplained_remainder_stays_flat_and_does_not_mix_slices(tmp_path):
    """Mirrors IgFLASH cine (Zenodo 4048253 expno 5) without visu_pars: NI=32, NSLICES=4, NR=1, movie=1.

    The 8 cardiac-movie frames sit inner to the 4 slices; guessing FG_SLICE x FG_CYCLE mixes slices.
    Unexplained remainder must stay on a flat 'frame' axis so frame order is preserved verbatim.
    """
    nx, ny, n_movie, nslices = 2, 2, 8, 4
    n_frames = n_movie * nslices
    raw = np.zeros((nx, ny, n_frames), dtype="<i2")
    for slc in range(nslices):
        for mov in range(n_movie):
            raw[:, :, slc * n_movie + mov] = slc * 100 + mov

    path = _write_legacy_2dseq(
        tmp_path / "cine",
        acqp={
            "ACQ_sw_version": ["<PV 6.0.1>"],
            "ACQ_dim": 2,
            "NSLICES": nslices,
            "NI": n_frames,
            "NR": 1,
            "ACQ_n_echo_images": 1,
            "ACQ_n_movie_frames": 1,
        },
        reco={
            "RECO_size": np.array([nx, ny]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_transposition": np.zeros(n_frames, dtype=int),
            "RECO_map_slope": np.ones(n_frames),
            "RECO_map_offset": np.zeros(n_frames),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        d3proc={"DATTYPE": "ip_short", "IM_SIX": nx, "IM_SIY": ny, "IM_SIZ": n_frames, "IM_SIT": 1},
        data=raw,
    )

    full = Dataset(path)
    ra = Dataset(path, mmap=True)
    assert full.shape == (nx, ny, n_frames)
    assert full.dim_type == ["spatial", "spatial", "frame"]
    for idx in range(n_frames):
        expected = (idx // n_movie) * 100 + (idx % n_movie)
        assert np.allclose(full.data[:, :, idx], expected)
        assert np.array_equal(ra.data[:, :, idx], full.data[:, :, idx])
    assert np.array_equal(ra.data[:, :, -1], full.data[:, :, -1])
    assert np.array_equal(ra.data[:, :, 3:15], full.data[:, :, 3:15])
    restored = full._schema.serialize(full.data, full._schema.layouts).astype("<i2")
    assert np.array_equal(restored, raw)


@pytest.mark.parametrize(
    ("acqp_extra", "reco_size", "n_frames"),
    [
        # 3D multi-inversion scan with NI=2, NR=3 -> rem=2 unexplained after NR=3 (e.g. MP2RAGE).
        ({"ACQ_dim": 3, "NSLICES": 1, "NI": 2, "NR": 3, "ACQ_n_echo_images": 1, "ACQ_n_movie_frames": 1}, [2, 2, 2], 6),
        # 2D inconsistent frame count where NR * echo == n_frames but declared NSLICES=4 is not consumed.
        ({"ACQ_dim": 2, "NSLICES": 4, "NI": 8, "NR": 2, "ACQ_n_echo_images": 2, "ACQ_n_movie_frames": 1}, [2, 2], 4),
    ],
)
def test_legacy_unexplained_or_inconsistent_loop_factors_stay_flat(tmp_path, acqp_extra, reco_size, n_frames):
    raw = np.arange(int(np.prod(reco_size)) * n_frames, dtype="<i2").reshape((*reco_size, n_frames), order="F")
    path = _write_legacy_2dseq(
        tmp_path / f"flat_{n_frames}",
        acqp={"ACQ_sw_version": ["<PV 3.0.1>"], **acqp_extra},
        reco={
            "RECO_size": np.array(reco_size),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_transposition": 0,
            "RECO_map_slope": 1.0,
            "RECO_map_offset": 0.0,
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        d3proc={
            "DATTYPE": "ip_short",
            "IM_SIX": reco_size[0],
            "IM_SIY": reco_size[1],
            "IM_SIZ": reco_size[2] if len(reco_size) == 3 else n_frames,
            "IM_SIT": n_frames if len(reco_size) == 3 else 1,
        },
        data=raw,
    )

    dataset = Dataset(path)
    assert dataset.shape == (*reco_size, n_frames)
    assert dataset.dim_type == ["spatial"] * len(reco_size) + ["frame"]
    assert np.allclose(dataset.data, raw.astype(float))


# ---------------------------------------------------------------------------
# 3. Legacy 2dseq geometry: slice_packages_index, affine_of_package, slice_distance
# ---------------------------------------------------------------------------


def test_legacy_multipack_reorders_grad_matrix_and_applies_per_pack_transposition(tmp_path):
    """Mirrors PV5.1 0.2H2/1 (3x5 orthogonal scout): ACQ_obj_order interleaved, RECO_transposition=[0]*5+[1]*10."""
    # Anatomical order: slices 0..4 axial (t=0), 5..9 sagittal (t=1), 10..14 coronal (t=1).
    anatomical = [AXIAL_GRAD] * 5 + [SAGITTAL_GRAD] * 5 + [CORONAL_GRAD] * 5
    obj_order = np.array([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13])
    grad_acq_order = np.array([anatomical[s] for s in obj_order])
    slice_offsets = np.tile(np.array([-4.0, -2.0, 0.0, 2.0, 4.0]), 3)
    transp = np.array([0] * 5 + [1] * 10)

    path = _write_legacy_2dseq(
        tmp_path / "1",
        acqp={
            "ACQ_sw_version": ["<PV 5.1>"],
            "ACQ_dim": 2,
            "ACQ_dim_desc": Verbatim("( 2 )\nSpatial Spatial"),
            "NSLICES": 15,
            "NI": 15,
            "NR": 1,
            "ACQ_obj_order": obj_order,
            "ACQ_grad_matrix": grad_acq_order,
            "ACQ_read_offset": np.zeros(15),
            "ACQ_phase1_offset": np.zeros(15),
            "ACQ_slice_offset": slice_offsets,
            "ACQ_slice_sepn": np.array([2.0, 2.0, 2.0]),
            "ACQ_slice_thick": 1.0,
            "ACQ_fov": np.array([6.0, 3.0]),
        },
        reco={
            "RECO_size": np.array([60, 15]),
            "RECO_fov": np.array([6.0, 3.0]),
            "RECO_transposition": transp,
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_map_slope": np.ones(15),
            "RECO_map_offset": np.zeros(15),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        data=np.zeros((60, 15, 15), dtype="<i2"),
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])
    assert dataset.slice_packages_index() == [(0, 5), (5, 5), (10, 5)]
    assert dataset.num_slice_packages == 3
    assert dataset.slice_distance == pytest.approx([2.0, 2.0, 2.0])

    # Pack 0 (t=0): read=1.0 mm, phase=2.0 mm; Packs 1 & 2 (t=1): swapped -> (2.0, 1.0) mm.
    a0 = dataset.affine_of_package(0)
    a1 = dataset.affine_of_package(1)
    a2 = dataset.affine_of_package(2)
    assert np.linalg.norm(a0[:3, 0]) == pytest.approx(1.0)
    assert np.linalg.norm(a0[:3, 1]) == pytest.approx(2.0)
    assert np.linalg.norm(a1[:3, 0]) == pytest.approx(2.0)
    assert np.linalg.norm(a1[:3, 1]) == pytest.approx(1.0)
    assert np.linalg.norm(a2[:3, 0]) == pytest.approx(2.0)
    assert np.linalg.norm(a2[:3, 1]) == pytest.approx(1.0)
    # Slice step vectors point along each package's slice normal.
    assert np.allclose(a0[:3, 2], [0.0, 0.0, 2.0])
    assert np.allclose(a1[:3, 2], [-2.0, 0.0, 0.0])
    assert np.allclose(a2[:3, 2], [0.0, -2.0, 0.0])

    with pytest.warns(RuntimeWarning, match="multiple slice packages"):
        assert np.allclose(dataset.affine, a0)


def test_legacy_single_slice_packs_use_thickness_and_right_handed_normal(tmp_path):
    """Mirrors bb20130412/1: 3 single-slice packs use ACQ_slice_thick=2.0 (not ACQ_slice_sepn=5.0) with det > 0."""
    g_ax = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    g_sag = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    g_cor = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])

    path = _write_legacy_2dseq(
        tmp_path / "1",
        acqp={
            "ACQ_sw_version": ["<PV 5.1>"],
            "ACQ_dim": 2,
            "ACQ_dim_desc": Verbatim("( 2 )\nSpatial Spatial"),
            "NSLICES": 3,
            "NI": 3,
            "NR": 1,
            "ACQ_obj_order": np.array([0, 2, 1]),
            "ACQ_grad_matrix": np.array([g_ax, g_cor, g_sag]),
            "ACQ_slice_offset": np.array([0.0, 0.0, 0.0]),
            "ACQ_slice_sepn": np.array([5.0, 2.0, 2.0]),
            "ACQ_slice_thick": 2.0,
        },
        reco={
            "RECO_size": np.array([64, 64]),
            "RECO_fov": np.array([6.0, 6.0]),
            "RECO_transposition": np.array([0, 1, 1]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_map_slope": np.ones(3),
            "RECO_map_offset": np.zeros(3),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        data=np.zeros((64, 64, 3), dtype="<i2"),
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])
    assert dataset.slice_packages_index() == [(0, 1), (1, 1), (2, 1)]
    assert dataset.slice_distance == pytest.approx([2.0, 2.0, 2.0])
    for pack in range(3):
        aff = dataset.affine_of_package(pack)
        assert np.linalg.norm(aff[:3, 2]) == pytest.approx(2.0)
        assert np.linalg.det(aff[:3, :3]) > 0


@pytest.mark.parametrize("source", ["pvm", "imnd_slice_list", "imnd_obj_order", "strided_acq"])
def test_legacy_ni_gt_nslices_reorders_grad_matrix(tmp_path, source):
    """When NI > NSLICES, slice order comes from PVM_ObjOrderList, IMND_obj_order/IMND_slice_list, or strided ACQ_obj_order."""
    g0 = AXIAL_GRAD
    g1 = SAGITTAL_GRAD
    # Acquisition order is interleaved [0, 2, 1, 3]; anatomical slices 0,1 = g0, 2,3 = g1.
    grad_acq_order = np.array([g0, g1, g0, g1])
    acqp = {
        "ACQ_sw_version": ["<PV 2.1.1>"],
        "ACQ_dim": 2,
        "ACQ_dim_desc": Verbatim("( 2 )\nSpatial Spatial"),
        "NSLICES": 4,
        "NI": 8,
        "NR": 1,
        "ACQ_n_echo_images": 2,
        "ACQ_obj_order": np.array([0, 1, 4, 5, 2, 3, 6, 7]),
        "ACQ_grad_matrix": grad_acq_order,
        "ACQ_slice_offset": np.array([-1.0, 1.0, -1.0, 1.0]),
        "ACQ_slice_sepn": np.array([2.0, 2.0]),
        "ACQ_slice_thick": 1.0,
    }
    method = None
    imnd = None
    if source == "pvm":
        acqp["ACQ_obj_order"] = np.arange(8)  # non-interleaved object list to prove PVM wins
        method = {"PVM_ObjOrderList": np.array([0, 2, 1, 3])}
    elif source == "imnd_slice_list":
        acqp["ACQ_obj_order"] = np.arange(8)
        imnd = {"IMND_slice_list": np.array([0, 2, 1, 3])}
    elif source == "imnd_obj_order":
        acqp["ACQ_obj_order"] = np.arange(8)
        imnd = {"IMND_obj_order": np.array([0, 2, 1, 3])}

    path = _write_legacy_2dseq(
        tmp_path / source,
        acqp=acqp,
        method=method,
        imnd=imnd,
        reco={
            "RECO_size": np.array([8, 8]),
            "RECO_fov": np.array([3.2, 3.2]),
            "RECO_transposition": np.zeros(8, dtype=int),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_map_slope": np.ones(8),
            "RECO_map_offset": np.zeros(8),
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        data=np.zeros((8, 8, 8), dtype="<i2"),
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])
    assert dataset.slice_packages_index() == [(0, 2), (2, 2)]
    assert dataset.slice_distance == pytest.approx([2.0, 2.0])


def test_legacy_3d_volume_uses_partition_step_and_transposition(tmp_path):
    """Mirrors sample.001/17: 3D slab ACQ_slice_thick=180 mm vs partition step fov[2]/size[2]=0.703125 mm."""
    path = _write_legacy_2dseq(
        tmp_path / "17",
        acqp={
            "ACQ_sw_version": ["<PV 2.1.1>"],
            "ACQ_dim": 3,
            "ACQ_dim_desc": Verbatim("( 3 )\nSpatial Spatial Spatial"),
            "NSLICES": 1,
            "NI": 1,
            "NR": 1,
            "ACQ_grad_matrix": AXIAL_GRAD.reshape(1, 3, 3),
            "ACQ_slice_offset": 0.0,
            "ACQ_slice_thick": 180.0,
        },
        reco={
            "RECO_size": np.array([8, 8, 16]),
            "RECO_fov": np.array([25.6, 22.0, 18.0]),
            "RECO_transposition": 1,
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_map_slope": 1.0,
            "RECO_map_offset": 0.0,
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        d3proc={"DATTYPE": 3, "IM_SIX": 8, "IM_SIY": 8, "IM_SIZ": 16, "IM_SIT": 1},
        data=np.zeros((8, 8, 16, 1), dtype="<i2"),
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])
    assert dataset.slice_packages_index() == [(0, 1)]
    assert dataset.slice_distance == pytest.approx([180.0 / 16.0])
    aff = dataset.affine
    # Transposition=1 swaps in-plane columns 0 (256/8=32) and 1 (220/8=27.5).
    assert np.linalg.norm(aff[:3, 0]) == pytest.approx(220.0 / 8.0)
    assert np.linalg.norm(aff[:3, 1]) == pytest.approx(256.0 / 8.0)
    assert np.linalg.norm(aff[:3, 2]) == pytest.approx(180.0 / 16.0)
    # Pre-PV6 3D origin places partition N/2 at slab centre (-fov/2 along normal).
    assert np.allclose(aff[:3, 3], [-128.0, -110.0, -90.0])


def test_legacy_non_spatial_2dseq_and_fid_still_refuse_image_affine(tmp_path):
    """Non-spatial legacy 2dseq and raw fid acquisitions must continue raising UnsupportedDatasetType on affine."""
    spec_path = _write_legacy_2dseq(
        tmp_path / "spec",
        acqp={
            "ACQ_sw_version": ["<PV 3.0.1>"],
            "ACQ_dim": 2,
            "ACQ_dim_desc": Verbatim("( 2 )\nSpectroscopic Spatial"),
            "NSLICES": 1,
            "NI": 1,
            "NR": 1,
            "ACQ_grad_matrix": AXIAL_GRAD.reshape(1, 3, 3),
        },
        reco={
            "RECO_size": np.array([8, 4]),
            "RECO_fov": np.array([2.0, 2.0]),
            "RECO_wordtype": "_16BIT_SGN_INT",
            "RECO_byte_order": "littleEndian",
            "RECO_map_slope": 1.0,
            "RECO_map_offset": 0.0,
            "RECO_image_type": "MAGNITUDE_IMAGE",
        },
        data=np.zeros((8, 4, 1), dtype="<i2"),
    )
    spec_ds = Dataset(spec_path, load=LOAD_STAGES["properties"])
    with pytest.raises(UnsupportedDatasetType, match="rather than purely spatial"):
        _ = spec_ds.affine

    fid_path = write_fid(
        tmp_path / "raw",
        acqp={
            "ACQ_sw_version": ["<PV 5.1>"],
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "GO_block_size": "continuous",
            "BYTORDA": "little",
            "ACQ_dim": 2,
            "ACQ_dim_desc": Verbatim("( 2 )\nSpatial Spatial"),
            "ACQ_size": np.array([16, 4]),
            "NI": 1,
            "NR": 1,
            "NSLICES": 1,
            "ACQ_phase_factor": 1,
            "PULPROG": ["<FLASH.ppg>"],
            "ACQ_grad_matrix": AXIAL_GRAD.reshape(1, 3, 3),
            "ACQ_fov": np.array([4.0, 4.0]),
        },
        method={"PVM_EncNReceivers": 1, "PVM_EncMatrix": np.array([8, 4]), "PVM_DigNp": 8},
        blocks=4,
    )
    fid_ds = Dataset(fid_path, load=LOAD_STAGES["properties"])
    with pytest.raises(UnsupportedDatasetType):
        _ = fid_ds.affine
    with pytest.raises(UnsupportedDatasetType):
        _ = fid_ds.slice_distance


# ---------------------------------------------------------------------------
# 4. 2D multi-package disk_reverse_slice_order & array VisuCoreDiskSliceOrder
# ---------------------------------------------------------------------------


def _write_multipack_2d(
    directory,
    *,
    packages,
    positions,
    orientations,
    slice_pack_distance,
    disk_order,
    include_pack_params=True,
    extra=None,
):
    total_slices = sum(count for _, count in packages)
    stored = np.stack([np.full((2, 2), s, dtype=np.int16) for s in range(total_slices)], axis=2)
    extra_params = {"VisuCoreDiskSliceOrder": disk_order, **(extra or {})}
    if "VisuFGOrderDesc" not in extra_params:
        extra_params["VisuFGOrderDesc"] = Verbatim(f"( 1 )\n({total_slices}, <FG_SLICE>, <>, 0, 2)")
        extra_params["VisuGroupDepVals"] = Verbatim("( 2 )\n(<VisuCorePosition>, 0) (<VisuCoreOrientation>, 0)")
    return write_2dseq(
        directory,
        size=(2, 2),
        extent=(20.0, 20.0),
        frame_groups=(("FG_SLICE", total_slices),),
        positions=positions,
        orientations=orientations,
        slice_packs=(0, packages) if include_pack_params else None,
        slice_pack_distance=slice_pack_distance if include_pack_params else None,
        extra=extra_params,
        data=stored,
    )


def test_2d_unequal_multipack_disk_reverse_flips_within_each_package(tmp_path):
    """Unequal packages [(0, 5), (5, 3)] with scalar disk_reverse_slice_order flip per package, never globally."""
    pos_p0 = stacked_positions((-20.0, -20.0, -3.0), (0.0, 0.0, 1.5), 5)
    pos_p1 = stacked_positions((0.0, -20.0, -20.0), (-1.0, 0.0, 0.0), 3)
    positions = np.vstack([pos_p0, pos_p1])
    orientations = np.vstack([axial_orientation(5), np.tile(SAGITTAL_VISU, (3, 1))])

    path = _write_multipack_2d(
        tmp_path / "1" / "pdata" / "1",
        packages=[(0, 5), (5, 3)],
        positions=positions,
        orientations=orientations,
        slice_pack_distance=[1.5, 1.0],
        disk_order="disk_reverse_slice_order",
    )

    full = Dataset(path)
    ra = Dataset(path, mmap=True)

    assert full.slice_packages_index() == [(0, 5), (5, 3)]
    assert full.slice_distance == pytest.approx([1.5, 1.0])
    # Pack 0 stays in 0..4 (reversed: 4..0); Pack 1 stays in 5..7 (reversed: 7..5).
    assert [int(full.data[0, 0, s]) for s in range(8)] == [4, 3, 2, 1, 0, 7, 6, 5]

    a0 = full.affine_of_package(0)
    a1 = full.affine_of_package(1)
    for k in range(5):
        assert np.allclose((a0 @ [0.0, 0.0, float(k), 1.0])[:3], pos_p0[4 - k])
    for k in range(3):
        assert np.allclose((a1 @ [0.0, 0.0, float(k), 1.0])[:3], pos_p1[2 - k])
    assert np.allclose(a0[:3, :2] / 10.0, axial_orientation(1).reshape(3, 3).T[:, :2])
    assert np.allclose(a1[:3, :2] / 10.0, SAGITTAL_VISU.reshape(3, 3).T[:, :2])

    fg_pos = full.frame_group_values["VisuCorePosition"]
    fg_ori = full.frame_group_values["VisuCoreOrientation"]
    expected_pos = np.vstack([pos_p0[::-1], pos_p1[::-1]])
    assert np.allclose(fg_pos[0, 0], expected_pos)
    assert np.allclose(fg_ori[0, 0, :5], axial_orientation(5))
    assert np.allclose(fg_ori[0, 0, 5:], np.tile(SAGITTAL_VISU, (3, 1)))

    # Serialize round-trip restores original disk order [0..7].
    serialized = full._schema.serialize(full.data, full._schema.layouts)
    assert [int(serialized[0, 0, s]) for s in range(8)] == list(range(8))

    # mmap random access agrees across single slices, within-pack, and cross-pack slices.
    for s in range(8):
        assert np.array_equal(ra.data[:, :, s], full.data[:, :, s])
    assert np.array_equal(ra.data[:, :, 3:7], full.data[:, :, 3:7])
    assert np.array_equal(ra.data[:, :, 1:8:2], full.data[:, :, 1:8:2])
    assert np.array_equal(ra.data[:, :, ::-1], full.data[:, :, ::-1])


@pytest.mark.parametrize("include_pack_params", [True, False])
def test_2d_equal_multipack_disk_reverse_preserves_package_order_and_distances(tmp_path, include_pack_params):
    """Equal packages [(0, 5), (5, 5), (10, 5)] must not swap Pack 0 and Pack 2 under disk_reverse_slice_order."""
    pos_p0 = stacked_positions((-20.0, -20.0, -3.0), (0.0, 0.0, 1.5), 5)
    pos_p1 = stacked_positions((0.0, -20.0, -20.0), (-2.0, 0.0, 0.0), 5)
    pos_p2 = stacked_positions((-20.0, 5.0, -20.0), (0.0, -2.5, 0.0), 5)
    positions = np.vstack([pos_p0, pos_p1, pos_p2])
    orientations = np.vstack(
        [
            axial_orientation(5),
            np.tile(SAGITTAL_VISU, (5, 1)),
            np.tile(CORONAL_VISU, (5, 1)),
        ]
    )

    path = _write_multipack_2d(
        tmp_path / f"packs_{include_pack_params}" / "pdata" / "1",
        packages=[(0, 5), (5, 5), (10, 5)],
        positions=positions,
        orientations=orientations,
        slice_pack_distance=[1.5, 2.0, 2.5],
        disk_order="disk_reverse_slice_order",
        include_pack_params=include_pack_params,
    )

    dataset = Dataset(path)
    assert dataset.slice_packages_index() == [(0, 5), (5, 5), (10, 5)]
    assert dataset.slice_distance == pytest.approx([1.5, 2.0, 2.5])
    assert [int(dataset.data[0, 0, s]) for s in range(15)] == [4, 3, 2, 1, 0, 9, 8, 7, 6, 5, 14, 13, 12, 11, 10]

    for pack_idx, expected_positions in enumerate((pos_p0[::-1], pos_p1[::-1], pos_p2[::-1])):
        aff = dataset.affine_of_package(pack_idx)
        for k in range(5):
            assert np.allclose((aff @ [0.0, 0.0, float(k), 1.0])[:3], expected_positions[k])


def test_2d_mixed_per_package_visucoredisksliceorder_array(tmp_path):
    """Mixed per-package VisuCoreDiskSliceOrder=[normal, reverse] must reverse Pack 1 even when values[0] is normal."""
    pos_p0 = stacked_positions((-20.0, -20.0, -3.0), (0.0, 0.0, 1.5), 5)
    pos_p1 = stacked_positions((0.0, -20.0, -20.0), (-1.0, 0.0, 0.0), 3)
    positions = np.vstack([pos_p0, pos_p1])
    orientations = np.vstack([axial_orientation(5), np.tile(SAGITTAL_VISU, (3, 1))])

    path = _write_multipack_2d(
        tmp_path / "mixed_pack" / "pdata" / "1",
        packages=[(0, 5), (5, 3)],
        positions=positions,
        orientations=orientations,
        slice_pack_distance=[1.5, 1.0],
        disk_order=Verbatim("( 2 )\ndisk_normal_slice_order disk_reverse_slice_order"),
    )

    full = Dataset(path)
    ra = Dataset(path, mmap=True)

    assert full.slice_packages_index() == [(0, 5), (5, 3)]
    assert [int(full.data[0, 0, s]) for s in range(8)] == [0, 1, 2, 3, 4, 7, 6, 5]

    a0 = full.affine_of_package(0)
    a1 = full.affine_of_package(1)
    for k in range(5):
        assert np.allclose((a0 @ [0.0, 0.0, float(k), 1.0])[:3], pos_p0[k])
    for k in range(3):
        assert np.allclose((a1 @ [0.0, 0.0, float(k), 1.0])[:3], pos_p1[2 - k])

    fg_pos = full.frame_group_values["VisuCorePosition"]
    assert np.allclose(fg_pos[0, 0], np.vstack([pos_p0, pos_p1[::-1]]))

    serialized = full._schema.serialize(full.data, full._schema.layouts)
    assert [int(serialized[0, 0, s]) for s in range(8)] == list(range(8))

    for s in range(8):
        assert np.array_equal(ra.data[:, :, s], full.data[:, :, s])
    assert np.array_equal(ra.data[:, :, 3:7], full.data[:, :, 3:7])


def test_2d_fg_slice_dependent_visucoredisksliceorder_array(tmp_path):
    """Per-slice VisuCoreDiskSliceOrder tied to FG_SLICE via VisuGroupDepVals (spec 7.3/7.4)."""
    pos_p0 = stacked_positions((-20.0, -20.0, -3.0), (0.0, 0.0, 1.5), 5)
    pos_p1 = stacked_positions((0.0, -20.0, -20.0), (-1.0, 0.0, 0.0), 3)
    positions = np.vstack([pos_p0, pos_p1])
    orientations = np.vstack([axial_orientation(5), np.tile(SAGITTAL_VISU, (3, 1))])
    per_slice_order = " ".join(["disk_reverse_slice_order"] * 5 + ["disk_normal_slice_order"] * 3)

    path = _write_multipack_2d(
        tmp_path / "fg_dep" / "pdata" / "1",
        packages=[(0, 5), (5, 3)],
        positions=positions,
        orientations=orientations,
        slice_pack_distance=[1.5, 1.0],
        disk_order=Verbatim(f"( 8 )\n{per_slice_order}"),
        extra={
            "VisuFGOrderDesc": Verbatim("( 1 )\n(8, <FG_SLICE>, <>, 0, 3)"),
            "VisuGroupDepVals": Verbatim("( 3 )\n(<VisuCorePosition>, 0) (<VisuCoreOrientation>, 0) (<VisuCoreDiskSliceOrder>, 0)"),
        },
    )

    full = Dataset(path)
    assert [int(full.data[0, 0, s]) for s in range(8)] == [4, 3, 2, 1, 0, 5, 6, 7]
    for k in range(5):
        assert np.allclose((full.affine_of_package(0) @ [0.0, 0.0, float(k), 1.0])[:3], pos_p0[4 - k])
    for k in range(3):
        assert np.allclose((full.affine_of_package(1) @ [0.0, 0.0, float(k), 1.0])[:3], pos_p1[k])


@pytest.mark.parametrize(
    "echo_orders",
    [
        ("disk_normal_slice_order", "disk_reverse_slice_order"),
        ("disk_reverse_slice_order", "disk_normal_slice_order"),
    ],
)
@pytest.mark.parametrize("multipack", [False, True])
def test_2d_fg_echo_disk_order_with_shared_positions_warns_and_preserves_affine_agreement(tmp_path, echo_orders, multipack):
    """If VisuCoreDiskSliceOrder varies on FG_ECHO while VisuCorePosition depends only on FG_SLICE,
    do not flip a subset of echoes; warn and keep stored order so every echo agrees with affine."""
    echoes, slices = 2, 5
    stored = np.zeros((2, 2, echoes, slices), dtype=np.int16)
    for echo in range(echoes):
        for slc in range(slices):
            stored[:, :, echo, slc] = echo * 100 + slc

    if multipack:
        packages = [(0, 3), (3, 2)]
        positions = np.vstack(
            [
                stacked_positions((-20.0, -20.0, 0.0), (0.0, 0.0, 1.0), 3),
                stacked_positions((0.0, -20.0, -20.0), (-1.0, 0.0, 0.0), 2),
            ]
        )
        orientations = np.vstack([axial_orientation(3), np.tile(SAGITTAL_VISU, (2, 1))])
        slice_pack_distance = [1.0, 1.0]
    else:
        packages = [(0, 5)]
        positions = stacked_positions((-20.0, -20.0, 0.0), (0.0, 0.0, 1.0), 5)
        orientations = axial_orientation(5)
        slice_pack_distance = [1.0]

    path = write_2dseq(
        tmp_path / f"shared_{echo_orders[0]}_{multipack}" / "pdata" / "1",
        size=(2, 2),
        extent=(20.0, 20.0),
        frame_groups=(("FG_ECHO", echoes), ("FG_SLICE", slices)),
        positions=positions,
        orientations=orientations,
        slice_packs=(1, packages),
        slice_pack_distance=slice_pack_distance,
        extra={
            "VisuCoreDiskSliceOrder": Verbatim(f"( 2 )\n{echo_orders[0]} {echo_orders[1]}"),
            "VisuFGOrderDesc": Verbatim(f"( 2 )\n({echoes}, <FG_ECHO>, <>, 0, 1) ({slices}, <FG_SLICE>, <>, 1, 2)"),
            "VisuGroupDepVals": Verbatim("( 3 )\n(<VisuCoreDiskSliceOrder>, 0) (<VisuCorePosition>, 0) (<VisuCoreOrientation>, 0)"),
        },
        data=stored,
    )

    with pytest.warns(RuntimeWarning, match="VisuCoreDiskSliceOrder varies across a non-slice frame group"):
        full = Dataset(path)
    ra = Dataset(path, mmap=True)

    # Stored slice order is preserved for both echoes.
    for echo in range(echoes):
        assert [int(full.data[0, 0, echo, s]) for s in range(slices)] == [echo * 100 + s for s in range(slices)]

    # Every echo and every slice agrees with affine_of_package (0 mm error).
    for pack_idx, (first, count) in enumerate(packages):
        aff = full.affine_of_package(pack_idx)
        for echo in range(echoes):
            for k in range(count):
                disk_slice = int(full.data[0, 0, echo, first + k]) - echo * 100
                affine_pos = (aff @ [0.0, 0.0, float(k), 1.0])[:3]
                assert np.allclose(affine_pos, positions[disk_slice])

    fg_pos = full.frame_group_values["VisuCorePosition"]
    assert np.allclose(fg_pos[0, 0, 0], positions)

    serialized = full._schema.serialize(full.data, full._schema.layouts)
    assert np.array_equal(serialized, stored.reshape((2, 2, echoes * slices), order="F"))

    with pytest.warns(RuntimeWarning, match="VisuCoreDiskSliceOrder varies across a non-slice frame group"):
        assert np.array_equal(ra.data[:, :, 0, :], full.data[:, :, 0, :])
    assert np.array_equal(ra.data[:, :, 1, :], full.data[:, :, 1, :])
    assert np.array_equal(ra.data[:, :, 1, 0], full.data[:, :, 1, 0])
    assert np.array_equal(ra.data[:, :, 0, -1], full.data[:, :, 0, -1])
    assert np.array_equal(ra.data[:, :, :, 1:4], full.data[:, :, :, 1:4])
    assert np.array_equal(ra.data[:, :, :, :], full.data)


def test_2d_fg_echo_disk_order_with_constant_per_frame_positions_warns_and_stays_unflipped(tmp_path):
    """Per-frame VisuCorePosition that does not vary across FG_ECHO still keeps stored order with a warning."""
    echoes, slices = 2, 5
    stored = np.zeros((2, 2, echoes, slices), dtype=np.int16)
    base_positions = stacked_positions((-20.0, -20.0, 0.0), (0.0, 0.0, 1.0), slices)
    per_frame_positions = np.zeros((echoes, slices, 3), dtype=float)
    for echo in range(echoes):
        for slc in range(slices):
            stored[:, :, echo, slc] = echo * 100 + slc
            per_frame_positions[echo, slc] = base_positions[slc]

    path = write_2dseq(
        tmp_path / "const_per_frame" / "pdata" / "1",
        size=(2, 2),
        extent=(20.0, 20.0),
        frame_groups=(("FG_ECHO", echoes), ("FG_SLICE", slices)),
        positions=per_frame_positions.reshape((-1, 3), order="F"),
        orientations=axial_orientation(slices),
        slice_packs=(1, [(0, slices)]),
        slice_pack_distance=[1.0],
        extra={
            "VisuCoreDiskSliceOrder": Verbatim("( 2 )\ndisk_normal_slice_order disk_reverse_slice_order"),
            "VisuFGOrderDesc": Verbatim(f"( 2 )\n({echoes}, <FG_ECHO>, <>, 0, 1) ({slices}, <FG_SLICE>, <>, 1, 1)"),
            "VisuGroupDepVals": Verbatim("( 2 )\n(<VisuCoreDiskSliceOrder>, 0) (<VisuCoreOrientation>, 0)"),
        },
        data=stored,
    )

    with pytest.warns(RuntimeWarning, match="VisuCoreDiskSliceOrder varies across a non-slice frame group"):
        full = Dataset(path)
    ra = Dataset(path, mmap=True)
    aff = full.affine_of_package(0)

    for echo in range(echoes):
        assert [int(full.data[0, 0, echo, s]) for s in range(slices)] == [echo * 100 + s for s in range(slices)]
        for k in range(slices):
            assert np.allclose((aff @ [0.0, 0.0, float(k), 1.0])[:3], base_positions[k])

    assert np.array_equal(full._schema.serialize(full.data, full._schema.layouts), stored.reshape((2, 2, echoes * slices), order="F"))
    with pytest.warns(RuntimeWarning, match="VisuCoreDiskSliceOrder varies across a non-slice frame group"):
        assert np.array_equal(ra.data[:, :, 1, :], full.data[:, :, 1, :])
    assert np.array_equal(ra.data[:, :, :, 1:4], full.data[:, :, :, 1:4])


@pytest.mark.parametrize(
    "echo_orders",
    [
        ("disk_normal_slice_order", "disk_reverse_slice_order"),
        ("disk_reverse_slice_order", "disk_normal_slice_order"),
    ],
)
@pytest.mark.parametrize("include_pack_params", [True, False])
def test_2d_fg_echo_dependent_visucoredisksliceorder_and_mmap(tmp_path, echo_orders, include_pack_params):
    """When per-frame VisuCorePosition also changes along FG_ECHO, reverse only reversed echoes per package
    and verify both data and affine_of_package match every frame's stored VisuCorePosition to 0 mm."""
    echoes, slices = 2, 5
    packages = [(0, 3), (3, 2)]
    pos_p0 = stacked_positions((-20.0, -20.0, 0.0), (0.0, 0.0, 1.0), 3)
    pos_p1 = stacked_positions((0.0, -20.0, -20.0), (-1.0, 0.0, 0.0), 2)
    logical_positions = np.vstack([pos_p0, pos_p1])
    orientations = np.vstack([axial_orientation(3), np.tile(SAGITTAL_VISU, (2, 1))])

    # On disk, each reversed echo stores both pixels and per-frame VisuCorePosition reversed per package.
    stored = np.zeros((2, 2, echoes, slices), dtype=np.int16)
    stored_positions_fg = np.zeros((echoes, slices, 3), dtype=float)
    for echo, order_name in enumerate(echo_orders):
        is_rev = order_name == "disk_reverse_slice_order"
        for first, count in packages:
            for k in range(count):
                disk_slc = first + (count - 1 - k if is_rev else k)
                logical_slc = first + k
                stored[:, :, echo, disk_slc] = echo * 100 + disk_slc
                stored_positions_fg[echo, disk_slc] = logical_positions[logical_slc]

    path = write_2dseq(
        tmp_path / f"echo_dep_{echo_orders[0]}_{include_pack_params}" / "pdata" / "1",
        size=(2, 2),
        extent=(20.0, 20.0),
        frame_groups=(("FG_ECHO", echoes), ("FG_SLICE", slices)),
        positions=stored_positions_fg.reshape((-1, 3), order="F"),
        orientations=orientations,
        slice_packs=(1, packages) if include_pack_params else None,
        slice_pack_distance=[1.0, 1.0] if include_pack_params else None,
        extra={
            "VisuCoreDiskSliceOrder": Verbatim(f"( 2 )\n{echo_orders[0]} {echo_orders[1]}"),
            "VisuFGOrderDesc": Verbatim(f"( 2 )\n({echoes}, <FG_ECHO>, <>, 0, 1) ({slices}, <FG_SLICE>, <>, 1, 1)"),
            "VisuGroupDepVals": Verbatim("( 2 )\n(<VisuCoreDiskSliceOrder>, 0) (<VisuCoreOrientation>, 0)"),
        },
        data=stored,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        full = Dataset(path)
        ra = Dataset(path, mmap=True)
        affines = [full.affine_of_package(i) for i in range(len(packages))]
        assert full.slice_packages_index() == packages
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    for echo, order_name in enumerate(echo_orders):
        expected_vals = [echo * 100 + s for s in ([2, 1, 0, 4, 3] if order_name == "disk_reverse_slice_order" else [0, 1, 2, 3, 4])]
        assert [int(full.data[0, 0, echo, s]) for s in range(slices)] == expected_vals

        for pack_idx, (first, count) in enumerate(packages):
            aff = affines[pack_idx]
            for k in range(count):
                disk_slc = int(full.data[0, 0, echo, first + k]) - echo * 100
                affine_pos = (aff @ [0.0, 0.0, float(k), 1.0])[:3]
                assert np.allclose(affine_pos, stored_positions_fg[echo, disk_slc])
                assert np.allclose(affine_pos, logical_positions[first + k])

    serialized = full._schema.serialize(full.data, full._schema.layouts)
    assert np.array_equal(serialized, stored.reshape((2, 2, echoes * slices), order="F"))

    assert np.array_equal(ra.data[:, :, 0, :], full.data[:, :, 0, :])
    assert np.array_equal(ra.data[:, :, 1, :], full.data[:, :, 1, :])
    assert np.array_equal(ra.data[:, :, 1, 0], full.data[:, :, 1, 0])
    assert np.array_equal(ra.data[:, :, 0, 0], full.data[:, :, 0, 0])
    assert np.array_equal(ra.data[:, :, 1, -1], full.data[:, :, 1, -1])
    assert np.array_equal(ra.data[:, :, :, 1:4], full.data[:, :, :, 1:4])
    assert np.array_equal(ra.data[:, :, :, :], full.data)


def test_2d_uniform_fg_echo_reverse_with_shared_positions_flips_all_echoes_and_affine(tmp_path):
    """Uniform [reverse, reverse] bound to FG_ECHO flips all echoes and shared FG_SLICE positions together."""
    echoes, slices = 2, 5
    stored = np.zeros((2, 2, echoes, slices), dtype=np.int16)
    for echo in range(echoes):
        for slc in range(slices):
            stored[:, :, echo, slc] = echo * 100 + slc
    positions = stacked_positions((-20.0, -20.0, 0.0), (0.0, 0.0, 1.0), slices)

    path = write_2dseq(
        tmp_path / "uniform_echo_rev" / "pdata" / "1",
        size=(2, 2),
        extent=(20.0, 20.0),
        frame_groups=(("FG_ECHO", echoes), ("FG_SLICE", slices)),
        positions=positions,
        orientations=axial_orientation(slices),
        slice_packs=(1, [(0, slices)]),
        slice_pack_distance=[1.0],
        extra={
            "VisuCoreDiskSliceOrder": Verbatim("( 2 )\ndisk_reverse_slice_order disk_reverse_slice_order"),
            "VisuFGOrderDesc": Verbatim(f"( 2 )\n({echoes}, <FG_ECHO>, <>, 0, 1) ({slices}, <FG_SLICE>, <>, 1, 2)"),
            "VisuGroupDepVals": Verbatim("( 3 )\n(<VisuCoreDiskSliceOrder>, 0) (<VisuCorePosition>, 0) (<VisuCoreOrientation>, 0)"),
        },
        data=stored,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        full = Dataset(path)
        ra = Dataset(path, mmap=True)
        aff = full.affine_of_package(0)
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    for echo in range(echoes):
        assert [int(full.data[0, 0, echo, s]) for s in range(slices)] == [echo * 100 + (slices - 1 - s) for s in range(slices)]
        for k in range(slices):
            disk_slc = int(full.data[0, 0, echo, k]) - echo * 100
            assert np.allclose((aff @ [0.0, 0.0, float(k), 1.0])[:3], positions[disk_slc])
    assert np.array_equal(ra.data[:, :, :, :], full.data)
    assert np.array_equal(full._schema.serialize(full.data, full._schema.layouts), stored.reshape((2, 2, echoes * slices), order="F"))


def test_3d_multipack_mixed_visucoredisksliceorder_flips_selected_volumes_only(tmp_path):
    """3D multi-volume array VisuCoreDiskSliceOrder=[normal, reverse] flips z only for volume 1."""
    nx, ny, nz, nvols = 2, 2, 3, 2
    stored = np.zeros((nx, ny, nz, nvols), dtype="<i2")
    for vol in range(nvols):
        for z in range(nz):
            stored[:, :, z, vol] = 100 * (vol + 1) + z

    proc = tmp_path / "3d_mixed" / "pdata" / "2"
    proc.mkdir(parents=True)
    write_jcampdx(
        proc / "visu_pars",
        {
            "VisuCreatorVersion": ["<360.3.7>"],
            "VisuCoreDim": 3,
            "VisuCoreSize": np.array([nx, ny, nz]),
            "VisuCoreDimDesc": Verbatim("( 3 )\nspatial spatial spatial"),
            "VisuCoreExtent": np.array([10.0, 10.0, 15.0]),
            "VisuCoreFrameCount": nvols,
            "VisuCoreWordType": "_16BIT_SGN_INT",
            "VisuCoreByteOrder": "littleEndian",
            "VisuCoreDataSlope": np.ones(nvols),
            "VisuCoreDataOffs": np.zeros(nvols),
            "VisuCoreDiskSliceOrder": Verbatim("( 2 )\ndisk_normal_slice_order disk_reverse_slice_order"),
            "VisuFGOrderDescDim": 1,
            "VisuFGOrderDesc": Verbatim(f"( 1 )\n({nvols}, <FG_SLICE>, <>, 0, 1)"),
            "VisuGroupDepVals": Verbatim("( 1 )\n(<VisuCoreDiskSliceOrder>, 0)"),
        },
    )
    write_binary(proc / "2dseq", stored, np.dtype("<i2"))

    full = Dataset(proc / "2dseq")
    ra = Dataset(proc / "2dseq", mmap=True)

    assert [int(full.data[0, 0, z, 0]) for z in range(nz)] == [100, 101, 102]
    assert [int(full.data[0, 0, z, 1]) for z in range(nz)] == [202, 201, 200]
    assert np.array_equal(ra.data[:, :, :, 0], full.data[:, :, :, 0])
    assert np.array_equal(ra.data[:, :, :, 1], full.data[:, :, :, 1])
    assert np.array_equal(full._schema.serialize(full.data, full._schema.layouts).astype("<i2"), stored)
