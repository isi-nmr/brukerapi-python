from pathlib import Path

import pytest

from brukerapi.dataset import Dataset
from test.conftest import TEST_DATA_ROOT, _is_required_github_data_file, _iter_corpus_files

TRAJECTORY_FIXTURES = sorted(path for path in _iter_corpus_files(TEST_DATA_ROOT) if path.name in {"traj", "trajDC", "b0"})
TRAJ_PATHS = [path for path in TRAJECTORY_FIXTURES if path.name == "traj"]


@pytest.mark.parametrize("traj_path", TRAJ_PATHS, ids=[str(path) for path in TRAJ_PATHS])
def test_traj_loads_directly(traj_path):
    dataset = Dataset(traj_path)

    assert dataset.data.shape == dataset.shape_storage
    assert dataset.data.size > 0


@pytest.mark.parametrize("traj_path", TRAJ_PATHS, ids=[str(path) for path in TRAJ_PATHS])
def test_traj_deserialize_serialize_preserves_stored_values(traj_path):
    dataset = Dataset(traj_path)
    stored = dataset._read_binary_file(traj_path, dataset.numpy_dtype, dataset.shape_storage)

    serialized = dataset._schema.serialize(dataset.data, dataset._schema.layouts)

    assert serialized.shape == dataset.shape_storage
    assert (serialized == stored).all()


@pytest.mark.parametrize("traj_path", TRAJ_PATHS, ids=[str(path) for path in TRAJ_PATHS])
def test_traj_loads_from_parent_fid(traj_path):
    parent_path = traj_path.parent / "fid"
    if not parent_path.exists():
        parent_path = traj_path.parent / "rawdata.job0"

    dataset = Dataset(parent_path)

    assert dataset.traj.shape == dataset._traj.shape_storage
    assert dataset.traj.size > 0


TRAJ_DC_PATHS = [path for path in TRAJECTORY_FIXTURES if path.name == "trajDC"]
B0_PATHS = [path for path in TRAJECTORY_FIXTURES if path.name == "b0"]


@pytest.mark.parametrize("traj_dc_path", TRAJ_DC_PATHS, ids=[str(path) for path in TRAJ_DC_PATHS])
def test_traj_dc_loads_directly_and_from_parent(traj_dc_path):
    dataset = Dataset(traj_dc_path)

    assert dataset.data.shape == dataset.shape_storage
    assert dataset.data.size > 0
    stored = dataset._read_binary_file(traj_dc_path, dataset.numpy_dtype, dataset.shape_storage)
    assert (dataset._schema.serialize(dataset.data, dataset._schema.layouts) == stored).all()

    parent_path = traj_dc_path.parent / "fid"
    if not parent_path.exists():
        parent_path = traj_dc_path.parent / "rawdata.job0"
    parent = Dataset(parent_path)
    assert parent.traj_dc.shape == dataset.data.shape


@pytest.mark.parametrize("b0_path", B0_PATHS, ids=[str(path) for path in B0_PATHS])
def test_b0_loads_directly_and_from_parent(b0_path):
    import numpy as np

    dataset = Dataset(b0_path)

    assert np.iscomplexobj(dataset.data)
    assert dataset.data.shape == dataset.shape_final
    assert dataset.dim_type == ["sample", "projection"]
    stored = dataset._read_binary_file(b0_path, dataset.numpy_dtype, dataset.shape_storage)
    assert np.array_equal(dataset._schema.serialize(dataset.data, dataset._schema.layouts), stored)

    parent_path = b0_path.parent / "fid"
    if not parent_path.exists():
        parent_path = b0_path.parent / "rawdata.job0"
    parent = Dataset(parent_path)
    assert np.array_equal(parent.b0, dataset.data)


@pytest.mark.parametrize(("bytorda", "expected_byteorder"), [("little", "<"), ("big", ">")])
def test_synthetic_b0_and_traj_dc_round_trip_with_bytorda(tmp_path, bytorda, expected_byteorder):
    import numpy as np

    from brukerapi.exceptions import DataNotLoaded, TrajNotLoaded
    from test.synthetic import write_binary, write_jcampdx

    exp = tmp_path / "spiral"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_dim": 2,
            "BYTORDA": bytorda,
            "PULPROG": ["<SPIRAL.ppg>"],
        },
    )
    write_jcampdx(exp / "method", {"PVM_SpiralNbOfInterleaves": 3})

    dtype = np.dtype(f"{expected_byteorder}f8")
    traj_dc_vals = np.arange(2 * 5 * 3, dtype=dtype).reshape((2, 5, 3), order="F")
    write_binary(exp / "trajDC", traj_dc_vals, dtype)

    angles = np.linspace(0.0, np.pi, 5 * 3).reshape((5, 3), order="F")
    b0_complex = np.exp(1j * angles)
    b0_stored = np.empty((2, 5, 3), dtype=dtype, order="F")
    b0_stored[0, ...] = b0_complex.real
    b0_stored[1, ...] = b0_complex.imag
    write_binary(exp / "b0", b0_stored, dtype)

    traj_dc = Dataset(exp / "trajDC")
    assert traj_dc.numpy_dtype == dtype
    assert np.array_equal(traj_dc.data, traj_dc_vals)
    assert traj_dc.dim_type == ["axis", "sample", "projection"]
    with pytest.raises(TrajNotLoaded):
        _ = traj_dc.traj_dc
    with pytest.raises(DataNotLoaded):
        _ = traj_dc.b0

    b0 = Dataset(exp / "b0")
    assert b0.numpy_dtype == dtype
    assert np.allclose(b0.data, b0_complex)
    assert b0.dim_type == ["sample", "projection"]
    assert np.array_equal(b0._schema.serialize(b0.data, b0._schema.layouts), b0_stored)


@pytest.mark.parametrize("filename", ["b0", "trajDC"])
def test_github_lfs_hydrates_optional_trajectory_binaries(filename):
    assert _is_required_github_data_file(Path("UTE3D") / filename)


def test_corpus_discovery_ignores_git_lfs_object_directories(tmp_path):
    experiment = tmp_path / "UTE3D"
    experiment.mkdir()
    expected = experiment / "b0"
    expected.touch()
    git_objects = tmp_path / ".git" / "lfs" / "objects" / "21" / "b0"
    git_objects.mkdir(parents=True)
    (git_objects / "b0").touch()
    (tmp_path / "b0").mkdir()

    assert list(_iter_corpus_files(tmp_path)) == [expected]


@pytest.mark.parametrize(("bytorda", "expected_byteorder"), [("little", "<"), ("big", ">")])
def test_traj_honors_bytorda(tmp_path, bytorda, expected_byteorder):
    """Spec 5.3: traj float64 values honor BYTORDA rather than assuming host endianness."""
    import numpy as np

    from test.synthetic import write_binary, write_jcampdx

    exp = tmp_path / "1"
    write_jcampdx(
        exp / "acqp",
        {
            "ACQ_dim": 2,
            "BYTORDA": bytorda,
            "PULPROG": ["<UTE.ppg>"],
        },
    )
    write_jcampdx(exp / "method", {"NPro": 3})
    dtype = np.dtype(f"{expected_byteorder}f8")
    values = np.arange(2 * 4 * 3, dtype=dtype).reshape((2, 4, 3), order="F")
    write_binary(exp / "traj", values, dtype)

    dataset = Dataset(exp / "traj")

    assert dataset.numpy_dtype == dtype
    assert np.array_equal(dataset.data, values)
