from pathlib import Path

import pytest

from brukerapi.dataset import Dataset

TRAJ_PATHS = sorted(Path("test/test_data").rglob("traj"))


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
