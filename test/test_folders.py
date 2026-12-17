import copy
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

from brukerapi.dataset import Dataset
from brukerapi.folders import (
    DEFAULT_DATASET_STATE,
    Experiment,
    Folder,
    Processing,
    Study,
    TypeFilter,
)
from test.synthetic import Verbatim, write_binary, write_jcampdx

PV51_STUDY_PATH = Path("test/test_data/PV51/0.2H2")


def test_folder_attribute_miss_supports_hasattr_deepcopy_and_pickle(tmp_path):
    (tmp_path / "child").mkdir()
    folder = Folder(tmp_path, recursive=False)

    assert not hasattr(folder, "missing")
    with pytest.raises(AttributeError, match="missing"):
        _ = folder.missing
    with pytest.raises(KeyError, match="Child 'missing' not found"):
        _ = folder["missing"]

    copied = copy.deepcopy(folder)
    restored = pickle.loads(pickle.dumps(folder))

    assert copied.path == folder.path
    assert restored.path == folder.path
    assert [child.path.name for child in copied.children] == [child.path.name for child in folder.children]
    assert [child.path.name for child in restored.children] == [child.path.name for child in folder.children]


def test_folder_is_not_iterable_and_points_at_children(tmp_path):
    """`__getitem__` must not make a folder iterable by the legacy protocol.

    Without an explicit opt out, `for child in folder` calls `folder[0]`, which
    misses and raises `KeyError: 0` against a name-keyed tree. `children` is the
    route that says whether names or objects are wanted.
    """
    (tmp_path / "child").mkdir()

    for cls in (Folder, Study, Experiment, Processing):
        assert cls.__iter__ is None, f"{cls.__name__} must opt out of iteration"

    folder = Folder(tmp_path)
    with pytest.raises(TypeError, match="not iterable"):
        iter(folder)
    with pytest.raises(TypeError, match="not iterable"):
        list(folder)

    assert [child.path.name for child in folder.children] == ["child"]
    assert folder["child"] is folder.children[0]


def test_type_filter_forwards_nondefault_filter_options(tmp_path):
    folder = Folder(tmp_path, recursive=False)
    type_filter = TypeFilter(Dataset, in_place=False, recursive=False)

    filtered = type_filter.filter(folder)

    assert type_filter.query is None
    assert type_filter.in_place is False
    assert type_filter.recursive is False
    assert isinstance(filtered, Folder)
    assert filtered is not folder


def test_folder_clean_and_in_place_filter_return_folder(tmp_path):
    folder = Folder(tmp_path, recursive=False)

    assert folder.clean() is folder
    assert TypeFilter(Dataset, in_place=True).filter(folder) is folder


def test_folder_dataset_state_defaults_are_fresh_and_inputs_are_not_mutated(tmp_path):
    custom_state = {
        "parameter_files": ["custom-parameter"],
        "property_files": [Path("custom-property.json")],
        "load": 1,
    }
    original_custom_state = copy.deepcopy(custom_state)
    original_default_state = copy.deepcopy(DEFAULT_DATASET_STATE)

    configured = Folder(tmp_path, recursive=False, dataset_state=custom_state)
    defaulted = Folder(tmp_path, recursive=False)

    assert custom_state == original_custom_state
    assert original_default_state == DEFAULT_DATASET_STATE
    assert configured._dataset_state["parameter_files"][-1] == "custom-parameter"
    assert configured._dataset_state["property_files"][-1] == Path("custom-property.json")
    assert defaulted._dataset_state == original_default_state
    assert configured._dataset_state is not defaulted._dataset_state


def test_folder_discovery_reuses_dataset_rawdata_subtype_rules(tmp_path):
    for name in [
        "rawdata.job0",
        "rawdata.Navigator",
        "rawdata.npz",
        "rawdata.json",
        "rawdata.anything",
    ]:
        (tmp_path / name).touch()
    write_jcampdx(
        tmp_path / "acqp",
        {"ACQ_jobs": Verbatim("( 1 )\n(8, 20, 5, 1, 101, 1, 1, 1, <echoNavigator>)")},
    )
    (tmp_path / "rawdata.echoNavigator").touch()

    folder = Folder(
        tmp_path,
        recursive=False,
        dataset_state={"parameter_files": [], "property_files": [], "load": 0},
    )

    datasets = {child.path.name for child in folder.children if isinstance(child, Dataset)}
    assert datasets == {"rawdata.job0", "rawdata.Navigator", "rawdata.echoNavigator"}


def test_folder_skips_empty_reconstruction_with_warning(tmp_path):
    (tmp_path / "2dseq").touch()
    (tmp_path / "visu_pars").touch()

    with pytest.warns(RuntimeWarning, match="Skipping invalid dataset.*empty or incomplete reconstruction"):
        folder = Folder(tmp_path, recursive=False)

    assert not any(isinstance(child, Dataset) for child in folder.children)


def test_folder_traversal_skips_processed_spectra(tmp_path):
    experiment_path = tmp_path / "1"
    processing_path = experiment_path / "pdata" / "1"
    processing_path.mkdir(parents=True)

    for path in [
        experiment_path / "acqp",
        experiment_path / "method",
        experiment_path / "fid",
        processing_path / "visu_pars",
        processing_path / "reco",
        processing_path / "2dseq",
        processing_path / "1r",
        processing_path / "1i",
    ]:
        path.write_text("")

    folder = Folder(
        tmp_path,
        dataset_state={"parameter_files": [], "property_files": [], "load": 0},
    )

    experiment = folder["1"]
    experiment_datasets = {child.path.name for child in experiment.children if isinstance(child, Dataset)}
    assert experiment_datasets == {"fid"}

    processing = next(child for child in experiment.get_processing_list() if isinstance(child, Processing))
    processing_datasets = {child.path.name for child in processing.children if isinstance(child, Dataset)}
    assert processing_datasets == {"2dseq"}


@pytest.mark.skipif(not PV51_STUDY_PATH.is_dir(), reason="PV51 test data is not available")
def test_study_get_dataset_returns_fid_and_2dseq():
    study = Study(
        PV51_STUDY_PATH,
        dataset_state={"parameter_files": [], "property_files": [], "load": 0},
    )

    fid = study.get_dataset(exp_id="10")
    reconstructed = study.get_dataset(exp_id="10", proc_id="1")

    assert fid.path.name == "fid"
    assert reconstructed.path.name == "2dseq"

    with fid, reconstructed:
        assert fid.data.size > 0
        assert reconstructed.data.size > 0


def test_study_get_dataset_falls_back_to_rawdata_when_there_is_no_fid(tmp_path):
    """Spec 13.1: ParaVision 360 writes no file named `fid`.

    Raw data lives in rawdata.jobN, so an unconditional exp["fid"] makes
    Study.get_dataset unusable for every PV360 study.
    """
    study = tmp_path / "20250814_100419_std_PV360_1_1"
    write_jcampdx(study / "subject", {"SUBJECT_id": ["<phantom>"], "SUBJECT_study_nr": 1})
    experiment = study / "26"
    write_jcampdx(
        experiment / "acqp",
        {
            "ACQ_word_size": "_32_BIT",
            "ACQ_sw_version": "<PV-360.3.7>",
            "BYTORDA": "little",
            "ACQ_jobs": Verbatim("( 1 )\n(8, 20, 5, 4, 101, 178571.4, 4, 1, <job0>)"),
        },
    )
    write_jcampdx(experiment / "method", {"Method": "<Bruker:FLASH>", "PVM_EncNReceivers": 1})
    write_binary(experiment / "rawdata.job0", np.arange(8 * 1 * 4, dtype="<i4"), np.dtype("<i4"))

    dataset = Study(study).get_dataset("26")

    assert dataset.path.name == "rawdata.job0"
    assert dataset.type == "rawdata"
    assert dataset.shape_storage == (8, 1, 4)


def test_study_get_dataset_still_raises_when_an_experiment_has_no_raw_data(tmp_path):
    study = tmp_path / "20250814_100419_std_PV360_1_1"
    write_jcampdx(study / "subject", {"SUBJECT_id": ["<phantom>"], "SUBJECT_study_nr": 1})
    write_jcampdx(study / "26" / "acqp", {"ACQ_scan_name": ["<empty>"]})

    with pytest.raises(KeyError, match="fid"):
        Study(study).get_dataset("26")


def test_folder_accepts_zipfile_archive_root_for_pvdatasets(tmp_path):
    """Spec 1.3/13.1: `zipfile.Path(zf)` archive root has `is_dir() == True` and `exists() == False`."""
    archive = tmp_path / "study.PvDatasets"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("my_study/subject", "##TITLE=Parameter List\n##JCAMPDX=4.24\n##DATATYPE=Parameter Values\n##$SUBJECT_id=( 60 )\n<phantom>\n##END=\n")
        zf.writestr("my_study/1/acqp", "##TITLE=Parameter List\n##JCAMPDX=4.24\n##DATATYPE=Parameter Values\n##$ACQ_scan_name=( 64 )\n<scan1>\n##END=\n")

    with zipfile.ZipFile(archive) as zf:
        root = Folder(zipfile.Path(zf), dataset_state={"parameter_files": [], "property_files": [], "load": 0})
        assert len(root.get_study_list()) == 1
        assert len(root.get_experiment_list()) == 1


def test_folder_make_tree_does_not_probe_accepted_datasets_as_jcampdx(tmp_path, monkeypatch):
    """Once a binary file is accepted as a Dataset, make_tree must not re-open it as JCAMP-DX."""
    write_jcampdx(tmp_path / "acqp", {"ACQ_word_size": "_32_BIT", "BYTORDA": "little"})
    write_binary(tmp_path / "fid", np.zeros(8, dtype="<i4"), np.dtype("<i4"))

    probed = []
    real_jcampdx = Folder.make_tree.__globals__["JCAMPDX"]

    def spy_jcampdx(path, *args, **kwargs):
        probed.append(Path(path).name)
        return real_jcampdx(path, *args, **kwargs)

    monkeypatch.setattr("brukerapi.folders.JCAMPDX", spy_jcampdx)
    folder = Folder(tmp_path, recursive=False, dataset_state={"parameter_files": [], "property_files": [], "load": 0})

    assert any(isinstance(child, Dataset) and child.path.name == "fid" for child in folder.children)
    assert "fid" not in probed


def test_folder_skips_dataset_with_unreadable_acqp_instead_of_aborting(tmp_path):
    """Spec 1.3: an unreadable `acqp` inside an aborted or `900000/` dir must not abort tree traversal."""
    bad_exp = tmp_path / "900000"
    write_jcampdx(bad_exp / "method", {"Method": ["<Bruker:FieldMap>"]})
    (bad_exp / "acqp").write_bytes(b"not a jcampdx file\xff\xfe")
    (bad_exp / "rawdata.job0").write_bytes(b"\x00" * 32)

    good_exp = tmp_path / "1"
    write_jcampdx(good_exp / "acqp", {"ACQ_scan_name": ["<good>"]})

    with pytest.warns(RuntimeWarning, match="Skipping invalid dataset.*rawdata.job0"):
        folder = Folder(tmp_path)

    assert {exp.path.name for exp in folder.get_experiment_list()} == {"900000", "1"}
    assert not folder["900000"].get_dataset_list()


@pytest.mark.parametrize("with_visu_pars", [True, False])
def test_processing_and_study_discover_fid_proc_and_fid_refscan_by_default(tmp_path, with_visu_pars):
    """Spec 3.5: PV360 3.0+ spectroscopy PROCNOs store fid_proc.64 and fid_refscan.64
    alongside visu_pars; Folder, Study, and Processing discover them by default."""
    study_dir = tmp_path / "study"
    exp_dir = study_dir / "1"
    proc_dir = exp_dir / "pdata" / "1"
    write_jcampdx(study_dir / "subject", {"SUBJECT_id": ["<mrs>"], "SUBJECT_study_nr": 1})
    write_jcampdx(exp_dir / "acqp", {"ACQ_sw_version": ["<PV-360.3.6>"], "BYTORDA": "little"})
    write_jcampdx(exp_dir / "method", {"PVM_SpecMatrix": np.array([4]), "PVM_EncNReceivers": 1})
    if with_visu_pars:
        write_jcampdx(proc_dir / "visu_pars", {"VisuCreatorVersion": ["<360.3.6>"]})

    vals = np.arange(8, dtype="<f8")
    write_binary(proc_dir / "fid_proc.64", vals, np.dtype("<f8"))
    write_binary(proc_dir / "fid_refscan.64", vals * 2.0, np.dtype("<f8"))
    (proc_dir / "1r").write_bytes(b"\x00" * 16)

    proc = Processing(proc_dir)
    assert {ds.path.name for ds in proc.get_dataset_list()} == {"fid_proc.64", "fid_refscan.64"}

    study = Study(study_dir)
    assert {ds.path.name for ds in study.get_dataset_list_rec()} == {"fid_proc.64", "fid_refscan.64"}
    assert [entry.path for entry in study.get_processing_list()] == [proc_dir]

    # Round-trip export of fid_proc.64 into a standalone directory reloads cleanly.
    out_dir = tmp_path / "exported"
    proc["fid_proc.64"].write(out_dir / "fid_proc.64")
    reloaded = Dataset(out_dir / "fid_proc.64")
    assert np.array_equal(reloaded.data, proc["fid_proc.64"].data)


@pytest.mark.parametrize("filename", ["fid_proc.64", "fid_refscan.64"])
def test_spectroscopy_export_reloads_its_own_acquisition_parameters(tmp_path, filename):
    for name, echo_time in (("source", 10), ("other", 99)):
        experiment = tmp_path / name
        write_jcampdx(experiment / "acqp", {"BYTORDA": "little", "ACQ_sw_version": ["<PV-360.3.6>"]})
        write_jcampdx(experiment / "method", {"PVM_SpecMatrix": np.array([4]), "PVM_SpecNEchoPoints": 4, "PVM_EncNReceivers": 1, "PVM_EchoTime": echo_time})

    path = tmp_path / "source" / "pdata" / "1" / filename
    write_binary(path, np.arange(8), np.dtype("<f8"))
    dataset = Dataset(path)

    output = tmp_path / "other" / "exports" / "roundtrip" / filename
    dataset.write(output)

    reloaded = Dataset(output)
    assert reloaded.TE == dataset.TE == 10
    assert np.array_equal(reloaded.data, dataset.data)


def test_experiment_and_study_discover_fid_refscan_with_distinct_id(tmp_path):
    """Spec 3.5: EXPNO fid.refscan is discovered alongside fid without colliding on id or get_dataset()."""
    study_dir = tmp_path / "study"
    exp_dir = study_dir / "9"
    exp_dir.mkdir(parents=True)
    write_jcampdx(study_dir / "subject", {"SUBJECT_id": ["<mrs>"], "SUBJECT_study_nr": 1})
    write_jcampdx(
        exp_dir / "acqp",
        {
            "ACQ_sw_version": ["<PV 6.0.1>"],
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "GO_block_size": "Standard_KBlock_Format",
            "BYTORDA": "little",
            "ACQ_dim": 1,
            "ACQ_dim_desc": ["Spectroscopic"],
            "ACQ_size": np.array([256]),
            "NI": 1,
            "NR": 1,
            "PULPROG": ["<STEAM.ppg>"],
        },
    )
    write_jcampdx(exp_dir / "method", {"PVM_SpecMatrix": np.array([128]), "PVM_EncNReceivers": 1})
    write_binary(exp_dir / "fid", np.arange(256, dtype="<i4"), np.dtype("<i4"))
    write_binary(exp_dir / "fid.refscan", np.arange(256, dtype="<i4") * 2, np.dtype("<i4"))

    exp = Experiment(exp_dir)
    assert {ds.path.name for ds in exp.get_dataset_list()} == {"fid", "fid.refscan"}
    assert exp["fid"].id != exp["fid.refscan"].id

    study = Study(study_dir)
    assert {ds.path.name for ds in study.get_dataset_list_rec()} == {"fid", "fid.refscan"}
    assert [ds.path.name for ds in study.get_dataset_list_rec() if ds.type == "fid" and ds.subtype == ""] == ["fid"]
    assert study.get_dataset("9").path.name == "fid"
    report = study.to_dict(props=["type", "subtype"])
    assert len(report) == 2
    assert set(report) == {"FID_9_mrs_1", "FID_REFSCAN_9_mrs_1"}

    filtered = Study(study_dir)
    filtered.query(["@type=='fid'", "@subtype==''"])
    assert [ds.path.name for ds in filtered.get_dataset_list_rec()] == ["fid"]
