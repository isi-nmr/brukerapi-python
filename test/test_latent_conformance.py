"""Paths the review corpus never exercises, proven from the specification.

None of these fires on any Bruker dataset available to the project, so each one
is reproduced synthetically: a MINIMAL_INSTANCE visu_pars without a slope, a
legacy d3proc-only reconstruction, an NAE>1 job, a 64-bit float job, and the
JCAMP-DX shapes 2.1/2.2 warn about.
"""

import numpy as np
import pytest

from brukerapi.dataset import LOAD_STAGES, Dataset
from brukerapi.folders import Experiment
from brukerapi.jcampdx import JCAMPDX
from brukerapi.utils import transposed_size
from test.synthetic import Verbatim, stacked_positions, write_2dseq, write_binary, write_fid, write_jcampdx


def test_the_reco_scaling_fallback_is_the_inverse_of_the_visu_one(tmp_path):
    """Spec 3.4: real = pixel / RECO_map_slope + RECO_map_offset.

    So VisuCoreDataSlope = 1 / RECO_map_slope; multiplying by RECO_map_slope
    instead makes every value slope^2 too small.
    """
    records = {"VisuCoreDataMin": np.zeros(2), "VisuCoreDataMax": np.full(2, 10.0)}
    path = write_2dseq(
        tmp_path / "1" / "pdata" / "1",
        frame_groups=(("FG_SLICE", 2),),
        data=np.full((4, 4, 2), 100, dtype="int16"),
    )
    # a derived visu_pars that carries no scaling of its own
    text = path.parent.joinpath("visu_pars").read_text()
    for name in ("VisuCoreDataSlope", "VisuCoreDataOffs"):
        start = text.index(f"##${name}=")
        end = text.index("##$", start + 1)
        text = text[:start] + text[end:]
    path.parent.joinpath("visu_pars").write_text(text)
    write_jcampdx(path.parent / "reco", {"RECO_map_slope": np.full(2, 4.0), "RECO_map_offset": np.zeros(2), **records})

    dataset = Dataset(path)

    assert np.allclose(dataset.slope, 0.25)
    assert np.allclose(dataset.data, 25.0)


def test_a_single_scaling_value_applies_to_every_frame(tmp_path):
    """Spec 7.4 cardinality: one value broadcasts, it is not an IndexError."""
    path = write_2dseq(
        tmp_path / "1" / "pdata" / "1",
        frame_groups=(("FG_SLICE", 3),),
        data=np.full((4, 4, 3), 2, dtype="int16"),
        records={"VisuCoreDataSlope": np.array([1.5]), "VisuCoreDataOffs": np.array([1.0])},
    )

    dataset = Dataset(path)

    assert np.allclose(dataset.data, 4.0)


def test_a_legacy_d3proc_reconstruction_uses_the_in_plane_matrix_only(tmp_path):
    """Spec 8: IM_SIZ is the number of frames, which shape_frames already counts;
    folding it into the block shape asks for IM_SIX*IM_SIY*IM_SIZ pixels per frame."""
    proc = tmp_path / "1" / "pdata" / "1"
    write_jcampdx(
        proc / "visu_pars",
        {
            "VisuCreatorVersion": ["<6.0.1>"],
            "VisuCoreFrameCount": 3,
            "VisuCoreDim": 2,
            "VisuCoreDimDesc": Verbatim("( 2 )\nspatial spatial"),
            "VisuCoreExtent": np.array([20.0, 15.0]),
            "VisuCoreFrameThickness": np.array([1.0]),
            "VisuCoreOrientation": np.tile(np.eye(3).reshape(-1), (3, 1)),
            # three slices, so three distinct centres -- repeating one position would
            # make this a single slice carrying three frames (spec 7.4)
            "VisuCorePosition": stacked_positions((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 3),
            "VisuCoreDataSlope": np.ones(3),
            "VisuCoreDataOffs": np.zeros(3),
            "VisuFGOrderDescDim": 1,
            "VisuFGOrderDesc": Verbatim("( 1 )\n(3, <FG_SLICE>, <>, 0, 0)"),
            "VisuInstanceType": "MINIMAL_INSTANCE",
        },
    )
    write_jcampdx(proc / "d3proc", {"IM_SIX": 4, "IM_SIY": 3, "IM_SIZ": 3, "DATTYPE": "ip_short", "PR_STA": np.zeros(16)})
    write_binary(proc / "2dseq", np.arange(36, dtype="<i2"), np.dtype("<i2"))

    dataset = Dataset(proc / "2dseq")

    assert dataset.shape_block == (4, 3)
    assert dataset.numpy_dtype == np.dtype("int16")
    assert dataset.data.shape == (4, 3, 3)


@pytest.mark.parametrize(
    ("symbol", "expected"),
    [("ip_short", "int16"), ("ip_u_short", "uint16"), ("ip_int", "int32"), ("ip_u_int", "uint32"), ("2", "uint8"), ("1", "int8")],
)
def test_the_d3proc_word_type_covers_every_member_and_both_forms(symbol, expected):
    from brukerapi.utils import DATTYPE_WORD_TYPES

    # spec 8: 0=ip_bit ... 6=ip_u_int, written as the symbol or the ordinal
    assert DATTYPE_WORD_TYPES[symbol] == expected


def test_reco_size_is_read_in_the_non_transposed_order():
    """Spec 6.9: RECO_transposition does not change how RECO_size is written,
    and the values are 1-based directions -- for two dimensions both 1 and 2
    mean the same exchange."""
    assert transposed_size((96, 128), 0) == (96, 128)
    assert transposed_size((96, 128), 1) == (128, 96)
    assert transposed_size((96, 128), 2) == (128, 96)
    assert transposed_size((96, 128, 32), 2) == (96, 32, 128)
    assert transposed_size((96, 128, 32), 3) == (32, 128, 96)


# spec 13.1: (storeDataMode, storageDataType, displayMode, logTimeStamp, accumMode, ...)
SETTINGS_64BIT = (
    "STORE_processed, STORE_64bit_float, DISPLAY_each_accumulation, LOG_none, ACCUM_average, "
    "0, 0, 0, 0, 4, 4, NORMALIZE_none, PIPELINE_processed, 0, STREAMING_none, DISPLAY_CoilsSideBySide, 1"
)


def rawdata_experiment(tmp_path, job, settings=None, *, words=None, dtype="<i4"):
    experiment = tmp_path / "26"
    write_jcampdx(
        experiment / "acqp",
        {
            "ACQ_word_size": "_32_BIT",
            "ACQ_sw_version": "<PV-360.3.7>",
            "BYTORDA": "little",
            "ACQ_jobs": Verbatim(f"( 1 )\n({job})"),
            **({"ACQ_ScanPipeJobSettings": Verbatim(f"( 1 )\n({settings})")} if settings else {}),
        },
    )
    write_jcampdx(experiment / "method", {"Method": "<Bruker:FLASH>", "PVM_EncNReceivers": 1})
    write_binary(experiment / "rawdata.job0", np.arange(words, dtype=dtype), np.dtype(dtype))
    return experiment / "rawdata.job0"


def test_an_eight_field_job_is_sized_from_the_scans_that_were_written(tmp_path):
    """Spec 3.3: `[3]` is nTotalScans -- what the experiment acquires, NAE times
    what it writes. nStoredScans is the last element of the 8-field form."""
    path = rawdata_experiment(tmp_path, "8, 20, 5, 12, 101, 178571.4, 1, 4", words=8 * 4)

    dataset = Dataset(path, load=LOAD_STAGES["properties"])

    assert dataset.shape_storage == (8, 1, 4)
    with pytest.warns(FutureWarning, match="format-dependent legacy semantics"):
        assert Dataset(path).data.shape == (4, 1, 4)


def test_a_64_bit_float_job_is_read_as_float64(tmp_path):
    """Spec 13.1: ACQ_ScanPipeJobSettings[j].storageDataType is the job word type."""
    path = rawdata_experiment(
        tmp_path,
        "8, 20, 5, 4, 101, 178571.4, 4, 1, <job0>",
        SETTINGS_64BIT,
        words=8 * 4,
        dtype="<f8",
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])

    assert dataset.numpy_dtype == np.dtype("<f8")


def test_rawdata_settings_control_stored_scans_receivers_and_discarded_jobs(tmp_path):
    """Specs 3.3/13.1: settings describe the physical rawdata file."""
    experiment = tmp_path / "27"
    settings = (
        "STORE_processed, STORE_32bit_signed, DISPLAY_none, LOG_none, ACCUM_average, "
        "0, 0, 0, 0, 3, 3, NORMALIZE_none, PIPELINE_processed, 0, STREAMING_none, "
        "DISPLAY_CoilsSideBySide, 1"
    )
    write_jcampdx(
        experiment / "acqp",
        {
            "ACQ_word_size": "_32_BIT",
            "ACQ_sw_version": "<PV-360.3.7>",
            "BYTORDA": "little",
            "ACQ_jobs": Verbatim("( 1 )\n(8, 20, 5, 2, 101, 1, 2, 1, <job0>)"),
            "ACQ_ScanPipeJobSettings": Verbatim(f"( 1 )\n({settings})"),
            "ACQ_ReceiverSelectPerChan": ["Yes", "Yes"],
        },
    )
    write_jcampdx(experiment / "method", {"Method": "<Bruker:FLASH>", "PVM_EncNReceivers": 2})
    write_binary(experiment / "rawdata.job0", np.arange(8 * 2 * 3, dtype="<i4"), np.dtype("<i4"))

    with pytest.warns(RuntimeWarning, match="nStoredScans=3 disagrees"):
        dataset = Dataset(experiment / "rawdata.job0", load=LOAD_STAGES["properties"])

    assert dataset.channels == 2
    assert dataset.shape_storage == (8, 2, 3)

    discard = tmp_path / "28"
    discard_settings = (
        "STORE_discard, STORE_32bit_signed, DISPLAY_none, LOG_none, ACCUM_average, "
        "0, 0, 0, 0, 1, 1, NORMALIZE_none, PIPELINE_processed, 0, STREAMING_none, "
        "DISPLAY_CoilsSideBySide, 1"
    )
    write_jcampdx(
        discard / "acqp",
        {
            "ACQ_word_size": "_32_BIT",
            "ACQ_sw_version": "<PV-360.3.7>",
            "BYTORDA": "little",
            "ACQ_jobs": Verbatim("( 1 )\n(8, 20, 5, 1, 101, 1, 1, 1, <job0>)"),
            "ACQ_ScanPipeJobSettings": Verbatim(f"( 1 )\n({discard_settings})"),
        },
    )
    write_jcampdx(discard / "method", {"Method": "<Bruker:FLASH>", "PVM_EncNReceivers": 1})
    write_binary(discard / "rawdata.job0", np.array([], dtype="<i4"), np.dtype("<i4"))

    with pytest.warns(RuntimeWarning, match="nStoredScans=3 disagrees"):
        discovered = Experiment(experiment).get_dataset_list()
    assert [job.path.name for job in discovered] == ["rawdata.job0"]
    assert Experiment(discard).get_dataset_list() == []


def test_a_dollar_comment_inside_a_string_is_data(tmp_path):
    """Spec 2.2: the text inside `<...>` is free-form, `$$` included."""
    path = tmp_path / "method"
    path.write_text("##TITLE=Parameter List\n##JCAMPDX=4.24\n##DATATYPE=Parameter Values\n##$PVM_Comment=( 64 )\n<a\n$$b>\n##END=\n")

    assert JCAMPDX(path)["PVM_Comment"].value == "a$$b"


def test_a_scalar_struct_is_not_eaten_as_a_size_bracket(tmp_path):
    """`##$VisuCoreSlicePacksDef=(0, 1)` is a value, not a size -- including when
    the line has a trailing blank."""
    path = tmp_path / "visu_pars"
    path.write_text("##TITLE=Parameter List\n##JCAMPDX=4.24\n##DATATYPE=Parameter Values\n##$VisuCoreSlicePacksDef=(0, 1) \n##END=\n")

    assert JCAMPDX(path)["VisuCoreSlicePacksDef"].value == [0, 1]


@pytest.mark.parametrize("stem", ["fid_proc", "fid_refscan"])
def test_the_procno_spectroscopy_fids_are_interleaved_float64(tmp_path, stem):
    """Spec 3.5: `fid_proc.64` / `fid_refscan.64` are 64-bit doubles with real and
    imaginary interleaved, 8 * 2 * PVM_SpecMatrix bytes -- one complex pair per
    spectral point.

    They were wired to the raw-fid recipes, so on PV360 the word type came from
    ACQ_word_size (int32) and the shape from the acquisition block model. The
    computed size was exactly half the file, and every real one was rejected.
    """
    points = 8
    proc = tmp_path / "1" / "pdata" / "1"
    proc.mkdir(parents=True)
    write_jcampdx(
        tmp_path / "1" / "acqp",
        {"ACQ_sw_version": ["<PV-360.3.6>"], "ACQ_word_size": "_32_BIT", "BYTORDA": "little", "ACQ_jobs": Verbatim("( 1 )\n(4096, 256, 2, 256, 101, 4385.9, 256, 1, <job0>)")},
    )
    write_jcampdx(tmp_path / "1" / "method", {"PVM_SpecMatrix": np.array([points]), "PVM_EncNReceivers": 1})
    spectrum = np.arange(1, points + 1) + 1j * np.arange(101, 101 + points)
    interleaved = np.empty(2 * points, dtype="<f8")
    interleaved[0::2] = spectrum.real
    interleaved[1::2] = spectrum.imag
    write_binary(proc / f"{stem}.64", interleaved, np.dtype("<f8"))

    dataset = Dataset(proc / f"{stem}.64")

    assert dataset.numpy_dtype == np.dtype("<f8")
    assert dataset.shape_storage == (2 * points,)
    assert np.array_equal(dataset.data, spectrum)


def test_a_spectroscopic_acquisition_keeps_its_receiver_count(tmp_path):
    """Spec 3.1: Nchan is the number of active receiver channels, with no
    spectroscopy exception.

    `ACQ_dim_desc` says whether a dimension is Spatial or Spectroscopic (spec
    5.1) and nothing about receivers, yet it was used to assert Nchan == 1 --
    which sizes the per-scan block short by the receiver factor. The PV360
    PRESS_1H scans are spectroscopic with PVM_EncNReceivers = 4, so the premise
    is false; they are job-based, so no `fid` in the corpus exercises it.

    The hard-code fired wherever ACQ_dim_desc is an array whose first entry is
    Spectroscopic, i.e. CSI.
    """
    receivers, points = 2, 8
    experiment = tmp_path / "1"
    acqp = {
        "ACQ_sw_version": ["<PV 6.0.1>"],
        "GO_raw_data_format": "GO_32BIT_SGN_INT",
        "GO_block_size": "Standard_KBlock_Format",
        "BYTORDA": "little",
        "ACQ_dim": 3,
        "ACQ_dim_desc": Verbatim("( 3 )\nSpectroscopic Spatial Spatial"),
        "ACQ_size": np.array([2 * points, 4, 4]),
        "NI": 1,
        "NR": 1,
        "PULPROG": ["<CSI.ppg>"],
    }
    method = {"PVM_EncNReceivers": receivers, "PVM_DigNp": points}
    write_fid(experiment, acqp, method, blocks=1)

    dataset = Dataset(experiment / "fid", load=LOAD_STAGES["properties"])

    assert dataset.scheme_id == "CSI"
    assert dataset.channels == receivers
    # spec 3.1: the per-scan block holds every active channel's samples
    assert dataset.acq_length == 2 * points * receivers


def test_parse_pvtime_handles_legacy_iso_and_struct_forms_and_rawdata_date(tmp_path):
    """Spec 2.2 / 7.1 / 9: parse_pvtime is locale-independent and handles legacy strings,
    ISO-8601 pvtime_t strings, and (seconds, ms, tzMinutes) structs on 2dseq, fid, and rawdata."""
    import datetime

    from brukerapi.utils import parse_pvtime

    assert parse_pvtime("14:09:24 6 Mar 2018") == datetime.datetime(2018, 3, 6, 14, 9, 24)
    expected_aware = datetime.datetime(2018, 3, 6, 14, 9, 24, 219000, tzinfo=datetime.timezone(datetime.timedelta(hours=1)))
    assert parse_pvtime("2018-03-06T14:09:24,219+0100") == expected_aware
    assert parse_pvtime([1520341764, 219, 60]) == expected_aware

    # Verify rawdata exposes date using ACQ_abs_time pvtime_t struct when ACQ_time is absent.
    experiment = tmp_path / "1"
    write_jcampdx(
        experiment / "acqp",
        {
            "ACQ_sw_version": ["<PV-360.3.6>"],
            "ACQ_word_size": "_32_BIT",
            "BYTORDA": "little",
            "ACQ_abs_time": Verbatim("(1520341764, 219, 60)"),
            "ACQ_jobs": Verbatim("( 1 )\n(8, 1, 0, 2, 101, 5000, 2, 1, <job0>)"),
        },
    )
    write_jcampdx(experiment / "method", {"PVM_EncNReceivers": 1})
    write_binary(experiment / "rawdata.job0", np.zeros((8, 1, 2), dtype="<i4"), np.dtype("<i4"))

    raw = Dataset(experiment / "rawdata.job0", load=LOAD_STAGES["properties"])
    assert raw.date == expected_aware


def test_2dseq_date_preserves_utc_z_timestamp(tmp_path):
    import datetime

    path = write_2dseq(
        tmp_path / "1" / "pdata" / "1",
        extra={"VisuStudyDate": ["<2018-03-06T13:09:24,219Z>"]},
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])
    assert dataset.get("date") == datetime.datetime.fromisoformat("2018-03-06T13:09:24.219+00:00")


def test_fid_date_falls_back_to_pv51_epoch_seconds(tmp_path):
    import datetime

    path = write_fid(
        tmp_path / "1",
        acqp={
            "ACQ_sw_version": ["<PV 5.1>"],
            "ACQ_abs_time": 1520341764,
            "GO_raw_data_format": "GO_32BIT_SGN_INT",
            "BYTORDA": "little",
            "ACQ_dim": 1,
            "ACQ_dim_desc": Verbatim("( 1 )\nSpectroscopic"),
            "ACQ_size": np.array([8]),
            "NI": 1,
            "NR": 1,
        },
        method={"PVM_EncNReceivers": 1},
    )

    dataset = Dataset(path, load=LOAD_STAGES["properties"])
    assert dataset.get("date") == datetime.datetime.fromisoformat("2018-03-06T13:09:24+00:00")


def test_pv360_bandwidth_and_group_delay_ignore_sentinels(tmp_path):
    """Spec 5.3 / 13.1: PV360 writes SW_h=0 and GRPDLY=-1 sentinels in acqp;
    bandwidth comes from ACQ_jobs[j].swh / PVM_SpecSWH / PVM_EffSWh and
    uncompensated group delay from ACQ_RxFilterInfo[j].groupDelay."""
    experiment = tmp_path / "1"
    proc = experiment / "pdata" / "1"
    write_jcampdx(
        experiment / "acqp",
        {
            "ACQ_sw_version": ["<PV-360.3.6>"],
            "ACQ_word_size": "_32_BIT",
            "BYTORDA": "little",
            "SW_h": 0,
            "GRPDLY": -1,
            "ACQ_jobs": Verbatim("( 2 )\n(8, 1, 0, 2, 101, 4385.964912280701, 2, 1, <job0>) (8, 1, 0, 2, 40.3, 10000.0, 2, 1, <Navigator>)"),
            "ACQ_RxFilterInfo": Verbatim("( 2 )\n(76.08333333333333, 0, 8, 19.86, 31) (0, 15.083333333333334, 27, 19.86, 31)"),
        },
    )
    write_jcampdx(
        experiment / "method",
        {
            "PVM_EncNReceivers": 1,
            "PVM_EffSWh": 50000,
            "PVM_SpecSWH": 4385.964912280701,
            "PVM_SpecMatrix": np.array([4]),
        },
    )
    write_binary(experiment / "rawdata.job0", np.zeros((8, 1, 2), dtype="<i4"), np.dtype("<i4"))
    write_binary(experiment / "rawdata.Navigator", np.zeros((8, 1, 2), dtype="<i4"), np.dtype("<i4"))
    write_binary(proc / "fid_proc.64", np.zeros(8, dtype="<f8"), np.dtype("<f8"))

    job0 = Dataset(experiment / "rawdata.job0", load=LOAD_STAGES["properties"])
    nav = Dataset(experiment / "rawdata.Navigator", load=LOAD_STAGES["properties"])
    fid_proc = Dataset(proc / "fid_proc.64", load=LOAD_STAGES["properties"])

    assert np.isclose(job0.sw_hz, 4385.964912280701)
    assert np.isclose(job0.dwell_s, 1.0 / 4385.964912280701 / 2.0)
    assert np.isclose(job0.group_delay, 76.08333333333333)

    assert np.isclose(nav.sw_hz, 10000.0)
    assert np.isclose(nav.dwell_s, 1.0 / 10000.0 / 2.0)
    assert nav.group_delay == 0.0

    assert np.isclose(fid_proc.sw_hz, 4385.964912280701)
    assert np.isclose(fid_proc.dwell_s, 1.0 / 4385.964912280701 / 2.0)

    # Without ACQ_RxFilterInfo, a negative GRPDLY sentinel is ignored rather than returned.
    sentinel_exp = tmp_path / "2"
    write_jcampdx(
        sentinel_exp / "acqp",
        {
            "ACQ_sw_version": ["<PV-360.3.6>"],
            "ACQ_word_size": "_32_BIT",
            "BYTORDA": "little",
            "ACQ_dim": 1,
            "ACQ_dim_desc": Verbatim("( 1 )\nSpectroscopic"),
            "ACQ_size": np.array([8]),
            "NI": 1,
            "NR": 1,
            "SW_h": 0,
            "GRPDLY": -1,
            "PULPROG": ["<PRESS.ppg>"],
        },
    )
    write_jcampdx(sentinel_exp / "method", {"PVM_EncNReceivers": 1, "PVM_SpecSWH": 4000.0, "PVM_EffSWh": 50000.0})
    write_binary(sentinel_exp / "fid", np.zeros(8, dtype="<i4"), np.dtype("<i4"))

    fid_sentinel = Dataset(sentinel_exp / "fid", load=LOAD_STAGES["properties"])
    assert fid_sentinel.sw_hz == 4000.0
    assert np.isclose(fid_sentinel.dwell_s, 1.0 / 4000.0 / 2.0)
    assert fid_sentinel.get("group_delay") is None
