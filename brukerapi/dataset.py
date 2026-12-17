import datetime
import json
import os
import os.path
import re
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from .data import DataRandomAccess
from .exceptions import (
    DataNotLoaded,
    DatasetTypeMismatch,
    FilterEvalFalse,
    IncompleteDataset,
    InvalidDataset,
    InvalidJcampdxFile,
    JcampdxFileError,
    JcampdxVersionError,
    NotADatasetDir,
    ParametersNotLoaded,
    PropertyConditionNotMet,
    SchemeNotLoaded,
    TrajNotLoaded,
    UnknownAcqSchemeException,
    UnsupportedDatasetType,
)
from .jcampdx import JCAMPDX
from .paths import as_path, file_size, listdir, read_array, traverse, with_suffix
from .schemas import Schema2dseq, SchemaB0, SchemaFid, SchemaFidCompanion, SchemaRawdata, SchemaSer, SchemaTraj
from .utils import DATTYPE_WORD_TYPES, parse_pvtime, transposed_size

LOAD_STAGES = {
    "empty": 0,
    "parameters": 1,
    "properties": 2,
    "all": 3,
}

RECIPE_EVAL_NAMESPACE = {
    "__builtins__": {"__import__": __import__},
    "abs": abs,
    "datetime": datetime,
    "DATTYPE_WORD_TYPES": DATTYPE_WORD_TYPES,
    "parse_pvtime": parse_pvtime,
    "transposed_size": transposed_size,
    # A recipe must size a file through this rather than os.stat: an archive
    # member has no filesystem path (see brukerapi.paths).
    "file_size": file_size,
    "float": float,
    "int": int,
    "len": len,
    "np": np,
    "os": os,
    "range": range,
    "str": str,
    "tuple": tuple,
}

# Dict of default dataset states
DEFAULT_STATES = {
    "fid": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_fid_core.json", Path(__file__).parents[0] / "config/properties_fid_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    # Spec 3.5: the PV360 spectroscopy PROCNO files, 64-bit doubles with real and
    # imaginary interleaved -- not the acquisition word type, and not the fid
    # block model, so they get recipes of their own.
    "fid_proc": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_fid_proc_core.json", Path(__file__).parents[0] / "config/properties_fid_proc_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    "fid_refscan": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_fid_proc_core.json", Path(__file__).parents[0] / "config/properties_fid_proc_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    "2dseq": {
        "parameter_files": ["visu_pars"],
        "optional_parameter_files": ["reco", "d3proc", "configscan"],
        "property_files": [Path(__file__).parents[0] / "config/properties_2dseq_core.json", Path(__file__).parents[0] / "config/properties_2dseq_custom.json"],
        "load": LOAD_STAGES["all"],
        "scale": True,
        "combine_complex": True,
        "mmap": False,
    },
    "traj": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_traj_core.json", Path(__file__).parents[0] / "config/properties_traj_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    # Spec 3.5 / 14.5: optional spiral delay-corrected trajectory and B0 eddy-current
    # phase-correction datasets, exposed alongside `traj`.
    "trajDC": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_traj_core.json", Path(__file__).parents[0] / "config/properties_traj_dc_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    "b0": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_b0_core.json", Path(__file__).parents[0] / "config/properties_b0_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    "rawdata": {
        "parameter_files": ["acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_rawdata_core.json", Path(__file__).parents[0] / "config/properties_rawdata_custom.json"],
        "load": LOAD_STAGES["all"],
        "mmap": False,
    },
    # Spec 3.2: TopSpin ser (and acqus-only 1D fid, e.g. PV360 pv2tsdata/<procno>/).
    "ser": {
        "parameter_files": ["acqus"],
        "optional_parameter_files": ["acqu2s", "acqu3s", "acqu4s", "acqu2", "acqu3", "acqu4", "procs", "acqp", "method"],
        "property_files": [Path(__file__).parents[0] / "config/properties_ser_core.json", Path(__file__).parents[0] / "config/properties_ser_custom.json"],
        "load": LOAD_STAGES["all"],
        "scale": True,
        "mmap": False,
    },
}

_EXPNO_RELATIVE_PATHS = {
    "method": "./method",
    "imnd": "./imnd",
    "acqp": "./acqp",
    "acqp.out": "./acqp.out",
    "configscan": "./configscan",
    "shim": "./shim",
    "shimcondition": "./shimcondition",
    "uxnmr.par": "./uxnmr.par",
    "specpar": "./specpar",
    "subject": "../subject",
    "ResultState": "../ResultState",
    "study.MR": "../study.MR",
    "study.PT": "../study.PT",
    "reco": "./pdata/1/reco",
    "reco.out": "./pdata/1/reco.out",
    "methreco": "./pdata/1/methreco",
    "pvmeta": "./pdata/1/pvmeta",
    "d3proc": "./pdata/1/d3proc",
    "id": "./pdata/1/id",
    "procs": "./pdata/1/procs",
    "roi": "./pdata/1/roi",
    "isa": "./pdata/1/isa",
    "visu_pars": "./pdata/1/visu_pars",
    "AdjStatePerScan": "./AdjStatePerScan",
    "AdjStatePerStudy": "../AdjStatePerStudy",
}

_TOPSPIN_ACQUISITION_PATHS = {
    "acqus": "./acqus",
    "acqu": "./acqu",
    "acqu2s": "./acqu2s",
    "acqu2": "./acqu2",
    "acqu3s": "./acqu3s",
    "acqu3": "./acqu3",
    "acqu4s": "./acqu4s",
    "acqu4": "./acqu4",
}


_PROCNO_RELATIVE_PATHS = {
    "method": "../../method",
    "imnd": "../../imnd",
    "acqp": "../../acqp",
    "acqp.out": "../../acqp.out",
    "configscan": "../../configscan",
    "shim": "../../shim",
    "shimcondition": "../../shimcondition",
    "uxnmr.par": "../../uxnmr.par",
    "specpar": "../../specpar",
    "subject": "../../../subject",
    "ResultState": "../../../ResultState",
    "study.MR": "../../../study.MR",
    "study.PT": "../../../study.PT",
    "reco": "./reco",
    "reco.out": "./reco.out",
    "methreco": "./methreco",
    "pvmeta": "./pvmeta",
    "d3proc": "./d3proc",
    "id": "./id",
    "procs": "./procs",
    "roi": "./roi",
    "isa": "./isa",
    "visu_pars": "./visu_pars",
    "AdjStatePerScan": "../../AdjStatePerScan",
    "AdjStatePerStudy": "../../../AdjStatePerStudy",
}

RELATIVE_PATHS = {
    "fid": {
        **_EXPNO_RELATIVE_PATHS,
        **_TOPSPIN_ACQUISITION_PATHS,
    },
    "fid_proc": dict(_PROCNO_RELATIVE_PATHS),
    "fid_refscan": dict(_PROCNO_RELATIVE_PATHS),
    "2dseq": dict(_PROCNO_RELATIVE_PATHS),
    "traj": dict(_EXPNO_RELATIVE_PATHS),
    "trajDC": dict(_EXPNO_RELATIVE_PATHS),
    "b0": dict(_EXPNO_RELATIVE_PATHS),
    "rawdata": dict(_EXPNO_RELATIVE_PATHS),
    "ser": {
        **_TOPSPIN_ACQUISITION_PATHS,
        "method": "./method",
        "acqp": "./acqp",
        "procs": "./pdata/1/procs",
        "proc": "./pdata/1/proc",
        "subject": "../subject",
    },
}

# Properties derived on access rather than stored on the instance, which a
# default report should still carry.
COMPUTED_REPORT_PROPERTIES = ("affine", "slice_distance")

# Spec 5.4/12: ACQ_grad_matrix rows are the read, phase and slice direction cosines,
# and Visu's DICOM patient frame follows from them in two steps.  On PV5.1/6/7 the
# matrix is written in the ParaVision subject frame (L->R, P->A, F->H), so only the
# DICOM conversion remains and ACQ_patient_pos cancels -- 1,341 Head_Supine and
# 221 Head_Prone corpus acquisitions share the one map.  On PV360 the matrix is in
# the magnet frame, and the declared position's magnet -> subject map (spec 5.6,
# ParaVision's GTB_ObjPosMatrix) comes first: Head_Prone and Head_Supine scans
# give the two maps the table predicts (#166).
VISU_DICOM_PV_MATRIX = np.diag((-1.0, -1.0, 1.0))
SUBJECT_POSITION_MATRICES = {  # subject = M_pos . magnet; the manual's "negates Gx and Gz" etc.
    "Head_Supine": np.diag((-1.0, 1.0, -1.0)),
    "Head_Prone": np.diag((1.0, -1.0, -1.0)),
    "Head_Left": np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    "Head_Right": np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    "Foot_Supine": np.eye(3),
    "Foot_Prone": np.diag((-1.0, -1.0, 1.0)),
    "Foot_Left": np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    "Foot_Right": np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
}

SUPPORTED_REPORT_FORMATS = frozenset({"json", "yml"})

# Metadata groups of the specification, as (name prefixes, explicit names).
# Explicit names win over prefixes: VisuAcqSoftwareVersion belongs to the 7.8
# equipment group, not to 7.9 acquisition.
METADATA_GROUPS = {
    "visu_instance": (("VisuInstance",), ("VisuVersion", "VisuUid", "VisuCreator", "VisuCreatorVersion", "VisuCreationDate")),
    "visu_core": ((), ("VisuCoreAtsCenterDistance", "VisuCoreModalityOffset")),
    "visu_subject": (("VisuSubject",), ()),
    "visu_study": (("VisuStudy",), ()),
    "visu_series": (("VisuSeries",), ("VisuExperimentNumber", "VisuProcessingNumber")),
    "visu_equipment": ((), ("VisuManufacturer", "VisuAcqSoftwareVersion", "VisuInstitution", "VisuStation", "VisuSystemOrderNumber")),
    "visu_acq": (("VisuAcq", "VisuAcquisition"), ("VisuMagneticFieldStrength",)),
    "visu_cardiac": (("VisuCardiac",), ()),
    "visu_resp": (("VisuResp",), ()),
    "visu_coil_receive": (("VisuCoilReceive",), ()),
    "visu_coil_transmit": (("VisuCoilTransmit",), ()),
    "visu_contrast_agent": (("VisuContrastAgent",), ()),
    "visu_mrs": (("VisuMrs",), ()),
    "visu_ct": (("VisuCt",), ()),
    "visu_pt": (("VisuPt",), ()),
    "subject": (("SUBJECT_", "CMN_study_"), ()),
    "study_mr": (("MR_study_",), ()),
    "study_pt": (("PT_study_",), ()),
}

# What "could not read this parameter file" looks like. FileNotFoundError is the
# ordinary case; the rest are a file that exists but is not a usable JCAMP-DX
# parameter list -- empty, truncated, or of an unsupported version.
OPTIONAL_PARAMETER_ERRORS = (FileNotFoundError, InvalidJcampdxFile, JcampdxFileError, JcampdxVersionError)

SUPPORTED_SUBTYPES = {
    "fid": {""},
    "fid_proc": {"64"},
    "fid_refscan": {"64"},
    "2dseq": {""},
    "traj": {""},
    "trajDC": {""},
    "b0": {""},
    "rawdata": {"Navigator", "DriftCompensation"},
    "ser": {""},
}
FID_COMPANION_SUBTYPES = {"navFid", "orig", "spiral"}


class Dataset:
    """
    Data set is created using one binary file {fid, 2dseq, rawdata, ...} and several JCAMP-DX
    files (method, acqp, visu_pars,...). The JCAMP-DX files necessary for a creation of a data set are denoted as
    **essential**. Each of the binary data files (fid, 2dseq,...) has slightly different data layout, i.e. the . The
    data in the binary files is stored Since the individual types of b some features We distinguish By he name of the
    binary file  we determine the **type** of data set.

    **Main components of a data set:**

    - **parameters**:

    Meta data essential for construction of schema and manipulation with the binary data file.

    - **properties**

    Derived from parameters.

    - **schema**:
        - :py:class:`~brukerapi.schemas.SchemaFid`
        - :py:class:`~brukerapi.schemas.Schema2dseq`
        - :py:class:`~brukerapi.schemas.SchemaRawdata`

    An object encapsulating all functionality dependent on metadata. It provides method to reshape data.

    - **data**:
        - :py:class:`numpy.ndarray`

    Array containing the data read from any of the supported binary files.

    **Experimental legacy ParaVision 2.x-3.x support:** ``2dseq`` reconstructions
    that ship ``reco`` and/or ``d3proc`` without ``visu_pars``, and experiments
    that ship ``imnd`` in place of ``method``, are supported on an experimental
    basis (spec §4.2, §6, §8).

    **Example:**

    .. highlight:: python
    .. code-block:: python

        from bruker.dataset import Dataset

        dataset = Dataset("path/2dseq")

    """

    def __init__(self, path, **state):
        """Constructor of Dataset

        Dataset can be constructed either by passing a path to one of the SUPPORTED binary files, or to a directory
        containing it. It is possible, to create an empty object using the load switch.

        :param path: **str** path to dataset
        :raise: :UnsupportedDatasetType: In case `Dataset.type` is not in SUPPORTED
        :raise: :IncompleteDataset: If any of the JCAMP-DX files, necessary to create a Dataset instance is missing

        """
        self.path = as_path(path)

        if not self.path.exists() and state.get("load") is not LOAD_STAGES["empty"]:
            raise FileNotFoundError(self.path)

        # directory constructor
        if self.path.is_dir():
            content = listdir(self.path)
            rawdata_jobs = sorted(
                (name for name in content if re.fullmatch(r"rawdata\.job\d+", name)),
                key=lambda name: int(name.rsplit("job", 1)[1]),
            )
            named_rawdata_jobs = sorted(name for name in content if name not in rawdata_jobs and self.is_supported_path(self.path / name, {"rawdata"}))
            if "fid" in content:
                self.path = self.path / "fid"
            elif "ser" in content:
                self.path = self.path / "ser"
            elif "2dseq" in content:
                self.path = self.path / "2dseq"
            elif rawdata_jobs:
                self.path = self.path / rawdata_jobs[0]
            elif named_rawdata_jobs:
                self.path = self.path / named_rawdata_jobs[0]
            elif state.get("load") is LOAD_STAGES["empty"] and self.path.stem in DEFAULT_STATES:
                pass
            else:
                raise NotADatasetDir(self.path)

        self.type = self.path.stem
        self.subtype = self.path.suffix
        if self.subtype:
            self.subtype = self.subtype[1:]  # remove the dot from the suffix
        self._properties = []
        self._declared_properties = set()

        if self.type not in DEFAULT_STATES:
            raise UnsupportedDatasetType(self.type)
        if self.type == "fid" and self.subtype in FID_COMPANION_SUBTYPES and not state.get("_auxiliary"):
            raise UnsupportedDatasetType(f"{self.path.name} is a fid companion (spec §3.5); load it as Dataset({with_suffix(self.path, '')!s}).fid_companions[{self.subtype!r}]")
        if not self._is_supported_subtype() and not (state.get("_auxiliary") and self.type == "fid" and self.subtype in FID_COMPANION_SUBTYPES):
            raise UnsupportedDatasetType(self.path.name)

        # set
        self._set_state(state)

        # validate path
        self._validate()

        # load data if the load kwarg is true
        self.load()

    def _is_supported_subtype(self):
        return self.is_supported_path(self.path)

    @staticmethod
    def is_supported_path(path, dataset_types=None):
        """Return whether a path denotes a supported primary dataset binary.

        Named PV360 rawdata jobs are inferred from the output-name field of
        the experiment's nine-field ``ACQ_jobs`` records.
        """
        path = as_path(path)
        dataset_type = path.stem
        subtype = path.suffix.removeprefix(".")
        if dataset_type not in SUPPORTED_SUBTYPES:
            return False
        if dataset_types is not None and dataset_type not in dataset_types:
            return False
        if dataset_type == "rawdata":
            if re.fullmatch(r"job\d+", subtype) or subtype in SUPPORTED_SUBTYPES[dataset_type]:
                return True
            if not subtype:
                return False
            try:
                jobs = JCAMPDX(path.parent / "acqp")["ACQ_jobs"].nested
            except Exception:
                return False
            return any(len(job) == 9 and str(job[8]) == subtype for job in jobs)
        return subtype in SUPPORTED_SUBTYPES[dataset_type]

    def __enter__(self):
        self._state["load"] = LOAD_STAGES["all"]
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()
        self._state["load"] = LOAD_STAGES["empty"]

    def __str__(self):
        """
        String representation is a path to the data set.
        """
        return str(self.path)

    def __getitem__(self, item):
        for parameter_file in self._parameters.values():
            try:
                return parameter_file[item]
            except KeyError:
                pass

        raise KeyError(item)

    def __contains__(self, item):
        return any(item in parameter_file for parameter_file in self._parameters.values())

    def keys(self):
        """Every parameter name reachable through ``[]``, listed once.

        A data set merges several JCAMP-DX files, and ``__getitem__`` returns
        the first file that holds the name. A name carried by more than one
        file therefore denotes one reachable value, and is listed once, in the
        order the files are searched.

        :raises :obj:`.ParametersNotLoaded`: if the parameters are not loaded
        """
        names = {}
        for parameter_file in self.parameters.values():
            names.update(dict.fromkeys(parameter_file))
        return names.keys()

    def __iter__(self):
        """Iterate the parameter names, so ``dict(dataset)`` matches ``[]``.

        There is deliberately no ``__len__``: a data set is an image first, so
        ``len(dataset)`` would read as a count of frames rather than of
        parameters. Use ``len(dataset.keys())`` for the parameter count, and
        :attr:`shape` for the data.
        """
        return iter(self.keys())

    def __call__(self, **kwargs):
        self._set_state(kwargs)
        return self

    def _is_topspin_fid(self):
        """Return whether this ``fid`` is a TopSpin ``acqus``-only dataset (no ParaVision ``acqp``)."""
        if self.type != "fid" or self.subtype:
            return False
        parent = self.path.parent
        return not (parent / "acqp").exists() and ((parent / "acqus").exists() or (parent / "acqu").exists())

    def _default_state_key(self):
        return "ser" if self.type == "ser" or self._is_topspin_fid() else self.type

    def _set_state(self, passed):
        result = deepcopy(getattr(self, "_state", DEFAULT_STATES[self._default_state_key()]))
        passed = deepcopy(passed)

        if "parameter_files" in passed:
            passed["parameter_files"] = result["parameter_files"] + passed["parameter_files"]

        if "property_files" in passed:
            passed["property_files"] = result["property_files"] + passed["property_files"]

        result.update(passed)
        self._state = result

    def _resolve_parameter_path(self, file):
        if file in RELATIVE_PATHS[self.type]:
            rel = RELATIVE_PATHS[self.type][file]
            path = traverse(self.path.parent, rel)
            if self.type in {"fid_proc", "fid_refscan"} and rel.startswith("../../"):
                directory = self.path.parent
                local = directory / file
                if local.is_file():
                    # Dataset.write() places both acquisition files beside the exported binary.
                    has_local_acquisition = (directory / "acqp").is_file() and (directory / "method").is_file()
                    if has_local_acquisition or not path.exists():
                        return local
            return path
        return as_path(file)

    def _validate(self):
        """Validate Dataset

        Check whether the dataset type is supported and complete. Dataset is allowed to be incomplete when load is
        set to `False`.

        :raise: :UnsupportedDatasetType: If ``Dataset.type`` is unsupported
        :raise: :IncompleteDataset: If any of the JCAMP-DX files, necessary to create a Dataset instance is missing
        """

        # Check whether dataset file is supported
        if self.type not in DEFAULT_STATES:
            raise UnsupportedDatasetType(self.type)

        # Check whether all necessary JCAMP-DX files are present
        if self._state.get("load") >= LOAD_STAGES["parameters"]:
            state_key = self._default_state_key()
            for i in DEFAULT_STATES[state_key]["parameter_files"]:
                param_path = self._resolve_parameter_path(i)
                available = set(listdir(param_path.parent))
                if i == "visu_pars" and self.type == "2dseq" and i not in available:
                    # Experimental legacy PV2.x-3.x fallback (spec 6/8): accept reco or d3proc when visu_pars is absent.
                    if not ({"reco", "d3proc"} & available):
                        raise IncompleteDataset(f"missing required parameter file: {i} ({param_path})")
                    continue
                if i == "method" and i not in available:
                    # Experimental legacy PV2.x-3.x fallback (spec 4.2): accept imnd when method is absent.
                    imnd_path = traverse(self.path.parent, RELATIVE_PATHS[self.type]["imnd"])
                    if "imnd" in set(listdir(imnd_path.parent)):
                        continue
                if i == "acqus" and i not in available and "acqu" in available:
                    continue
                if i not in available:
                    raise IncompleteDataset(f"missing required parameter file: {i} ({param_path})")

            if self.type == "2dseq":
                visu_path = traverse(self.path.parent, RELATIVE_PATHS[self.type]["visu_pars"])
                if visu_path.exists():
                    metadata_paths = [visu_path]
                else:
                    metadata_paths = [
                        traverse(self.path.parent, RELATIVE_PATHS[self.type][name])
                        for name in ("reco", "d3proc")
                        if traverse(self.path.parent, RELATIVE_PATHS[self.type][name]).exists()
                    ]
                empty_components = [path for path in (self.path, *metadata_paths) if path.is_file() and file_size(path) == 0]
                if empty_components:
                    components = ", ".join(f"{path.name} ({path})" for path in empty_components)
                    raise InvalidDataset(f"Invalid dataset, empty or incomplete reconstruction: empty {components}")

    def load(self):
        """
        Load parameters, properties, schema and data. In case, there is a traj file related to a fid file,
        traj is loaded as well.
        """

        if self._state["load"] is LOAD_STAGES["empty"]:
            return

        self.load_parameters()

        if self._state["load"] is LOAD_STAGES["parameters"]:
            return

        self.load_properties()

        if self._state["load"] is LOAD_STAGES["properties"]:
            return

        self.load_schema()
        self.load_data()
        try:
            self.load_traj()
        except Exception as error:
            self._traj = None
            warnings.warn(
                f"Could not load optional trajectory {self.path.parent / 'traj'}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
        try:
            self.load_traj_dc()
        except Exception as error:
            self._traj_dc = None
            warnings.warn(
                f"Could not load optional trajectory {self.path.parent / 'trajDC'}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
        try:
            self.load_b0()
        except Exception as error:
            self._b0 = None
            warnings.warn(
                f"Could not load optional B0 correction {self.path.parent / 'b0'}: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
        self.load_fid_companions()

    def unload(self):
        """
        Unload parameters, properties, schema and data. In case, there is a traj file related to a fid file,
        traj is unloaded as well.
        """
        self.unload_parameters()
        self.unload_properties()
        self.unload_schema()
        self.unload_data()
        self.unload_traj()
        self.unload_traj_dc()
        self.unload_b0()
        self.unload_fid_companions()

    """
    PARAMETERS
    """

    def load_parameters(self):
        """
        Load all parameters essential for reading of given dataset type.
        For instance, type `fid` data set loads acqp and method file, from parent directory in which the fid file is contained.
        """
        self._read_parameters()

    def unload_parameters(self):
        self._parameters = None

    def add_parameter_file(self, file):
        """
        Load additional jcamp-dx file and add it to Dataset parameter space. It is later available via getters,
        or using the dot notation.
        :param file_type: JCAMP-DX file to add to the data set. Must be located in the same folder, or the first proc subfolder.

        **Example:**

        .. highlight:: python
        .. code-block:: python

            from bruker.dataset import Dataset

            dataset = Dataset(".../2dseq")
            dataset.add_parameter_file("method")
            dataset["PVM_DwDir"].value

        """
        path = self._resolve_parameter_path(file)

        if not hasattr(self, "_parameters") or self._parameters is None:
            self._parameters = {path.name: JCAMPDX(path)}
        else:
            self._parameters[path.name] = JCAMPDX(path)

    def _read_parameters(self):
        """
        Read parameters from the essential JCAMP-DX files.

        :return:
        """
        # `add_parameters` is the documented way to pull in a non-essential
        # JCAMP-DX file (the study-level `subject`, spec 9/7.5). It used to be
        # stored as an inert state key, so every caller that asked for the
        # subject silently got a dataset without it -- and an `id` degenerate
        # enough that reporting two studies into one directory overwrote.
        state_key = self._default_state_key()
        required = list(DEFAULT_STATES[state_key]["parameter_files"])
        optional = list(self._state.get("optional_parameter_files", []))
        legacy_2dseq = self.type == "2dseq" and not traverse(self.path.parent, RELATIVE_PATHS[self.type]["visu_pars"]).exists()
        if legacy_2dseq:
            # Legacy reconstructions without visu_pars read reco/d3proc and may use experiment metadata.
            required = [name for name in required if name != "visu_pars"]
            for extra in ("acqp", "method", "imnd"):
                if extra not in optional:
                    optional.append(extra)

        fallbacks = {}
        if (
            "method" in required
            and not traverse(self.path.parent, RELATIVE_PATHS[self.type]["method"]).exists()
            and traverse(self.path.parent, RELATIVE_PATHS[self.type]["imnd"]).exists()
        ):
            fallbacks["method"] = "imnd"
        if (
            "acqus" in required
            and not traverse(self.path.parent, RELATIVE_PATHS[self.type]["acqus"]).exists()
            and traverse(self.path.parent, RELATIVE_PATHS[self.type]["acqu"]).exists()
        ):
            fallbacks["acqus"] = "acqu"

        required = [fallbacks.get(name, name) for name in required]
        state_parameter_files = [fallbacks.get(name, name) for name in self._state["parameter_files"] if not (legacy_2dseq and name == "visu_pars")]
        parameter_files = state_parameter_files + optional + self._state.get("add_parameters", [])
        for file in parameter_files:
            try:
                self.add_parameter_file(file)
            except OPTIONAL_PARAMETER_ERRORS as error:
                # A required file that is missing or unreadable is fatal; an
                # optional one is not.
                if file in required:
                    raise
                self._skip_optional_parameter_file(file, error)
        if legacy_2dseq and not (set(self._parameters or {}) & {"reco", "d3proc"}):
            visu_path = traverse(self.path.parent, RELATIVE_PATHS[self.type]["visu_pars"])
            raise IncompleteDataset(f"missing required parameter file: visu_pars ({visu_path})")

        # The vendor's first reconstruction is the conventional default. A
        # fid can have several reconstructions, however, so callers can select
        # the one whose input-order declaration applies with ``reco_path=``.
        reco_path = self._state.get("reco_path")
        if reco_path is not None:
            self.add_parameter_file(reco_path)
        elif (self.type == "fid" and not self._is_topspin_fid()) or self.type == "fid_proc":
            try:
                self.add_parameter_file("reco")
            except OPTIONAL_PARAMETER_ERRORS as error:
                self._skip_optional_parameter_file("reco", error)

    @staticmethod
    def _skip_optional_parameter_file(file, error):
        """Carry on without an optional parameter file, saying so unless it is absent.

        Spec 1.3 makes every PROCNO entry optional -- a derived reconstruction
        carries no `reco` at all -- so a `fid` must not depend on one. Absence was
        already tolerated; a file that is present but unreadable, which is what an
        aborted reconstruction leaves behind, was not, and took the whole
        experiment down with it.
        """
        if isinstance(error, FileNotFoundError):
            return
        warnings.warn(
            f"ignoring unreadable optional parameter file {file}: {type(error).__name__}: {error}",
            RuntimeWarning,
            stacklevel=3,
        )

    def _write_parameters(self, parent):
        for type_, jcampdx in self._parameters.items():
            jcampdx.write(parent / type_)

    """
    PROPERTIES
    """

    def load_properties(self):
        """
        Load properties from two default configuration files. First configuration file contains core properties -
        properties essential for data loading, second contains custom properties - to provide more information about
        given data set, such as the date of measurement, the echo time, etc.

        Some properties depend on values of parameters from JCAMP-DX files which are not essential for creating the
        dataset. For instance, the date property of the fid dataset type is dependent on the AdjStatePerScan. Such
        JCAMP-DX file can be added using the `add_parameter_file` function, then the `load_properties` function can
        be called to reevaluate values of properties, so that the properties dependent on parameters stored in
        non-essential JCAMP-DX files are loaded.

        **Example:**

        .. highlight:: python
        .. code-block:: python

            from bruker.dataset import Dataset

            dataset = Dataset(".../fid")
            dataset.add_parameter_file("AdjStatePerScan")
            dataset.load_properties()
            dataset.date

        """
        for file in self._state["property_files"]:
            self.add_property_file(file)

        self._state["load_properties"] = True

    def unload_properties(self):
        for property in self._properties:
            if hasattr(self, property):
                delattr(self, property)
        self._properties = []
        self._declared_properties = set()
        self._state["load_properties"] = False

    def reload_properties(self):
        self.unload_properties()
        self.load_properties()

    def get(self, name, default=None):
        """Value of property `name`, or `default` where it does not resolve.

        Which properties a dataset carries is ParaVision-version dependent: a
        recipe whose conditions do not match, or whose parameters the files do
        not contain, leaves its property unset. Attribute access reports that as
        an :class:`AttributeError`, which a caller can only handle by wrapping
        every read in ``try``/``except`` -- and that swallows misspellings and
        genuine errors from a recipe along with it.

        A name no configuration declares still raises, so a typo does not
        quietly become `default`::

            dataset.get("TE")  # 4.0, or None where there is no echo time
            dataset.get("TE", "n/a")  # 4.0, or "n/a"
            dataset.get("TEE")  # AttributeError

        Parameters are a separate layer, read with ``dataset[key]`` or
        ``dataset.parameters``.
        """
        try:
            return getattr(self, name)
        except AttributeError:
            if name in self._declared_properties:
                return default
            raise

    def add_property_file(self, path):
        with open(path) as f:
            for property in json.load(f).items():
                self._add_property(property)

    def _add_property(self, property):
        """Add property to the dataset and schema

        * Evaluate the condition for a given command if these are fulfilled, the next step follows, otherwise,
            the next command is processed.
        * Get the value of the property using command and parameters of the dataset.
        * Set the property of a dataset
        * Set the property of a schema

        :param property: tuple containing the name of the property and a list of possible commands to create it
        """
        # Declared whether or not a recipe resolves, so that `get` can tell an
        # unresolved property from a name that was never a property at all.
        self._declared_properties.add(property[0])

        if property[0] == "scheme_id" and self._state.get("scheme_id") is not None:
            scheme_id = self._state["scheme_id"]
            if scheme_id not in {"CART_2D", "CART_3D", "FIELD_MAP", "RADIAL", "EPI", "dEPI", "SPECTROSCOPY", "CSI", "SPIRAL", "ZTE"}:
                raise UnknownAcqSchemeException(f"invalid scheme_id override {scheme_id!r}")
            self.scheme_id = scheme_id
            if "scheme_id" not in self._properties:
                self._properties.append("scheme_id")
            return

        for desc in property[1]:
            try:
                self._eval_conditions(desc["conditions"])
                try:
                    value = self._make_element(desc["cmd"])
                    self.__setattr__(property[0], value)

                    if not hasattr(self, "_properties"):
                        self._properties = [
                            property[0],
                        ]
                    else:
                        self._properties.append(property[0])

                    break
                # if some of the parameters needed for evaluation is missing
                except (KeyError, ValueError, IndexError):
                    pass

            except (PropertyConditionNotMet, AttributeError, IndexError):
                pass

        if property[0] == "scheme_id" and not hasattr(self, "scheme_id"):
            scheme_id = self._infer_scheme_id()
            if scheme_id is not None:
                self.scheme_id = scheme_id
                self._properties.append("scheme_id")

        if self.type == "2dseq" and property[0] in {"slope", "offset"} and not hasattr(self, property[0]) and "visu_pars" not in (self._parameters or {}):
            # Spec 1.3 / 8 / 13.3: d3proc-only legacy 2dseq reconstructions
            # carry neither visu_pars nor reco scaling parameters; default to
            # identity scaling so dataset.slope / dataset.offset never raise.
            setattr(self, property[0], np.array([1.0 if property[0] == "slope" else 0.0]))
            self._properties.append(property[0])

    def _parameter_value(self, key, default=None):
        try:
            return self[key].value
        except KeyError:
            return default

    def _positive_int_parameter(self, *names):
        """First positive integer among `names`, or None if absent/invalid."""
        for name in names:
            value = self._parameter_value(name)
            if value is None:
                continue
            try:
                parsed = int(np.atleast_1d(value).reshape(-1)[0])
            except (TypeError, ValueError, IndexError):
                continue
            if parsed > 0:
                return parsed
        return None

    def _legacy_frame_layout(self):
        """Factor legacy PV2.x-3.x ``2dseq`` frames into semantic axes (spec 5.2, 6.11, 8).

        Visu datasets without ``VisuFGOrderDesc`` keep their raw ``shape_frames``
        unchanged. Legacy datasets lacking ``visu_pars`` factor ``NI * NR`` (and
        ``COMPLEX_IMAGE`` doubling) in Fortran fastest-to-slowest order:
        ``FG_ECHO``, ``FG_SLICE``, ``FG_MOVIE``, ``FG_CYCLE``, ``FG_COMPLEX``.
        """
        shape_frames = tuple(getattr(self, "shape_frames", (1,)) or (1,))
        if "visu_pars" in (self._parameters or {}):
            return shape_frames, ["frame"] * len(shape_frames)

        n_frames = int(shape_frames[0]) if shape_frames else 1
        if len(shape_frames) != 1 or n_frames <= 1:
            return shape_frames, ["frame"] * len(shape_frames)

        encoded_dim = len(getattr(self, "shape_block", ()) or ())
        img_type = self._parameter_value("RECO_image_type")
        is_complex = img_type is not None and "COMPLEX" in str(img_type).upper()
        nr = self._positive_int_parameter("NR")
        ni = self._positive_int_parameter("NI")
        n_echo = self._positive_int_parameter("ACQ_n_echo_images", "IMND_n_echo_images")
        n_movie = self._positive_int_parameter("ACQ_n_movie_frames")
        nslices = self._positive_int_parameter("NSLICES", "IMND_n_slices")

        # Do not guess axis semantics when a minimal legacy dataset (e.g.
        # d3proc-only or NI/NR without NSLICES/echo/movie/complex) omits all
        # semantic frame descriptors.
        has_semantic = any(
            (
                is_complex,
                bool(n_echo and n_echo > 1),
                bool(n_movie and n_movie > 1),
                encoded_dim == 2 and nslices is not None,
                encoded_dim != 2 and bool(nr and nr > 1),
            )
        )
        if not has_semantic:
            return (n_frames,), ["frame"]

        rem = n_frames
        outer = []
        inner = []

        if is_complex and rem % 2 == 0:
            outer.append(("FG_COMPLEX", 2))
            rem //= 2

        ni_base = (nslices if (encoded_dim == 2 and nslices) else 1) * (n_echo if (n_echo and n_echo > 1) else 1)
        movie_in_ni = bool(n_movie and n_movie > 1 and ni is not None and ni % (ni_base * n_movie) == 0)
        movie_done = False

        if nr and nr > 1 and rem % nr == 0:
            if not movie_in_ni and n_movie and n_movie > 1 and nr % n_movie == 0:
                cycles = nr // n_movie
                if cycles > 1:
                    outer.append(("FG_CYCLE", cycles))
                outer.append(("FG_MOVIE", n_movie))
                movie_done = True
            else:
                outer.append(("FG_CYCLE", nr))
            rem //= nr

        if n_echo and n_echo > 1 and rem % n_echo == 0:
            inner.append(("FG_ECHO", n_echo))
            rem //= n_echo

        if encoded_dim == 2 and nslices and nslices > 1 and rem % nslices == 0:
            inner.append(("FG_SLICE", nslices))
            rem //= nslices

        if not movie_done and n_movie and n_movie > 1 and rem % n_movie == 0:
            inner.append(("FG_MOVIE", n_movie))
            rem //= n_movie

        if rem > 1 or (encoded_dim == 2 and nslices and nslices > 1 and not any(name == "FG_SLICE" for name, _ in inner)):
            # Unexplained or inconsistent frame count (e.g. cardiac cine or
            # method-specific loops absent from ACQP). Do not guess whether an
            # unknown factor sits inner or outer to FG_SLICE, or slices will mix.
            return (n_frames,), ["frame"]

        axes = inner + list(reversed(outer))
        if not axes:
            axes = [("frame", n_frames)]
        return tuple(size for _, size in axes), [name for name, _ in axes]

    def _legacy_shape_fg(self):
        return self._legacy_frame_layout()[0]

    def _legacy_dim_type(self):
        return self._legacy_frame_layout()[1]

    def _rawdata_job_index(self):
        """Index of this PV360 rawdata job in ``ACQ_jobs`` (spec 13.1)."""
        if self.type != "rawdata":
            return None
        try:
            jobs = self["ACQ_jobs"].nested
        except KeyError:
            jobs = []
        if not jobs:
            return None
        if any(len(job) == 9 for job in jobs):
            return next(
                (index for index, job in enumerate(jobs) if len(job) == 9 and str(job[8]) == self.subtype),
                None,
            )
        try:
            return int(self.subtype.removeprefix("job"))
        except ValueError:
            return None

    @property
    def rawdata_job_settings(self):
        """The §13.1 settings record paired with this rawdata job, if present."""
        index = self._rawdata_job_index()
        try:
            settings = self["ACQ_ScanPipeJobSettings"].nested
        except KeyError:
            settings = []
        return settings[index] if index is not None and index < len(settings) else None

    @property
    def rawdata_rx_filter_info(self):
        """The §5.3 receiver-filter info record paired with this rawdata job, if present."""
        index = self._rawdata_job_index()
        try:
            info = self["ACQ_RxFilterInfo"].nested
        except KeyError:
            info = []
        return info[index] if index is not None and index < len(info) else None

    @property
    def rawdata_job_discarded(self):
        """Whether §13.1 says this job's data is intentionally not written."""
        settings = self.rawdata_job_settings
        return bool(settings and str(settings[0]) == "STORE_discard")

    @property
    def rawdata_stored_scans(self):
        """Number of scans physically written for this rawdata job (spec 3.3)."""
        index = self._rawdata_job_index()
        try:
            jobs = self["ACQ_jobs"].nested
        except KeyError:
            jobs = []
        if index is None or index >= len(jobs):
            return None
        job = jobs[index]
        job_stored = int(job[6] if len(job) == 9 else job[-1])
        settings = self.rawdata_job_settings
        if settings is None or len(settings) <= 9:
            return job_stored
        settings_stored = int(settings[9])
        if settings_stored != job_stored and not getattr(self, "_warned_rawdata_stored_scans", False):
            warnings.warn(
                f"ACQ_ScanPipeJobSettings nStoredScans={settings_stored} disagrees with ACQ_jobs nStoredScans={job_stored} for {self.path}; using the settings value",
                RuntimeWarning,
                stacklevel=2,
            )
            self._warned_rawdata_stored_scans = True
        return settings_stored

    @property
    def rawdata_job_channel(self):
        """The RF channel this rawdata job is acquired on -- ``chanNum``, spec 3.3.

        Only the nine-field PV360 form of ``ACQ_jobs`` carries it; the eight-field
        PV6/PV7 form has no channel field, and there is one channel to select from.
        """
        index = self._rawdata_job_index()
        try:
            jobs = self["ACQ_jobs"].nested
        except KeyError:
            return 1
        if index is None or index >= len(jobs) or len(jobs[index]) != 9:
            return 1
        return int(jobs[index][7])

    @property
    def rawdata_channels(self):
        """Number of receivers stored for this job (spec 3.3, 14.4).

        Spec 3.3 keys the count on the job's own channel: look up
        ``c = ACQ_jobs[n].chanNum``, then count the ``Yes`` entries of
        ``ACQ_ReceiverSelectPerChan`` row ``c-1``. The flat ``ACQ_ReceiverSelect``
        gives the same count for the common single-channel case, and
        ``PVM_EncNReceivers`` is the method-side mirror -- a last resort, not the
        arbiter.
        """
        selected = self._parameter_value("ACQ_ReceiverSelectPerChan")
        if selected is not None:
            selected = np.atleast_2d(selected)
            channel = self.rawdata_job_channel
            row = channel - 1 if 0 < channel <= selected.shape[0] else 0
            return self._count_selected(selected[row])

        selected = self._parameter_value("ACQ_ReceiverSelect")
        if selected is not None:
            return self._count_selected(np.atleast_1d(selected))

        return int(self._parameter_value("PVM_EncNReceivers", 1))

    @property
    def topspin_numpy_dtype(self):
        """Decode the TopSpin word type and byte order from the acquisition parameters."""
        dtypa = self._parameter_value("DTYPA", 0)
        word_type = {"0": "i4", "int": "i4", "1": "f4", "float": "f4", "2": "f8", "double": "f8"}.get(str(dtypa).strip().casefold())
        if word_type is None:
            raise InvalidDataset(f"Unsupported TopSpin DTYPA {dtypa!r} in {self.path}")
        byte_order = ">" if str(self._parameter_value("BYTORDA", 0)) in {"1", "big"} else "<"
        return np.dtype(word_type).newbyteorder(byte_order)

    @property
    def topspin_dataset_id(self):
        """Include the experiment, processing number, and optional voxel in a PV360 export ID."""
        directory = self.path.parent
        parent = directory.parent
        if parent.name == "pv2tsdata":
            parts = (parent.parent.name, directory.name)
        elif parent.name == "voxel" and parent.parent.parent.name == "pv2tsdata":
            proc_dir = parent.parent
            parts = (proc_dir.parent.parent.name, proc_dir.name, parent.name, directory.name)
        else:
            parts = (directory.name,)
        return "_".join((self.type.upper(), *parts))

    @property
    def topspin_block_words(self):
        """Per-FID stored word count in a TopSpin ``ser`` or 1D ``fid`` (spec 3.2).

        Each 1D FID of ``TD`` real words is zero-padded up to a 1024-byte boundary.
        A 1D TopSpin ``fid`` stored without trailing padding is accepted as-is.
        """
        td = int(self["TD"].value)
        itemsize = self.numpy_dtype.itemsize
        if self.type == "fid" and self.path.exists() and file_size(self.path) == td * itemsize:
            return td
        words_per_kblock = 1024 // itemsize
        return int(np.ceil(td / words_per_kblock)) * words_per_kblock

    @property
    def topspin_outer_shape(self):
        """Indirect dimension sizes ``(TD2, TD3, ...)`` for TopSpin ``ser`` (spec 3.2)."""
        if self.type == "fid":
            return ()
        dims = []
        for stem in ("acqu2s", "acqu3s", "acqu4s"):
            params = self._parameters.get(stem) or self._parameters.get(stem[:-1])
            if params is not None and "TD" in params:
                dims.append(int(params["TD"].value))
        if dims:
            return tuple(dims)
        block_bytes = self.topspin_block_words * self.numpy_dtype.itemsize
        if self.path.exists() and block_bytes > 0:
            size = file_size(self.path)
            if size > 0 and size % block_bytes == 0:
                return (size // block_bytes,)
        return (1,)

    @property
    def topspin_is_quadrature(self):
        """Whether TopSpin ``AQ_mod`` stores interleaved complex pairs (spec 5.3)."""
        aq_mod = self._parameter_value("AQ_mod")
        return str(aq_mod).casefold() not in {"0", "qf"}

    @staticmethod
    def _count_selected(values):
        return sum(str(value).casefold() in {"yes", "on", "1"} for value in values)

    def _fid_proc_layout(self):
        """Return ``(shape, dim_type)`` for ``fid_proc.64`` / ``fid_refscan.64`` (spec 3.5)."""
        spec_matrix = self._parameter_value("PVM_SpecMatrix")
        if spec_matrix is None:
            total_complex = int(file_size(self.path) // self.numpy_dtype.itemsize // 2)
            return (total_complex,), ["k_space_encode_step_0"]

        n_points = int(np.prod(np.atleast_1d(spec_matrix)))
        if self.type == "fid_refscan":
            return (n_points,), ["k_space_encode_step_0"]

        # Spec 3.5: fid_proc.64 layout is nPoints x nSlices x nPh1 x nPh2 x nRep
        # (channel- and average-combined).  Only include spatial axes when
        # ACQ_dim > 1 because 1-D SVS methods still carry an unused PVM_Matrix
        # default (e.g. 128).
        shape = [n_points]
        dim_type = ["k_space_encode_step_0"]

        n_slices = int(self._parameter_value("NSLICES", 1) or 1)
        if n_slices > 1:
            shape.append(n_slices)
            dim_type.append("slice")

        acq_dim = int(self._parameter_value("ACQ_dim", 1) or 1)
        if acq_dim > 1:
            spatial = self._parameter_value("PVM_Matrix")
            if spatial is None:
                spatial = self._parameter_value("PVM_EncMatrix")
            if spatial is not None:
                spatial_sizes = [int(value) for value in np.atleast_1d(spatial)[: acq_dim - 1] if int(value) > 0]
                for index, size in enumerate(spatial_sizes, start=1):
                    shape.append(size)
                    dim_type.append(f"k_space_encode_step_{index}")
            elif self.path.exists():
                total_complex = int(file_size(self.path) // self.numpy_dtype.itemsize // 2)
                n_rep = int(self._parameter_value("NR", 1) or 1)
                known = int(np.prod(shape)) * n_rep
                if total_complex > known and total_complex % known == 0:
                    shape.append(total_complex // known)
                    dim_type.append("k_space_encode_step_1")

        n_rep = int(self._parameter_value("NR", 1) or 1)
        if n_rep > 1:
            shape.append(n_rep)
            dim_type.append("repetition")

        return tuple(shape), dim_type

    @property
    def fid_proc_shape(self):
        """Final complex array shape for ``fid_proc.64`` / ``fid_refscan.64``."""
        return self._fid_proc_layout()[0]

    @property
    def fid_proc_dim_type(self):
        """Axis labels matching :attr:`fid_proc_shape`."""
        return self._fid_proc_layout()[1]

    def _infer_scheme_id(self):
        # Source of truth for format inference:
        # https://github.com/CoBrALab/pvraw/blob/main/FILE_FORMAT.md
        pulprog = str(self._parameter_value("PULPROG", "")).upper()
        method = str(self._parameter_value("Method") or self._parameter_value("IMND_method", "")).upper()
        family = f"{pulprog} {method}"
        traversal = str(self._parameter_value("VisuAcqKSpaceTraversal", ""))
        is_epi = str(self._parameter_value("VisuAcqIsEpiSequence", "")).casefold() == "yes"

        if "SPIRAL" in family or self._parameter_value("PVM_SpiralNbOfInterleaves") is not None or traversal == "SpiralTraversal":
            return "SPIRAL"
        if "ZTE" in family:
            return "ZTE"

        n_projections = self._parameter_value("NPro")
        if self.type in {"traj", "trajDC", "b0"}:
            return "RADIAL" if traversal == "RadialTraversal" or (n_projections is not None and int(n_projections) > 0) else None

        if "CSI" in family:
            return "CSI"
        if "FIELDMAP" in family or "FLOWMAP" in family:
            return "FIELD_MAP"
        if "DTIEPI" in family or "EPSI" in family:
            return "dEPI"
        if "EPI" in family or is_epi:
            return "EPI"
        dim = self._parameter_value("ACQ_dim")
        descriptions = np.atleast_1d(self._parameter_value("ACQ_dim_desc", [])).tolist()
        if any(str(description) == "Spectroscopic" for description in descriptions):
            return "SPECTROSCOPY" if dim is not None and int(dim) == 1 else "CSI"

        if traversal == "RadialTraversal" or (
            n_projections is not None and int(n_projections) > 0 and ((self.path.parent / "traj").exists() or "RADIAL" in family or "UTE" in family)
        ):
            return "RADIAL"

        acq_size = np.atleast_1d(self._parameter_value("ACQ_size", []))
        enc_matrix = np.atleast_1d(self._parameter_value("PVM_EncMatrix", []))
        if dim in (2, 3) and len(acq_size) >= dim and len(enc_matrix) >= dim:
            read_matches = acq_size[0] == 2 * enc_matrix[0]
            phase_matches = np.array_equal(acq_size[1:dim], enc_matrix[1:dim])
            if read_matches and phase_matches:
                return f"CART_{dim}D"

        if traversal == "RectilinearTraversal" and dim in (2, 3):
            return f"CART_{dim}D"

        return None

    def _make_element(self, cmd):
        """
        Calculate value of a property using the command string.

        :param cmd: command string, or list of command strings
        :return: value of property, or list of values of properties
        """
        if isinstance(cmd, str):
            return eval(self._sub_parameters(cmd), {**RECIPE_EVAL_NAMESPACE, "self": self})
        if isinstance(cmd, (int, float)):
            return cmd
        if isinstance(cmd, list):
            element = []
            for cmd_ in cmd:
                element.append(self._make_element(cmd_))
            return element
        return None

    def _eval_conditions(self, conditions):
        """

        Condition can be in the following forms:

        - a string
        - a list with two elements

        :param conditions:
        :return:
        """
        for condition in conditions:
            try:
                if isinstance(condition, str):
                    if not self._make_element(condition):
                        raise PropertyConditionNotMet
                elif isinstance(condition, list) and self._make_element(condition[0]) not in condition[1]:
                    raise PropertyConditionNotMet
            except KeyError:
                raise PropertyConditionNotMet from KeyError

    def _sub_parameters(self, recipe):
        def substitute_parameter(match):
            name = match.group("name")
            accessor = match.group("accessor")
            if accessor is not None:
                return f"self['{name}'].{accessor}"
            return f"self['{name}'].value"

        recipe = re.sub(
            r"#(?P<name>[a-zA-Z0-9_]+)(?:\.(?P<accessor>[a-zA-Z_][a-zA-Z0-9_]*))?(?![a-zA-Z0-9_])",
            substitute_parameter,
            recipe,
        )
        return re.sub(
            r"@(?P<name>[a-zA-Z0-9_]+)(?![a-zA-Z0-9_])",
            lambda match: f"self.{match.group('name')}",
            recipe,
        )

    """
    SCHEMA
    """

    def load_schema(self):
        """
        Load the schema for given data set.
        """
        if self.type == "ser" or self._is_topspin_fid():
            self._schema = SchemaSer(self)
        elif self.type == "fid":
            self._schema = SchemaFid(self)
        elif self.type in {"fid_proc", "fid_refscan"}:
            self._schema = SchemaFidCompanion(self)
        elif self.type == "2dseq":
            self._schema = Schema2dseq(self)
        elif self.type == "rawdata":
            self._schema = SchemaRawdata(self)
        elif self.type in {"traj", "trajDC"}:
            self._schema = SchemaTraj(self)
        elif self.type == "b0":
            self._schema = SchemaB0(self)

    def unload_schema(self):
        self._schema = None

    """
    DATA
    """

    def load_data(self):
        """

        Load the data file. The data is first read from the binary file to a data vector. Then the data vector is
        deserialized into a data array. The process of deserialization is different for each data set type and is
        implemented in the individual subclasses of the :class:`brukerapi.schemas.Schema`,
        i.e. :class:`brukerapi.schemas.SchemaFid`, :class:`brukerapi.schemas.Schema2dseq`,
        :class:`brukerapi.schemas.SchemaRawdata`.

        If the object was created with random_access=True, the data is not read,
        instead it can be accessed using sub-arrays.

        **called in the class constructor.**
        """
        if self._state["mmap"]:
            if self.type != "2dseq":
                raise UnsupportedDatasetType(f"random access (mmap=True) is not supported for {self.type} datasets")
            self._data = DataRandomAccess(self)
        else:
            self._data = self._read_data()

    def unload_data(self):
        """
        Remove the data array from the data set.
        """
        self._data = None

    def _read_data(self):
        data = self._read_binary_file(self.path, self.numpy_dtype, self.shape_storage)
        return self._schema.deserialize(data, self._schema.layouts)

    def _read_binary_file(self, path, dtype, shape):
        """Read Bruker binary file

        Parameters
        ----------
        path
        dtype - numpy dtype obtained using GO_raw_data_format and BYTORDA, or VisuCoreWordType and VisuCoreByteOrder parameters

        Returns
        -------
        1D ndarray containing the full data vector
        """

        actual_bytes = file_size(path)
        expected_bytes = int(np.prod(shape) * dtype.itemsize)
        if actual_bytes != expected_bytes:
            with path.open("rb") as binary:
                signature = binary.read(42)

            if signature == b"version https://git-lfs.github.com/spec/v1":
                raise InvalidDataset(f"Invalid dataset, Git LFS pointer stub at {path}; fetch the binary file content")

            if actual_bytes == 0:
                raise InvalidDataset(f"Invalid dataset, empty binary file at {path}; expected {expected_bytes} bytes for shape {tuple(shape)} and dtype {dtype}")

            frame_shape = tuple(shape[:-1]) if len(shape) > 1 else tuple(shape)
            frame_bytes = int(np.prod(frame_shape) * dtype.itemsize)
            if actual_bytes < frame_bytes:
                raise InvalidDataset(
                    f"Invalid dataset, empty or stub file at {path}: got {actual_bytes} bytes, less than one frame ({frame_bytes} bytes); "
                    f"expected {expected_bytes} bytes for shape {tuple(shape)} and dtype {dtype}"
                )

            raise InvalidDataset(f"Invalid dataset size at {path}: expected {expected_bytes} bytes for shape {tuple(shape)} and dtype {dtype}, got {actual_bytes} bytes")

        return read_array(path, dtype, shape)

    def _write_data(self, path):
        data = self._data.copy()
        data = self._schema.serialize(data, self._schema.layouts)
        self._write_binary_file(path, data, self.shape_storage, self.numpy_dtype)

    def _write_binary_file(self, path, data, storage_layout, dtype):
        fp = np.memmap(path, mode="w+", dtype=dtype, shape=storage_layout, order="F")
        fp[:] = data

    """
    TRAJECTORY
    """

    def load_traj(self, **kwargs):
        if (self.path.parent / "traj").exists() and self.type not in {"traj", "trajDC", "b0"}:
            self._traj = Dataset(
                self.path.parent / "traj",
                load=LOAD_STAGES["empty"],
                scheme_id=getattr(self, "scheme_id", None),
            )
            self._traj._parameters = self.parameters
            self._traj.load_properties()
            self._traj._schema = SchemaTraj(self._traj)
            self._traj.load_data()
        else:
            self._traj = None

    def unload_traj(self):
        self._traj = None

    def load_traj_dc(self, **kwargs):
        if (self.path.parent / "trajDC").exists() and self.type not in {"traj", "trajDC", "b0"}:
            self._traj_dc = Dataset(
                self.path.parent / "trajDC",
                load=LOAD_STAGES["empty"],
                scheme_id=getattr(self, "scheme_id", None),
            )
            self._traj_dc._parameters = self.parameters
            self._traj_dc.load_properties()
            self._traj_dc._schema = SchemaTraj(self._traj_dc)
            self._traj_dc.load_data()
        else:
            self._traj_dc = None

    def unload_traj_dc(self):
        self._traj_dc = None

    def load_b0(self, **kwargs):
        if (self.path.parent / "b0").exists() and self.type not in {"traj", "trajDC", "b0"}:
            self._b0 = Dataset(
                self.path.parent / "b0",
                load=LOAD_STAGES["empty"],
                scheme_id=getattr(self, "scheme_id", None),
            )
            self._b0._parameters = self.parameters
            self._b0.load_properties()
            self._b0._schema = SchemaB0(self._b0)
            self._b0.load_data()
        else:
            self._b0 = None

    def unload_b0(self):
        self._b0 = None

    """
    FID COMPANIONS
    """

    def load_fid_companions(self):
        self._fid_companions = {}
        if self.type != "fid" or self.subtype or self._state.get("_auxiliary"):
            return

        for subtype in sorted(FID_COMPANION_SUBTYPES):
            path = with_suffix(self.path, f".{subtype}")
            if not path.exists():
                continue

            companion = Dataset(path, load=LOAD_STAGES["empty"], _auxiliary=True)
            companion._parameters = self.parameters
            companion.numpy_dtype = self.numpy_dtype
            if subtype == "orig":
                companion.shape_storage = self.shape_storage
                companion.dim_type = self.dim_type
            else:
                words = file_size(path) // self.numpy_dtype.itemsize
                companion.shape_storage = (words,)
                # Spec 3.5: a fid.spiral / fid.navFid is a stream of acquisitions
                # of PVM_DigNp complex points each. Where that divides the file
                # exactly, hand the caller the acquisitions rather than a vector
                # it has to re-derive the shape of.
                digitized = self._parameter_value("PVM_DigNp")
                samples = 2 * int(digitized) if digitized is not None else 0
                if samples and words % samples == 0:
                    companion.shape_final = (samples // 2, words // samples)
                    companion.dim_type = ["sample", "acquisition"]
                else:
                    companion.shape_final = (words // 2,)
                    companion.dim_type = ["sample"]
            companion._schema = SchemaFidCompanion(companion, primary_schema=self._schema)
            companion.load_data()
            self._fid_companions[subtype] = companion

    def unload_fid_companions(self):
        self._fid_companions = {}

    """
    EXPORT INTERFACE
    """

    def write(self, path, **kwargs):
        """
        Write the Dataset instance to the disk. This consists of writing the binary data file {fid, rawdata, 2dseq,
        ...} and respective JCAMP-DX files {method, acqp, visu_pars, reco}.

        :param path: *str* Path to one of the supported data set types.
        :param kwargs:
        :return:
        """

        path = Path(path)

        if path.name.split(".")[0] != self.type:
            raise DatasetTypeMismatch

        parent = path.parent

        if not parent.exists():
            os.makedirs(parent, exist_ok=True)

        self._write_parameters(parent)
        self._write_data(path)

    def report(self, path=None, props=None, verbose=None, format_=None):
        """
        Save properties to JSON, or YAML file.

        if path is None then save report in-place as path / self.id + '.' + format_
        if path is a path to a folder then save report to path / self.id + '.' + format_
        if path is a json, or yml file save report to path

        :param path: *str* path to a resulting report file
        :param props: *list* names of properties to be exported
        :param format_: *str* `json` or `yml`, used when the file name is derived
        """
        format_ = (format_ or "json").lstrip(".")
        if format_ not in SUPPORTED_REPORT_FORMATS:
            raise ValueError(f"unsupported report format {format_!r}, expected one of {sorted(SUPPORTED_REPORT_FORMATS)}")

        report_id = getattr(self, "id", f"{self.path.parent.name}_{self.type}")
        if path is None:
            path = self.path.parent / f"{report_id}.{format_}"
        else:
            path = Path(path)
            if path.is_dir():
                path /= f"{report_id}.{format_}"

        if verbose:
            print(f"bruker report: {self.path!s} -> {path!s}")

        if path.suffix == ".json":
            self.to_json(path, props=props)
        elif path.suffix == ".yml":
            self.to_yaml(path, props=props)
        else:
            raise ValueError(f"unsupported report file name {path.name!r}, expected a .json or .yml suffix")

    def to_json(self, path=None, props=None):
        """
        Save properties to JSON file.

        :param path: *str* path to a resulting report file
        :param names: *list* names of properties to be exported
        """
        if path:
            with open(path, "w") as json_file:
                json.dump(self.to_dict(props=props), json_file, indent=4)
        else:
            return json.dumps(self.to_dict(props=props), indent=4)
        return None

    def to_yaml(self, path=None, props=None):
        """
        Save properties to YAML file.

        :param path: *str* path to a resulting report file
        :param names: *list* names of properties to be exported
        """
        if path:
            with open(path, "w") as yaml_file:
                yaml.dump(self.to_dict(props=props), yaml_file, default_flow_style=False)
        else:
            return yaml.dump(self.to_dict(props=props), default_flow_style=False)
        return None

    def to_dict(self, props=None):
        """
        Export properties as dict.

        :param path: *str* path to a resulting report file
        :param names: *list* names of properties to be exported
        """

        if not props:
            props = list(vars(self).keys())
            props += [name for name in COMPUTED_REPORT_PROPERTIES if name not in props]

        # list of Dataset properties to be excluded from the export
        reserved = {
            "_parameters",
            "path",
            "_data",
            "_traj",
            "_traj_dc",
            "_b0",
            "_fid_companions",
            "_state",
            "_schema",
            "random_access",
            "study_id",
            "study_nr",
            "exp_id",
            "proc_id",
            "subj_id",
            "_properties",
            "type",
            "subtype",
        }
        props = [prop for prop in props if prop not in reserved and not prop.startswith("_")]

        properties = {}

        for var in props:
            if var in COMPUTED_REPORT_PROPERTIES:
                # Computed rather than stored, and not available for every dataset:
                # a report of a whole folder must not fail on a spectroscopy scan.
                try:
                    value = getattr(self, var)
                except (AttributeError, IndexError, KeyError, UnsupportedDatasetType):
                    continue
            else:
                value = self.__getattribute__(var)
            properties[var] = self._encode_property(value)

        return properties

    def _encode_property(self, var):
        """
        Encoder subclassing was not used due to complicated debugging
        :param var:
        :return:
        """
        if isinstance(var, Path):
            return str(var)
        if isinstance(var, (np.integer, np.int32)):
            return int(var)
        if isinstance(var, np.floating):
            return float(var)
        if isinstance(var, np.ndarray):
            return var.tolist()
        if isinstance(var, np.dtype):
            return var.name
        if isinstance(var, list):
            return [self._encode_property(var_) for var_ in var]
        if isinstance(var, tuple):
            return self._encode_property(list(var))
        if isinstance(var, dict):
            # grouped metadata is a dict of dicts of parameter values
            return {key: self._encode_property(value) for key, value in var.items()}
        if isinstance(var, (datetime.datetime, str)):
            return str(var)
        return var

    def query(self, query):
        if isinstance(query, str):
            query = [query]

        for q in query:
            try:
                if not eval(
                    self._sub_parameters(q),
                    {"__builtins__": {}, "np": np, "self": self},
                ):
                    raise FilterEvalFalse(f"Query evaluated false: {q!r}")
            except FilterEvalFalse:
                raise
            except (KeyError, AttributeError, NameError, SyntaxError, TypeError) as error:
                raise FilterEvalFalse(f"Invalid query {q!r}: {type(error).__name__}: {error}") from error

    """
    PROPERTIES
    """

    @property
    def data(self):
        """Legacy primary data array.

        FID datasets use this view for reordered k-space, while PV-360
        ``rawdata.jobN`` datasets expose their decoded acquisition stream.
        Prefer :attr:`raw` or :attr:`kspace` when the representation matters.

        :type: *numpy.ndarray*
        """
        if self._data is not None:
            if self.type == "rawdata" and not getattr(self, "_warned_legacy_rawdata_data", False):
                warnings.warn(
                    "Dataset.data has format-dependent legacy semantics: FID "
                    "datasets expose reordered k-space, but PV-360 rawdata.jobN "
                    "datasets expose a decoded acquisition stream. Use "
                    "Dataset.raw for (sample, shot, receiver) acquisitions or "
                    "Dataset.kspace for ordered k-space.",
                    FutureWarning,
                    stacklevel=2,
                )
                self._warned_legacy_rawdata_data = True
            return self._data
        raise DataNotLoaded

    @data.setter
    def data(self, value):
        self._data = value

    @staticmethod
    def _parse_disk_reverse_flags(value):
        """Convert ``VisuCoreDiskSliceOrder`` (scalar or array) into a 1-D boolean array."""
        if value is None:
            return np.zeros(0, dtype=bool)
        values = np.atleast_1d(value).reshape(-1)
        return np.array([str(entry).strip().lower() == "disk_reverse_slice_order" for entry in values], dtype=bool)

    def _disk_reverse_slice_order_flags(self):
        """Per-entry reverse flags for ``VisuCoreDiskSliceOrder`` (spec 7.2/7.3/7.4)."""
        return self._parse_disk_reverse_flags(self._parameter_value("VisuCoreDiskSliceOrder"))

    def _is_disk_reverse_slice_order(self):
        """Whether any entry of ``VisuCoreDiskSliceOrder`` requests reversed slice storage (spec 7.2/7.3/7.4)."""
        return bool(self._disk_reverse_slice_order_flags().any())

    def _visu_group_dep_owner(self, param_name):
        """Return ``(group_name, group_len, dep_offset)`` if ``VisuGroupDepVals`` binds `param_name` to a frame group."""
        dependencies = self._parameter_value("VisuGroupDepVals")
        descriptors = self._parameter_value("VisuFGOrderDesc")
        if dependencies is None or descriptors is None:
            return None
        if dependencies and isinstance(dependencies[0], str):
            dependencies = [dependencies]
        if descriptors and not isinstance(descriptors[0], (list, tuple, np.ndarray)):
            descriptors = [descriptors]
        for descriptor in descriptors:
            try:
                fg_len = int(descriptor[0])
                group_name = str(descriptor[1])
                vals_start, vals_count = int(descriptor[3]), int(descriptor[4])
            except (IndexError, TypeError, ValueError):
                continue
            for index in range(vals_start, vals_start + vals_count):
                if not (0 <= index < len(dependencies)) or len(dependencies[index]) < 2:
                    continue
                if str(dependencies[index][0]) == param_name:
                    try:
                        dep_offset = int(dependencies[index][1])
                    except (TypeError, ValueError):
                        dep_offset = 0
                    return group_name, fg_len, dep_offset
        return None

    def _valid_packages_for_slice_count(self, slice_count, packages=None):
        """Validated ``[(first, count)]`` slice-package ranges covering `slice_count`."""
        if packages is None:
            packages = self.slice_packages_index()
        if not packages:
            return [(0, slice_count)]
        valid = all(count >= 0 and first >= 0 and first + count <= slice_count for first, count in packages)
        if not valid or sum(count for _, count in packages) != slice_count:
            return [(0, slice_count)]
        return packages

    def _resolve_fg_slice_rel(self, encoded_dim=None):
        """Relative axis index of ``FG_SLICE`` within ``shape_fg``, or None."""
        if encoded_dim is None:
            encoded_dim = int(getattr(self, "encoded_dim", 2))
        shape_fg = tuple(getattr(self, "shape_fg", ()) or ())
        dim_type = [str(name).upper() for name in getattr(self, "dim_type", ())]
        if not shape_fg or "FG_SLICE" not in dim_type:
            return None
        rel = dim_type.index("FG_SLICE") - encoded_dim
        return rel if 0 <= rel < len(shape_fg) else None

    def _non_slice_fg_disk_order_info(self, *, encoded_dim=None, fg_slice_rel=None, warn=False):
        """Classify non-slice-FG variation of ``VisuCoreDiskSliceOrder`` for 2-D datasets.

        Returns ``(status, full_mask)`` where ``status`` is:
        - ``"none"``: ``VisuCoreDiskSliceOrder`` does not vary across any non-slice FG.
        - ``"consistent"``: varies across non-slice FG(s) and ``VisuCorePosition`` also
          varies along every such FG, so per-frame slice reversal keeps data and geometry aligned.
        - ``"inconsistent"``: varies across non-slice FG(s) while ``VisuCorePosition`` does
          not, so flipping only a subset of frames would break agreement with ``affine``.
        """
        if encoded_dim is None:
            encoded_dim = int(getattr(self, "encoded_dim", 2))
        if encoded_dim >= 3:
            return "none", None
        flags = self._disk_reverse_slice_order_flags()
        if flags.size <= 1 or flags.all() or not flags.any():
            return "none", None
        full_fg = tuple(getattr(self, "shape_fg", ()) or ())
        if len(full_fg) <= 1:
            return "none", None
        if fg_slice_rel is None:
            fg_slice_rel = self._resolve_fg_slice_rel(encoded_dim)
        if fg_slice_rel is None or not (0 <= fg_slice_rel < len(full_fg)):
            return "none", None

        full_mask = self._disk_reverse_frame_flags(full_fg, encoded_dim=encoded_dim, fg_slice_rel=fg_slice_rel)
        if full_mask is None:
            return "none", None
        other_axes = [ax for ax in range(len(full_fg)) if ax != fg_slice_rel]
        varying_other_axes = [ax for ax in other_axes if not np.all(full_mask == np.take(full_mask, [0], axis=ax))]
        if not varying_other_axes:
            return "none", None

        raw_pos = self._parameter_value("VisuCorePosition")
        n_frames = int(np.prod(full_fg, dtype=int))
        positions_vary = False
        if raw_pos is not None:
            pos = np.atleast_2d(np.asarray(raw_pos, dtype=float))
            if pos.ndim == 2 and pos.shape == (n_frames, 3):
                pos_fg = pos.reshape((*full_fg, 3), order="F")
                positions_vary = all(not np.allclose(pos_fg, np.take(pos_fg, [0], axis=ax)) for ax in varying_other_axes)

        if positions_vary:
            return "consistent", full_mask

        if warn and not getattr(self, "_warned_inconsistent_disk_slice_order", False):
            path = getattr(self, "path", "<unknown>")
            warnings.warn(
                f"VisuCoreDiskSliceOrder varies across a non-slice frame group while VisuCorePosition does not for {path}; leaving stored slice order unchanged",
                RuntimeWarning,
                stacklevel=3,
            )
            self._warned_inconsistent_disk_slice_order = True
        return "inconsistent", None

    def _disk_reverse_flags_for_packages(self, packages):
        """Resolve per-package reverse booleans from ``VisuCoreDiskSliceOrder`` (spec 7.3/7.4/7.10)."""
        flags = self._disk_reverse_slice_order_flags()
        n_packs = len(packages)
        if flags.size == 0 or not flags.any():
            return [False] * n_packs
        if flags.size == 1 or flags.all():
            return [True] * n_packs

        total_slices = sum(count for _, count in packages)
        dep = self._visu_group_dep_owner("VisuCoreDiskSliceOrder")
        if dep is not None:
            group_name, fg_len, dep_offset = dep
            window = flags[dep_offset : dep_offset + fg_len] if flags.size >= dep_offset + fg_len else flags
            if str(group_name).upper() == "FG_SLICE":
                return [bool(window[first]) if 0 <= first < window.size else False for first, _ in packages]
            if window.size and window.all():
                return [True] * n_packs
            return [False] * n_packs

        if flags.size == n_packs:
            return [bool(flags[index]) for index in range(n_packs)]
        if flags.size == total_slices:
            return [bool(flags[first]) if 0 <= first < flags.size else False for first, _ in packages]

        shape_fg = tuple(getattr(self, "shape_fg", ()) or ())
        fg_slice_rel = self._resolve_fg_slice_rel()
        if shape_fg and fg_slice_rel is not None and flags.size == int(np.prod(shape_fg)) and shape_fg[fg_slice_rel] == total_slices:
            flags_fg = flags.reshape(shape_fg, order="F")
            other_axes = [ax for ax in range(len(shape_fg)) if ax != fg_slice_rel]
            if any(not np.all(flags_fg == np.take(flags_fg, [0], axis=ax)) for ax in other_axes):
                return [False] * n_packs
            selector = [0] * len(shape_fg)
            selector[fg_slice_rel] = slice(None)
            slice_flags = flags_fg[tuple(selector)]
            return [bool(slice_flags[first]) for first, _ in packages]

        return [bool(flags[min(index, flags.size - 1)]) for index in range(n_packs)]

    def _disk_slice_order_permutation(self, slice_count, packages=None):
        """Return a 1-D involution reversing slices within each reversed package, or None if identity."""
        if slice_count <= 1:
            return None
        packages = self._valid_packages_for_slice_count(slice_count, packages=packages)
        pack_flags = self._disk_reverse_flags_for_packages(packages)
        if not any(pack_flags):
            return None
        perm = np.arange(slice_count, dtype=int)
        for (first, count), is_rev in zip(packages, pack_flags):
            if is_rev and count > 1:
                perm[first : first + count] = perm[first : first + count][::-1]
        if np.array_equal(perm, np.arange(slice_count, dtype=int)):
            return None
        return perm

    def _disk_reverse_frame_flags(self, fg_shape, *, encoded_dim, fg_slice_rel=None, frame_index=None):
        """Boolean array of shape `fg_shape` indicating reversed storage per frame-group position, or None.

        Used when ``VisuCoreDiskSliceOrder`` varies across frames or non-slice frame groups
        (spec 7.4: frame-group-dependent or ``VisuCoreFrameCount``-length arrays).
        """
        flags = self._disk_reverse_slice_order_flags()
        if flags.size == 0 or not flags.any():
            return None
        if flags.size == 1 or flags.all():
            return np.ones(fg_shape, dtype=bool)

        full_fg = tuple(getattr(self, "shape_fg", ()) or fg_shape)
        full_frames = int(np.prod(full_fg, dtype=int)) if full_fg else 1
        dim_type = [str(name).upper() for name in getattr(self, "dim_type", ())]

        dep = self._visu_group_dep_owner("VisuCoreDiskSliceOrder")
        full_mask = None
        if dep is not None:
            group_name, fg_len, dep_offset = dep
            window = flags[dep_offset : dep_offset + fg_len] if flags.size >= dep_offset + fg_len else flags
            group_upper = str(group_name).upper()
            if group_upper in dim_type:
                rel_axis = dim_type.index(group_upper) - encoded_dim
                if 0 <= rel_axis < len(full_fg) and window.size == full_fg[rel_axis]:
                    bcast_shape = [1] * len(full_fg)
                    bcast_shape[rel_axis] = fg_len
                    full_mask = np.broadcast_to(window.reshape(bcast_shape), full_fg).copy()

        if full_mask is None:
            if flags.size == full_frames and full_fg:
                full_mask = flags.reshape(full_fg, order="F")
            elif encoded_dim == 3 and full_fg and flags.size == full_fg[0]:
                bcast_shape = [1] * len(full_fg)
                bcast_shape[0] = flags.size
                full_mask = np.broadcast_to(flags.reshape(bcast_shape), full_fg).copy()
            elif fg_slice_rel is not None and 0 <= fg_slice_rel < len(full_fg):
                packages = self._valid_packages_for_slice_count(full_fg[fg_slice_rel])
                pack_flags = self._disk_reverse_flags_for_packages(packages)
                slice_flags = np.zeros(full_fg[fg_slice_rel], dtype=bool)
                for (first, count), is_rev in zip(packages, pack_flags):
                    slice_flags[first : first + count] = is_rev
                bcast_shape = [1] * len(full_fg)
                bcast_shape[fg_slice_rel] = full_fg[fg_slice_rel]
                full_mask = np.broadcast_to(slice_flags.reshape(bcast_shape), full_fg).copy()
            else:
                return None

        if frame_index is not None:
            flat = full_mask.flatten(order="F")
            return flat[np.asarray(frame_index, dtype=int)].reshape(fg_shape, order="F")
        if full_mask.shape == tuple(fg_shape):
            return full_mask
        return None

    def _raw_visu_geometry(self):
        """Unreversed ``(position, orientation)`` arrays straight from ``visu_pars``."""
        position = self._parameter_value("VisuCorePosition")
        orientation = self._parameter_value("VisuCoreOrientation")
        if position is None or orientation is None:
            raise UnsupportedDatasetType(f"an image affine for {self.path}, which carries no VisuCorePosition/VisuCoreOrientation (spec 7.2),")

        position = np.atleast_2d(np.asarray(position, dtype=float))
        orientation = np.atleast_2d(np.asarray(orientation, dtype=float))
        if orientation.shape[1] != 9 or position.shape[1] != 3:
            raise UnsupportedDatasetType(f"an image affine for {self.path}, whose frames carry no 3x3 orientation and 3-vector position (spec 7.2),")
        return position, orientation

    def _slice_axis_geometry(self, position, orientation):
        """Reduce per-frame 2-D geometry arrays to one entry per ``FG_SLICE`` index."""
        if int(self._parameter_value("VisuCoreDim", 2)) >= 3:
            return position, orientation
        shape_fg = tuple(getattr(self, "shape_fg", ()) or ())
        if len(shape_fg) <= 1:
            return position, orientation
        fg_slice_rel = self._resolve_fg_slice_rel()
        if fg_slice_rel is None:
            return position, orientation
        n_frames = int(np.prod(shape_fg, dtype=int))
        sel = tuple(slice(None) if ax == fg_slice_rel else 0 for ax in range(len(shape_fg)))
        if position.shape[0] == n_frames:
            position = position.reshape((*shape_fg, 3), order="F")[sel]
        if orientation.shape[0] == n_frames:
            orientation = orientation.reshape((*shape_fg, 9), order="F")[sel]
        return position, orientation

    def _frame_geometry(self):
        """Per-frame ``(position, orientation)`` in the order the data array is in.

        ``VisuCoreDiskSliceOrder = disk_reverse_slice_order`` reverses stored
        slices within each slice package, and :class:`~brukerapi.schemas.Schema2dseq`
        flips the data accordingly, so the geometry of a 2-D stack has to be
        reversed per package with it (spec 7.2/7.3/7.4/7.10). For a 3-D volume
        ``VisuCorePosition`` already refers to the first voxel of the *last*
        stored frame, which is where the flip puts index 0, so nothing moves.
        """
        position, orientation = self._raw_visu_geometry()

        if int(self._parameter_value("VisuCoreDim", 2)) < 3 and position.shape[0] > 1 and self._is_disk_reverse_slice_order():
            status, full_mask = self._non_slice_fg_disk_order_info(warn=True)
            if status == "inconsistent":
                return position, orientation
            if status == "consistent" and full_mask is not None:
                shape_fg = tuple(getattr(self, "shape_fg", ()) or ())
                fg_slice_rel = self._resolve_fg_slice_rel()
                if shape_fg and fg_slice_rel is not None and position.shape[0] == int(np.prod(shape_fg, dtype=int)):
                    slice_count = shape_fg[fg_slice_rel]
                    packages = self._valid_packages_for_slice_count(slice_count)
                    other_axes = [ax for ax in range(len(shape_fg)) if ax != fg_slice_rel]
                    pos_fg = position.reshape((*shape_fg, 3), order="F").copy()
                    ori_fg = orientation.reshape((*shape_fg, 9), order="F").copy() if orientation.shape[0] == position.shape[0] else None
                    for other_idx in np.ndindex(tuple(shape_fg[ax] for ax in other_axes)):
                        fg_sel = [slice(None)] * len(shape_fg)
                        for ax, val in zip(other_axes, other_idx):
                            fg_sel[ax] = val
                        slice_flags = full_mask[tuple(fg_sel)]
                        perm = np.arange(slice_count, dtype=int)
                        changed = False
                        for first, count in packages:
                            if count > 1 and slice_flags[first]:
                                perm[first : first + count] = perm[first : first + count][::-1]
                                changed = True
                        if changed:
                            sel = tuple(fg_sel)
                            pos_fg[sel] = pos_fg[sel][perm]
                            if ori_fg is not None:
                                ori_fg[sel] = ori_fg[sel][perm]
                    position = pos_fg.reshape((-1, 3), order="F")
                    if ori_fg is not None:
                        orientation = ori_fg.reshape((-1, 9), order="F")
                return position, orientation

            packages = self.slice_packages_index()
            total_slices = sum(count for _, count in packages)
            perm = self._disk_slice_order_permutation(total_slices, packages=packages)
            if perm is not None:
                if position.shape[0] == total_slices:
                    position = position[perm]
                    if orientation.shape[0] == position.shape[0]:
                        orientation = orientation[perm]
                else:
                    shape_fg = tuple(getattr(self, "shape_fg", ()) or ())
                    fg_slice_rel = self._resolve_fg_slice_rel()
                    if shape_fg and fg_slice_rel is not None and position.shape[0] == int(np.prod(shape_fg, dtype=int)) and shape_fg[fg_slice_rel] == total_slices:
                        pos_fg = np.take(position.reshape((*shape_fg, 3), order="F"), perm, axis=fg_slice_rel)
                        position = pos_fg.reshape((-1, 3), order="F")
                        if orientation.shape[0] == position.shape[0]:
                            ori_fg = np.take(orientation.reshape((*shape_fg, 9), order="F"), perm, axis=fg_slice_rel)
                            orientation = ori_fg.reshape((-1, 9), order="F")
                    else:
                        fallback_perm = self._disk_slice_order_permutation(position.shape[0], packages=[(0, position.shape[0])])
                        if fallback_perm is not None:
                            position = position[fallback_perm]
                            if orientation.shape[0] == position.shape[0]:
                                orientation = orientation[fallback_perm]

        return position, orientation

    @staticmethod
    def _safe_float_array(value):
        """Parse a scalar, array, or numeric-prefixed JCAMP string into a 1-D float array."""
        if value is None:
            return None
        if isinstance(value, str):
            match = re.match(r"\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)", value)
            return np.array([float(match.group(1))], dtype=float) if match else None
        try:
            return np.atleast_1d(np.asarray(value, dtype=float)).reshape(-1)
        except (TypeError, ValueError):
            out = []
            for item in np.atleast_1d(value).reshape(-1):
                match = re.match(r"\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)", str(item))
                if not match:
                    return None
                out.append(float(match.group(1)))
            return np.array(out, dtype=float)

    @staticmethod
    def _pack_transposition(transp_arr, first, nslices):
        """Resolve per-package ``RECO_transposition`` for the package starting at slice `first`."""
        if transp_arr.size <= 1:
            return int(transp_arr[0]) if transp_arr.size == 1 else 0
        if transp_arr.size == nslices:
            return int(transp_arr[first])
        if nslices > 0 and transp_arr.size % nslices == 0:
            stride = transp_arr.size // nslices
            return int(transp_arr[first * stride])
        return int(transp_arr[min(first, transp_arr.size - 1)])

    def _legacy_2dseq_geometry(self):
        """Derive ``(packages, affines)`` in DICOM LPS for legacy PV2.x-3.x ``2dseq`` without ``visu_pars``.

        Follows spec 5.4, 6.9, 7.10, 12, and 13.3: reorders ``ACQ_grad_matrix``
        using ``ACQ_obj_order`` / ``PVM_ObjOrderList`` / ``IMND_obj_order`` /
        ``IMND_slice_list``, applies per-package ``RECO_transposition``, uses
        ``ACQ_slice_thick`` with a right-handed normal for single-slice packages,
        and uses the 3-D partition step ``fov[2] / size[2]`` for 3-D volumes.
        """
        grad = self._parameter_value("ACQ_grad_matrix")
        if grad is None:
            grad = self._parameter_value("ACQ_GradientMatrix")
        if grad is None:
            raise UnsupportedDatasetType(f"an image affine for {self.path}, which carries no VisuCorePosition/VisuCoreOrientation or ACQ_grad_matrix (spec 5.4/7.2),")

        matrices = np.asarray(grad, dtype=float).reshape(-1, 3, 3)
        if matrices.shape[0] > 1:
            matrices = matrices[np.argsort(self._slice_acquisition_order(matrices.shape[0]))]

        pv_version = str(getattr(self, "pv_version", "") or "")
        if not pv_version:
            pv_version = str(self._parameter_value("ACQ_sw_version", "") or "").replace("PV-", "").replace("PV ", "").strip()
        generation = pv_version.split(".")[0]
        is_pv360 = generation == "360" or "ACQ_GradientMatrix" in self or "ACQ_ScanPipeJobSettings" in self
        frame = VISU_DICOM_PV_MATRIX
        if is_pv360:
            patient_pos = str(self._parameter_value("ACQ_patient_pos", ""))
            if patient_pos not in SUBJECT_POSITION_MATRICES:
                raise UnsupportedDatasetType(f"an image affine for {self.path}, a PV360 dataset whose ACQ_patient_pos {patient_pos!r} is not a subject position of spec 5.6,")
            frame = VISU_DICOM_PV_MATRIX @ SUBJECT_POSITION_MATRICES[patient_pos]

        shape_block = tuple(getattr(self, "shape_block", ()) or ())
        dim = int(self._parameter_value("ACQ_dim") or self._parameter_value("IMND_dim") or len(shape_block) or 2)
        if dim not in (2, 3):
            raise UnsupportedDatasetType(f"an image affine for {self.path}, whose legacy dimension {dim} is neither 2 nor 3 (spec 5.1/13.3),")
        nslices = int(self._parameter_value("NSLICES") or self._parameter_value("IMND_n_slices") or matrices.shape[0])

        fov_cm = self._safe_float_array(self._parameter_value("RECO_fov"))
        fov_pre_transp = fov_cm is not None
        if fov_cm is None:
            fov_cm = self._safe_float_array(self._parameter_value("IMND_fov"))
            fov_pre_transp = fov_cm is not None
        if fov_cm is None:
            fov_cm = self._safe_float_array(self._parameter_value("ACQ_fov"))
            fov_pre_transp = fov_cm is not None
        if fov_cm is None:
            pr_sta = self._safe_float_array(self._parameter_value("PR_STA"))
            if pr_sta is not None and pr_sta.size >= dim and np.all(pr_sta[:dim] > 0):
                fov_cm = pr_sta[:dim]
                fov_pre_transp = False
        if fov_cm is None or fov_cm.size < dim:
            raise UnsupportedDatasetType(f"an image affine for {self.path}, which carries no legacy FOV (spec 6.11/8/13.3),")
        fov = fov_cm[:dim] * 10.0  # cm -> mm

        size = self._safe_float_array(self._parameter_value("RECO_size"))
        size_pre_transp = size is not None and size.size >= dim
        if not size_pre_transp:
            size_list = list(shape_block)
            if dim == 3 and len(size_list) == 2:
                im_siz = self._positive_int_parameter("IM_SIZ")
                if im_siz is not None:
                    size_list.append(im_siz)
            size = np.array(size_list, dtype=float)
        if size.size < dim or np.any(size[:dim] <= 0):
            raise UnsupportedDatasetType(f"an image affine for {self.path}, which carries no valid legacy matrix size (spec 6.9/8/13.3),")

        transp = self._parameter_value("RECO_transposition")
        transp_arr = np.atleast_1d(np.asarray(transp, dtype=int)).reshape(-1) if transp is not None else np.array([0], dtype=int)

        read_off = self._safe_float_array(self._parameter_value("ACQ_read_offset"))
        if read_off is None:
            read_off = self._safe_float_array(self._parameter_value("IMND_read_offset"))
        phase_off = self._safe_float_array(self._parameter_value("ACQ_phase1_offset"))
        if phase_off is None:
            phase_off = self._safe_float_array(self._parameter_value("IMND_phase1_offset"))
        slice_off = self._safe_float_array(self._parameter_value("ACQ_slice_offset"))
        if slice_off is None:
            slice_off = self._safe_float_array(self._parameter_value("IMND_slice_offset"))
        offs = [np.zeros(1) if values is None else values for values in (read_off, phase_off, slice_off)]

        sepn = self._safe_float_array(self._parameter_value("ACQ_slice_sepn"))
        thick = self._safe_float_array(self._parameter_value("ACQ_slice_thick") or self._parameter_value("IMND_slice_thick"))
        thick_val = float(thick[0]) if (thick is not None and thick.size and thick[0] > 0) else 1.0

        if dim == 3:
            packages = [(0, 1)]
        else:
            packages = []
            start = 0
            for idx in range(1, nslices):
                m_prev = matrices[min(idx - 1, len(matrices) - 1)]
                m_curr = matrices[min(idx, len(matrices) - 1)]
                if not np.allclose(m_prev, m_curr, atol=1e-4):
                    packages.append((start, idx - start))
                    start = idx
            packages.append((start, nslices - start))

        def _at(arr, idx):
            return arr[min(idx, len(arr) - 1)]

        def _pack_sepn(pack_idx, first):
            if sepn is None or sepn.size == 0:
                return thick_val
            if sepn.size == len(packages):
                val = float(sepn[pack_idx])
            elif sepn.size > first:
                val = float(sepn[first])
            else:
                val = float(sepn[0])
            return val if val > 0 else thick_val

        affines = []
        for pack_idx, (first, count) in enumerate(packages):
            t_pack = self._pack_transposition(transp_arr, first, nslices)
            pack_fov = fov.copy()
            pack_size = size.copy()
            if t_pack > 0:
                a, b = (0, dim - 1) if t_pack >= dim else (t_pack - 1, t_pack)
                if not fov_pre_transp:
                    pack_fov[a], pack_fov[b] = pack_fov[b], pack_fov[a]
                if not size_pre_transp:
                    pack_size[a], pack_size[b] = pack_size[b], pack_size[a]

            matrix = _at(matrices, first)
            read, phase, normal = (frame @ matrix.T).T
            centre = frame @ (matrix.T @ [_at(v, first) for v in offs])
            cols = [-read * pack_fov[0] / pack_size[0], -phase * pack_fov[1] / pack_size[1]]
            origin = centre + read * pack_fov[0] / 2.0 + phase * pack_fov[1] / 2.0
            if dim == 3:
                step = pack_fov[2] / pack_size[2]
                cols.append(normal * step)
                # Pre-PV6 places partition N/2 at slab centre; PV6+ centres the grid between partitions.
                origin = origin - normal * (pack_fov[2] / 2.0 - (0.0 if generation in {"", "2", "3", "4", "5"} else step / 2.0))
            elif count <= 1:
                # Single-slice package: use slice thickness, not inter-slice separation.
                step = thick_val
                cols.append(normal * step)
            elif len(offs[2]) > first + 1 and offs[2][first + 1] != offs[2][first]:
                centre_next = frame @ (matrix.T @ [_at(v, first + 1) for v in offs])
                cols.append(centre_next - centre)
            else:
                step = _pack_sepn(pack_idx, first)
                cols.append(normal * step)

            if t_pack > 0:
                a, b = (0, dim - 1) if t_pack >= dim else (t_pack - 1, t_pack)
                cols[a], cols[b] = cols[b], cols[a]

            if dim == 2 and count <= 1:
                # Spec 12: single-slice orientation row 2 is the right-handed
                # completion of the (possibly transposed) in-plane axes.
                n0, n1 = np.linalg.norm(cols[0]), np.linalg.norm(cols[1])
                if n0 > 0 and n1 > 0:
                    cols[2] = np.cross(cols[0] / n0, cols[1] / n1) * abs(step)

            affine = np.eye(4)
            affine[:3, :3] = np.column_stack(cols)
            affine[:3, 3] = origin
            affines.append(affine)
        return packages, affines

    def slice_packages_index(self):
        """``[(first_frame, n_slices)]`` per slice package -- spec 7.10.

        Packages may have different slice counts, so each package carries its own
        count.  PV5.1 writes no slice-package parameters at all; there, frames
        sharing one orientation are grouped instead. Legacy PV2.x-3.x ``2dseq``
        reconstructions without ``visu_pars`` derive packages from
        ``ACQ_grad_matrix`` (spec 5.4/13.3).
        """
        packs = self._parameter_value("VisuCoreSlicePacksSlices")
        if packs is not None:
            return [(int(first), int(count)) for first, count in np.atleast_2d(np.asarray(packs, dtype=int))]

        if self._parameter_value("VisuCorePosition") is None or self._parameter_value("VisuCoreOrientation") is None:
            if self.type == "2dseq" and "visu_pars" not in (self._parameters or {}):
                try:
                    packages, _ = self._legacy_2dseq_geometry()
                    return packages
                except UnsupportedDatasetType:
                    pass
            # Without geometry there is no evidence for a package boundary.
            # Keep the dataset loadable (and let affine access report the
            # missing geometry) rather than treating it as a malformed split.
            frame_count = self._parameter_value("VisuCoreFrameCount")
            if frame_count is None:
                shape_frames = getattr(self, "shape_frames", (1,))
                frame_count = shape_frames[0] if shape_frames else 1
            return [(0, int(frame_count))]

        position, orientation = self._raw_visu_geometry()
        position, orientation = self._slice_axis_geometry(position, orientation)
        count = position.shape[0]
        if orientation.shape[0] < count:
            return [(0, count)]

        packages, start = [], 0
        for index in range(1, count + 1):
            if index == count or not np.allclose(orientation[index], orientation[start], atol=1e-9):
                packages.append((start, index - start))
                start = index
        return packages

    def affine_of_package(self, package=0):
        """4x4 voxel-index -> patient-coordinate transform of one slice package.

        Built straight from the parameters that define the geometry (spec 7.2,
        7.10, 12): ``VisuCoreOrientation`` maps patient to image coordinates
        (``i = M.p``), so its transpose maps image to patient, and
        ``VisuCorePosition`` is the centre of the first voxel transferred, which
        is the translation. On legacy PV2.x-3.x ``2dseq`` datasets lacking
        ``visu_pars``, falls back to ``acqp``/``reco``/``imnd``/``d3proc``
        geometry (spec 5.4, 6.9, 12, 13.3).

        The result is in the Visu/DICOM patient frame (R->L, A->P, F->H).  A
        NIfTI writer converts with ``np.diag([-1, -1, 1, 1]) @ affine``; the
        ParaVision user-interface frame needs both ends transformed, per spec 12.
        """
        if self.type == "2dseq" and "visu_pars" not in (self._parameters or {}):
            _, affines = self._legacy_2dseq_geometry()
            return affines[package]

        dimension = int(self._parameter_value("VisuCoreDim", 2))
        size = np.atleast_1d(np.asarray(self._parameter_value("VisuCoreSize"), dtype=float))
        extent = np.atleast_1d(np.asarray(self._parameter_value("VisuCoreExtent"), dtype=float))
        position, orientation = self._frame_geometry()
        position, orientation = self._slice_axis_geometry(position, orientation)

        first, count = self.slice_packages_index()[package]
        rotation = orientation[first if orientation.shape[0] > first else 0].reshape(3, 3).T
        origin = position[first if position.shape[0] > first else 0]

        columns = [
            rotation[:, 0] * (extent[0] / size[0]),
            rotation[:, 1] * (extent[1] / size[1] if dimension >= 2 else 1.0),
        ]
        if dimension >= 3:
            columns.append(rotation[:, 2] * (extent[2] / size[2]))
        elif count > 1 and position.shape[0] > first + 1 and not np.allclose(position[first + 1], origin):
            # The step between two measured slice centres carries direction *and*
            # spacing; VisuCoreSlicePacksSliceDist gives only an unsigned distance.
            columns.append(position[first + 1] - origin)
        else:
            distance = self._parameter_value("VisuCoreSlicePacksSliceDist")
            if distance is not None:
                distances = np.atleast_1d(np.asarray(distance, dtype=float))
                step = float(distances[package if distances.size > package else 0])
            else:
                step = float(np.atleast_1d(np.asarray(self._parameter_value("VisuCoreFrameThickness", 1.0), dtype=float))[0])
            columns.append(rotation[:, 2] * step)

        affine = np.eye(4)
        affine[:3, :3] = np.column_stack(columns)
        affine[:3, 3] = origin
        return affine

    @property
    def affine(self):
        """4x4 voxel-index -> patient-coordinate transform of the first slice package.

        :raise: :UnsupportedDatasetType: if the frames are not purely spatial, or
            carry no geometry at all
        """
        descriptors = np.atleast_1d(np.asarray(self._parameter_value("VisuCoreDimDesc", []))).astype(str)
        if not descriptors.size and self.type == "2dseq" and "visu_pars" not in (self._parameters or {}):
            descriptors = np.atleast_1d(np.asarray(self._parameter_value("ACQ_dim_desc", []))).astype(str)
        if descriptors.size and any(descriptor.lower() != "spatial" for descriptor in descriptors):
            raise UnsupportedDatasetType(f"an image affine for {self.path}, whose frames are {sorted(set(descriptors))} rather than purely spatial (spec 7.2),")
        if len(self.slice_packages_index()) > 1:
            warnings.warn(
                f"{self.path} has multiple slice packages; a single affine cannot describe them -- use get_slice_packages() / affine_of_package(i)",
                RuntimeWarning,
                stacklevel=2,
            )
        return self.affine_of_package(0)

    @property
    def slice_distance(self):
        """Centre-to-centre slice spacing of each slice package, in mm.

        This is the length of the affine's slice column, so it reports the step
        the geometry is actually built from: the measured distance between two
        ``VisuCorePosition`` centres where there are two, the encoded plane step
        of a 3-D volume, and the declared ``VisuCoreSlicePacksSliceDist`` only
        where nothing was measured.

        Neither parameter a caller would reach for otherwise gives that number.
        ``VisuCoreFrameThickness`` is the slab thickness of a 3-D acquisition,
        not a plane step, and ``resolution[2]`` is zero where the third
        dimension is not spatial and a cross-package diagonal where the
        reconstruction holds several packages.

        Spacing is not thickness: a gapped acquisition has slices thinner than
        the distance between them, and ``VisuCoreFrameThickness`` remains the
        source for the thickness. One value per package, because packages can
        be spaced differently (spec 7.10).

        :raise: :UnsupportedDatasetType: if the frames carry no geometry
        """
        return [float(np.linalg.norm(self.affine_of_package(package)[:3, 2])) for package in range(len(self.slice_packages_index()))]

    @property
    def ats_center_distance(self):
        """Distance (mm) from the ATS reference origin to the selected study position.

        Spec 5.8 / 7.2 / 12: reads ``VisuCoreAtsCenterDistance`` and falls back
        to ``ACQ_AtsCenterDistance`` on raw acquisitions. Returns ``None`` when
        neither parameter is present. ParaVision already writes
        ``VisuCorePosition``, ``ACQ_slice_offset``, vendor DICOM
        ``ImagePositionPatient``, and vendor NIfTI exports in the ATS study
        frame, so :attr:`affine` is not shifted by this distance.
        """
        value = self._parameter_value("VisuCoreAtsCenterDistance")
        if value is None:
            value = self._parameter_value("ACQ_AtsCenterDistance")
        if value is None:
            return None
        array = np.atleast_1d(np.asarray(value, dtype=float))
        return float(array[0]) if array.size else None

    @property
    def modality_offset(self):
        """Offset vector (mm) mapping the Visu patient frame to the modality isocentre.

        Spec 7.2 / 12: reads ``VisuCoreModalityOffset`` (shape ``(3,)`` for a
        single vector, or ``(N, 3)`` if frame-dependent) and returns ``None``
        when absent. On PV360 ATS scans with a bed shift (``ACQ_AtsOffsets``),
        ``p_isocentre = p_visu + dataset.modality_offset`` converts a Visu/DICOM
        patient coordinate back to the magnet isocentre frame.
        """
        value = self._parameter_value("VisuCoreModalityOffset")
        if value is None:
            return None
        array = np.asarray(value, dtype=float)
        if array.size == 3:
            return array.reshape(3)
        return array

    def _acquisition_value(self, name, fallback, *, per_package=False):
        """`name` from acqp, else `fallback` from the method (spec 4.2), repeated per slice if per package.

        acqp is the primary source (spec 5.4).  A custom sequence can leave the
        ACQ_* geometry unset and maintain only the GeoObject values, so the
        method's ``PVM_SPackArr*`` stand in -- with a warning, because the corpus
        shows ``PVM_SPackArrGradOrient`` equal to ``ACQ_grad_matrix`` on every
        PV6/PV7 scan but differing by a read-axis sign on some PV5.1 and most
        PV360 ones.
        """
        value = self._parameter_value(name)
        if value is not None:
            return np.asarray(value, dtype=float)
        value = self._parameter_value(fallback)
        if value is None:
            return None
        warnings.warn(f"{self.path}: acqp carries no {name}; using the method's {fallback}", RuntimeWarning, stacklevel=3)
        value = np.asarray(value, dtype=float)
        if per_package:
            counts = np.atleast_1d(np.asarray(self._parameter_value("PVM_SPackArrNSlices", 1), dtype=int))
            value = np.repeat(value.reshape(counts.size, -1), counts, axis=0)
        return value

    def _slice_acquisition_order(self, count):
        """The slice acquired at each position: ACQ_obj_order, PVM_ObjOrderList, or IMND order (spec 5.2/5.4)."""
        expected = list(range(count))

        def _valid_perm(raw):
            if raw is None:
                return None
            try:
                arr = np.atleast_1d(np.asarray(raw, dtype=int)).reshape(-1)
            except (TypeError, ValueError):
                return None
            if arr.size == count and sorted(arr.tolist()) == expected:
                return arr
            return None

        obj_order = self._parameter_value("ACQ_obj_order")
        for candidate in (
            obj_order,
            self._parameter_value("PVM_ObjOrderList"),
            self._parameter_value("IMND_obj_order"),
            self._parameter_value("IMND_slice_list"),
        ):
            perm = _valid_perm(candidate)
            if perm is not None:
                return perm

        if obj_order is not None:
            try:
                arr = np.atleast_1d(np.asarray(obj_order, dtype=int)).reshape(-1)
            except (TypeError, ValueError):
                arr = None
            if arr is not None and arr.size > count and arr.size % count == 0:
                factor = arr.size // count
                for derived in (arr[::factor] // factor, arr[:count]):
                    perm = _valid_perm(derived)
                    if perm is not None:
                        return perm

        return np.arange(count)

    def acquisition_affines(self):
        """4x4 voxel-index -> patient-coordinate transforms of a raw acquisition, one per slice.

        The acquisition-side counterpart of :attr:`affine`, built from ``acqp``
        (spec 5.4, 12) so that k-space can be related to anatomy in the same
        Visu/DICOM patient frame as the reconstruction: ``ACQ_grad_matrix`` gives
        the read, phase and slice directions, the ``ACQ_*_offset`` the slice
        centre along them, ``ACQ_fov`` the extent.  The matrix is stored in
        acquisition order (``ACQ_obj_order``), the offsets per slice.

        Voxel ``(i, j[, k])`` of the image a Fourier transform of the k-space
        matrix yields -- ``PVM_EncMatrix`` points per axis -- is at
        ``affine @ (i, j, k, 1)``: index N/2 is the field-of-view centre and the
        in-plane image axes run against the gradient directions, as ParaVision's
        own reconstruction has it.  A 3-D volume gets one affine whose third
        column is the partition step.  The frame is that of the *declared*
        subject position (``ACQ_patient_pos``), as Visu's is (spec 12): on
        PV5.1/6/7 the gradient matrix already carries the position, on PV360 it
        is applied here.  Validated against the matching 2dseq on 1,507 corpus
        acquisitions: every 2-D slice reproduces its ``VisuCorePosition``
        exactly, 3-D volumes to within half a partition.

        Objects (``NI``) map onto slices by a method-dependent nesting that only
        the reconstruction's ``VisuFGOrderDesc`` records; for ``NI == NSLICES``
        object *k* is slice *k*.

        :raises UnsupportedDatasetType: for anything but a 2-D or 3-D spatial
            fid/rawdata acquisition, one without a gradient matrix, or a PV360
            one without a known subject position

        """
        if self.type not in ("fid", "rawdata"):
            raise UnsupportedDatasetType(f"an acquisition affine for {self.path}, which is not a raw acquisition,")
        dimension = int(self._parameter_value("ACQ_dim", 0))
        descriptors = np.atleast_1d(np.asarray(self._parameter_value("ACQ_dim_desc", []))).astype(str)
        if dimension not in (2, 3) or any(descriptor != "Spatial" for descriptor in descriptors):
            raise UnsupportedDatasetType(f"an acquisition affine for {self.path}, whose {dimension} dimensions are {descriptors.tolist()} rather than 2 or 3 spatial (spec 5.1),")
        grad_matrix = self._parameter_value("ACQ_grad_matrix")
        if grad_matrix is None:
            grad_matrix = self._parameter_value("ACQ_GradientMatrix")
        if grad_matrix is not None:
            matrices = np.asarray(grad_matrix, dtype=float)
        else:
            matrices = self._acquisition_value("ACQ_grad_matrix", "PVM_SPackArrGradOrient", per_package=True)
        if matrices is None:
            raise UnsupportedDatasetType(f"an acquisition affine for {self.path}, which carries neither ACQ_grad_matrix nor PVM_SPackArrGradOrient (spec 5.4),")

        pv_version = str(getattr(self, "pv_version", "") or "")
        if not pv_version:
            pv_version = str(self._parameter_value("ACQ_sw_version", "") or "").replace("PV-", "").replace("PV ", "").strip()
        generation = pv_version.split(".")[0]
        is_pv360 = generation == "360" or "ACQ_GradientMatrix" in self or "ACQ_ScanPipeJobSettings" in self
        frame = VISU_DICOM_PV_MATRIX
        if is_pv360:
            position = str(self._parameter_value("ACQ_patient_pos", ""))
            if position not in SUBJECT_POSITION_MATRICES:
                raise UnsupportedDatasetType(
                    f"an acquisition affine for {self.path}, a PV360 acquisition whose ACQ_patient_pos {position!r} is not a subject position of spec 5.6,"
                )
            frame = VISU_DICOM_PV_MATRIX @ SUBJECT_POSITION_MATRICES[position]
        matrices = matrices.reshape(-1, 3, 3)  # C-order (spec 2.3)
        if matrices.shape[0] > 1:
            # spec 5.4: built from the slice-pack orientations *and the slice
            # order* -- one matrix per acquisition position; the offsets are per slice
            matrices = matrices[np.argsort(self._slice_acquisition_order(matrices.shape[0]))]
        slices = int(self._parameter_value("NSLICES") or matrices.shape[0])

        offsets = [
            self._acquisition_value("ACQ_read_offset", "PVM_SPackArrReadOffset", per_package=True),
            self._acquisition_value("ACQ_phase1_offset", "PVM_SPackArrPhase1Offset", per_package=True),
        ]
        slice_offsets = self._parameter_value("ACQ_slice_offset")
        if slice_offsets is None:
            # the package centre, spread over its slices (spec 4.2: PVM_SPackArrSliceDistance is centre to centre)
            warnings.warn(f"{self.path}: acqp carries no ACQ_slice_offset; spreading the method's PVM_SPackArrSliceOffset over its slices", RuntimeWarning, stacklevel=2)
            centres = np.atleast_1d(np.asarray(self._parameter_value("PVM_SPackArrSliceOffset", 0.0), dtype=float))
            counts = np.atleast_1d(np.asarray(self._parameter_value("PVM_SPackArrNSlices", slices), dtype=int))
            distances = np.resize(
                np.atleast_1d(np.asarray(self._parameter_value("PVM_SPackArrSliceDistance", self._parameter_value("PVM_SliceThick", 1.0)), dtype=float)), counts.size
            )
            slice_offsets = np.concatenate([centre + (np.arange(count) - (count - 1) / 2) * distance for centre, count, distance in zip(centres, counts, distances)])
        offsets.append(slice_offsets)
        offsets = [np.zeros(1) if values is None else np.atleast_1d(np.asarray(values, dtype=float)).reshape(-1) for values in offsets]

        fov = self._parameter_value("ACQ_fov")
        fov = np.atleast_1d(np.asarray(self._acquisition_value("ACQ_fov", "PVM_Fov") if fov is None else fov, dtype=float)) * (1.0 if fov is None else 10.0)  # ACQ_fov is in cm
        candidates = [np.atleast_1d(np.asarray(self._parameter_value(name, []), dtype=float)) for name in ("PVM_EncMatrix", "PVM_Matrix")]
        size = next((values[:dimension] for values in candidates if values.size >= dimension), None)
        if size is None:
            # a non-Cartesian or legacy method lists fewer sizes (spec 4.2); the acquired phase-encode counts complete them
            acquired = np.atleast_1d(np.asarray(self._parameter_value("ACQ_size", []), dtype=float))
            longest = max(candidates, key=np.size)
            size = np.array([longest[k] if k < longest.size else acquired[k] if k < acquired.size else 1.0 for k in range(dimension)])
        spacing = next(
            (
                float(np.atleast_1d(value)[0])
                for value in (
                    self._parameter_value("ACQ_slice_sepn"),
                    self._parameter_value("PVM_SPackArrSliceDistance"),
                    self._parameter_value("ACQ_slice_thick"),
                    self._parameter_value("PVM_SliceThick"),
                )
                if value is not None
            ),
            1.0,
        )

        def at(values, index):
            return values[min(index, len(values) - 1)]

        affines = []
        for index in range(slices):
            matrix = at(matrices, index)
            read, phase, normal = (frame @ matrix.T).T  # the three directions in the patient frame
            centre = frame @ (matrix.T @ [at(values, index) for values in offsets])
            columns = [-read * fov[0] / size[0], -phase * fov[1] / size[1]]
            origin = centre + read * fov[0] / 2 + phase * fov[1] / 2
            if dimension == 3:
                step = fov[2] / size[2]
                columns.append(normal * step)
                # Pre-PV6 puts partition N/2 at the centre like the in-plane axes; PV6 onwards centres the grid between partitions
                origin = origin - normal * (fov[2] / 2 - (0.0 if generation in {"2", "3", "4", "5"} else step / 2))
            else:
                step = spacing
                for other in (index + 1, index - 1):
                    if 0 <= other < slices and np.allclose(at(matrices, other), matrix) and at(offsets[2], other) != at(offsets[2], index):
                        step = (at(offsets[2], other) - at(offsets[2], index)) * (1 if other > index else -1)
                        break
                columns.append(normal * step)
            affine = np.eye(4)
            affine[:3, :3] = np.column_stack(columns)
            affine[:3, 3] = origin
            affines.append(affine)
        return affines

    def acquisition_affine(self, index=0):
        """4x4 voxel-index -> patient-coordinate transform of slice `index` of a raw acquisition; see :meth:`acquisition_affines`."""
        return self.acquisition_affines()[index]

    def get_slice_packages(self):
        """Return one in-memory 2dseq dataset per slice package.

        Package datasets carry their package-specific ``visu_pars``,
        geometry properties, and data array. Unequal package depths are
        therefore represented without padding. No files are written unless
        the caller explicitly writes the returned datasets.
        """
        if self.type != "2dseq":
            raise UnsupportedDatasetType(f"slice packages are only available for 2dseq, not {self.type}")
        if len(self.slice_packages_index()) <= 1:
            return [self]

        from .splitters import SlicePackageSplitter

        return SlicePackageSplitter().split(self, write=False)

    def to_kspace(self, *, bart=False):
        """Return a supported raw acquisition in k-space order.

        FIDs are already decoded into k-space; validated Cartesian ParaVision
        360 ``rawdata.jobN`` streams are reshaped on demand. Set ``bart=True``
        for BART's 16-axis array layout. It is intentionally not a reconstruction
        API: EPI and non-Cartesian raw data require acquisition-specific
        handling.
        """
        if self.type not in {"fid", "rawdata"} or self._is_topspin_fid():
            raise UnsupportedDatasetType(f"k-space conversion is not available for {self.type} datasets")
        return self._schema.to_kspace(bart=bart)

    @property
    def raw(self):
        """Decoded acquisition stream as ``(sample, shot, receiver)``.

        The stream preserves on-disk acquisition order.  Use :attr:`kspace`
        when phase lines, objects, and other supported acquisition dimensions
        must be put into k-space order.
        """
        if self.type not in {"fid", "rawdata"} or self._is_topspin_fid():
            raise UnsupportedDatasetType(f"raw acquisition data is not available for {self.type} datasets")
        return self._schema.raw()

    @property
    def kspace(self):
        """Derived k-space representation of a raw acquisition.

        Unlike :attr:`data`, this may reshape PV-360 ``rawdata.jobN`` streams
        using validated acquisition metadata. Use :meth:`to_kspace` for the
        optional BART layout.
        """
        return self.to_kspace()

    @property
    def frame_group_values(self):
        """Metadata values reshaped onto their declared frame-group axes.

        Keys are Visu parameter names without angle brackets.  The leading
        axes of each returned array align with :attr:`data`; trailing axes
        retain parameter payload, for example the nine B-matrix elements.
        """
        if self.type != "2dseq":
            return {}

        dependencies = self._parameter_value("VisuGroupDepVals", [])
        descriptors = self._parameter_value("VisuFGOrderDesc", [])
        if dependencies is None or descriptors is None:
            return {}
        if dependencies and isinstance(dependencies[0], str):
            dependencies = [dependencies]
        if descriptors and not isinstance(descriptors[0], (list, tuple, np.ndarray)):
            descriptors = [descriptors]

        grouped = {}
        # Spec 7.4: ownership runs from the frame-group descriptor, whose
        # (valsStart, valsCnt) is a window into VisuGroupDepVals.
        # VisuGroupDepVals[k][1] is that entry's start index in the *dependent
        # parameter* array, not an index into VisuFGOrderDesc -- and it is
        # almost always 0, which used to put every dependent parameter on frame
        # group 0.
        for descriptor in descriptors:
            try:
                vals_start, vals_count = int(descriptor[3]), int(descriptor[4])
                group_name = str(descriptor[1])
                axis = next(axis for axis, dim_type in enumerate(self.dim_type) if str(dim_type) == group_name)
            except (IndexError, StopIteration, TypeError, ValueError):
                continue
            for index in range(vals_start, vals_start + vals_count):
                if not (0 <= index < len(dependencies)) or len(dependencies[index]) < 2:
                    continue
                try:
                    offset = int(dependencies[index][1])
                except (TypeError, ValueError):
                    offset = 0
                grouped.setdefault(str(dependencies[index][0]), []).append((axis, offset, group_name))

        values = {}
        for name, windows in grouped.items():
            if name not in self:
                continue
            for axis, offset, group_name in windows:
                # Spec 7.4: `valsStart` is where this group's block begins inside
                # the dependent array. Two groups may share one array -- a DTI
                # PROCNO concatenates the cycle labels and the map labels into a
                # single VisuFGElemComment -- and then each needs its own window.
                # Only such a shared array is keyed by group, so a parameter owned
                # by one group keeps its plain name.
                key = name if len(windows) == 1 else f"{name}[{group_name}]"
                value = self._frame_group_window(name, axis, offset, shared=len(windows) > 1)
                if value is not None:
                    values[key] = value
        return values

    def _frame_group_window(self, name, axis, offset, *, shared):
        """The slice of dependent parameter `name` that the group on `axis` owns."""
        data_shape = self._data.shape
        parameter = np.asarray(self[name].value)
        axis_size = data_shape[axis]
        if (offset or shared) and parameter.ndim and parameter.shape[0] >= offset + axis_size:
            parameter = parameter[offset : offset + axis_size]
        if int(self._parameter_value("VisuCoreDim", 2)) < 3 and str(self.dim_type[axis]).upper() == "FG_SLICE" and parameter.ndim and parameter.shape[0] == axis_size:
            perm = self._disk_slice_order_permutation(axis_size)
            if perm is not None:
                parameter = parameter[perm]
        return self._align_to_frame_groups(parameter, [axis])

    def _align_to_frame_groups(self, parameter, parameter_axes):
        """`parameter` reshaped so its leading axes line up with :attr:`data`."""
        data_shape = self._data.shape
        if len(parameter_axes) == 1 and parameter.ndim and parameter.shape[0] != data_shape[parameter_axes[0]]:
            matches = [axis for axis in range(self.encoded_dim, self._data.ndim) if data_shape[axis] == parameter.shape[0]]
            if len(matches) == 1:
                parameter_axes = matches
        axis_sizes = tuple(data_shape[axis] for axis in parameter_axes)
        leading_size = int(np.prod(axis_sizes, dtype=int))
        if parameter.size == 0 or parameter.size % leading_size:
            return None
        payload_shape = parameter.shape[len(parameter_axes) :]
        if parameter.ndim < len(parameter_axes) or parameter.shape[: len(parameter_axes)] != axis_sizes:
            payload_shape = (parameter.size // leading_size,)
        aligned = np.reshape(parameter, axis_sizes + payload_shape, order="F")

        payload_axes = tuple(range(self._data.ndim, self._data.ndim + len(payload_shape)))
        source_positions = tuple(parameter_axes) + payload_axes
        aligned = np.transpose(aligned, np.argsort(source_positions))
        target_shape = []
        source_axis = 0
        for axis in range(self._data.ndim + len(payload_shape)):
            if axis in source_positions:
                target_shape.append(aligned.shape[source_axis])
                source_axis += 1
            else:
                target_shape.append(1)
        return np.reshape(aligned, target_shape)

    @staticmethod
    def _metadata_field(name, prefix):
        """Snake-case `name` with `prefix` removed, if it ends on a word boundary.

        ``VisuAcq`` is a prefix of ``VisuAcquisitionProtocol`` without being its
        group prefix, and stripping it blindly yields `uisition_protocol`.
        """
        field = name.removeprefix(prefix)
        boundary = not prefix or prefix.endswith("_") or not field or field[0].isupper() or field[0] == "_"
        if not boundary:
            return None
        return re.sub(r"(?<!^)(?=[A-Z])", "_", field.lstrip("_")).lower()

    @property
    def metadata(self):
        """Grouped Visu and SUBJECT metadata with snake-case field names.

        The groups are the ones the specification defines (7.1, 7.5-7.9, 7.11-7.13, 9).
        Several of them cannot be recognised from a name prefix -- no parameter
        is called ``VisuEquipment*``, and the 7.1 administration group is spelled
        ``VisuUid``/``VisuCreator``/... -- so those members are listed by name.
        """
        metadata = {group: {} for group in METADATA_GROUPS}
        for parameter_file in self._parameters.values():
            for name in parameter_file.get_parameters():
                for group, (prefixes, names) in METADATA_GROUPS.items():
                    if name in names:
                        group_prefix = "".join(part.capitalize() for part in group.split("_"))
                        prefix = group_prefix if name.startswith(group_prefix) else "Visu"
                        field = self._metadata_field(name, prefix)
                    else:
                        # longest prefix first, so VisuAcquisitionProtocol is not
                        # cut at the shorter VisuAcq
                        candidates = sorted((prefix for prefix in prefixes if name.startswith(prefix)), key=len, reverse=True)
                        field = next((field for field in (self._metadata_field(name, prefix) for prefix in candidates) if field is not None), None)
                    if field is None:
                        continue
                    metadata[group][field] = parameter_file[name].value
                    break
        return {group: values for group, values in metadata.items() if values}

    @property
    def slice_packages(self):
        """In-memory package-specific 2dseq datasets."""
        return self.get_slice_packages()

    @property
    def traj(self):
        """Trajectory array loaded from a `traj` file

        :type: *numpy.ndarray*
        """
        if getattr(self, "_traj", None) is not None:
            return self._traj.data
        raise TrajNotLoaded

    @property
    def traj_dc(self):
        """Delay-corrected spiral trajectory array loaded from a ``trajDC`` file (spec §3.5).

        :type: *numpy.ndarray*
        """
        if getattr(self, "_traj_dc", None) is not None:
            return self._traj_dc.data
        raise TrajNotLoaded("trajDC not loaded")

    @property
    def b0(self):
        """Complex B0 eddy-current phase-correction array loaded from a ``b0`` file (spec §3.5).

        :type: *numpy.ndarray*
        """
        if getattr(self, "_b0", None) is not None:
            return self._b0.data
        raise DataNotLoaded("b0 not loaded")

    @property
    def fid_companions(self):
        """Auxiliary ``fid.<subtype>`` datasets keyed by subtype."""
        return self._fid_companions.copy()

    @property
    def parameters(self):
        if self._parameters is not None:
            return self._parameters
        raise ParametersNotLoaded

    @parameters.setter
    def parameters(self, value):
        self._parameters = value

    @property
    def schema(self):
        if self._schema is not None:
            return self._schema
        raise SchemeNotLoaded

    @property
    def dim(self):
        """number of dimensions of the data array

        :type: *int*
        """
        return self.data.ndim

    @property
    def shape(self):
        """shape of data array

        :type: *tuple*
        """
        return self.data.shape
