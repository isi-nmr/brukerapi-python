import copy
from pathlib import Path

import numpy as np

from .dataset import Dataset
from .jcampdx import JCAMPDX
from .utils import index_to_slice

SUPPORTED_FG = ["FG_ISA", "FG_IRMODE", "FG_ECHO"]


class Splitter:
    @staticmethod
    def _inherited_state(dataset):
        """State of `dataset` to give a split part, without loading anything."""
        state = {key: value for key, value in dataset._state.items() if key not in {"load", "mmap", "parameter_files", "property_files"}}
        state["property_files"] = []
        state["load"] = 0
        return state

    def write(self, datasets, path_out=None):
        for dataset in datasets:
            target = Path(path_out) / dataset.path.parents[0].name / dataset.path.name if path_out else Path(dataset.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            dataset.write(target)

    def _split_data(self, dataset, range, fg_abs_index):
        """
        Get slice of the data array correspondent to given slice package

        :param dataset:
        :param frame_range:
        :param fg_abs_index:
        :return:
        """
        return dataset.data[index_to_slice(range, dataset.shape, fg_abs_index)].copy()

    def _split_VisuCoreDataMin(self, dataset, visu_pars, select, fg_rel_index):
        """

        :param scheme:
        :param select: int, or slice
        :param fg_index:
        :return:
        """
        VisuCoreDataMin = visu_pars["VisuCoreDataMin"]
        value = np.reshape(VisuCoreDataMin.value, dataset.shape_final[dataset.encoded_dim :], order="F")
        value = value[index_to_slice(select, value.shape, fg_rel_index)]
        VisuCoreDataMin.size = (int(np.prod(value.shape)),)
        VisuCoreDataMin.value = value.flatten(order="F")

    def _split_VisuCoreDataMax(self, dataset, visu_pars, select, fg_rel_index):
        """

        :param scheme:
        :param select: int, or slice
        :param fg_index:
        :return:
        """
        VisuCoreDataMax = visu_pars["VisuCoreDataMax"]
        value = np.reshape(VisuCoreDataMax.value, dataset.shape_final[dataset.encoded_dim :], order="F")
        value = value[index_to_slice(select, value.shape, fg_rel_index)]
        VisuCoreDataMax.size = (int(np.prod(value.shape)),)
        VisuCoreDataMax.value = value.flatten(order="F")

    def _split_VisuCoreDataOffs(self, dataset, visu_pars, select, fg_rel_index):
        """

        :param scheme:
        :param select: int, or slice
        :param fg_index:
        :return:
        """
        VisuCoreDataOffs = visu_pars["VisuCoreDataOffs"]
        value = np.reshape(VisuCoreDataOffs.value, dataset.shape_final[dataset.encoded_dim :], order="F")
        value = value[index_to_slice(select, value.shape, fg_rel_index)]
        VisuCoreDataOffs.size = (int(np.prod(value.shape)),)
        VisuCoreDataOffs.value = value.flatten(order="F")

    def _split_VisuCoreDataSlope(self, dataset, visu_pars, select, fg_rel_index):
        """

        :param scheme:
        :param select: int, or slice
        :param fg_index:
        :return:
        """
        VisuCoreDataSlope = visu_pars["VisuCoreDataSlope"]
        value = np.reshape(VisuCoreDataSlope.value, dataset.shape_final[dataset.encoded_dim :], order="F")
        value = value[index_to_slice(select, value.shape, fg_rel_index)]
        VisuCoreDataSlope.size = (int(np.prod(value.shape)),)
        VisuCoreDataSlope.value = value.flatten(order="F")

    def _split_VisuCoreTransposition(self, dataset, visu_pars, index, fg_rel_index):
        try:
            VisuCoreTransposition = visu_pars["VisuCoreTransposition"]
        except KeyError:
            return

        if np.atleast_1d(VisuCoreTransposition.value).size == 1:
            return

        value = np.reshape(VisuCoreTransposition.value, dataset.shape_final[dataset.encoded_dim :], order="F")
        value = value[index_to_slice(index, value.shape, fg_rel_index)]
        VisuCoreTransposition.size = (int(np.prod(value.shape)),)
        VisuCoreTransposition.value = value.flatten(order="F")


class FrameGroupSplitter(Splitter):
    def __init__(self, fg):
        if fg not in SUPPORTED_FG:
            raise NotImplementedError(f"Split operation for {fg} is not implemented")

        super().__init__()
        self.fg = fg

    def split(self, dataset, select=None, write=None, path_out=None, **kwargs):
        """Split Bruker object along a dimension of specific frame group.
        Only the frame groups listed in SPLIT_FG_IMPLEMENTED can be used to split the object.

        Parameters
        ----------
        fg - list of fg's along which to split
        index - list of lists of indexes

        Returns
        -------
        List of objects incurred during splitting.

        """

        if write is None:
            write = False

        if self.fg not in dataset.dim_type:
            raise ValueError(f"Dataset does not contain {self.fg} frame group")

        """
        CHECK if FG and index are valid
        """
        # absolute index of FG_SLICE among dimensions of the dataset
        fg_abs_index = dataset.dim_type.index(self.fg)

        # index of FG_SLICE among frame group dimensions of the dataset
        fg_rel_index = fg_abs_index - dataset.encoded_dim

        # number of samples in self.fg dimension
        fg_size = dataset.shape[fg_abs_index]

        # If no index is specified, all elements of given dimension will be split
        if select is None:
            select = list(range(0, fg_size))

        if isinstance(select, int):
            select = [
                select,
            ]

        if max(select) >= fg_size:
            raise IndexError(f"Selection {select} out of bounds, size of {self.fg} dimension is {fg_size}")

        """
        PERFORM splitting
        """
        datasets = []

        for select_ in select:
            name = f"{dataset.path.parents[0].name}_{self.fg}_{select_}/2dseq"

            # A load=0 Dataset does not need its path to exist. Creating it here
            # put a *directory* where the 2dseq file belongs, which made every
            # write fail with IsADirectoryError and gave the in-memory split a
            # filesystem side effect.
            dataset_ = Dataset(dataset.path.parents[1] / name, **self._inherited_state(dataset))

            dataset_.parameters = self._split_params(dataset, select_, fg_abs_index, fg_rel_index, fg_size)

            # construct properties from the new set of parameters
            dataset_.load_properties()

            # construct schema
            dataset_.load_schema()

            # SPLIT data
            dataset_.data = self._split_data(dataset, select_, fg_abs_index)

            # append to result
            datasets.append(dataset_)

        if write:
            self.write(datasets, path_out=path_out)

        return datasets

    def _split_params(self, dataset, select, fg_abs_index, fg_rel_index, fg_size):
        visu_pars = copy.deepcopy(dataset.parameters["visu_pars"])

        self._split_VisuCoreFrameCount(visu_pars, fg_size)
        self._split_VisuFGOrderDescDim(visu_pars)
        self._split_VisuFGOrderDesc(visu_pars, self.fg)
        self._split_VisuCoreDataSlope(dataset, visu_pars, select, fg_rel_index)
        self._split_VisuCoreDataOffs(dataset, visu_pars, select, fg_rel_index)
        self._split_VisuCoreDataMin(dataset, visu_pars, select, fg_rel_index)
        self._split_VisuCoreDataMax(dataset, visu_pars, select, fg_rel_index)
        if "VisuCoreTransposition" in visu_pars:
            self._split_VisuCoreTransposition(dataset, visu_pars, select, fg_rel_index)

        if self.fg == "FG_ECHO":
            self._split_params_FG_ECHO(select, visu_pars)
        if self.fg == "FG_ISA":
            self._split_params_FG_ISA(dataset, select, fg_rel_index, visu_pars)

        return {"visu_pars": visu_pars}

    def _split_params_FG_ISA(self, dataset, select, fg_rel_index, visu_pars):
        self._split_VisuCoreDataUnits(visu_pars, dataset, select, fg_rel_index)
        self._split_VisuFGElemComment(visu_pars, dataset, select, fg_rel_index)

    def _split_params_FG_ECHO(self, select, visu_pars):
        self._split_VisuAcqEchoTime(visu_pars, select)

    def _split_VisuCoreFrameCount(self, visu_pars, fg_size):
        VisuCoreFrameCount = visu_pars["VisuCoreFrameCount"]
        value = int(VisuCoreFrameCount.value / fg_size)
        VisuCoreFrameCount.value = value

    def _split_VisuFGOrderDescDim(self, visu_pars):
        if "VisuFGOrderDescDim" not in visu_pars:
            return
        VisuFGOrderDescDim = visu_pars["VisuFGOrderDescDim"]
        value = VisuFGOrderDescDim.value - 1

        if value >= 1:
            VisuFGOrderDescDim.value = value
        else:
            del visu_pars["VisuFGOrderDescDim"]

    def _split_VisuCoreDataUnits(self, visu_pars, fg_scheme, index, fg_index):
        VisuCoreDataUnits = visu_pars["VisuCoreDataUnits"]
        value = VisuCoreDataUnits.value
        VisuCoreDataUnits.value = value[index]
        VisuCoreDataUnits.size = (65,)

    def _split_VisuFGOrderDesc(self, visu_pars, fg):
        VisuFGOrderDesc = visu_pars["VisuFGOrderDesc"]
        dep_param = visu_pars.params.get("VisuGroupDepVals")
        dep_entries = list(dep_param.nested) if dep_param is not None else []

        kept_groups = []
        kept_deps = []
        for group in VisuFGOrderDesc.nested:
            if group[1] == fg:
                continue
            updated = list(group)
            if dep_param is not None and len(updated) >= 5:
                old_start, count = int(updated[3]), int(updated[4])
                updated[3] = len(kept_deps)
                kept_deps.extend(dep_entries[old_start : old_start + count])
            kept_groups.append(updated)

        if kept_groups:
            VisuFGOrderDesc.size = (len(kept_groups),)
            VisuFGOrderDesc.value = kept_groups
        else:
            del visu_pars["VisuFGOrderDesc"]

        if dep_param is not None:
            if kept_deps:
                dep_param.size = (len(kept_deps),)
                dep_param.value = kept_deps
            else:
                del visu_pars["VisuGroupDepVals"]

    def _split_VisuFGElemComment(self, visu_pars, fg_scheme, index, fg_index):
        VisuFGElemComment = visu_pars["VisuFGElemComment"]

        value = VisuFGElemComment.value

        value = value[index]
        VisuFGElemComment.value = value
        VisuFGElemComment.size = (65,)

    def _split_VisuAcqEchoTime(self, visu_pars, select):
        VisuAcqEchoTime = visu_pars["VisuAcqEchoTime"]
        value = VisuAcqEchoTime.list
        VisuAcqEchoTime.size = (1,)
        VisuAcqEchoTime.value = float(value[select])


class SlicePackageSplitter(Splitter):
    """
    Split 2dseq data set along individual slice packages
    """

    def split(self, dataset, write=None, path_out=None):
        """
        Split 2dseq data set containing multiple data sets into a list of 2dseq data sets containing individual slice packages.

        This functionality might be used for instance when converting data to a different data format.

        :param dataset: 2dseq dataset with multiple slice packages
        :param write: if True, split data sets will be written to drive
        :param path_out: a path to store data sets (optional)
        :return: list of split data sets
        """

        if write is None:
            write = False

        packages = dataset.slice_packages_index()

        # list of split data sets
        datasets = []

        # Which frame group holds the slices. Spec 7.10: VisuCoreSlicePacksDef is
        # (fg_index, num_packages), and an fg_index of -1 is a documented sentinel
        # meaning there is no slices frame group and every frame belongs to the
        # packages -- it must not be used as an index.
        packs_def = np.atleast_1d(dataset._parameter_value("VisuCoreSlicePacksDef", []))
        group_index = int(packs_def[0]) if packs_def.size else -1
        if group_index >= 0:
            fg_rel_index = group_index
        elif "VisuFGOrderDesc" in dataset:
            groups = dataset["VisuFGOrderDesc"].sub_list(1)
            fg_rel_index = groups.index("FG_SLICE") if "FG_SLICE" in groups else 0
        else:
            fg_rel_index = 0

        # index of the slice axis among the dimensions of the dataset
        fg_abs_index = fg_rel_index + dataset.encoded_dim

        # slice package split loop
        for sp_index, (first_frame, frame_count) in enumerate(packages):
            frame_range = range(first_frame, first_frame + frame_count)

            # name of the data set created by the split
            name = f"{dataset.path.parents[0].name}_sp_{sp_index}/2dseq"

            # construct a new Dataset, without loading data, the data will be supplied later.
            # The parent's state (property_files, scale, combine_complex, ...) is
            # carried over so a package is read the same way its source was.
            dataset_ = Dataset(dataset.path.parents[1] / name, **self._inherited_state(dataset))

            # SPLIT parameters
            dataset_.parameters = self._split_parameters(
                dataset,
                frame_range,
                fg_rel_index=fg_rel_index,
                fg_abs_index=fg_abs_index,
                sp_index=sp_index,
                frame_count=frame_count,
            )

            # construct properties from the new set of parameters
            dataset_.load_properties()

            # change id
            dataset_.id = f"{dataset_.id}_sp_{sp_index}"

            # construct schema
            dataset_.load_schema()

            # SPLIT data
            dataset_.data = self._split_data(dataset, frame_range, fg_abs_index)

            # append to result
            datasets.append(dataset_)

        if write:
            self.write(datasets, path_out=path_out)

        return datasets

    def _split_parameters(self, dataset, frame_range, *, fg_rel_index, fg_abs_index, sp_index, frame_count):
        # create a copy of visu_pars of the original data set
        visu_pars_ = copy.deepcopy(dataset.parameters["visu_pars"])

        # modify individual parameters so that the resulting data set is consistent
        self._split_VisuCorePosition(visu_pars_, frame_range, frame_count)
        self._split_VisuCoreOrientation(visu_pars_, frame_range, frame_count)
        self._split_VisuCoreDataMin(dataset, visu_pars_, frame_range, fg_rel_index)
        self._split_VisuCoreDataMax(dataset, visu_pars_, frame_range, fg_rel_index)
        self._split_VisuCoreDataOffs(dataset, visu_pars_, frame_range, fg_rel_index)
        self._split_VisuCoreDataSlope(dataset, visu_pars_, frame_range, fg_rel_index)
        if "VisuCoreTransposition" in dataset:
            self._split_VisuCoreTransposition(dataset, visu_pars_, frame_range, fg_rel_index)
        self._split_VisuCoreFrameCount(dataset, visu_pars_, frame_count, fg_abs_index)
        self._split_VisuFGOrderDesc(visu_pars_, fg_rel_index, frame_count)
        self._split_VisuCoreSlicePacksDef(visu_pars_, fg_rel_index)
        self._split_VisuCoreSlicePacksSlices(visu_pars_, frame_count)
        self._split_VisuCoreSlicePacksSliceDist(dataset, visu_pars_, sp_index)

        return {"visu_pars": visu_pars_}

    def _split_VisuCoreFrameCount(self, dataset, visu_pars, frame_count, fg_ind_abs):
        VisuCoreFrameCount = visu_pars["VisuCoreFrameCount"]

        layout = np.array(dataset.shape_final)
        layout[0 : dataset.encoded_dim] = 1
        layout[fg_ind_abs] = 1
        frames = int(frame_count * np.prod(layout))

        VisuCoreFrameCount.value = frames

    def _split_VisuCoreOrientation(self, visu_pars, frame_range, frame_count):
        VisuCoreOrientation = visu_pars["VisuCoreOrientation"]
        value = np.atleast_2d(VisuCoreOrientation.value)
        if value.shape[0] == 1:
            return
        VisuCoreOrientation.value = value[frame_range, :].flatten(order="C")
        VisuCoreOrientation.size = (frame_count, 9)

    def _split_VisuCorePosition(self, visu_pars, frame_range, frame_count):
        VisuCorePosition = visu_pars["VisuCorePosition"]
        value = np.atleast_2d(VisuCorePosition.value)
        if value.shape[0] == 1:
            return
        VisuCorePosition.value = value[frame_range, :].flatten(order="C")
        VisuCorePosition.size = (frame_count, 3)

    def _split_VisuFGOrderDesc(self, visu_pars, fg_rel_ind, frame_count):
        if "VisuFGOrderDesc" not in visu_pars:
            return
        VisuFGOrderDesc = visu_pars["VisuFGOrderDesc"]
        value = VisuFGOrderDesc.value

        if isinstance(value[fg_rel_ind], list):
            value[fg_rel_ind][0] = frame_count
        else:
            value[0] = frame_count

        VisuFGOrderDesc.value = value

    @staticmethod
    def _synthesise_parameter(visu_pars, key, value):
        _, parameter = JCAMPDX.handle_jcampdx_line(f"##${key}={value}", visu_pars.version)
        visu_pars.set_parameter(key, parameter)

    def _split_VisuCoreSlicePacksDef(self, visu_pars, fg_rel_index):
        if "VisuCoreSlicePacksDef" not in visu_pars:
            self._synthesise_parameter(visu_pars, "VisuCoreSlicePacksDef", f"({fg_rel_index}, 1)")
            return
        VisuCoreSlicePacksDef = visu_pars["VisuCoreSlicePacksDef"]
        value = VisuCoreSlicePacksDef.value
        value[1] = 1
        VisuCoreSlicePacksDef.value = value

    def _split_VisuCoreSlicePacksSlices(self, visu_pars, frame_count):
        if "VisuCoreSlicePacksSlices" not in visu_pars:
            self._synthesise_parameter(visu_pars, "VisuCoreSlicePacksSlices", f"( 1 )\n(0, {frame_count})")
            return
        VisuCoreSlicePacksSlices = visu_pars["VisuCoreSlicePacksSlices"]
        VisuCoreSlicePacksSlices.value = [[0, frame_count]]
        VisuCoreSlicePacksSlices.size = (1,)

    def _split_VisuCoreSlicePacksSliceDist(self, dataset, visu_pars, sp_index):
        if "VisuCoreSlicePacksSliceDist" not in visu_pars:
            self._synthesise_parameter(visu_pars, "VisuCoreSlicePacksSliceDist", str(dataset.slice_distance[sp_index]))
            return
        VisuCoreSlicePacksSliceDist = visu_pars["VisuCoreSlicePacksSliceDist"]
        # spec 7.10: the inter-slice distance is a double, and truncating it
        # loses the fractional millimetres of every non-integer slice spacing
        value = float(VisuCoreSlicePacksSliceDist.array[sp_index])
        VisuCoreSlicePacksSliceDist.value = value
        VisuCoreSlicePacksSliceDist.size = (1,)
