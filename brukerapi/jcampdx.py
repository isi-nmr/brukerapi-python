import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .exceptions import InvalidJcampdxFile, JcampdxFileError, JcampdxVersionError, ParameterNotFound
from .paths import as_path

# Spec 2.1: parameter lists are 4.24; the spnamN shape files are JCAMP-DX 5.00.
# These are version numbers only -- whatever Bruker appends to the record is a
# library identification or a `$$` comment, and is stripped before the check.
SUPPORTED_VERSIONS = ["4.24", "5.0", "5.00", "5.01"]
GRAMMAR = {
    "COMMENT_LINE": r"\$\$[^\n]*\n",
    "PARAMETER": r"^##",
    "USER_DEFINED": r"\$",
    "TRAILING_EOL": r"\n$",
    "DATA_LABEL": r"\(XY..XY\)",
    "DATA_DELIMETERS": r", |\n",
    "SIZE_BRACKET": r"^\([^\(\)<>]*\)(?!\s*$)",
    "LIST_DELIMETER": ", ",
    "EQUAL_SIGN": "=",
    "SINGLE_NUMBER": r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?",
    "PARALLEL_BRACKET": r"\) ",
    "HEADER": "TITLE|JCAMPDX|JCAMP-DX|DATA TYPE|DATATYPE|ORIGIN|OWNER",
    "VERSION_TITLE": "JCAMPDX|JCAMP-DX",
}

MAX_LINE_LEN = 78

# Spec 2.2: ParaVision 360 writes parameter files as UTF-8, and string values may
# contain non-ASCII characters. The encoding is a property of the format, so it is
# named here rather than left to the process locale -- under LC_ALL=C a valid
# `visu_pars` would otherwise be rejected, and under a single-byte code page it
# would decode without error into the wrong string.
ENCODING = "utf-8"

# Precompile all regexes
_COMPILED_GRAMMAR = {k: re.compile(v) if k not in ["LIST_DELIMETER", "EQUAL_SIGN"] else v for k, v in GRAMMAR.items()}

# Example usage:
_COMMENT_RE = _COMPILED_GRAMMAR["COMMENT_LINE"]
_USER_DEFINED_RE = _COMPILED_GRAMMAR["USER_DEFINED"]
_TRAILING_EOL_RE = _COMPILED_GRAMMAR["TRAILING_EOL"]
_DATA_LABEL_RE = _COMPILED_GRAMMAR["DATA_LABEL"]
_SIZE_BRACKET_RE = _COMPILED_GRAMMAR["SIZE_BRACKET"]
_SINGLE_NUMBER_RE = _COMPILED_GRAMMAR["SINGLE_NUMBER"]
_PARALLEL_BRACKET_RE = _COMPILED_GRAMMAR["PARALLEL_BRACKET"]
_HEADER_RE = _COMPILED_GRAMMAR["HEADER"]
_VERSION_TITLE_RE = _COMPILED_GRAMMAR["VERSION_TITLE"]
_PARAMETER_RE = re.compile(GRAMMAR["PARAMETER"], re.MULTILINE)
# Spec 2.2/10.1: the text inside <...> is free-form, and ParaVision writes
# escaped delimiters (\< and \>) in the reco filter-graph descriptors. A
# backslash is not always an escape though -- an empty study description is
# written as `<\>` -- so the escaped reading is tried first and a string that
# never terminates under it is re-read with the backslash as content. The
# inside is captured, because the angle brackets delimit the value, they are
# not part of it.
_STRING_RE = re.compile(r"<((?:\\.|[^<>\\])*)>|<([^<>]*)>")


def unquote_string(val_str):
    """Return the value of a ``<...>`` string, without its delimiters.

    Spec 2.2: the angle brackets are the string delimiter, so `<abc>` is the
    string `abc` and `<>` is the empty string. Anything that is not a delimited
    string -- an enum symbol, a number -- is returned unchanged. The text
    between the delimiters is kept verbatim, escapes included, so that
    :func:`quote_string` restores the value exactly as it was written.
    """
    match = _STRING_RE.fullmatch(val_str)
    if match is None:
        return val_str
    return match.group(1) if match.group(1) is not None else match.group(2)


def quote_string(value):
    """Put string values of ``value`` back inside their ``<...>`` delimiters.

    The inverse of :func:`unquote_string`, applied to every string in a scalar,
    list, nested list or array value, and preserving its container.
    """
    if isinstance(value, str):
        return f"<{value}>"
    if isinstance(value, list):
        return [quote_string(item) for item in value]
    if isinstance(value, np.ndarray) and value.dtype.kind in "US":
        return np.array([f"<{item}>" for item in value.flat]).reshape(value.shape)
    return value


class Parameter:
    """
    Data model of a single jcamp-dx parameter.

    It consists of three main parts:
    - key_str
    - size_str
    - val_str

    For instance, the following data entry:

    ##$VisuCoreSize=( 2 )
    192 192

    Is stored as:

    - key_str: ##$VisuCoreSize
    - size_str: ( 2 )
    - val_str: 192 192

    The value is parsed once it is requested. Parse methods are different for individual subclasses.
    """

    def __init__(self, key_str, size_str, val_str, version):
        """
        :param key_str: key part of the parameter e.g. ##$ACQ_ReceiverSelect
        :param size_str: size part of the parameter e.g. ( 8 )
        :param val_str: value part of the parameter Yes Yes Yes Yes No No No No
        :param version: version of the parent jcamp-dx file 4.24
        """
        self.key_str = key_str
        self.size_str = size_str
        self.val_str = val_str
        self.version = version
        self.comments_before = []

    def __str__(self):
        str_ = f"{self.key_str}"

        if self.version == "4.24":
            str_ += "="
        else:
            str_ += "= "

        if self.size_str != "":
            str_ += f"{self.size_str}\n"

        str_ += f"{self.val_str}"

        if self.comments_before:
            return "\n".join(self.comments_before) + "\n" + str_
        return str_

    def __repr__(self):
        return self.key_str

    def to_dict(self):
        result = {"value": self._encode_parameter(self.value)}

        if self.size:
            result["size"] = self._encode_parameter(self.size)

        return result

    def _encode_parameter(self, var):
        if isinstance(var, (np.integer, np.int32)):
            return int(var)
        if isinstance(var, np.floating):
            return float(var)
        if isinstance(var, np.ndarray):
            return var.tolist()
        if isinstance(var, np.dtype):
            return var.name
        if isinstance(var, list):
            return [self._encode_parameter(var_) for var_ in var]
        if isinstance(var, tuple):
            return self._encode_parameter(list(var))
        return var

    @property
    def key(self):
        return self.key_str.replace("##", "").replace("$", "").rstrip()

    @key.setter
    def key(self, key):
        # Throw error
        pass

    @property
    def user_defined(self):
        return bool(_USER_DEFINED_RE.search(self.key_str))

    @property
    def tuple(self):
        value = self.value
        if isinstance(value, (int, float)):
            return (value,)
        return tuple(value)

    @property
    def list(self):
        value = self.value
        if isinstance(value, list):
            return value
        if isinstance(value, (float, int, str)):
            return [value]
        return list(value)

    @property
    def nested(self):
        """Return value as nested list

        For example the following entry is nested by default:
        ##$VisuFGOrderDesc=( 2 )
        (6, <FG_ECHO>, <>, 0, 1) (5, <FG_SLICE>, <>, 1, 2)

        But this one not:
        ##$VisuFGOrderDesc=( 2 )
        (5, <FG_SLICE>, <>, 1, 2)

        This proprerty allows treat the parameter as nested list in all cases.

        """
        value = self.list
        if isinstance(value[0], list):
            return value
        return [value]

    @property
    def array(self):
        return np.atleast_1d(self.value)

    @property
    def shape(self):
        value = self.value
        if isinstance(value, np.ndarray):
            return value.shape
        raise AttributeError

    @classmethod
    def pack_key(cls, value, usr_defined):
        assert isinstance(value, str)

        val_str = value

        if usr_defined:
            val_str = "$" + val_str

        return "##" + val_str


class GenericParameter(Parameter):
    def __init__(self, key_str, size_str, val_str, version):
        super().__init__(key_str, size_str, val_str, version)

    @classmethod
    def from_values(cls, version, key, size, value, user_defined):
        parameter = cls(cls.pack_key(key, user_defined), "", "", version)
        parameter.size = size
        parameter.value = value
        return parameter

    @property
    def value(self):
        val_str = self._normalize_line_breaks(self.val_str, separate_lines=isinstance(self.size, range))

        val_str = self._unwrap_list(val_str)

        val_str_list = GenericParameter.split_parallel_lists(val_str)

        if isinstance(val_str_list, str):
            value = GenericParameter.parse_value(val_str_list)
        elif isinstance(val_str_list, list):
            value = []
            for val_str in val_str_list:
                value.append(GenericParameter.parse_value(val_str))

        if isinstance(value, np.ndarray) and self.size:
            if "str" not in value.dtype.name:
                shape = self._declared_shape()
                if isinstance(shape, tuple):
                    try:
                        return np.reshape(value, shape, order="C")
                    except ValueError as error:
                        # spec 2.3: the element count has to match the product of the
                        # declared dimensions, and a mismatch is a diagnosable
                        # condition, not an internal error
                        raise InvalidJcampdxFile(f"{self.key}: {value.size} values do not fill the declared size {self.size}") from error
                return value
            return np.reshape(value, self._text_shape(value.size), order="C")
        return value

    def _declared_shape(self):
        """Return the NumPy shape tuple implied by ``self.size``.

        Spec 2.1: TopSpin JCAMP-DX 5.0 files write 1-D array bounds as inclusive
        ranges such as ``(0..31)`` for 32 elements, whereas ``self.size`` keeps
        ``range(0, 31)`` so serialization round-trips ``(0..31)`` verbatim.
        """
        if isinstance(self.size, range):
            return (self.size.stop - self.size.start + 1,)
        return self.size

    def _text_shape(self, count):
        """The shape `count` parsed text values take under the declared size.

        Spec 2.3 writes a **string** array with one length indicator per array
        dimension plus a final one for the string length -- ``( 6, 65 )`` is six
        strings, not 390 -- while an **enum** array carries no string-length
        dimension at all, so ``ACQ_ReceiverSelectPerChan=( 2, 7 )`` really is two
        channels of seven receivers. Both parse to a text dtype, and the element
        count is what separates them.

        Leaving every text array flat, as this used to, made the 2-D enum arrays
        unindexable: spec 3.3 asks for ``ACQ_ReceiverSelectPerChan[chanNum-1]``
        and there were no rows to index.
        """
        declared = self._declared_shape()
        if not isinstance(declared, tuple):
            return (count,)
        size = tuple(int(length) for length in declared)
        if count == int(np.prod(size)):
            return size
        if len(size) > 1 and count == int(np.prod(size[:-1])):
            return size[:-1]
        # An unrecognised shape stays flat rather than raising: unlike the numeric
        # case above, a text array has always been delivered this way.
        return (count,)

    @value.setter
    def value(self, value):
        size = self.size

        # Spec 2.2: a string is written inside <...>, an enum symbol is written
        # bare, and nothing about the Python value tells the two apart. Which
        # one this parameter holds is read from how it is already written, so
        # that a value taken from `value` and put back is written as it came.
        if _STRING_RE.search(self.val_str):
            value = quote_string(value)

        if isinstance(value, float):
            val_str = self.serialize_float(value, self.version)
        elif isinstance(value, int):
            val_str = str(value)
        elif isinstance(value, list):
            if isinstance(value[0], list):
                val_str = self.serialize_nested_list(value, self.version)
                size = (len(value),)
            else:
                val_str = self.serialize_list(value, self.version)
        elif isinstance(value, np.ndarray):
            val_str = self.serialize_ndarray(value, self.version)
        else:
            val_str = value

        self.size = size
        self.val_str = val_str

    def primed_dict(self, index):
        nested_list = self.nested
        primed_dict = OrderedDict()

        for list in nested_list:
            primed_dict[list[index]] = list

        return primed_dict

    def sub_list(self, index):
        nested_list = self.nested
        sub_list = []
        for list in nested_list:
            sub_list.append(list[index])

        return sub_list

    @property
    def size(self):
        match = re.fullmatch(r"\(\s*(.*?)\s*\)\s*", self.size_str)
        if match is None:
            return None

        size_str = match.group(1).strip()
        if size_str == "":
            return None

        # "(3,3)\n" -> 3,3
        if ".." in size_str:
            try:
                size_str = np.array(size_str.split(".."), dtype="int32")
                size = range(size_str[0], size_str[1])
            except ValueError:
                # size bracket is returned as string
                # catches (XY..XY) etc.
                size = match.group(1).strip()

        elif "," in size_str:
            try:
                size = tuple(np.array(size_str.split(","), dtype="int32"))
            except ValueError as error:
                raise InvalidJcampdxFile(f"{self.key}: size bracket {self.size_str.strip()!r} is not a list of integers") from error
        else:
            try:
                size = (int(size_str),)
            except ValueError as error:
                raise InvalidJcampdxFile(f"{self.key}: size bracket {self.size_str.strip()!r} is not an integer") from error

        return size

    @size.setter
    def size(self, size):
        if size is None:
            self.size_str = ""
            return

        if isinstance(size, tuple):
            # (1,3,3) -> "( 1,3,3 )"
            if len(size) > 1:
                size_str = f"( {str(size)[1:-1]} )"
            # (1,) -> "( 1 )"
            else:
                size_str = f"( {str(size)[1:-2]} )"
        elif isinstance(size, range):
            size_str = f"({size.start}..{size.stop})"
        elif isinstance(size, int):
            size_str = f"( {size!s} )"
        else:
            size_str = f"({size})"

        self.size_str = size_str

    @classmethod
    def _split_outside_angle_brackets(cls, value, delimiter, *, respect_parens=False, escapes=True):
        """Split on `delimiter`, ignoring occurrences inside `<...>` strings.

        With ``respect_parens`` the split also ignores anything inside a nested
        ``(...)`` group, which is what keeps a struct array's elements intact
        (spec 2.3). A backslash escapes the character after it, so ``\\>`` does
        not close a string (spec 2.2/10.1) -- unless reading it that way leaves a
        string open, in which case the backslash was content and the split is
        redone without escapes.
        """
        parts = []
        start = 0
        angle_depth = 0
        paren_depth = 0
        index = 0

        while index < len(value):
            char = value[index]
            if escapes and char == "\\" and index + 1 < len(value):
                index += 2
                continue
            if char == "<":
                angle_depth += 1
            elif char == ">" and angle_depth:
                angle_depth -= 1
            elif angle_depth == 0 and respect_parens and char == "(":
                paren_depth += 1
            elif angle_depth == 0 and respect_parens and char == ")" and paren_depth:
                paren_depth -= 1
            elif angle_depth == 0 and paren_depth == 0 and value.startswith(delimiter, index):
                parts.append(value[start:index])
                index += len(delimiter)
                start = index
                continue
            index += 1

        if escapes and angle_depth:
            return cls._split_outside_angle_brackets(value, delimiter, respect_parens=respect_parens, escapes=False)

        parts.append(value[start:])
        return parts

    @classmethod
    def parse_value(cls, val_str, size_bracket=None):
        val_str = cls._normalize_line_breaks(val_str)

        # sharp string
        if val_str.startswith("<") and val_str.endswith(">"):
            val_strs = [value for value in cls._split_outside_angle_brackets(val_str, " ") if value]

            # `<1> <2>` is a list of the strings "1" and "2", never of numbers,
            # so an all-string value skips the numeric casts made below.
            if val_strs and all(_STRING_RE.fullmatch(value) for value in val_strs):
                val_strs = [unquote_string(value) for value in val_strs]

                if len(val_strs) == 1:
                    return val_strs[0]
                return np.array(val_strs)

        # int/float
        if _SINGLE_NUMBER_RE.fullmatch(val_str):
            try:
                try:
                    value = int(val_str)
                except ValueError:
                    value = float(val_str)

                # if value is int, or float, return, tuple will be parsed as list later on
                if isinstance(value, (float, int)):
                    return value
            except (ValueError, SyntaxError):
                pass

        # list
        if val_str.startswith("(") and val_str.endswith(")"):
            val_strs = cls._split_outside_angle_brackets(val_str[1:-1], ", ", respect_parens=True)
            value = []

            for val_str in val_strs:
                value.append(cls.parse_value(val_str))

            return value

        val_strs = [value for value in cls._split_outside_angle_brackets(val_str, " ") if value]

        if len(val_strs) > 1:
            # try casting into int, or float array, if both of casts fail, it should be string array
            try:
                return np.array(val_strs).astype("int")
            except ValueError:
                pass

            try:
                return np.array(val_strs).astype("float")
            except ValueError:
                pass

            return np.array([unquote_string(value) for value in val_strs])
        if not val_strs:
            # a parameter written with no value at all, e.g. `##$ACQ_operator= `
            return ""
        return val_strs[0]

    @staticmethod
    def _normalize_line_breaks(value, *, separate_lines=False):
        # A value block ends where the next ## record begins, and it begins after
        # the `##$name=` or after a `(` or `, ` delimiter, so blanks at either end
        # are layout, not content -- unlike blanks inside it, which the wrap does
        # not touch.
        # Spec 2.2: ParaVision hard-wraps a value near column 80 by INSERTING a
        # newline; no character of the value is removed, and the wrap can fall
        # inside a <...> string or a struct tuple. Undoing it therefore means
        # deleting the newline and nothing else -- substituting a space invents
        # one that was never on disk. The wrapped line already carries the space
        # before its newline, so joining preserves the blanks inside the value.
        # TopSpin JCAMP-DX 5.0 range-sized arrays `(a..b)` wrap between tokens by
        # replacing the separating space with a newline (`255\n255`), so outside
        # `<...>` strings each line break acts as whitespace.
        if not separate_lines:
            return re.sub(r"\r?\n", "", value).strip()

        parts = []
        angle_depth = 0
        index = 0
        length = len(value)
        while index < length:
            ch = value[index]
            if ch == "<":
                angle_depth += 1
                parts.append(ch)
                index += 1
            elif ch == ">" and angle_depth:
                angle_depth -= 1
                parts.append(ch)
                index += 1
            elif ch in ("\r", "\n"):
                if ch == "\r" and index + 1 < length and value[index + 1] == "\n":
                    index += 2
                else:
                    index += 1
                if not angle_depth:
                    parts.append(" ")
            else:
                parts.append(ch)
                index += 1
        return "".join(parts).strip()

    @classmethod
    def serialize_value(cls, value, version):
        if isinstance(value, (float, np.floating)):
            val_str = cls.serialize_float(value, version)
        elif isinstance(value, (int, np.integer)):
            val_str = str(value)
        elif isinstance(value, (list, np.ndarray)):
            val_str = cls.serialize_list(value, version)
        else:
            val_str = value
        return val_str

    @classmethod
    def serialize_float(cls, value, version):
        if str(version) == "4.24":
            return f"{value:.6e}"
        return str(value)

    @classmethod
    def serialize_list(cls, value, version):
        if isinstance(value[0], (list, np.ndarray)):
            val_str = ""

            for value_ in value:
                val_str += cls.serialize_list(value_, version)
                val_str += " "

            return val_str

        val_str = "("

        for item in value:
            val_str += cls.serialize_value(item, version)
            val_str += ", "

        return val_str[:-2] + ")"

    @classmethod
    def serialize_nested_list(cls, values, version):
        val_str = ""

        for value in values:
            val_str += GenericParameter.serialize_list(value, version)
            val_str += " "

        return val_str[0:-1]

    @classmethod
    def serialize_ndarray(cls, value, version):
        return " ".join(cls.serialize_value(value_, version) for value_ in value)

    @classmethod
    def split_parallel_lists(cls, val_str):
        lst = cls._split_outside_angle_brackets(val_str, ") ")

        if len(lst) == 1:
            return lst[0]

        def restore_right_bra(string):
            if string.endswith(")"):
                return string
            return string + ")"

        for i in range(len(lst)):
            lst[i] = restore_right_bra(lst[i])

        return lst

    def _unwrap_list(self, val_str):
        marker = re.compile(r"@(\d+)\*\(")
        search_from = 0

        while match := marker.search(val_str, search_from):
            # Spec 2.2/2.3: text inside <...> is literal string content, never
            # a run-length encoding marker.
            prefix_depth = 0
            pos = 0
            while pos < match.start():
                if val_str[pos] == "\\" and pos + 1 < match.start() and val_str[pos + 1] in "<>":
                    pos += 2
                    continue
                if val_str[pos] == "<":
                    prefix_depth += 1
                elif val_str[pos] == ">" and prefix_depth:
                    prefix_depth -= 1
                pos += 1
            if prefix_depth:
                search_from = match.end()
                continue

            angle_depth = 0
            parenthesis_depth = 1
            index = match.end()

            while index < len(val_str) and parenthesis_depth:
                if val_str[index] == "<":
                    angle_depth += 1
                elif val_str[index] == ">" and angle_depth:
                    angle_depth -= 1
                elif angle_depth == 0:
                    if val_str[index] == "(":
                        parenthesis_depth += 1
                    elif val_str[index] == ")":
                        parenthesis_depth -= 1
                index += 1

            if parenthesis_depth:
                break

            value = val_str[match.end() : index - 1]
            replacement = " ".join([value] * int(match.group(1)))
            val_str = f"{val_str[: match.start()]}{replacement}{val_str[index:]}"
            search_from = match.start()

        return val_str


class HeaderParameter(Parameter):
    def __init__(self, key_str, size_str, val_str, version):
        super().__init__(key_str, size_str, val_str, version)

    @property
    def value(self):
        return self.val_str

    @value.setter
    def value(self, val_str):
        self.val_str = val_str

    @property
    def size(self):
        return None


class DataParameter(Parameter):
    def __init__(self, key_str, size_str, val_str, version):
        super().__init__(key_str, size_str, val_str, version)

    @property
    def value(self):
        val_list = [value for value in re.split(r",\s*|\s+", self.val_str.strip()) if value]
        data = [GenericParameter.parse_value(value) for value in val_list]
        return np.reshape(data, (-1, 2))

    @value.setter
    def value(self, value):
        values = np.asarray(value).reshape(-1)
        if values.size % 2:
            raise ValueError("XY data requires an even number of values")

        self.val_str = "\n".join(f"{values[index]:.6e}, {values[index + 1]:.6e}" for index in range(0, values.size, 2))

    @property
    def size(self):
        return self.size_str[1:-1]

    @size.setter
    def size(self, value):
        self.size_str = f"({value})"


class JCAMPDX:
    """Representation of a single jcamp-dx file.

    It's main component is a dictionary of parameters.

    **Example:**

    .. highlight:: python
    .. code-block:: python

        from bruker.jcampdx import JCAMPDX

        visu_pars = JCAMPDX("path/visu_pars")
        size = visu_pars.get_value("VisuCoreSize")

    """

    def __init__(self, path, load=None, **kwargs):
        """JCAMPDX constructor

        JCAMPDX object is constructed by passing a path to a valid jcamp-dx file. It is possible to construct an
        empty object.
        """
        if load is None:
            load = True

        # If path is directory
        self.path = as_path(path)
        self._version = None

        if self.path.is_dir():
            raise InvalidJcampdxFile(path)

        self.params = {}

        self.unload()

        if load:
            self.load()
        else:
            JCAMPDX.verify_version(self.version)

    @property
    def type(self):
        return self.path.name

    def __str__(self, file=None):
        if self.params == {}:
            return self.type

        jcampdx_serial = ""

        for param in self.params.values():
            jcampdx_serial += f"{JCAMPDX.wrap_lines(str(param))}\n"

        tail = [*getattr(self, "_end_comments", []), "##END=", *getattr(self, "_trailing_comments", [])]
        return jcampdx_serial + "\n".join(tail)

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.unload()

    def __add__(self, other):
        self.params.update(other.params)
        return self

    def __getitem__(self, key):
        return self.params[key]

    def __iter__(self):
        return iter(self.params)

    def __len__(self):
        return len(self.params)

    def __contains__(self, item):
        return item in self.params

    def __delitem__(self, key):
        del self.params[key]

    def load(self):
        self.load_parameters()

    def load_parameters(self):
        self.params, self._end_comments, self._trailing_comments = JCAMPDX.read_jcampdx(self.path, with_comments=True)

    def unload(self):
        self.params = {}
        self._end_comments = []
        self._trailing_comments = []

    def to_dict(self):
        parameters = {}

        for param in self.params.items():
            parameters[param[0]] = param[1].to_dict()

        return parameters

    def to_json(self, path=None):
        """
        Save properties to JSON file.

        :param path: *str* path to a resulting report file
        :param names: *list* names of properties to be exported
        """
        if path:
            with open(path, "w") as json_file:
                json.dump(self.to_dict(), json_file, indent=4)
        else:
            return json.dumps(self.to_dict(), indent=4)
        return None

    @property
    def version(self):
        if self._version is not None:
            return self._version

        for key in ("JCAMPDX", "JCAMP-DX"):
            if key in self.params:
                return self.parse_version(self.params[key].value)

        try:
            with self.path.open("r", encoding=ENCODING) as f:
                version = self._detect_version(f)
        except (UnicodeDecodeError, OSError) as e:
            raise InvalidJcampdxFile from e

        if version is not None:
            return version
        raise InvalidJcampdxFile(self.path)

    @version.setter
    def version(self, value):
        self.verify_version(value)
        self._version = value

    def keys(self):
        return self.params.keys()

    """
    PUBLIC INTERFACE
    """

    def get_parameters(self):
        return self.params

    def get_parameter(self, key):
        return self.params[key]

    def set_parameter(self, key, value):
        self.params[key] = value

    def get_value(self, key, default=None):
        """Value of parameter `key`, or `default` when it is absent.

        Which parameters a file carries is ParaVision-version dependent, so a
        caller that tolerates an absent key would otherwise have to wrap every
        read in ``try``/``except KeyError``.
        """
        parameter = self.params.get(key)
        return default if parameter is None else parameter.value

    def get_list(self, key):
        """Idea is to ensure, that a parameter will be a list even if parameter only contains one entry"""
        value = self.get_value(key)
        if isinstance(value, list):
            return value
        if isinstance(value, np.ndarray):
            return list(value)
        return [
            value,
        ]

    def get_nested_list(self, key):
        value = self.get_value(key)
        if not isinstance(value, list):
            value = [
                value,
            ]

        if not isinstance(value[0], list):
            value = [
                value,
            ]

        return value

    def set_nested_list(self, key, value):
        self.params[key].value = value

    def get_int(self, key):
        return int(self.get_value(key))

    def set_int(self, key, value):
        self.params[key].value = value

    def get_float(self, key):
        return float(self.get_value(key))

    def get_tuple(self, key):
        value = self.get_value(key)

        if isinstance(value, (int, float)):
            return (value,)
        return tuple(value)

    def get_array(self, key, dtype=None, shape=(-1,), order="C"):
        parameter = self.get_parameter(key)
        value = parameter.value
        size = parameter.size

        value = np.atleast_1d(value)

        if dtype is not None:
            value = value.astype(dtype)

        # user did not specify shape, try to get the size_bracket
        if shape == (-1,) and isinstance(size, tuple):
            shape = size

        return np.reshape(value, shape, order=order)

    def set_array(self, key, value, file=None, order="C"):
        self.get_parameter(key, file)

        value = np.reshape(value, (-1,), order=order)
        self.__setattr__(key, value.tolist())

    def get_str(self, key, strip_sharp=None):
        if strip_sharp is None:
            strip_sharp = True

        value = str(self.get_value(key))

        if strip_sharp and value.startswith("<") and value.endswith(">"):
            value = value[1:-1]

        return value

    @classmethod
    def verify_version(cls, version):
        if isinstance(version, str):
            version = cls.parse_version(version)
        if version not in SUPPORTED_VERSIONS:
            raise JcampdxVersionError(version)

    @staticmethod
    def parse_version(value):
        """The version number out of a ``##JCAMP-DX=`` record's value.

        Spec 2.1: ``$$`` starts a JCAMP-DX comment, and ParaVision writes one on
        this very record -- a real `spnam1` carries
        ``##JCAMP-DX= 5.00 $$ BRUKER JCAMP library (alpha version)``.  Bruker also
        appends a bare library identification (``5.00 Bruker JCAMP library``).
        Neither is part of the version, so take the first token and leave the rest
        as what it is: a comment.
        """
        return str(value).split("$$", 1)[0].strip().split(maxsplit=1)[0] if str(value).strip() else ""

    @classmethod
    def _detect_version(cls, lines):
        for index, line in enumerate(lines):
            if index >= 10:
                break
            if line.startswith(("##JCAMPDX=", "##JCAMP-DX=")):
                return cls.parse_version(line.split("=", 1)[1])
        return None

    @classmethod
    def load_parameter(cls, path, key):
        with open(path, encoding=ENCODING) as f:
            try:
                content = f.read()
            except (UnicodeDecodeError, OSError) as e:
                raise InvalidJcampdxFile(path) from e

        match = re.search(
            rf"^##\$?{re.escape(key)}=.*?(?=^##|\Z)",
            content,
            flags=re.MULTILINE | re.DOTALL,
        )

        if match is None:
            raise ParameterNotFound(key, path)

        cleaned_lines = []
        angle_depth = 0
        for raw_line in match.group().splitlines(keepends=True):
            if raw_line.lstrip().startswith("$$") and not angle_depth:
                continue
            angle_depth += raw_line.count("<") - raw_line.count(">")
            angle_depth = max(angle_depth, 0)
            cleaned_lines.append(raw_line)

        line = "".join(cleaned_lines).rstrip("\r\n")
        key, parameter = JCAMPDX.handle_jcampdx_line(line, None)

        return key, parameter

    @classmethod
    def read_jcampdx(cls, path, *, with_comments=False):
        """Parse `path` into a dict of parameters.

        With ``with_comments=True`` the comment records that belong to no
        parameter are returned as well, as
        ``(params, comments_before_end, comments_after_end)``, so that writing
        the file back reproduces them.
        """
        path = as_path(path)

        params = {}

        try:
            with path.open(encoding=ENCODING) as f:
                content = f.read()
        except FileNotFoundError:
            # a caller distinguishes "not there" from "not readable": an optional
            # parameter file is allowed to be absent
            raise
        except UnicodeDecodeError as e:
            raise JcampdxFileError(f"file {path} is not {ENCODING} text") from e
        except OSError as e:
            raise JcampdxFileError(f"file {path} could not be read") from e

        comments_by_parameter = []
        pending_comments = []
        end_comments = []
        trailing_comments = []
        content_without_comments = []
        seen_end = False
        angle_depth = 0
        for line in content.splitlines(keepends=True):
            if line.lstrip().startswith("$$") and not angle_depth:
                # Spec 2.1: a $$ line is a comment record of its own. The ones
                # around ##END= -- the last @vis block and the "File finished by
                # PARX" trailer -- belong to no parameter, so they are kept
                # separately rather than dropped.
                (trailing_comments if seen_end else pending_comments).append(line.rstrip("\r\n"))
                continue
            if line.startswith("##"):
                if line.startswith("##END=") or line.rstrip("\r\n").rstrip() == "##END":
                    seen_end = True
                    end_comments = pending_comments
                    pending_comments = []
                    continue
                comments_by_parameter.append(pending_comments)
                pending_comments = []
            # spec 2.2: the text inside <...> is free-form and may start a line
            # with `$$`, which is then data rather than a comment
            angle_depth += line.count("<") - line.count(">")
            angle_depth = max(angle_depth, 0)
            content_without_comments.append(line)
        content = "".join(content_without_comments)

        # split into individual entries; ##END / ##END= markers were already
        # filtered above so parameters after ##END= stay aligned with comments
        content = _PARAMETER_RE.split(content)[1:]

        # strip trailing EOL
        content = [_TRAILING_EOL_RE.sub("", x) for x in content]

        version = cls._detect_version(content_without_comments)
        if version is None:
            raise JcampdxFileError(f"file {path} is not a JCAMP-DX file")

        cls.verify_version(version)

        for index, line in enumerate(content):
            # Restore the ##
            key, parameter = JCAMPDX.handle_jcampdx_line(f"##{line}", version)
            parameter.comments_before = comments_by_parameter[index]
            params[key] = parameter

        if with_comments:
            return params, end_comments, trailing_comments
        return params

    @classmethod
    def handle_jcampdx_line(cls, line, version):
        key_str, size_str, val_str = cls.divide_jcampdx_line(line)

        if _DATA_LABEL_RE.search(line):
            parameter = DataParameter(key_str, size_str, val_str, version)
        elif _HEADER_RE.search(key_str):
            parameter = HeaderParameter(key_str, size_str, val_str, version)
        else:
            parameter = GenericParameter(key_str, size_str, val_str, version)

        return parameter.key, parameter

    @classmethod
    def divide_jcampdx_line(cls, line):
        key_str, val_str = cls.split_key_value_pair(line)
        val_str, siz_str = cls.strip_size_bracket(val_str)
        return key_str, siz_str, val_str

    @classmethod
    def split_key_value_pair(cls, line):
        # ASSUMPTION the first occurrence of = in jcampdx line divides key and value pair
        # example:
        match = re.search(GRAMMAR["EQUAL_SIGN"], line)
        if match is None:
            raise InvalidJcampdxFile(f"JCAMP-DX record without '=': {line[:60]!r}")
        key = line[0 : match.start()]
        val_str = line[match.end() :].lstrip()
        return key, val_str

    @classmethod
    def strip_size_bracket(cls, val_str):
        """Strip size bracket if it's found in value string.

        Examples of strings with size bracket:
        '( 2 ) Spatial Spatial'
        '( 1, 20 ) <>'

        :param val_str: value string
        :return value: value string without bracket in case, size bracket is found, otherwise returns unmodified val_str
        :return size: size bracket str
        """
        match = re.search(GRAMMAR["SIZE_BRACKET"], val_str)

        if match is None:
            return val_str, ""
        size_bracket = val_str[match.start() : match.end()]
        val_str = val_str[match.end() :].lstrip()

        return val_str, size_bracket

    @classmethod
    def wrap_lines(cls, line):
        """Hard-wrap a record the way ParaVision does: by inserting newlines.

        Splitting on whitespace and rebuilding, as this used to do, deletes the
        character it breaks at and collapses runs of blanks, so the value read
        back differs from the one written (spec 2.2). Wrapping a ``$$`` line is
        worse still: its tail no longer starts with ``$$``, so on re-read it is
        parsed as value data of the preceding parameter (spec 2.1).
        """
        line_wraps = []

        for physical_line in line.split("\n"):
            if physical_line.lstrip().startswith("$$"):
                line_wraps.append(physical_line)
                continue

            rest = physical_line
            while len(rest) > MAX_LINE_LEN:
                cut = rest.rfind(" ", 1, MAX_LINE_LEN)
                # Keep the space on the left-hand line: the wrap inserts a
                # newline, it does not consume the character it breaks at.
                cut = MAX_LINE_LEN if cut <= 0 else cut + 1
                line_wraps.append(rest[:cut])
                rest = rest[cut:]
            line_wraps.append(rest)

        return "\n".join(line_wraps)

    def write(self, path):
        """
        Write JCAMP-DX object into file
        :param path:
        :return:
        """
        with Path(path).open("w", encoding=ENCODING) as f:
            f.write(f"{self!s}\n")
