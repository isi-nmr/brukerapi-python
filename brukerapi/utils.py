import datetime
import re

import numpy as np

_UTC = datetime.timezone.utc  # noqa: UP017 - datetime.UTC requires Python 3.11

_PV_MONTHS = {
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "may": 5,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_LEGACY_PVTIME_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})\s+(\d{1,2})\s+([A-Za-z]{3})\s+(\d{4})$")
_ISO_PVTIME_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:[.,](\d+))?(Z|[+-]\d{2}:?\d{2})?$")


def parse_pvtime(value):
    """Parse a ParaVision timestamp in legacy string, ISO-8601 ``pvtime_t``, or struct form (spec 2.2/7.1).

    Accepted representations:
    - Legacy string: ``HH:MM:SS DD Mon YYYY`` (locale-independent English month names)
    - ISO-8601 ``pvtime_t`` string: ``YYYY-MM-DDTHH:MM:SS,zzz±HHMM`` (fractional seconds / tz optional)
    - ``pvtime_t`` struct: ``(seconds, milliseconds, tzMinutes)``
    - Legacy integer: Unix seconds in UTC (PV5.1 ``ACQ_abs_time``)
    """
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        try:
            return datetime.datetime.fromtimestamp(int(value), tz=_UTC)
        except (OverflowError, OSError) as exc:
            raise ValueError(f"ParaVision epoch timestamp is out of range: {value!r}") from exc

    if isinstance(value, (list, tuple, np.ndarray)):
        items = list(np.atleast_1d(value).reshape(-1))
        if len(items) == 1 and isinstance(items[0], str):
            value = items[0]
        elif len(items) == 3:
            seconds, milliseconds, tz_minutes = int(items[0]), int(items[1]), int(items[2])
            tz = datetime.timezone(datetime.timedelta(minutes=tz_minutes))
            return datetime.datetime.fromtimestamp(seconds, tz=tz) + datetime.timedelta(milliseconds=milliseconds)
        else:
            raise ValueError(f"Unsupported ParaVision timestamp struct: {value!r}")

    if isinstance(value, str):
        text = value.strip().strip("<>").strip()
        iso_match = _ISO_PVTIME_RE.match(text)
        if iso_match:
            year, month, day, hour, minute, second = (int(iso_match.group(i)) for i in range(1, 7))
            frac = iso_match.group(7)
            microsecond = int(frac[:6].ljust(6, "0")) if frac else 0
            tz_str = iso_match.group(8)
            if tz_str is None:
                tz = None
            elif tz_str == "Z":
                tz = _UTC
            else:
                compact = tz_str.replace(":", "")
                sign = -1 if compact[0] == "-" else 1
                tz_offset = sign * (int(compact[1:3]) * 60 + int(compact[3:5]))
                tz = datetime.timezone(datetime.timedelta(minutes=tz_offset))
            return datetime.datetime(year, month, day, hour, minute, second, microsecond, tzinfo=tz)

        legacy_match = _LEGACY_PVTIME_RE.match(text)
        if legacy_match:
            hour, minute, second, day, month_name, year = legacy_match.groups()
            month = _PV_MONTHS.get(month_name.lower())
            if month is not None:
                return datetime.datetime(int(year), month, int(day), int(hour), int(minute), int(second))

    raise ValueError(f"Unsupported ParaVision timestamp: {value!r}")


# Spec 8: DATTYPE is the legacy d3proc word type, written as the symbol rather
# than the ordinal. `#define ip_float ip_int` means it cannot express float
# data, so RECO_wordtype/VisuCoreWordType are always preferable.
DATTYPE_WORD_TYPES = {
    "ip_byte": "int8",
    "1": "int8",
    "ip_u_byte": "uint8",
    "2": "uint8",
    "ip_short": "int16",
    "3": "int16",
    "ip_u_short": "uint16",
    "4": "uint16",
    "ip_int": "int32",
    "5": "int32",
    "ip_u_int": "uint32",
    "6": "uint32",
}


def transposed_size(size, transposition):
    """`size` with the exchange recorded by a transposition parameter applied.

    Spec 6.9: the values are 1-based direction numbers, so `v` exchanges axes
    `v-1` and `v`, and `v == len(size)` exchanges the first and the last. For
    two dimensions both `1` and `2` therefore mean the same exchange.
    """
    size = tuple(int(length) for length in np.atleast_1d(size))
    value = int(np.atleast_1d(transposition).reshape(-1)[0])
    if not value or len(size) < 2:
        return size

    first, second = (0, len(size) - 1) if value >= len(size) else (value - 1, value)
    swapped = list(size)
    swapped[first], swapped[second] = swapped[second], swapped[first]
    return tuple(swapped)


def index_to_slice(index, data_shape, dim_index):
    out = []

    if isinstance(index, range):
        index = slice(index.start, index.stop)

    for i in range(len(data_shape)):
        if i != dim_index:
            out.append(slice(0, data_shape[i]))
        else:
            out.append(index)

    return tuple(out)


def simple_measurement(dataset):
    if dataset.encoded_dim == 1:
        axes = (0,)
    elif dataset.encoded_dim == 2:
        axes = (0, 1)
    elif dataset.encoded_dim == 3:
        axes = (0, 1, 2)
    else:
        raise ValueError("Simple measurement supports one to three encoded dimensions")

    return np.fft.fftshift(np.fft.fft2(dataset.data, axes=axes), axes=axes)


def simple_reconstruction(dataset, **kwargs):
    """
    Simple Fourier reconstruction
    :return: image
    """
    if dataset.encoded_dim == 1:
        axes = (0,)
    elif dataset.encoded_dim == 2:
        axes = (0, 1)
    elif dataset.encoded_dim == 3:
        axes = (0, 1, 2)
    else:
        raise ValueError("Simple reconstruction supports one to three encoded dimensions")

    data = np.fft.fftshift(np.fft.ifft2(dataset.data, axes=axes), axes=axes)

    if kwargs.get("COMBINE_CHANNELS") is True:
        return combine_channels(dataset, data=data)
    return data


def combine_channels(dataset, data=None):
    if data is None:
        data = dataset.data

    if "channel" not in dataset.dim_type:
        return data

    channel_dim = dataset.dim_type.index("channel")
    return np.sqrt(np.sum(np.abs(data) ** 2, axis=channel_dim, keepdims=True))
