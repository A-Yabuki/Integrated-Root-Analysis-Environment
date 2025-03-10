from __future__ import annotations
import datetime as dt
import time
import numbers


# Unix time 0
_POSIX_DATETIME_MIN = dt.datetime(year=1970, month=1, day=1, tzinfo=dt.UTC)

_STD_OFFSET = dt.timedelta(seconds=-time.timezone)
if time.daylight:
    # if Daylight Saving Time (DST) is valid,
    _DST_OFFSET = dt.timedelta(seconds=-time.altzone)
else:
    _DST_OFFSET = _STD_OFFSET

# time difference between dst and standard
_DST_DIFF = _DST_OFFSET - _STD_OFFSET


def is_aware(t: dt.time | dt.datetime) -> bool:
    """
    check given datetime is timezone-aware or not.
    Parameters
    ----------
    t: dt.time | dt.datetime
        dt.time or dt.datetime object.

    Returns
    -------
    is_aware : bool
        given datetime is timezone-aware or not.
    """
    return (t.tzinfo is not None) and (t.tzinfo.utcoffset(t) is not None)


def is_dst(t: dt.datetime):
    """
    Check whether given datetime is daylight saving time.
    Parameters
    ----------
    t: dt.datetime
        dt.time or dt.datetime object.

    Returns
    -------
    is_dst
        t is dst or not
    """
    tmp = (t.year, t.month, t.day, t.hour, t.minute, t.second, t.weekday(), 0, 0)
    stamp = time.mktime(tmp)
    lt = time.localtime(stamp)
    return lt.tm_isdst > 0



def utcequal(t1: dt.time | dt.datetime, t2: dt.time | dt.datetime) -> bool:
    """
    Evaluate whether given times are equal, compensating for time zone differences.
    Parameters
    ----------
    t1, t2: dt.time | dt.datetime
        dt.time or dt.datetime object.

    Returns
    -------
    is_equal : bool
        given datetime expresses same time.
    """
    return t1.astimezone(dt.UTC) == t2.astimezone(dt.UTC)


def to_posix_timestamp(t: dt.datetime) -> float:
    """
    Convert given datetime to a posix timestamp.
    Parameters
    ----------
    t: dt.datetime
        dt.time or dt.datetime object.

    Returns
    -------
    posix_timestamp : float
        total seconds since 1970/01/01 00:00:00
    """
    return (t.astimezone(tz=dt.UTC) - _POSIX_DATETIME_MIN) / dt.timedelta(seconds=1)


class UnixTime:
    # System max unix time
    _POSIX_DATETIME_SYSTEM_MAX = dt.datetime(year=3000, month=1, day=1, tzinfo=dt.UTC)
    _MIN = to_posix_timestamp(_POSIX_DATETIME_MIN)
    _MAX = to_posix_timestamp(_POSIX_DATETIME_SYSTEM_MAX)

    def __init__(self, t: UnixTime | numbers.Real | dt.datetime) -> None:
        """
        UnixTime

        Parameters
        ----------
        t : UnixTime | numbers.Real | dt.datetime
            Posix Timestamp or general datetime object.
        """
        self._sec: float = 0
        if isinstance(t, UnixTime):
            self._sec = t._sec

        elif isinstance(t, numbers.Real):
            sec = float(t)
            if sec < 0:
                raise ValueError(
                    f"Argument 't' must not be negative, but {sec} was given.")

            self._sec = sec

        elif isinstance(t, dt.datetime):
            self._sec = to_posix_timestamp(t)

        else:
            raise TypeError(f"Argument 't' must be of type 'numbers.Real', 'datetime.datetime' or 'UnixTime'")

    def __str__(self) -> str:
        return time.ctime(self._sec)

    def __add__(self, other: UnixTime | numbers.Real | dt.datetime) -> UnixTime:
        tmp = UnixTime(other)
        return UnixTime(self._sec + tmp._sec)

    def __iadd__(self, other: UnixTime | numbers.Real | dt.datetime) -> None:
        tmp = UnixTime(other)
        self._sec += tmp._sec

    def __sub__(self, other: UnixTime | numbers.Real | dt.datetime) -> UnixTime:
        tmp = UnixTime(other)
        return UnixTime(self._sec - tmp._sec)

    def __isub__(self, other: UnixTime | numbers.Real | dt.datetime) -> None:
        tmp = UnixTime(other)
        self._sec -= tmp._sec

    def __eq__(self, other: UnixTime | numbers.Real | dt.datetime) -> bool:
        tmp = UnixTime(other)
        return self._sec == tmp._sec

    @classmethod
    def min(cls) -> UnixTime:
        return UnixTime(cls._MIN)

    @classmethod
    def max(cls) -> UnixTime:
        return UnixTime(cls._MAX)

    @classmethod
    def now(cls) -> UnixTime:
        return UnixTime(dt.datetime.now())

    def datetime(self, timezone: dt.timezone | None = None):
        return dt.datetime.fromtimestamp(self._sec, tz=timezone)
