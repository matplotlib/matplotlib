import datetime
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Final, TypeAlias, overload

from dateutil.relativedelta import relativedelta
from dateutil.rrule import (
    DAILY,
    FR,
    HOURLY,
    MINUTELY,
    MO,
    MONTHLY,
    SA,
    SECONDLY,
    SU,
    TH,
    TU,
    WE,
    WEEKLY,
    YEARLY,
    rrule,
    weekday,
)

import numpy as np
import numpy.typing as npt

from matplotlib import ticker, units
from matplotlib.axis import Axis

__all__ = (
    "datestr2num",
    "date2num",
    "num2date",
    "num2timedelta",
    "drange",
    "set_epoch",
    "get_epoch",
    "DateFormatter",
    "ConciseDateFormatter",
    "AutoDateFormatter",
    "DateLocator",
    "RRuleLocator",
    "AutoDateLocator",
    "YearLocator",
    "MonthLocator",
    "WeekdayLocator",
    "DayLocator",
    "HourLocator",
    "MinuteLocator",
    "SecondLocator",
    "MicrosecondLocator",
    "rrule",
    "MO",
    "TU",
    "WE",
    "TH",
    "FR",
    "SA",
    "SU",
    "YEARLY",
    "MONTHLY",
    "WEEKLY",
    "DAILY",
    "HOURLY",
    "MINUTELY",
    "SECONDLY",
    "MICROSECONDLY",
    "relativedelta",
    "DateConverter",
    "ConciseDateConverter",
    "rrulewrapper",
)

_TZ: TypeAlias = str | datetime.tzinfo

UTC: datetime.timezone

EPOCH_OFFSET: float
MICROSECONDLY: Final = 7
HOURS_PER_DAY: float
MIN_PER_HOUR: float
SEC_PER_MIN: float
MONTHS_PER_YEAR: float
DAYS_PER_WEEK: float
DAYS_PER_MONTH: float
DAYS_PER_YEAR: float
MINUTES_PER_DAY: float
SEC_PER_HOUR: float
SEC_PER_DAY: float
SEC_PER_WEEK: float
MUSECONDS_PER_DAY: float

MONDAY: weekday
TUESDAY: weekday
WEDNESDAY: weekday
THURSDAY: weekday
FRIDAY: weekday
SATURDAY: weekday
SUNDAY: weekday
WEEKDAYS: tuple[weekday, weekday, weekday, weekday, weekday, weekday, weekday]

def _get_tzinfo(tz: _TZ | None = None) -> datetime.tzinfo: ...
def _reset_epoch_test_example() -> None: ...
def set_epoch(epoch: str) -> None: ...
def get_epoch() -> str: ...
def _dt64_to_ordinalf(d: npt.NDArray[np.datetime64]) -> npt.NDArray[np.floating]: ...
def _from_ordinalf(x: float, tz: _TZ | None = None) -> datetime.datetime: ...
# Ideally str | Sequence[str] would get an override, but because a str is a valid Sequence[str],
# it's not possible to distinguish between them in the type system
# See https://github.com/python/typing/issues/256
def datestr2num(d: str | Sequence[str] | npt.NDArray[np.str_], default: datetime.datetime | None = None) -> float | npt.NDArray[np.floating]: ...

@overload
def date2num(d: datetime.date | np.datetime64) -> float: ...
@overload
def date2num(d: Sequence[datetime.date] | Sequence[np.datetime64] | npt.NDArray[Any]) -> npt.NDArray[np.floating]: ...

@overload
def num2date(x: float, tz: _TZ | None = None) -> datetime.datetime: ...
@overload
def num2date(x: Sequence[float] | npt.NDArray[Any], tz: _TZ | None = None) -> list[datetime.datetime]: ...

@overload
def num2timedelta(x: float) -> datetime.timedelta: ...
@overload
def num2timedelta(x: Sequence[float] | npt.NDArray[Any]) -> list[datetime.timedelta]: ...

def drange(dstart: datetime.datetime, dend: datetime.datetime, delta: datetime.timedelta) -> npt.NDArray[np.floating]: ...
def _wrap_in_tex(text: str) -> str: ...

class DateFormatter(ticker.Formatter):
    tz: datetime.tzinfo
    fmt: str
    def __init__(self, fmt: str, tz: _TZ | None = None, *, usetex: bool | None = None) -> None: ...
    def set_tzinfo(self, tz: _TZ | None) -> None: ...

class ConciseDateFormatter(ticker.Formatter):
    defaultfmt: str
    formats: Sequence[str]
    zero_formats: Sequence[str]
    offset_formats: Sequence[str]
    show_offset: bool
    @property
    def offset_string(self) -> str: ...
    def __init__(
        self,
        locator: ticker.Locator,
        tz: _TZ | None = None,
        formats: Sequence[str] | None = None,
        offset_formats: Sequence[str] | None = None,
        zero_formats: Sequence[str] | None = None,
        show_offset: bool = True,
        *,
        usetex: bool | None = None,
    ) -> None: ...

class AutoDateFormatter(ticker.Formatter):
    defaultfmt: str
    # The callables are always called with (x, pos).
    scaled: dict[float, str | Callable[[float, int | None], str]]
    def __init__(
        self,
        locator: ticker.Locator,
        tz: _TZ | None = None,
        defaultfmt: str = "%Y-%m-%d",
        *,
        usetex: bool | None = None,
    ) -> None: ...

class rrulewrapper:
    def __init__(self, freq: int, tzinfo: datetime.tzinfo | None = None, **kwargs: Any) -> None: ...
    def set(self, **kwargs: Any) -> None: ...
    # Forwards to the wrapped dateutil.rrule.rrule.
    def __getattr__(self, name: str) -> Any: ...

class DateLocator(ticker.Locator):
    hms0d: dict[str, int]
    tz: datetime.tzinfo
    def __init__(self, tz: _TZ | None = None) -> None: ...
    def set_tzinfo(self, tz: _TZ | None) -> None: ...
    def datalim_to_dt(self) -> tuple[datetime.datetime, datetime.datetime]: ...
    def viewlim_to_dt(self) -> tuple[datetime.datetime, datetime.datetime]: ...
    def nonsingular(self, vmin: float, vmax: float) -> tuple[float, float]: ...

# In contrast to the base class, the tick_values() methods below take datetimes.

class RRuleLocator(DateLocator):
    rule: rrulewrapper
    def __init__(self, o: rrulewrapper, tz: _TZ | None = None) -> None: ...
    def tick_values(self, vmin: datetime.datetime, vmax: datetime.datetime) -> Sequence[float]: ...  # type: ignore[override]
    @staticmethod
    def get_unit_generic(freq: int) -> float: ...

class AutoDateLocator(DateLocator):
    minticks: int
    maxticks: dict[int, int]
    interval_multiples: bool
    intervald: dict[int, Sequence[int]]
    def __init__(
        self,
        tz: _TZ | None = None,
        minticks: int = 5,
        maxticks: int | dict[int, int] | None = None,
        interval_multiples: bool = True,
    ) -> None: ...
    def tick_values(self, vmin: datetime.datetime, vmax: datetime.datetime) -> Sequence[float]: ...  # type: ignore[override]
    def get_locator(self, dmin: datetime.datetime, dmax: datetime.datetime) -> DateLocator: ...

class YearLocator(RRuleLocator):
    base: ticker._Edge_integer
    def __init__(self, base: int = 1, month: int = 1, day: int = 1, tz: _TZ | None = None) -> None: ...

class MonthLocator(RRuleLocator):
    def __init__(
        self,
        bymonth: int | Iterable[int] | None = None,
        bymonthday: int | Iterable[int] = 1,
        interval: int = 1,
        tz: _TZ | None = None,
    ) -> None: ...

class WeekdayLocator(RRuleLocator):
    def __init__(
        self,
        byweekday: int | weekday | Iterable[int | weekday] = 1,
        interval: int = 1,
        tz: _TZ | None = None,
    ) -> None: ...

class DayLocator(RRuleLocator):
    def __init__(
        self,
        bymonthday: int | Iterable[int] | None = None,
        interval: int = 1,
        tz: _TZ | None = None,
    ) -> None: ...

class HourLocator(RRuleLocator):
    def __init__(
        self,
        byhour: int | Iterable[int] | None = None,
        interval: int = 1,
        tz: _TZ | None = None,
    ) -> None: ...

class MinuteLocator(RRuleLocator):
    def __init__(
        self,
        byminute: int | Iterable[int] | None = None,
        interval: int = 1,
        tz: _TZ | None = None,
    ) -> None: ...

class SecondLocator(RRuleLocator):
    def __init__(
        self,
        bysecond: int | Iterable[int] | None = None,
        interval: int = 1,
        tz: _TZ | None = None,
    ) -> None: ...

class MicrosecondLocator(DateLocator):
    def __init__(self, interval: int = 1, tz: _TZ | None = None) -> None: ...
    def tick_values(self, vmin: datetime.datetime, vmax: datetime.datetime) -> Sequence[float]: ...  # type: ignore[override]

class DateConverter(units.ConversionInterface):
    def __init__(self, *, interval_multiples: bool = True) -> None: ...
    def axisinfo(self, unit: datetime.tzinfo | None, axis: Axis | None) -> units.AxisInfo: ...  # type: ignore[override]
    @staticmethod
    def convert(value: Any, unit: Any, axis: Any) -> float | npt.NDArray[np.floating]: ...
    @staticmethod
    def default_units(x: Any, axis: Any) -> datetime.tzinfo | None: ...

class ConciseDateConverter(DateConverter):
    def __init__(
        self,
        formats: Sequence[str] | None = None,
        zero_formats: Sequence[str] | None = None,
        offset_formats: Sequence[str] | None = None,
        show_offset: bool = True,
        *,
        interval_multiples: bool = True,
    ) -> None: ...
