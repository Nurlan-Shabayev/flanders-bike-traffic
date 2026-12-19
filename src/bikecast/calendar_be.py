"""Belgian public holidays and Flemish school holidays.

Everything here is derived from the date alone, so the app can fill it in
automatically instead of asking the user.
"""

from __future__ import annotations

from functools import lru_cache

import holidays
import pandas as pd

# Flemish school holidays (start, end inclusive, type), from the Flemish Ministry of Education
SCHOOL_HOLIDAYS = [
    ("2018-12-24", "2019-01-06", "christmas"),
    ("2019-03-04", "2019-03-10", "spring"),
    ("2019-04-08", "2019-04-22", "easter"),
    ("2019-07-01", "2019-08-31", "summer"),
    ("2019-10-28", "2019-11-03", "autumn"),
    ("2019-12-23", "2020-01-05", "christmas"),
    ("2020-02-24", "2020-03-01", "spring"),
    ("2020-04-06", "2020-04-19", "easter"),
    ("2020-07-01", "2020-08-31", "summer"),
    ("2020-11-02", "2020-11-08", "autumn"),
    ("2020-12-21", "2021-01-03", "christmas"),
    ("2021-02-15", "2021-02-21", "spring"),
    ("2021-04-05", "2021-04-18", "easter"),
    ("2021-07-01", "2021-08-31", "summer"),
    ("2021-11-01", "2021-11-07", "autumn"),
    ("2021-12-27", "2022-01-09", "christmas"),
    ("2022-02-28", "2022-03-06", "spring"),
    ("2022-04-04", "2022-04-18", "easter"),
    ("2022-07-01", "2022-08-31", "summer"),
    ("2022-10-31", "2022-11-06", "autumn"),
    ("2022-12-26", "2023-01-08", "christmas"),
    ("2023-02-20", "2023-02-26", "spring"),
    ("2023-04-03", "2023-04-16", "easter"),
    ("2023-07-01", "2023-08-31", "summer"),
    ("2023-10-30", "2023-11-05", "autumn"),
    ("2023-12-25", "2024-01-07", "christmas"),
    ("2024-02-12", "2024-02-18", "spring"),
    ("2024-04-01", "2024-04-14", "easter"),
    ("2024-07-01", "2024-08-31", "summer"),
    ("2024-10-28", "2024-11-03", "autumn"),
    ("2024-12-23", "2025-01-05", "christmas"),
    ("2025-03-03", "2025-03-09", "spring"),
    ("2025-04-07", "2025-04-21", "easter"),
    ("2025-07-01", "2025-08-31", "summer"),
    ("2025-10-27", "2025-11-02", "autumn"),
    ("2025-12-22", "2026-01-04", "christmas"),
    ("2026-02-16", "2026-02-22", "spring"),
    ("2026-04-06", "2026-04-19", "easter"),
    ("2026-07-01", "2026-08-31", "summer"),
    ("2026-11-02", "2026-11-08", "autumn"),
    ("2026-12-21", "2027-01-03", "christmas"),
]

HOLIDAY_TYPES = ["none", "christmas", "spring", "easter", "summer", "autumn"]


@lru_cache(maxsize=1)
def _holiday_lookup() -> pd.Series:
    """Map every school-holiday date to its holiday type."""
    parts = [
        pd.Series(kind, index=pd.date_range(start, end, freq="D"))
        for start, end, kind in SCHOOL_HOLIDAYS
    ]
    return pd.concat(parts)


def school_holiday_type(days: pd.Series) -> pd.Series:
    """Return the school-holiday type for each date ("none" outside holidays)."""
    days = pd.to_datetime(days).dt.normalize()
    return days.map(_holiday_lookup()).fillna("none").astype(str)


def is_public_holiday(days: pd.Series) -> pd.Series:
    days = pd.to_datetime(days).dt.normalize()
    years = sorted(days.dt.year.unique().tolist())
    be = holidays.Belgium(years=years)
    return days.dt.date.map(lambda d: int(d in be)).astype("int8")
