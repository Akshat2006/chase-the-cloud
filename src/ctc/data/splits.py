"""Date-based train/val/test/case splits with exclusions and a leakage check.

Dates are inclusive UTC calendar days. A sample window (context + leads) belongs to a split only
if *every* frame lies inside that split, so windows straddling a boundary are dropped.
"""
from __future__ import annotations

import datetime as dt
from itertools import combinations

Interval = tuple[dt.date, dt.date]


def _d(s) -> dt.date:
    return s if isinstance(s, dt.date) else dt.date.fromisoformat(str(s))


def _subtract(iv: Interval, ex: Interval) -> list[Interval]:
    a, b = iv
    c, d = ex
    if d < a or c > b:
        return [iv]
    out = []
    if c > a:
        out.append((a, c - dt.timedelta(days=1)))
    if d < b:
        out.append((d + dt.timedelta(days=1), b))
    return out


def load_splits(cfg: dict) -> dict[str, list[Interval]]:
    out = {}
    for name, spec in cfg["splits"].items():
        ivs = [(_d(a), _d(b)) for a, b in spec["ranges"]]
        for a, b in spec.get("exclude", []):
            ivs = [p for iv in ivs for p in _subtract(iv, (_d(a), _d(b)))]
        out[name] = sorted(ivs)
    return out


def gap_days(x: Interval, y: Interval) -> int:
    """Whole days strictly between two inclusive intervals (negative if they overlap)."""
    if x[1] < y[0]:
        return (y[0] - x[1]).days - 1
    if y[1] < x[0]:
        return (x[0] - y[1]).days - 1
    return -1


def check_no_leakage(splits: dict[str, list[Interval]], min_gap_days: int = 1) -> list[str]:
    errs = []
    for (na, ia), (nb, ib) in combinations(splits.items(), 2):
        for x in ia:
            for y in ib:
                g = gap_days(x, y)
                if g < min_gap_days:
                    errs.append(f"{na} {x} vs {nb} {y}: gap {g} d < {min_gap_days} d")
    return errs


def download_periods(cfg: dict) -> list[Interval]:
    """Every split/case range (exclusions ignored: case studies need data there), merged and cut into
    calendar months. Returns inclusive (first day, last day) pairs, in time order."""
    ivs = sorted((_d(a), _d(b)) for spec in cfg["splits"].values() for a, b in spec["ranges"])
    merged: list[list[dt.date]] = []
    for a, b in ivs:
        if merged and a <= merged[-1][1] + dt.timedelta(days=1):
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        cur = a
        while cur <= b:
            nxt = dt.date(cur.year + (cur.month == 12), cur.month % 12 + 1, 1)
            out.append((cur, min(b, nxt - dt.timedelta(days=1))))
            cur = nxt
    return out


def split_of_window(splits: dict[str, list[Interval]], start: dt.datetime, end: dt.datetime) -> str | None:
    for name, ivs in splits.items():
        for a, b in ivs:
            if a <= start.date() and end.date() <= b:
                return name
    return None
