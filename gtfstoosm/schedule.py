"""
Opening hours and interval tags computed from GTFS trip times.

Pure functions only (no polars, no network) so the logic is easy to test.
Times are minutes since the start of the service day and may exceed 24h.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from statistics import median

DAY_ORDER = ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]

# (start_minute, end_minute, interval_minutes)
Band = tuple[int, int, int]


@dataclass
class DayData:
    """What runs on one weekday for one route variant."""

    # (first departure, last arrival) of every trip
    spans: list[tuple[int, int]] = field(default_factory=list)
    # first-stop departures of trips that are NOT frequency-based
    departures: list[int] = field(default_factory=list)
    # (start, end, interval_minutes) of frequency-based trips
    freq_windows: list[tuple[int, int, int]] = field(default_factory=list)


def parse_minutes(value: str | None) -> int | None:
    """'06:40:00' -> 400. Hours above 23 are kept ('25:10:00' -> 1510)."""
    if not value:
        return None
    try:
        parts = str(value).strip().split(":")
        return int(parts[0]) * 60 + int(parts[1])
    except (ValueError, IndexError):
        return None


def fmt_minutes(minutes: int) -> str:
    """Minutes -> 'HH:MM', wrapped to the 24h clock."""
    minutes %= 24 * 60
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def format_days(days: Iterable[str]) -> str:
    """
    Compact weekday list, always adding PH when Sunday is included.

    ['Mo','Tu','We','Th','Fr'] -> 'Mo-Fr'; ['Su'] -> 'Su,PH';
    ['Sa','Su'] -> 'Sa-Su,PH'. The whole week stays 'Mo-Su' (PH is already in it).
    """
    idx = sorted({DAY_ORDER.index(d) for d in days})
    parts: list[str] = []
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        if j > i:
            parts.append(f"{DAY_ORDER[idx[i]]}-{DAY_ORDER[idx[j]]}")
        else:
            parts.append(DAY_ORDER[idx[i]])
        i = j + 1
    if 6 in idx and len(idx) < 7:
        parts.append("PH")
    return ",".join(parts)


def _similar(a: int, b: int, tol_abs: int, tol_rel: float) -> bool:
    return abs(a - b) <= max(tol_abs, tol_rel * max(a, b))


def compute_bands(
    departures: Sequence[int],
    freq_windows: Sequence[tuple[int, int, int]] = (),
    max_gap: int = 180,
    tol_abs: int = 2,
    tol_rel: float = 0.15,
) -> list[Band]:
    """
    Time bands with a constant headway.

    Frequency-based trips give their window and headway directly. For the
    others the headway is the gap between consecutive departures, taken per
    hour (median) and merged with neighbouring hours when similar. Gaps longer
    than ``max_gap`` minutes are treated as no service. Bands use whole hours.
    """
    bands: list[Band] = [
        (s, e, iv) for s, e, iv in freq_windows if iv > 0 and e > s
    ]

    deps = sorted(set(departures))
    kept = [
        (deps[i], deps[i + 1] - deps[i])
        for i in range(len(deps) - 1)
        if 0 < deps[i + 1] - deps[i] <= max_gap
    ]
    if kept:
        own: dict[int, list[int]] = {}
        covered: dict[int, int] = {}
        for start, gap in kept:
            own.setdefault(start // 60, []).append(gap)
            # hours entirely inside a long gap inherit its headway
            for h in range(start // 60 + 1, (start + gap) // 60):
                covered.setdefault(h, gap)

        values = {h: round(median(v)) for h, v in own.items()}
        for h, v in covered.items():
            values.setdefault(h, v)

        runs: list[dict] = []
        for h in sorted(values):
            v = values[h]
            cur = runs[-1] if runs else None
            if (
                cur is not None
                and h == cur["end_h"] + 1
                and _similar(v, cur["ref"], tol_abs, tol_rel)
            ):
                cur["end_h"] = h
                cur["vals"].append(v)
            else:
                runs.append({"start_h": h, "end_h": h, "ref": v, "vals": [v]})

        last_gap_hour = kept[-1][0] // 60
        ends_at_last_departure = kept[-1][0] + kept[-1][1] == deps[-1]
        for run in runs:
            end = (run["end_h"] + 1) * 60
            if ends_at_last_departure and run["end_h"] == last_gap_hour:
                end = max(end, -(-deps[-1] // 60) * 60)
            bands.append(
                (run["start_h"] * 60, end, max(1, round(median(run["vals"]))))
            )

    return sorted(bands)


def dominant_interval(
    bands: Iterable[Band], tol_abs: int = 2, tol_rel: float = 0.15
) -> int | None:
    """
    The headway that covers most service time.

    Each distinct headway is scored with the total duration of all bands whose
    headway is similar to it, so 9/10/11 min bands support each other. Ties go
    to the shorter headway.
    """
    weighted = [(e - s, iv) for s, e, iv in bands if e > s and iv > 0]
    if not weighted:
        return None
    best: tuple[int, int] | None = None  # (score, -interval)
    for _, candidate in weighted:
        score = sum(
            dur for dur, iv in weighted if _similar(candidate, iv, tol_abs, tol_rel)
        )
        key = (score, -candidate)
        if best is None or key > best:
            best = key
    assert best is not None
    return -best[1]


def build_schedule_tags(day_data: dict[str, DayData]) -> dict[str, str]:
    """
    Build opening_hours and a single `interval` from per-day data.

    Days with the same service window are grouped, and Sunday always carries
    PH. `interval` is the dominant headway of the whole week; no
    `interval:conditional` is generated, so hand-mapped time bands in OSM are
    never contradicted. Frequency windows end at the window end (not the end
    of the last trip).
    """
    windows: dict[str, str] = {}
    all_bands: list[Band] = []
    for day in DAY_ORDER:
        data = day_data.get(day)
        if data is None or not data.spans:
            continue
        start = min(s for s, _ in data.spans)
        end = max(e for _, e in data.spans)
        windows[day] = f"{fmt_minutes(start)}-{fmt_minutes(end)}"
        all_bands.extend(compute_bands(data.departures, data.freq_windows))

    if not windows:
        return {}

    groups: dict[str, list[str]] = {}
    for day, window in windows.items():
        groups.setdefault(window, []).append(day)

    opening = [
        f"{format_days(days)} {window}" for window, days in groups.items()
    ]
    tags = {"opening_hours": "; ".join(opening)}

    interval = dominant_interval(all_bands)
    if interval is not None:
        tags["interval"] = str(interval)

    return tags
