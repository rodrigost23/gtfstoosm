"""Tests for gtfstoosm.schedule and the GTFS-driven schedule tags."""

import zipfile

import polars as pl

from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.gtfs import GTFSFeed
from gtfstoosm.schedule import (
    DayData,
    build_schedule_tags,
    compute_bands,
    fmt_minutes,
    format_days,
    parse_minutes,
)


def hm(text: str) -> int:
    h, m = text.split(":")
    return int(h) * 60 + int(m)


class TestFormatDays:
    def test_sunday_always_gets_ph(self):
        assert format_days(["Su"]) == "Su,PH"
        assert format_days(["Sa", "Su"]) == "Sa-Su,PH"
        assert format_days(["Mo", "Tu", "We", "Th", "Fr", "Su"]) == "Mo-Fr,Su,PH"

    def test_no_ph_without_sunday(self):
        assert format_days(["Mo", "Tu", "We", "Th", "Fr"]) == "Mo-Fr"
        assert format_days(["Sa"]) == "Sa"

    def test_full_week_is_left_alone(self):
        assert format_days(["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]) == "Mo-Su"


class TestTimes:
    def test_parse_and_format(self):
        assert parse_minutes("06:40:00") == 400
        assert parse_minutes("25:10:00") == 1510
        assert parse_minutes("") is None
        assert parse_minutes("abc") is None
        assert fmt_minutes(1510) == "01:10"


class TestComputeBands:
    def test_hourly_departures_make_one_band(self):
        deps = [hm(f"{h:02d}:01") for h in range(5, 21)]
        assert compute_bands(deps) == [(hm("05:00"), hm("21:00"), 60)]

    def test_peak_and_off_peak_make_separate_bands(self):
        peak = [hm("06:00") + 15 * i for i in range(13)]  # 06:00-09:00 every 15
        off = [hm("09:00") + 60 * i for i in range(1, 6)]  # 10:00-14:00 hourly
        bands = compute_bands(peak + off)
        assert bands[0] == (hm("06:00"), hm("09:00"), 15)
        assert bands[1][2] == 60
        assert bands[1][0] == hm("09:00")

    def test_long_service_hole_is_not_a_band(self):
        deps = [hm("06:00"), hm("07:00"), hm("08:00"), hm("20:00"), hm("21:00")]
        bands = compute_bands(deps)
        # nothing is claimed between 08:00 and 20:00 (gap > 3h)
        assert all(not (hm("09:00") <= s < hm("20:00")) for s, _, _ in bands)

    def test_frequency_windows_are_used_directly(self):
        bands = compute_bands([], [(hm("05:00"), hm("09:00"), 12)])
        assert bands == [(hm("05:00"), hm("09:00"), 12)]

    def test_single_departure_has_no_band(self):
        assert compute_bands([hm("07:00")]) == []


class TestBuildScheduleTags:
    def _week(self, **by_day):
        return {d: DayData(**kw) for d, kw in by_day.items()}

    def test_opening_hours_get_ph_on_sunday(self):
        sunday = dict(spans=[(hm("07:00"), hm("13:30"))], departures=[], freq_windows=[])
        saturday = dict(spans=[(hm("06:00"), hm("19:20"))], departures=[], freq_windows=[])
        weekday = dict(spans=[(hm("05:00"), hm("23:00"))], departures=[], freq_windows=[])
        data = self._week(Mo=weekday, Tu=weekday, We=weekday, Th=weekday, Fr=weekday,
                          Sa=saturday, Su=sunday)
        tags = build_schedule_tags(data)
        assert tags["opening_hours"] == (
            "Mo-Fr 05:00-23:00; Sa 06:00-19:20; Su,PH 07:00-13:30"
        )

    def test_never_generates_interval_conditional(self):
        deps = [hm("07:00") + 30 * i for i in range(10)]
        sunday = dict(spans=[(deps[0], deps[-1] + 20)], departures=deps, freq_windows=[])
        weekday_deps = [hm("06:00") + 10 * i for i in range(30)]
        weekday = dict(spans=[(weekday_deps[0], weekday_deps[-1] + 20)],
                       departures=weekday_deps, freq_windows=[])
        data = self._week(Mo=weekday, Tu=weekday, We=weekday, Th=weekday, Fr=weekday,
                          Su=sunday)
        tags = build_schedule_tags(data)
        assert "interval:conditional" not in tags
        assert tags["interval"] == "10"  # weekdays cover most of the service time

    def test_interval_is_the_dominant_headway_of_frequency_windows(self):
        day = dict(
            spans=[(hm("05:00"), hm("23:00"))],
            departures=[],
            freq_windows=[
                (hm("05:00"), hm("06:00"), 60),
                (hm("06:00"), hm("08:52"), 4),
                (hm("08:52"), hm("11:48"), 8),
                (hm("11:48"), hm("12:00"), 12),
                (hm("12:00"), hm("15:00"), 10),
                (hm("15:00"), hm("20:00"), 9),
                (hm("20:00"), hm("23:00"), 30),
            ],
        )
        tags = build_schedule_tags(self._week(Mo=day))
        assert tags["interval"] == "10"
        assert tags["opening_hours"] == "Mo 05:00-23:00"

    def test_plain_interval_when_whole_week_has_one_band(self):
        deps = [hm("06:00") + 20 * i for i in range(10)]
        day = dict(spans=[(deps[0], deps[-1] + 20)], departures=deps, freq_windows=[])
        data = self._week(**{d: day for d in ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]})
        tags = build_schedule_tags(data)
        assert tags["opening_hours"].startswith("Mo-Su ")
        assert tags["interval"] == "20"
        assert "interval:conditional" not in tags

    def test_no_departures_means_no_interval_tags(self):
        day = dict(spans=[(hm("06:00"), hm("07:00"))], departures=[], freq_windows=[])
        tags = build_schedule_tags(self._week(Mo=day))
        assert set(tags) == {"opening_hours"}

    def test_empty_input(self):
        assert build_schedule_tags({}) == {}


class TestScheduleFromGtfs:
    """The builder feeds trips, stop_times, calendar and frequencies in."""

    def _tables(self):
        trips = pl.DataFrame(
            {
                "route_id": ["R1"] * 4,
                "shape_id": ["S1"] * 4,
                "trip_id": ["a", "b", "c", "f"],
                "service_id": ["WK", "WK", "SUN", "WK"],
            }
        )
        stop_times = pl.DataFrame(
            {
                "trip_id": ["a", "a", "b", "b", "c", "c", "f", "f"],
                "stop_sequence": [1, 2, 1, 2, 1, 2, 1, 2],
                "departure_time": ["06:00:00", "06:20:00", "07:00:00", "07:20:00",
                                   "08:00:00", "08:20:00", "10:00:00", "10:30:00"],
                "arrival_time": ["06:00:00", "06:20:00", "07:00:00", "07:20:00",
                                 "08:00:00", "08:20:00", "10:00:00", "10:30:00"],
            }
        ).lazy()
        calendar = pl.DataFrame(
            {
                "service_id": ["WK", "SUN"],
                "monday": [1, 0], "tuesday": [1, 0], "wednesday": [1, 0],
                "thursday": [1, 0], "friday": [1, 0],
                "saturday": [0, 0], "sunday": [0, 1],
            }
        )
        frequencies = pl.DataFrame(
            {
                "trip_id": ["f"],
                "start_time": ["10:00:00"],
                "end_time": ["12:00:00"],
                "headway_secs": [600],
                "exact_times": [0],
            }
        )
        return trips, stop_times, calendar, frequencies

    def test_frequency_trip_gives_interval_and_extends_hours(self):
        trips, stop_times, calendar, frequencies = self._tables()
        tags = OSMRelationBuilder()._calculate_schedule_tags(
            "R1", "S1", trips, stop_times, calendar, frequencies
        )
        # frequency service ends exactly at the window end (12:00)
        assert tags["opening_hours"] == "Mo-Fr 06:00-12:00; Su,PH 08:00-08:20"
        assert tags["interval"] == "10"
        assert "interval:conditional" not in tags

    def test_without_frequencies_still_works(self):
        trips, stop_times, calendar, _ = self._tables()
        tags = OSMRelationBuilder()._calculate_schedule_tags(
            "R1", "S1", trips, stop_times, calendar, None
        )
        assert tags["opening_hours"].startswith("Mo-Fr 06:00-")
        assert "Su,PH" in tags["opening_hours"]


def test_frequencies_txt_is_loaded(tmp_path):
    path = tmp_path / "feed.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("agency.txt", "agency_id,agency_name,agency_url,agency_timezone\n1,A,http://a,UTC\n")
        zf.writestr("stops.txt", "stop_id,stop_name,stop_lat,stop_lon\n1,S,0,0\n")
        zf.writestr("routes.txt", "route_id,route_short_name,route_type\nR,1,3\n")
        zf.writestr("trips.txt", "route_id,service_id,trip_id\nR,S,t\n")
        zf.writestr("stop_times.txt", "trip_id,arrival_time,departure_time,stop_id,stop_sequence\nt,06:00:00,06:00:00,1,1\n")
        zf.writestr("frequencies.txt", "trip_id,start_time,end_time,headway_secs\nt,06:00:00,09:00:00,600\n")
    feed = GTFSFeed(feed_dir=str(path))
    feed.load()
    assert "frequencies" in feed.tables
