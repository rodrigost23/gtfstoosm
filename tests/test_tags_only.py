"""Tests for the --tags-only mode."""

from unittest.mock import patch

import polars as pl

from gtfstoosm.cli import main, parse_args
from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMRelation
from gtfstoosm.utils import Progress


def _existing_route(rel_id: int = 100) -> OSMRelation:
    tags = {
        "type": "route",
        "route": "bus",
        "ref": "1",
        "name": "Hand-made name",
        "from": "A",
        "to": "B",
        "opening_hours": "Mo-Su 05:00-23:00",
        "interval": "30",
        "colour": "#000000",
    }
    rel = OSMRelation(id=rel_id, version=7, tags=tags.copy())
    rel.original_tags = tags.copy()
    rel.add_member("node", 1, "platform")
    rel.add_member("way", 2)
    rel.original_members = [
        type(m)(type=m.type, ref=m.ref, role=m.role) for m in rel.members
    ]
    return rel


class TestTagsOnlyCLI:
    def test_parse_args(self):
        args = parse_args(["-i", "in.zip", "-o", "out.osc", "--tags-only"])
        assert args.tags_only is True
        assert parse_args(["-i", "in.zip", "-o", "out.osc"]).tags_only is False

    def test_conflicts_with_stop_options(self, tmp_path):
        feed = tmp_path / "feed.zip"
        feed.write_bytes(b"")
        for extra in ("--add-missing-stops", "--exclude-stops", "--exclude-routes"):
            code = main(
                ["-i", str(feed), "-o", str(tmp_path / "o.osc"), "--tags-only", extra]
            )
            assert code == 1

    def test_passes_option_to_converter(self, tmp_path):
        feed = tmp_path / "feed.zip"
        feed.write_bytes(b"")
        with patch("gtfstoosm.cli.convert_gtfs_to_osm") as convert:
            code = main(["-i", str(feed), "-o", str(tmp_path / "o.osc"), "--tags-only"])
        assert code == 0
        assert convert.call_args.kwargs["tags_only"] is True


class TestTagsOnlyBuilder:
    def test_forces_stops_and_ways_off(self):
        builder = OSMRelationBuilder(add_missing_stops=True, tags_only=True)
        assert builder.exclude_stops is True
        assert builder.exclude_routes is True
        assert builder.add_missing_stops is False

    def test_merge_overwrites_what_gtfs_computed_but_never_deletes_tags(self):
        builder = OSMRelationBuilder(tags_only=True)
        existing = {
            "name": "Hand-made name",
            "from": "A",
            "colour": "#000000",
            "network": "Old",
            "operator": "Tijuca",
            "interval": "30",
            "opening_hours": "Mo-Su 05:00-23:00",
        }
        merged = builder._merge_tags(
            existing,
            {
                "name": "Route 1 Generated",
                "from": "Generated",
                "colour": "#FF0000",
                "network": "Intersul",
                "operator": "Intersul",
                "duration": "00:30",
                "interval:conditional": "10 @ (Mo-Fr 06:00-20:00)",
                "opening_hours": "Mo-Fr 06:00-20:00",
            },
        )
        assert merged["name"] == "Hand-made name"
        assert merged["from"] == "Generated"  # tags-only refreshes from/to from the feed
        assert merged["colour"] == "#FF0000"
        assert merged["network"] == "Intersul"
        assert merged["operator"] == "Tijuca"  # agency name must not replace it
        assert merged["duration"] == "00:30"  # filled because it was missing
        assert merged["opening_hours"] == "Mo-Fr 06:00-20:00"
        assert merged["interval:conditional"] == "10 @ (Mo-Fr 06:00-20:00)"
        assert merged["interval"] == "30"  # nothing is ever removed
        assert set(existing) <= set(merged)

    def test_from_and_to_are_kept_in_a_normal_run(self):
        builder = OSMRelationBuilder()
        merged = builder._merge_tags(
            {"from": "A", "to": "B"}, {"from": "Generated", "to": "Generated"}
        )
        assert merged["from"] == "A" and merged["to"] == "B"

    def test_merge_keeps_hand_mapped_schedule_when_gtfs_computed_none(self):
        builder = OSMRelationBuilder(tags_only=True)
        existing = {
            "opening_hours": "Mo-Fr 05:00-23:00; Su,PH 07:00-13:30",
            "interval": "10",
            "interval:conditional": "4 @ (Mo-Fr 06:00-09:00)",
        }
        merged = builder._merge_tags(existing, {"colour": "#FF0000"})
        for key, value in existing.items():
            assert merged[key] == value

    def test_merge_fills_operator_when_missing(self):
        builder = OSMRelationBuilder(tags_only=True)
        merged = builder._merge_tags({}, {"operator": "Agency"})
        assert merged["operator"] == "Agency"

    def test_default_mode_still_keeps_existing_values(self):
        builder = OSMRelationBuilder()
        merged = builder._merge_tags(
            {"colour": "#000000", "opening_hours": "Mo-Su 05:00-23:00"},
            {"colour": "#FF0000", "opening_hours": "Mo-Fr 06:00-20:00"},
        )
        assert merged["colour"] == "#000000"
        assert merged["opening_hours"] == "Mo-Su 05:00-23:00"

    def test_write_only_modifies_existing_and_keeps_members(self, tmp_path):
        builder = OSMRelationBuilder(tags_only=True)

        existing = _existing_route()
        existing.tags = builder._merge_tags(
            existing.tags, {"colour": "#FF0000", "network": "New"}
        )

        brand_new = OSMRelation(id=-5, tags={"type": "route", "ref": "2"})
        builder.relations = [existing, brand_new]
        builder.new_stops = []

        out = tmp_path / "out.osc"
        builder.write_to_file(str(out))
        xml = out.read_text()

        assert "<create>" not in xml
        assert "<modify>" in xml
        assert 'id="100"' in xml
        assert 'id="-5"' not in xml
        assert '<member type="node" ref="1" role="platform">' in xml
        assert '<member type="way" ref="2" role="">' in xml
        assert 'k="colour" v="#FF0000"' in xml


class TestIndexedSchedule:
    """Duration/schedule come from one-pass indexes, not per-trip CSV scans."""

    def _tables(self):
        trips = pl.DataFrame(
            {
                "route_id": ["R1", "R1", "R1"],
                "shape_id": ["S1", "S1", "S1"],
                "trip_id": ["t1", "t2", "t3"],
                "service_id": ["WK", "WK", "SAT"],
            }
        )
        stop_times = pl.DataFrame(
            {
                "trip_id": ["t1", "t1", "t1", "t2", "t2", "t3", "t3"],
                # deliberately out of order: first/last must follow stop_sequence
                "stop_sequence": [2, 1, 3, 1, 2, 1, 2],
                "departure_time": [
                    "06:10:00", "06:00:00", "06:20:00",
                    "20:00:00", "20:30:00",
                    "08:00:00", "08:30:00",
                ],
                "arrival_time": [
                    "06:10:00", "06:00:00", "06:20:00",
                    "20:00:00", "20:30:00",
                    "08:00:00", "08:30:00",
                ],
            }
        ).lazy()
        calendar = pl.DataFrame(
            {
                "service_id": ["WK", "SAT"],
                "monday": [1, 0], "tuesday": [1, 0], "wednesday": [1, 0],
                "thursday": [1, 0], "friday": [1, 0],
                "saturday": [0, 1], "sunday": [0, 0],
            }
        )
        return trips, stop_times, calendar

    def test_duration_uses_sequence_order(self):
        _, stop_times, _ = self._tables()
        builder = OSMRelationBuilder()
        assert builder._calculate_duration("t1", stop_times) == "00:20"
        assert builder._calculate_duration("missing", stop_times) is None

    def test_schedule_tags(self):
        trips, stop_times, calendar = self._tables()
        tags = OSMRelationBuilder()._calculate_schedule_tags(
            "R1", "S1", trips, stop_times, calendar, None
        )
        assert tags["opening_hours"] == "Mo-Fr 06:00-20:30; Sa 08:00-08:30"

    def test_unknown_variant_is_empty(self):
        trips, stop_times, calendar = self._tables()
        builder = OSMRelationBuilder()
        assert builder._calculate_schedule_tags(
            "R9", "S9", trips, stop_times, calendar, None
        ) == {}


class TestProgress:
    def test_wrap_yields_every_item_and_ends_at_the_total(self, capsys):
        bar = Progress(20, "Routes")
        assert list(bar.wrap(range(20))) == list(range(20))
        err = capsys.readouterr().err
        assert "20/20" in err
        assert "\r" not in err

    def test_disabled_is_silent(self, capsys):
        list(Progress(5, "x", enabled=False).wrap(range(5)))
        assert capsys.readouterr().err == ""

    def test_jobs_and_no_progress_flags(self):
        args = parse_args(["-i", "a.zip", "-o", "b.osc", "-j", "2", "--no-progress"])
        assert args.jobs == 2
        assert args.no_progress is True


class TestOverwriteFlag:
    """--overwrite: GTFS tags replace the OSM ones, in a normal run too."""

    def test_default_run_keeps_names_and_from_to(self):
        merged = OSMRelationBuilder()._merge_tags(
            {"name": "Mine", "from": "A", "to": "B"},
            {"name": "Feed", "from": "X", "to": "Y", "ref": "11"},
        )
        assert merged["name"] == "Mine" and merged["from"] == "A" and merged["to"] == "B"

    def test_overwrite_replaces_what_gtfs_gives_and_keeps_the_rest(self):
        merged = OSMRelationBuilder(overwrite=True)._merge_tags(
            {"name": "Mine", "from": "A", "to": "B", "description": "keep", "interval": "30"},
            {"name": "Feed", "from": "X", "to": "Y", "opening_hours": "Mo-Su 05:00-23:00"},
        )
        assert merged["name"] == "Feed" and merged["from"] == "X" and merged["to"] == "Y"
        assert merged["opening_hours"] == "Mo-Su 05:00-23:00"
        assert merged["description"] == "keep" and merged["interval"] == "30"  # never deleted

    def test_overwrite_also_replaces_operator(self):
        merged = OSMRelationBuilder(overwrite=True)._merge_tags(
            {"operator": "Company"}, {"operator": "Agency"}
        )
        assert merged["operator"] == "Agency"

    def test_overwrite_is_off_by_default_and_the_cli_passes_it(self):
        from gtfstoosm.cli import parse_args

        assert parse_args(["-i", "f.zip", "-o", "o.osc"]).overwrite is False
        assert parse_args(["-i", "f.zip", "-o", "o.osc", "--overwrite"]).overwrite is True
