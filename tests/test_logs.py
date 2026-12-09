"""Console output: log format, per-variant context, Overpass reasons and the summary."""

import io
import logging
from unittest.mock import patch

import polars as pl
import requests
from rich.console import Console

from gtfstoosm import logs, overpass
from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMNode, OSMRelation, OSMWay


def _capture(verbose=False):
    """Route the log to a string and return it."""
    out = io.StringIO()
    with patch.object(logs, "console", Console(file=out, width=200, force_terminal=False)):
        logs.setup_logging(verbose)
    return out


class TestLogFormat:
    def test_line_has_date_time_level_and_message(self):
        out = _capture()
        logging.getLogger("gtfstoosm.convert").warning("hello")
        line = out.getvalue()
        assert "hello" in line and "WARNING" in line
        assert line.lstrip()[:4].isdigit()  # starts with the year
        assert "-" in line.split()[0]  # the date

    def test_module_is_hidden_unless_verbose(self):
        out = _capture(verbose=False)
        logging.getLogger("gtfstoosm.convert").info("plain")
        assert "convert.py" not in out.getvalue()

        out = _capture(verbose=True)
        logging.getLogger("gtfstoosm.convert").info("detailed")
        assert "test_logs.py" in out.getvalue()  # file:line of the call

    def test_debug_only_with_verbose(self):
        out = _capture(verbose=False)
        logging.getLogger("gtfstoosm.convert").debug("noise")
        assert "noise" not in out.getvalue()
        out = _capture(verbose=True)
        logging.getLogger("gtfstoosm.convert").debug("noise")
        assert "noise" in out.getvalue()

    def test_brackets_in_names_are_not_taken_as_markup(self):
        out = _capture()
        logging.getLogger("gtfstoosm.convert").info("stop [/bold] name")
        assert "[/bold]" in out.getvalue()

    def test_setup_twice_does_not_duplicate_lines(self):
        _capture()
        out = _capture()
        logging.getLogger("gtfstoosm.convert").info("once")
        assert out.getvalue().count("once") == 1


class TestContext:
    def test_each_item_of_the_loop_tags_its_log_lines(self):
        out = _capture()
        log = logging.getLogger("gtfstoosm.convert")
        for item in logs.contextual(["a", "b"], lambda i: f"11 · {i}"):
            log.info(f"working on {item}")
        log.info("after")
        text = out.getvalue()
        assert "[11 · a] working on a" in text
        assert "[11 · b] working on b" in text
        assert "[11" not in text.split("after")[0].split("working on b")[1]
        assert "[11 ·" not in text[text.index("after") - 5 :]

    def test_context_is_cleared_after_an_exception(self):
        out = _capture()
        try:
            for _ in logs.contextual(["x"], lambda i: "ctx"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        logging.getLogger("gtfstoosm.convert").info("clean")
        assert "[ctx]" not in out.getvalue()


class TestOverpassReasons:
    def _fail(self, error):
        with patch("gtfstoosm.overpass.requests.post", side_effect=error):
            try:
                overpass.query("q", endpoints=["https://one.example/api", "https://two.example/api"])
            except overpass.OverpassError as e:
                return e
        raise AssertionError("expected OverpassError")

    def test_message_is_short_and_lists_the_mirrors_in_the_attribute(self):
        e = self._fail(requests.ConnectionError("HTTPSConnectionPool(host=..., port=443): Max retries"))
        assert str(e) == "all 2 Overpass mirrors failed, 2 round(s) each"
        assert e.errors == [
            "one.example (round 1): connection failed",
            "two.example (round 1): connection failed",
            "one.example (round 2): connection failed",
            "two.example (round 2): connection failed",
        ]

    def test_timeouts_and_bad_bodies_get_plain_reasons(self):
        assert "timed out" in self._fail(requests.Timeout("x")).errors[0]
        assert "not JSON" in self._fail(ValueError("Expecting value")).errors[0]

    def test_each_failed_mirror_is_logged_once_by_host(self, caplog):
        with caplog.at_level(logging.WARNING):
            self._fail(requests.Timeout("x"))
        warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
        assert warnings == [
            "Overpass mirror one.example failed (round 1 of 2): timed out",
            "Overpass mirror two.example failed (round 1 of 2): timed out",
            "Overpass mirror one.example failed (round 2 of 2): timed out",
            "Overpass mirror two.example failed (round 2 of 2): timed out",
        ]

    def test_it_is_an_expected_error(self):
        from gtfstoosm.errors import ExpectedError

        assert issubclass(overpass.OverpassError, ExpectedError)

    def test_a_mirror_that_fails_is_tried_again_after_the_last_one(self):
        ok = requests.Response()
        ok.status_code = 200
        ok._content = b'{"elements": []}'
        # A fails, B fails, A fails again, B answers on its second try
        responses = [requests.Timeout("x"), requests.Timeout("x"), requests.Timeout("x"), ok]
        calls = []

        def post(url, **kwargs):
            calls.append(url)
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        with patch("gtfstoosm.overpass.requests.post", side_effect=post):
            assert overpass.query("q", endpoints=["https://one.example/api", "https://two.example/api"]) == {"elements": []}
        assert calls == [
            "https://one.example/api",
            "https://two.example/api",
            "https://one.example/api",
            "https://two.example/api",
        ]

    def test_a_single_round_tries_each_mirror_once(self):
        import pytest

        with patch("gtfstoosm.overpass.requests.post", side_effect=requests.Timeout("x")) as post:
            with pytest.raises(overpass.OverpassError):
                overpass.query("q", endpoints=["https://one.example/api", "https://two.example/api"], rounds=1)
        assert post.call_count == 2


def _stops(*rows):
    return pl.DataFrame(
        {
            "stop_id": [r[0] for r in rows],
            "name": [r[1] for r in rows],
            "lat": [r[2] for r in rows],
            "lon": [r[3] for r in rows],
        }
    )


class TestUnmatchedStops:
    def _run(self, stops, osm_elements, add_missing, caplog):
        builder = OSMRelationBuilder()
        with patch("gtfstoosm.overpass.query", return_value={"elements": osm_elements}):
            with caplog.at_level(logging.INFO):
                builder._get_stop_objects(stops, add_missing_stops=add_missing)
        return [r for r in caplog.records]

    def test_warns_with_the_names_of_stops_left_out(self, caplog):
        stops = _stops(("s1", "Santa Cruz", -22.9, -43.68), ("s2", "Ernesto de Souza", -22.8, -43.5))
        found = [{"type": "node", "id": 1, "lat": -22.9, "lon": -43.68, "tags": {"highway": "bus_stop"}}]
        records = self._run(stops, found, False, caplog)
        info = [r.getMessage() for r in records if r.levelno == logging.INFO]
        warn = [r.getMessage() for r in records if r.levelno == logging.WARNING]
        assert "Stops: 1 of 2 matched in OSM" in info[-1]
        assert len(warn) == 1
        assert "1 stop(s) without a match" in warn[0]
        assert "Ernesto de Souza" in warn[0]
        assert "--add-missing-stops" in warn[0]

    def test_no_warning_when_every_stop_matched(self, caplog):
        stops = _stops(("s1", "Santa Cruz", -22.9, -43.68))
        found = [{"type": "node", "id": 1, "lat": -22.9, "lon": -43.68, "tags": {"highway": "bus_stop"}}]
        records = self._run(stops, found, False, caplog)
        assert not [r for r in records if r.levelno == logging.WARNING]

    def test_no_warning_when_missing_stops_are_created(self, caplog):
        stops = _stops(("s1", "Nowhere", -22.9, -43.68))
        records = self._run(stops, [], True, caplog)
        assert not [r for r in records if r.levelno == logging.WARNING]
        assert "1 created" in [r.getMessage() for r in records][-1]

    def test_long_lists_are_cut(self, caplog):
        stops = _stops(*[(f"s{i}", f"Stop {i}", -22.9 + i / 100, -43.6) for i in range(8)])
        warn = [
            r.getMessage()
            for r in self._run(stops, [], False, caplog)
            if r.levelno == logging.WARNING
        ]
        assert "8 stop(s)" in warn[0] and "(+3 more)" in warn[0]


class TestSummary:
    def _builder(self):
        b = OSMRelationBuilder()
        new_route = OSMRelation(id=-1, tags={"type": "route"})
        new_master = OSMRelation(id=-2, tags={"type": "route_master"})
        old_route = OSMRelation(id=10, tags={"type": "route", "name": "new"})
        old_route.original_tags = {"type": "route", "name": "old"}
        same = OSMRelation(id=11, tags={"type": "route"})
        same.original_tags = {"type": "route"}
        b.relations = [new_route, new_master, old_route, same]
        b.new_stops = [OSMNode(id=-5, lat=1.0, lon=1.0, tags={})]
        way = OSMWay(id=7, nodes=[1, 2], tags={"bus": "yes"})
        way.original_tags = {}
        b.modified_stops = [way]
        b.written_files = ["/tmp/out.osc"]
        return dict(b.summary())

    def test_counts_new_and_modified_relations(self):
        rows = self._builder()
        assert rows["Routes"] == "1 new, 1 modified"
        assert rows["Route masters"] == "1 new, 0 modified"

    def test_matched_relations_without_a_change_are_counted_apart(self):
        assert "1 matched" in self._builder()["Already up to date"]

    def test_stops_and_ways(self):
        assert self._builder()["Stops"] == "1 new, 1 modified (1 mapped as ways)"

    def test_output_path(self):
        assert self._builder()["Output"] == "/tmp/out.osc"

    def test_split_output_lists_the_range(self):
        b = OSMRelationBuilder()
        b.written_files = ["/tmp/o-001.osc", "/tmp/o-002.osc", "/tmp/o-003.osc"]
        assert dict(b.summary())["Output"] == "3 files, from /tmp/o-001.osc to /tmp/o-003.osc"

    def test_tags_only_has_no_stops_row(self):
        assert "Stops" not in dict(OSMRelationBuilder(tags_only=True).summary())
