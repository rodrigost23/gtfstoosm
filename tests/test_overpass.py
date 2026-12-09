"""Tests for Overpass mirror fallback and the bulk existing-relations lookup."""

from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from gtfstoosm import overpass
from gtfstoosm.convert import OSMRelationBuilder


def _resp(status=200, payload=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload if payload is not None else {"elements": []}
    return r


class TestMirrorFallback:
    def test_first_mirror_ok_makes_one_request(self):
        with patch("gtfstoosm.overpass.requests.post", return_value=_resp()) as post:
            overpass.query("q")
        assert post.call_count == 1
        assert post.call_args.args[0] == overpass.ENDPOINTS[0]

    def test_falls_through_errors_in_order_without_retrying_a_mirror(self):
        calls = []

        def fake_post(url, **kwargs):
            calls.append(url)
            if len(calls) == 1:
                raise ConnectionError("down")
            if len(calls) == 2:
                return _resp(status=429)
            return _resp(payload={"elements": [{"type": "relation", "id": 1}]})

        with patch("gtfstoosm.overpass.requests.post", side_effect=fake_post):
            result = overpass.query("q")

        assert calls == overpass.ENDPOINTS[:3]  # each mirror tried exactly once
        assert result["elements"][0]["id"] == 1

    def test_runtime_error_remark_moves_to_next_mirror(self):
        bad = _resp(payload={"elements": [], "remark": "runtime error: out of memory"})
        good = _resp(payload={"elements": [{"id": 9}]})
        with patch("gtfstoosm.overpass.requests.post", side_effect=[bad, good]) as post:
            assert overpass.query("q")["elements"] == [{"id": 9}]
        assert post.call_count == 2

    def test_all_mirrors_failing_raises(self):
        with patch("gtfstoosm.overpass.requests.post", side_effect=TimeoutError("t")):
            with pytest.raises(overpass.OverpassError):
                overpass.query("q")


ELEMENTS = [
    {
        "type": "relation", "id": 10, "version": 3,
        "tags": {"type": "route", "route": "bus", "ref": "1", "from": "A", "to": "B"},
        "members": [{"type": "way", "ref": 5, "role": ""}],
    },
    {
        "type": "relation", "id": 11, "version": 1,
        "tags": {"type": "route", "route": "bus", "ref": "other", "gtfs:route_id": "R1"},
        "members": [],
    },
    {
        "type": "relation", "id": 20, "version": 2,
        "tags": {"type": "route_master", "route_master": "bus", "ref": "1"},
        "members": [{"type": "relation", "ref": 10, "role": ""},
                    {"type": "relation", "ref": 12, "role": ""}],
    },
    {
        "type": "relation", "id": 12, "version": 1,
        "tags": {"type": "route", "route": "bus", "ref": "1-variant"},
        "members": [],
    },
    {"type": "relation", "id": 99, "tags": {"type": "route", "ref": "2"}, "members": []},
]


class TestBulkMatching:
    def test_matches_by_ref_gtfs_id_and_master_members(self):
        index = OSMRelationBuilder._index_elements(ELEMENTS)
        result = OSMRelationBuilder._match_existing(index, "1", "R1")

        assert result["master"].id == 20
        assert result["master"].version == 2
        assert {r.id for r in result["routes"]} == {10, 11, 12}
        route10 = next(r for r in result["routes"] if r.id == 10)
        assert route10.members[0].ref == 5
        assert route10.original_members == route10.members
        assert 99 not in {r.id for r in result["routes"]}

    def test_unknown_ref_matches_nothing(self):
        index = OSMRelationBuilder._index_elements(ELEMENTS)
        result = OSMRelationBuilder._match_existing(index, "zzz", "nope")
        assert result == {"master": None, "routes": []}

    def test_each_lookup_gets_fresh_objects(self):
        index = OSMRelationBuilder._index_elements(ELEMENTS)
        a = OSMRelationBuilder._match_existing(index, "1", None)
        b = OSMRelationBuilder._match_existing(index, "1", None)
        a["master"].tags["colour"] = "#fff"
        assert "colour" not in b["master"].tags


class TestStopQueryFailure:
    STOPS = pl.DataFrame(
        {"stop_id": ["s1"], "lat": [-22.9], "lon": [-43.2], "name": ["A"]}
    )

    def test_all_mirrors_failing_aborts_instead_of_returning_no_stops(self):
        # "0 stops found" would drop the OSM stops from existing relations
        builder = OSMRelationBuilder(add_missing_stops=True)
        with patch("gtfstoosm.overpass.requests.post", side_effect=TimeoutError("t")):
            with pytest.raises(overpass.OverpassError, match="aborting"):
                builder._get_stop_objects(self.STOPS, True, 10)
        assert builder.new_stops == []

    def test_falls_back_to_another_mirror(self):
        node = {"type": "node", "id": 5, "lat": -22.9, "lon": -43.2, "tags": {}}
        responses = [_resp(status=502), _resp(payload={"elements": [node]})]
        builder = OSMRelationBuilder()
        with patch("gtfstoosm.overpass.requests.post", side_effect=responses):
            found = builder._get_stop_objects(self.STOPS, False, 10)
        assert [n.id for n in found] == [5]


class TestBuildMastersQueryCount:
    def _gtfs(self, refs):
        n = len(refs)
        return {
            "stops": pl.DataFrame(
                {"stop_id": ["s"], "stop_lat": [-22.9], "stop_lon": [-43.2]}
            ),
            "routes": pl.DataFrame(
                {
                    "route_id": [f"R{r}" for r in refs],
                    "route_short_name": refs,
                    "route_long_name": ["x"] * n,
                    "route_type": [3] * n,
                }
            ),
        }

    def _builder(self, refs):
        b = OSMRelationBuilder(tags_only=True)
        from gtfstoosm.osm import OSMRelation

        b.relations = [
            OSMRelation(id=-i - 1, tags={"type": "route", "ref": r})
            for i, r in enumerate(refs)
        ]
        return b

    def test_single_overpass_query_for_many_routes(self):
        refs = [str(i) for i in range(30)]
        builder = self._builder(refs)
        with patch(
            "gtfstoosm.overpass.requests.post", return_value=_resp()
        ) as post:
            builder.build_route_masters(self._gtfs(refs))
        assert post.call_count == 1

    def test_few_routes_never_trigger_the_whole_feed_bulk_query(self):
        # A single route (e.g. --route-ref-pattern '^608$' for line 608) must not download
        # every relation in the feed's bbox
        refs = ["608"]
        builder = self._builder(refs)
        with patch.object(OSMRelationBuilder, "_fetch_existing_index") as bulk, patch.object(
            OSMRelationBuilder,
            "_find_existing_routes",
            return_value={"master": None, "routes": []},
        ) as per_route:
            builder.build_route_masters(self._gtfs(refs))
        assert bulk.call_count == 0
        assert per_route.call_count == 1

    def test_falls_back_to_per_route_when_bulk_fails(self):
        refs = ["1", "2", "3"]
        builder = self._builder(refs)
        bulk_error = overpass.OverpassError("all down")
        with patch.object(
            OSMRelationBuilder, "_fetch_existing_index", side_effect=bulk_error
        ), patch.object(
            OSMRelationBuilder,
            "_find_existing_routes",
            return_value={"master": None, "routes": []},
        ) as per_route:
            builder.build_route_masters(self._gtfs(refs))
        assert per_route.call_count == 3

    def test_failing_relation_lookup_aborts_instead_of_creating_a_new_route(self):
        # "could not ask Overpass" is not "the route does not exist"
        builder = self._builder(["608"])
        with patch("gtfstoosm.overpass.requests.post", side_effect=TimeoutError("t")):
            with pytest.raises(overpass.OverpassError, match="route '608'.*aborting"):
                builder.build_route_masters(self._gtfs(["608"]))
        # nothing was turned into a new route_master
        assert not any(r.tags.get("route_master") for r in builder.relations)

    def test_one_failing_lookup_among_many_aborts_the_run(self):
        refs = ["1", "2", "3"]
        builder = self._builder(refs)

        def lookup(self, ref, name, bbox, gtfs_route_id=None):
            if ref == "2":
                raise overpass.OverpassError("all mirrors down")
            return {"master": None, "routes": []}

        with patch.object(
            OSMRelationBuilder,
            "_fetch_existing_index",
            side_effect=overpass.OverpassError("bulk down"),
        ), patch.object(OSMRelationBuilder, "_find_existing_routes", lookup):
            with pytest.raises(overpass.OverpassError, match="all mirrors down"):
                builder.build_route_masters(self._gtfs(refs))

    def test_a_lookup_that_answers_with_no_relations_still_creates_the_route(self):
        builder = self._builder(["608"])
        with patch("gtfstoosm.overpass.requests.post", return_value=_resp()):
            builder.build_route_masters(self._gtfs(["608"]))
        assert any(r.tags.get("route_master") for r in builder.relations)
