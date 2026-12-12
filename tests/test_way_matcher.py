"""The --way-matcher option: parsing, validation and dispatch (no network needed)."""

from unittest.mock import patch

import polars as pl
import pytest

from gtfstoosm.cli import parse_args
from gtfstoosm.convert import WAY_MATCHERS, OSMRelationBuilder


class TestOption:
    def test_graph_is_the_default_and_valhalla_is_opt_in(self):
        args = parse_args(["--input", "in.zip", "--output", "out.osm"])
        assert args.way_matcher == "graph"
        assert OSMRelationBuilder().way_matcher == "graph"
        args = parse_args(["--input", "in.zip", "--output", "out.osm", "--way-matcher", "valhalla"])
        assert args.way_matcher == "valhalla"

    @pytest.mark.parametrize("name", WAY_MATCHERS)
    def test_each_matcher_can_be_chosen(self, name):
        args = parse_args(["--input", "in.zip", "--output", "out.osm", "--way-matcher", name])
        assert args.way_matcher == name
        assert OSMRelationBuilder(way_matcher=name).way_matcher == name

    def test_unknown_matcher_is_refused_by_the_cli(self):
        with pytest.raises(SystemExit):
            parse_args(["--input", "in.zip", "--output", "out.osm", "--way-matcher", "magic"])

    def test_unknown_matcher_is_refused_by_the_builder(self):
        with pytest.raises(ValueError, match="magic"):
            OSMRelationBuilder(way_matcher="magic")


class TestDispatch:
    shapes = pl.DataFrame({"shape_id": ["s"], "shape_pt_sequence": [1]})
    stops = pl.DataFrame({"lat": [0.0], "lon": [0.0]})

    def test_valhalla_matcher_calls_valhalla(self):
        builder = OSMRelationBuilder(way_matcher="valhalla")
        with (
            patch.object(builder, "_get_route_ways_valhalla", return_value=[1, 2]) as v,
            patch.object(builder, "_get_route_ways_graph") as g,
        ):
            assert builder._get_route_ways("s", self.shapes, self.stops) == [1, 2]
        v.assert_called_once()
        g.assert_not_called()

    def test_graph_matcher_calls_the_graph_search(self):
        builder = OSMRelationBuilder(way_matcher="graph")
        with (
            patch.object(builder, "_get_route_ways_valhalla") as v,
            patch.object(builder, "_get_route_ways_graph", return_value=[3]) as g,
        ):
            assert builder._get_route_ways("s", self.shapes, self.stops) == [3]
        g.assert_called_once()
        v.assert_not_called()
