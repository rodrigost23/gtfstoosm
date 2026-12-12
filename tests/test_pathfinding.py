"""Tests for the graph way matcher: road rules, graph building and the path search."""

import pytest

pytest.importorskip("networkx")
pytest.importorskip("shapely")

from gtfstoosm import roads  # noqa: E402
from gtfstoosm.pathfinding import MatchParams, match_ways  # noqa: E402

# Metres on a flat plane around (0, 0): one degree is 111320 m both ways there
PROJECTION = roads.Projection(lat0=0.0, lon0=0.0)
M = 111_320.0


def way(way_id, nodes, tags=None):
    """An Overpass way element. ``nodes`` maps node id -> (x, y) in metres."""
    return {
        "type": "way",
        "id": way_id,
        "nodes": [n for n, _ in nodes],
        "geometry": [{"lat": y / M, "lon": x / M} for _, (x, y) in nodes],
        "tags": {"highway": "secondary", **(tags or {})},
    }


def graph_of(*ways):
    return roads.build_graph(ways, PROJECTION)


# --- tag rules --------------------------------------------------------------


class TestRules:
    def test_routable_classes(self):
        assert roads.is_routable({"highway": "secondary"})
        assert roads.is_routable({"highway": "busway"})
        assert not roads.is_routable({"highway": "footway"})
        assert not roads.is_routable({"highway": "cycleway"})

    def test_access_most_specific_key_wins(self):
        assert not roads.is_routable({"highway": "residential", "access": "no"})
        assert roads.is_routable({"highway": "residential", "access": "no", "bus": "yes"})
        assert not roads.is_routable({"highway": "residential", "bus": "no"})
        assert roads.is_routable({"highway": "residential", "motor_vehicle": "yes"})
        assert not roads.is_routable({"highway": "residential", "motor_vehicle": "private"})

    def test_service_roads_that_are_not_for_routes(self):
        assert not roads.is_routable({"highway": "service", "service": "driveway"})
        assert not roads.is_routable({"highway": "service", "service": "parking_aisle"})
        assert roads.is_routable({"highway": "service", "service": "driveway", "bus": "designated"})
        assert roads.is_routable({"highway": "service"})

    def test_area_is_not_routable(self):
        assert not roads.is_routable({"highway": "service", "area": "yes"})

    def test_bus_only(self):
        assert roads.is_bus_only({"highway": "busway"})
        assert roads.is_bus_only({"highway": "service", "access": "no", "bus": "designated"})
        assert not roads.is_bus_only({"highway": "secondary", "bus": "yes"})
        # a bus lane on a normal road is still open to cars
        assert not roads.is_bus_only({"highway": "secondary", "bus": "designated"})

    @pytest.mark.parametrize(
        "tags, expected",
        [
            ({}, 0),
            ({"oneway": "yes"}, 1),
            ({"oneway": "-1"}, -1),
            ({"oneway": "no"}, 0),
            ({"junction": "roundabout"}, 1),
            ({"oneway": "yes", "oneway:bus": "no"}, 0),
            ({"oneway": "no", "oneway:psv": "yes"}, 1),
        ],
    )
    def test_oneway_direction(self, tags, expected):
        assert roads.oneway_direction(tags) == expected


# --- graph ------------------------------------------------------------------


class TestGraph:
    def test_two_way_road_has_both_directions(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (100, 0))]))
        assert g.has_edge(1, 2) and g.has_edge(2, 1)
        assert g[1][2]["way"] == 1
        assert g[1][2]["length"] == pytest.approx(100, abs=0.5)

    def test_oneway_has_one_direction(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (100, 0))], {"oneway": "yes"}))
        assert g.has_edge(1, 2) and not g.has_edge(2, 1)

    def test_reverse_oneway(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (100, 0))], {"oneway": "-1"}))
        assert g.has_edge(2, 1) and not g.has_edge(1, 2)

    def test_ways_that_buses_cannot_use_are_left_out(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (100, 0))], {"highway": "footway"}))
        assert g.number_of_edges() == 0

    def test_way_with_missing_geometry_is_ignored(self):
        broken = way(1, [(1, (0, 0)), (2, (100, 0))])
        broken["geometry"][1] = None
        assert graph_of(broken).number_of_edges() == 0

    def test_bus_only_edge_wins_over_a_road_on_the_same_nodes(self):
        a = way(1, [(1, (0, 0)), (2, (100, 0))])
        b = way(2, [(1, (0, 0)), (2, (100, 0))], {"highway": "busway"})
        assert graph_of(a, b)[1][2]["way"] == 2
        assert graph_of(b, a)[1][2]["way"] == 2


# --- fetching ---------------------------------------------------------------


class TestRoadFetcher:
    def test_query_text(self):
        q = roads.build_query((-22.9, -43.7, -22.8, -43.6))
        assert 'way["highway"](-22.900000,-43.700000,-22.800000,-43.600000)' in q
        assert "out geom" in q

    def test_a_box_inside_a_downloaded_one_is_not_downloaded_again(self):
        calls = []

        def fake(query, timeout):
            calls.append(query)
            return {"elements": [{"type": "way", "id": 1}]}

        fetcher = roads.RoadFetcher(fake)
        big = (0.0, 0.0, 1.0, 1.0)
        assert fetcher.get(big) == [{"type": "way", "id": 1}]
        assert fetcher.get((0.2, 0.2, 0.4, 0.4)) == [{"type": "way", "id": 1}]
        assert len(calls) == 1
        fetcher.get((0.5, 0.5, 2.0, 2.0))  # sticks out of the first box
        assert len(calls) == 2

    def test_bbox_margin(self):
        s, w, n, e = roads.bbox_of([(0.0, 0.0), (0.0, 0.001)], margin_m=100)
        assert s == pytest.approx(-100 / M)
        assert n == pytest.approx(100 / M)
        assert w == pytest.approx(-100 / M)
        assert e == pytest.approx(0.001 + 100 / M)


# --- the search -------------------------------------------------------------


def xy_shape(*points):
    return list(points)


class TestMatch:
    def test_follows_a_road_split_in_ways(self):
        g = graph_of(
            way(1, [(1, (0, 0)), (2, (100, 0))]),
            way(2, [(2, (100, 0)), (3, (200, 0))]),
            way(3, [(3, (200, 0)), (4, (300, 0))]),
        )
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(10, 3), (290, 3)])
        assert r.ways == [1, 2, 3]
        assert r.broken == 0 and r.unanchored == 0

    def test_takes_the_carriageway_that_runs_the_way_the_shape_runs(self):
        # two one-way carriageways side by side, opposite directions
        east = way(1, [(1, (0, 0)), (2, (300, 0))], {"oneway": "yes"})
        west = way(2, [(3, (300, 8)), (4, (0, 8))], {"oneway": "yes"})
        g = graph_of(east, west)
        r = match_ways(g, xy_shape((0, 4), (300, 4)), [(20, 4), (280, 4)])
        assert r.ways == [1]

    def test_prefers_the_busway_beside_a_road(self):
        shared_in = way(1, [(1, (-100, 0)), (2, (0, 0))])
        trunk = way(2, [(2, (0, 0)), (3, (150, 1)), (4, (300, 0))], {"highway": "trunk"})
        busway = way(3, [(2, (0, 0)), (5, (150, -1)), (4, (300, 0))], {"highway": "busway"})
        shared_out = way(4, [(4, (300, 0)), (6, (400, 0))])
        g = graph_of(shared_in, trunk, busway, shared_out)
        # the shape runs a little closer to the trunk road
        r = match_ways(g, xy_shape((-100, 0), (150, 0.5), (400, 0)), [(-60, 0), (360, 0)])
        assert r.ways == [1, 3, 4]

    def test_does_not_leave_the_shape_for_a_parallel_road(self):
        shared_in = way(1, [(1, (-100, 0)), (2, (0, 0))])
        main = way(2, [(2, (0, 0)), (3, (300, 0))])
        far = way(3, [(2, (0, 0)), (4, (0, 80)), (5, (300, 80)), (3, (300, 0))])
        shared_out = way(4, [(3, (300, 0)), (6, (400, 0))])
        g = graph_of(shared_in, main, far, shared_out)
        r = match_ways(g, xy_shape((-100, 0), (400, 0)), [(-60, 0), (360, 0)])
        assert r.ways == [1, 2, 4]

    def test_respects_oneway_even_when_the_detour_is_longer(self):
        west = way(1, [(1, (-100, 0)), (2, (0, 0))])
        upper = way(2, [(2, (0, 0)), (3, (300, 0))], {"oneway": "-1"})  # westbound only
        down = way(3, [(2, (0, 0)), (4, (0, -60))])
        lower = way(4, [(4, (0, -60)), (5, (300, -60))])
        up = way(5, [(5, (300, -60)), (3, (300, 0))])
        east = way(6, [(3, (300, 0)), (6, (400, 0))])
        g = graph_of(west, upper, down, lower, up, east)
        r = match_ways(g, xy_shape((-100, 0), (400, 0)), [(-60, 0), (360, 0)])
        assert r.ways == [1, 3, 4, 5, 6]

    def test_a_dead_end_spur_is_not_entered(self):
        a = way(1, [(1, (0, 0)), (2, (150, 0))])
        spur = way(2, [(2, (150, 0)), (3, (150, 50))])
        b = way(3, [(2, (150, 0)), (4, (300, 0))])
        g = graph_of(a, spur, b)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (280, 0)])
        assert r.ways == [1, 3]

    def test_a_stop_on_the_other_side_of_a_one_way_pair_takes_the_right_edge(self):
        east = way(1, [(1, (0, 0)), (2, (300, 0))], {"oneway": "yes"})
        west = way(2, [(3, (300, 10)), (4, (0, 10))], {"oneway": "yes"})
        g = graph_of(east, west)
        # the stop is nearer the westbound carriageway but the shape goes east
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(50, 8), (250, 8)])
        assert r.ways == [1]

    def test_no_path_is_reported_not_invented(self):
        a = way(1, [(1, (0, 0)), (2, (100, 0))])
        b = way(2, [(3, (200, 0)), (4, (300, 0))])  # not connected to a
        g = graph_of(a, b)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(10, 0), (290, 0)])
        assert r.broken == 1
        assert r.ways == [1, 2]

    def test_a_stop_without_a_road_is_counted(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (300, 0))]))
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(10, 0), (150, 500)])
        assert r.unanchored == 1
        assert r.ways == [1]

    def test_way_used_in_part_is_reported(self):
        g = graph_of(
            way(1, [(1, (0, 0)), (2, (100, 0)), (3, (1000, 0))]),
        )
        r = match_ways(g, xy_shape((0, 0), (150, 0)), [(10, 0), (130, 0)])
        assert r.ways == [1]
        assert r.partial == [1]

    def test_whole_ways_are_not_reported_as_partial(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (100, 0))]), way(2, [(2, (100, 0)), (3, (200, 0))]))
        r = match_ways(g, xy_shape((0, 0), (200, 0)), [(10, 0), (190, 0)])
        assert r.partial == []

    def test_empty_inputs(self):
        g = graph_of(way(1, [(1, (0, 0)), (2, (100, 0))]))
        assert match_ways(g, [(0, 0)], [(0, 0)]).ways == []
        assert match_ways(g, [(0, 0), (100, 0)], []).ways == []
        assert match_ways(graph_of(), [(0, 0), (100, 0)], [(0, 0)]).ways == []

    def test_a_stop_beside_a_bus_bay_does_not_pull_the_route_into_it(self):
        m1 = way(1, [(1, (0, 0)), (2, (100, 0))])
        m2 = way(2, [(2, (100, 0)), (3, (200, 0))])
        m3 = way(3, [(3, (200, 0)), (4, (300, 0))])
        bay = way(4, [(2, (100, 0)), (5, (110, 6)), (6, (190, 6)), (3, (200, 0))], {"highway": "service"})
        g = graph_of(m1, m2, m3, bay)
        # the stop is a metre from the bay but the shape runs on the main road
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (150, 5), (280, 0)])
        assert r.ways == [1, 2, 3]

    def test_the_shape_beats_a_shorter_road_a_few_metres_off(self):
        shared_in = way(1, [(1, (-100, 0)), (2, (0, 0))])
        # the shape follows the long way round; the chord across is shorter but 8 m off
        round_way = way(2, [(2, (0, 0)), (3, (50, 30)), (4, (250, 30)), (5, (300, 0))])
        chord = way(3, [(2, (0, 0)), (6, (150, 22)), (5, (300, 0))])
        shared_out = way(4, [(5, (300, 0)), (7, (400, 0))])
        g = graph_of(shared_in, round_way, chord, shared_out)
        shape = xy_shape((-100, 0), (0, 0), (50, 30), (250, 30), (300, 0), (400, 0))
        r = match_ways(g, shape, [(-60, 0), (360, 0)])
        assert r.ways == [1, 2, 4]

    def test_a_busway_far_from_the_shape_does_not_win(self):
        shared_in = way(1, [(1, (-100, 0)), (2, (0, 0))])
        near = way(2, [(2, (0, 0)), (3, (300, 0))])
        far = way(3, [(2, (0, 0)), (4, (0, 60)), (5, (300, 60)), (3, (300, 0))], {"highway": "busway"})
        shared_out = way(4, [(3, (300, 0)), (6, (400, 0))])
        g = graph_of(shared_in, near, far, shared_out)
        r = match_ways(g, xy_shape((-100, 0), (400, 0)), [(-60, 0), (360, 0)])
        assert r.ways == [1, 2, 4]

    def test_a_busway_bay_takes_a_stop_beside_it(self):
        m1 = way(1, [(1, (0, 0)), (2, (100, 0))])
        m2 = way(2, [(2, (100, 0)), (3, (200, 0))])
        m3 = way(3, [(3, (200, 0)), (4, (300, 0))])
        bay = way(4, [(2, (100, 0)), (5, (110, 6)), (6, (190, 6)), (3, (200, 0))], {"highway": "busway"})
        g = graph_of(m1, m2, m3, bay)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (150, 5), (280, 0)])
        assert r.ways == [1, 4, 3]
        assert r.broken == 0

    def test_a_busway_within_the_band_takes_the_stop_and_the_stretch_between(self):
        m1 = way(1, [(1, (0, 0)), (2, (100, 0))])
        main = way(5, [(2, (100, 0)), (3, (200, 0))])
        busway = way(2, [(2, (100, 0)), (6, (110, 15)), (7, (190, 15)), (3, (200, 0))], {"highway": "busway"})
        m3 = way(3, [(3, (200, 0)), (4, (300, 0))])
        g = graph_of(m1, main, busway, m3)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (150, 14), (280, 0)])
        assert r.ways == [1, 2, 3]
        assert r.broken == 0

    def test_a_busway_dead_end_is_left_for_the_road_when_that_leaves_a_gap(self):
        m1 = way(1, [(1, (0, 0)), (2, (100, 0))])
        main = way(5, [(2, (100, 0)), (3, (200, 0))])
        m3 = way(3, [(3, (200, 0)), (4, (300, 0))])
        stub = way(2, [(2, (100, 0)), (6, (110, 15)), (7, (190, 15))], {"highway": "busway"})
        g = graph_of(m1, main, m3, stub)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (150, 14), (280, 0)])
        assert r.ways == [1, 5, 3]
        assert r.broken == 0

    def test_a_busway_35_m_from_the_shape_does_not_take_a_stop(self):
        m1 = way(1, [(1, (0, 0)), (2, (100, 0))])
        main = way(2, [(2, (100, 0)), (3, (200, 0))])
        m3 = way(3, [(3, (200, 0)), (4, (300, 0))])
        far = way(4, [(2, (100, 0)), (6, (110, 35)), (7, (190, 35)), (3, (200, 0))], {"highway": "busway"})
        g = graph_of(m1, main, m3, far)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (150, 33), (280, 0)])
        assert r.ways == [1, 2, 3]

    def test_a_bus_road_that_needs_a_loop_back_along_the_shape_is_not_taken(self):
        # a one-way bus road beside the last stop, reached only by a ring that goes
        # back 150 m: the road the shape follows is used instead
        m1 = way(1, [(1, (0, 0)), (2, (200, 0))])
        m2 = way(2, [(2, (200, 0)), (3, (300, 0))])
        ring = way(3, [(3, (300, 0)), (8, (300, 100)), (9, (150, 100)), (10, (150, 3))])
        bus = way(
            4,
            [(10, (150, 3)), (11, (270, 3)), (12, (290, 3))],
            {"highway": "service", "bus": "designated", "access": "no", "oneway": "yes"},
        )
        g = graph_of(m1, m2, ring, bus)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (280, 2)])
        assert r.ways == [1, 2]
        assert r.broken == 0

    def _two_roads_that_do_not_meet(self):
        # the busway runs on the shape; a one-way service road 10 m beside it passes
        # nearer the last stop but is reached only by a ring that goes back 200 m
        b1 = way(1, [(1, (0, 0)), (2, (150, 0))], {"highway": "busway"})
        b2 = way(2, [(2, (150, 0)), (3, (300, 0))], {"highway": "busway"})
        ring = way(3, [(3, (300, 0)), (8, (300, 60)), (9, (100, 60)), (10, (100, 10))])
        side = way(
            4,
            [(10, (100, 10)), (11, (190, 10)), (12, (210, 10))],
            {"highway": "service", "oneway": "yes"},
        )
        return graph_of(b1, b2, ring, side), xy_shape((0, 0), (300, 0)), [(20, 0), (200, 11)]

    def test_the_road_the_shape_follows_is_tried_when_the_nearest_one_leaves_a_loop(self):
        g, shape, stops = self._two_roads_that_do_not_meet()
        r = match_ways(g, shape, stops, MatchParams(snap_shape_weight=0.0))
        assert r.ways == [1, 2]
        assert r.broken == 0

    def test_that_road_is_not_tried_when_it_is_too_far_from_the_shape(self):
        g, shape, stops = self._two_roads_that_do_not_meet()
        params = MatchParams(snap_shape_weight=0.0, max_anchor_shape_distance=-1.0)
        r = match_ways(g, shape, stops, params)
        assert r.ways == [1, 2, 3, 4]

    def test_a_bus_road_a_little_further_from_the_shape_but_going_the_same_way_is_taken(self):
        m1 = way(1, [(1, (0, 0)), (2, (100, 0))])
        main = way(5, [(2, (100, 0)), (3, (200, 0))])
        busway = way(2, [(2, (100, 0)), (6, (110, 20)), (7, (190, 20)), (3, (200, 0))], {"highway": "busway"})
        m3 = way(3, [(3, (200, 0)), (4, (300, 0))])
        g = graph_of(m1, main, busway, m3)
        r = match_ways(g, xy_shape((0, 0), (300, 0)), [(20, 0), (150, 19), (280, 0)])
        assert r.ways == [1, 2, 3]

    def test_params_are_overridable(self):
        assert MatchParams(tau=30.0).tau == 30.0
        assert MatchParams().bus_only_factor < 1 < MatchParams().service_factor
