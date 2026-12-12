"""Stops that are already mapped as ways (platform lines/areas) match like nodes."""

from unittest.mock import patch

import polars as pl

from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMNode, OSMWay

# A 41 m platform running west from A along one latitude
A = (-22.9, -43.68)
B = (-22.9, -43.6804)


def _way(way_id, points, tags=None, **extra):
    return {
        "type": "way",
        "id": way_id,
        "version": 3,
        "nodes": list(range(1, len(points) + 1)),
        "geometry": [{"lat": la, "lon": lo} for la, lo in points],
        "tags": tags or {"highway": "bus_stop", "public_transport": "platform"},
        **extra,
    }


def _node(node_id, lat, lon, tags=None):
    return {
        "type": "node",
        "id": node_id,
        "version": 2,
        "lat": lat,
        "lon": lon,
        "tags": tags or {"highway": "bus_stop", "public_transport": "platform"},
    }


def _stops(*rows):
    return pl.DataFrame(
        {
            "stop_id": [r[0] for r in rows],
            "lat": [r[1] for r in rows],
            "lon": [r[2] for r in rows],
            "name": [r[3] if len(r) > 3 else "Stop" for r in rows],
        }
    )


def _run(elements, stops, add_missing=False, radius=10.0, builder=None):
    builder = builder or OSMRelationBuilder(add_missing_stops=add_missing)
    with patch("gtfstoosm.overpass.query", return_value={"elements": elements}) as q:
        found = builder._get_stop_objects(stops, add_missing, radius)
    return builder, found, q


class TestDistanceToLine:
    def test_distance_is_to_the_line_not_the_centre(self):
        d = OSMRelationBuilder._distance_to_polyline([A, B], -22.90003, -43.68)
        assert 3.0 < d < 3.6  # 3.3 m above the end point
        centre = (-22.9, -43.6802)
        centre_d = OSMRelationBuilder()._calculate_distance(-22.90003, -43.68, *centre)
        assert centre_d > 15  # what a centroid match would have measured

    def test_distance_to_the_middle_of_a_segment(self):
        d = OSMRelationBuilder._distance_to_polyline([A, B], -22.90002, -43.6802)
        assert 2.0 < d < 2.4

    def test_inside_a_closed_way_is_zero(self):
        ring = [
            (-22.9, -43.68),
            (-22.9, -43.6801),
            (-22.9001, -43.6801),
            (-22.9001, -43.68),
            (-22.9, -43.68),
        ]
        assert OSMRelationBuilder._distance_to_polyline(ring, -22.90005, -43.68005) == 0.0
        # 0.0002 degrees of longitude west of the ring is about 20 m from its edge
        assert OSMRelationBuilder._distance_to_polyline(ring, -22.9, -43.6803) > 15

    def test_open_way_has_no_inside(self):
        # three points that would enclose the stop if they were closed
        hook = [(-22.9, -43.68), (-22.9, -43.6801), (-22.9001, -43.6801)]
        assert OSMRelationBuilder._distance_to_polyline(hook, -22.90005, -43.68005) > 3


class TestMatchingWays:
    def test_stop_at_the_end_of_a_long_platform_matches_it(self):
        _, found, _ = _run([_way(900, [A, B])], _stops(("s1", -22.90003, -43.68)))
        assert [type(e) for e in found] == [OSMWay]
        assert found[0].id == 900
        assert found[0].geometry[0] == A

    def test_too_far_from_the_line_creates_a_stop_instead(self):
        # 20 m from the line: outside the 10 m radius even though a way is there
        builder, found, _ = _run(
            [_way(900, [A, B])], _stops(("s1", -22.90018, -43.6802)), add_missing=True
        )
        assert [type(e) for e in found] == [OSMNode]
        assert found[0].id < 0
        assert builder.new_stops == found

    def test_station_buildings_are_never_matched(self):
        ring = [(-22.9, -43.68), (-22.9, -43.6801), (-22.9001, -43.6801), (-22.9, -43.68)]
        station = _way(
            901,
            ring,
            {"amenity": "bus_station", "public_transport": "station", "building": "yes"},
        )
        _, found, _ = _run([station], _stops(("s1", -22.90005, -43.68005)), add_missing=True)
        assert [type(e) for e in found] == [OSMNode]
        assert found[0].id < 0

    def test_a_way_without_geometry_is_ignored(self):
        bare = {"type": "way", "id": 902, "nodes": [1, 2], "tags": {"highway": "bus_stop"}}
        _, found, _ = _run([bare], _stops(("s1", -22.9, -43.68)), add_missing=True)
        assert found[0].id < 0

    def test_a_way_serves_one_stop_per_query(self):
        stops = _stops(("s1", -22.90003, -43.68), ("s2", -22.90003, -43.6802))
        _, found, _ = _run([_way(900, [A, B])], stops, add_missing=True)
        assert found[0].id == 900
        assert found[1].id < 0  # the second stop does not reuse the platform

    def test_a_node_wins_a_tie_with_a_way(self):
        elements = [
            _way(900, [(-22.9, -43.68), (-22.9, -43.6801)]),
            _node(7, -22.9, -43.68),
        ]
        _, found, _ = _run(elements, _stops(("s1", -22.9, -43.68)))
        assert [type(e) for e in found] == [OSMNode]

    def test_a_closer_way_beats_a_farther_node(self):
        elements = [
            _node(7, -22.90006, -43.6802),
            _way(900, [A, B]),
        ]
        _, found, _ = _run(elements, _stops(("s1", -22.90001, -43.6802)))
        assert found[0].id == 900

    def test_gtfs_stop_id_on_a_way_matches_from_farther_away(self):
        tagged = _way(
            900,
            [A, B],
            {"highway": "bus_stop", "public_transport": "platform", "gtfs:stop_id": "s1"},
        )
        # 15 m from the line: beyond the radius, inside 2 x radius
        _, found, _ = _run([tagged], _stops(("s1", -22.90013, -43.6802)))
        assert found[0].id == 900

    def test_query_asks_for_ways_and_their_geometry(self):
        _, _, q = _run([], _stops(("s1", -22.9, -43.68)), add_missing=True)
        text = q.call_args.args[0]
        assert 'way["highway"="bus_stop"]' in text
        assert 'way["public_transport"="platform"]' in text
        assert "out meta geom" in text


class TestTaggingAndOutput:
    def test_matched_way_gets_the_gtfs_tags_and_is_written_with_its_nodes(self, tmp_path):
        way = _way(900, [A, B], {"highway": "bus_stop", "public_transport": "platform"})
        builder, found, _ = _run(
            [way], _stops(("s1", -22.90003, -43.68, "Santa Cruz"))
        )
        assert builder.modified_stops == found
        assert found[0].tags["gtfs:stop_id"] == "s1"
        assert found[0].tags["bus"] == "yes"
        assert found[0].tags["name"] == "Santa Cruz"

        out = tmp_path / "o.osc"
        builder.write_to_file(str(out))
        xml = out.read_text()
        assert "<modify>" in xml
        assert '<way id="900"' in xml
        assert "<nd ref='1'></nd>" in xml and "<nd ref='2'></nd>" in xml
        assert '<tag k="gtfs:stop_id" v="s1"></tag>' in xml

    def test_a_way_without_a_highway_tag_gets_no_highway_tag(self):
        # highway=bus_stop is for nodes; a platform drawn as a way gets public_transport only
        bare = _way(900, [A, B], {"public_transport": "platform"})
        _, found, _ = _run([bare], _stops(("s1", -22.90003, -43.68, "Santa Cruz")))
        assert "highway" not in found[0].tags
        assert found[0].tags["bus"] == "yes"
        assert found[0].tags["public_transport"] == "platform"

    def test_a_node_without_a_highway_tag_still_gets_bus_stop(self):
        bare = _node(7, -22.9, -43.68, {"public_transport": "platform"})
        _, found, _ = _run([bare], _stops(("s1", -22.9, -43.68)))
        assert found[0].tags["highway"] == "bus_stop"

    def test_an_existing_highway_tag_on_a_way_is_never_rewritten(self):
        mapped = _way(900, [A, B], {"highway": "bus_stop", "public_transport": "platform"})
        _, found, _ = _run([mapped], _stops(("s1", -22.90003, -43.68)))
        assert found[0].tags["highway"] == "bus_stop"

    def test_a_highway_platform_way_with_bus_yes_is_found(self):
        old_style = _way(900, [A, B], {"highway": "platform", "bus": "yes"})
        _, found, q = _run([old_style], _stops(("s1", -22.90003, -43.68)))
        assert found[0].id == 900
        assert 'way["highway"="platform"]["bus"="yes"]' in q.call_args.args[0]
        # a platform that was not tagged public_transport=platform gets it
        assert found[0].tags["public_transport"] == "platform"
        assert found[0].tags["highway"] == "platform"

    def test_a_way_that_needs_no_change_is_not_written(self, tmp_path):
        done = _way(
            900,
            [A, B],
            {
                "highway": "bus_stop",
                "public_transport": "platform",
                "bus": "yes",
                "name": "Santa Cruz",
                "gtfs:stop_id": "s1",
            },
        )
        builder, _, _ = _run([done], _stops(("s1", -22.90003, -43.68, "Santa Cruz")))
        out = tmp_path / "o.osc"
        builder.write_to_file(str(out))
        assert "<way" not in out.read_text()

    def test_a_node_and_a_way_with_the_same_id_are_both_kept(self):
        elements = [
            _way(5, [A, B]),
            _node(5, -22.9, -43.6802),
        ]
        stops = _stops(("s1", -22.90003, -43.68), ("s2", -22.9, -43.6802))
        builder, found, _ = _run(elements, stops)
        assert {type(e) for e in found} == {OSMWay, OSMNode}
        assert len(builder.modified_stops) == 2

    def test_split_writes_the_modified_way_in_the_first_file(self, tmp_path):
        from gtfstoosm.osm import OSMRelation

        way = _way(900, [A, B])
        builder = OSMRelationBuilder(split=1)
        builder, _, _ = _run([way], _stops(("s1", -22.90003, -43.68)), builder=builder)
        builder.relations = [
            OSMRelation(id=10, version=1, tags={"type": "route", "ref": "1"}),
            OSMRelation(id=11, version=1, tags={"type": "route", "ref": "2"}),
        ]
        for rel in builder.relations:
            rel.original_tags = {}
        out = tmp_path / "o.osc"
        builder.write_to_file(str(out))
        first = (tmp_path / "o-001.osc").read_text()
        second = (tmp_path / "o-002.osc").read_text()
        assert '<way id="900"' in first
        assert "<way" not in second


class TestGtfsName:
    """The OSM name is kept; the feed's name goes in an XML comment, never in a tag."""

    def test_a_different_existing_name_is_kept_and_the_feed_name_is_a_comment(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "Ponto do Seu Zé"})
        builder, found, _ = _run([el], _stops(("s1", A[0], A[1], "Rua A")), radius=10.0)
        assert found[0].tags["name"] == "Ponto do Seu Zé"
        assert "gtfs:name" not in found[0].tags
        assert found[0].xml_comment == "GTFS name: Rua A"
        assert found[0].to_xml().startswith("<!-- GTFS name: Rua A -->\n")

    def test_the_same_name_has_no_comment(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "Rua A"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "Rua A")), radius=10.0)
        assert found[0].xml_comment == ""
        assert "<!--" not in found[0].to_xml()

    def test_a_missing_name_is_filled_in_without_a_comment(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "Rua A")), radius=10.0)
        assert found[0].tags["name"] == "Rua A"
        assert found[0].xml_comment == ""

    def test_a_stale_gtfs_name_tag_is_left_alone(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "X", "gtfs:name": "Old"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "New")), radius=10.0)
        assert found[0].tags["gtfs:name"] == "Old"
        assert found[0].xml_comment == "GTFS name: New"

    def test_xml_characters_stay_as_text_in_the_comment(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "X"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "A & B")), radius=10.0)
        assert found[0].to_xml().startswith("<!-- GTFS name: A & B -->\n")

    def test_a_double_dash_in_the_feed_name_cannot_break_the_comment(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "X"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "A -- B")), radius=10.0)
        assert found[0].to_xml().startswith("<!-- GTFS name: A - - B -->\n")


class TestStopPositions:
    def test_a_stop_position_is_never_matched_or_rewritten(self):
        pos = _node(1, A[0], A[1], {"highway": "bus_stop", "public_transport": "stop_position"})
        builder, found, _ = _run([pos], _stops(("s1", A[0], A[1])), radius=10.0)
        assert found == [] and builder.modified_stops == []  # nothing rewritten

    def test_the_platform_next_to_it_is_still_found(self):
        pos = _node(1, A[0], A[1], {"public_transport": "stop_position", "bus": "yes"})
        plat = _node(2, A[0], A[1] - 0.00003)
        _, found, _ = _run([pos, plat], _stops(("s1", A[0], A[1])), radius=10.0)
        assert [f.id for f in found] == [2]


class TestMatchByRef:
    """platform_code/stop_code only help to match; they are never written."""

    @staticmethod
    def _stop(**codes):
        data = {"stop_id": ["s1"], "lat": [A[0]], "lon": [A[1]], "name": ["Terminal :: A9"]}
        data.update({k: [v] for k, v in codes.items()})
        return pl.DataFrame(data)

    def test_matching_ref_wins_over_a_nearer_platform(self):
        near = _node(1, A[0], A[1])  # on top of the stop, no ref
        way = _way(2, [(A[0], A[1] - 0.00004), (A[0], A[1] - 0.00008)],
                   {"highway": "platform", "bus": "yes", "ref": "A9"})  # ~3-7 m away
        _, found, _ = _run([near, way], self._stop(platform_code="A9"), radius=10.0)
        assert [f.id for f in found] == [2]
        assert isinstance(found[0], OSMWay)

    def test_ignores_case_and_spaces(self):
        near = _node(1, A[0], A[1])
        other = _node(2, A[0], A[1] - 0.00005, {"highway": "bus_stop", "ref": " a9 "})
        _, found, _ = _run([near, other], self._stop(platform_code="A9"), radius=10.0)
        assert [f.id for f in found] == [2]

    def test_stop_code_is_used_too(self):
        near = _node(1, A[0], A[1])
        other = _node(2, A[0], A[1] - 0.00005, {"highway": "bus_stop", "ref": "TALA09"})
        _, found, _ = _run([near, other], self._stop(stop_code="TALA09"), radius=10.0)
        assert [f.id for f in found] == [2]

    def test_a_far_platform_with_the_same_ref_is_not_used(self):
        # same ref in another terminal, 100 m away: the nearby one is taken
        near = _node(1, A[0], A[1])
        far = _node(2, A[0], A[1] - 0.001, {"highway": "bus_stop", "ref": "A9"})
        _, found, _ = _run([near, far], self._stop(platform_code="A9"), radius=10.0)
        assert [f.id for f in found] == [1]

    def test_gtfs_stop_id_still_has_priority(self):
        by_id = _node(1, A[0], A[1] - 0.00005,
                      {"highway": "bus_stop", "gtfs:stop_id": "s1"})
        by_ref = _node(2, A[0], A[1], {"highway": "bus_stop", "ref": "A9"})
        _, found, _ = _run([by_id, by_ref], self._stop(platform_code="A9"), radius=10.0)
        assert [f.id for f in found] == [1]

    def test_without_ref_columns_it_is_plain_proximity(self):
        near = _node(1, A[0], A[1])
        _, found, _ = _run([near], _stops(("s1", A[0], A[1])), radius=10.0)
        assert [f.id for f in found] == [1]

    def test_the_ref_is_never_written_to_the_platform(self):
        other = _node(2, A[0], A[1], {"highway": "bus_stop", "name": "X"})
        builder, found, _ = _run([other], self._stop(platform_code="A9", stop_code="TALA09"), radius=10.0)
        assert "ref" not in found[0].tags
        assert not any(v in ("A9", "TALA09") for v in found[0].tags.values())

    def test_locations_carry_the_ref_columns(self):
        stops = pl.DataFrame({
            "stop_id": ["s1"], "stop_lat": [-22.9], "stop_lon": [-43.2],
            "stop_name": ["X"], "platform_code": ["A9"], "stop_code": [None],
        })
        out = OSMRelationBuilder()._get_stop_locations(["s1"], stops)
        assert out["platform_code"].to_list() == ["A9"]


class TestOverwriteStopName:
    def test_with_overwrite_the_stop_name_is_replaced(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "Ponto do Seu Zé"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "Rua A")), radius=10.0,
                           builder=OSMRelationBuilder(overwrite=True))
        assert found[0].tags["name"] == "Rua A"

    def test_without_overwrite_the_stop_name_is_kept(self):
        el = _node(1, A[0], A[1], {"highway": "bus_stop", "name": "Ponto do Seu Zé"})
        _, found, _ = _run([el], _stops(("s1", A[0], A[1], "Rua A")), radius=10.0)
        assert found[0].tags["name"] == "Ponto do Seu Zé"
