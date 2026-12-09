"""The throwaway terminal_stops script: pairing, moving and creating platforms."""

import importlib.util
import sys
from pathlib import Path

from gtfstoosm.osm import OSMNode, OSMWay

_spec = importlib.util.spec_from_file_location(
    "terminal_stops", Path(__file__).parent.parent / "scripts" / "terminal_stops.py"
)
ts = importlib.util.module_from_spec(_spec)
sys.modules["terminal_stops"] = ts  # dataclasses looks the module up while loading
_spec.loader.exec_module(ts)

LAT, LON = -22.9, -43.68
DEG_M = 1 / 111_000  # one metre in degrees of latitude


def _p(stop_id, code, dlat_m=0.0, name=None):
    return ts.Platform(stop_id, name or f"Terminal :: Plataforma {code}", LAT + dlat_m * DEG_M, LON, code)


def _n(node_id, dlat_m=0.0, **tags):
    n = OSMNode(id=node_id, version=2, lat=LAT + dlat_m * DEG_M, lon=LON, tags=dict(tags))
    n.original_tags = dict(tags)
    return n


def _run(platforms, candidates, vertices=frozenset(), **kw):
    return ts.plan(platforms, candidates, set(vertices), **kw)


def test_creates_a_node_when_the_platform_is_missing():
    items, new, changed = _run([_p("s1", "A9")], [])
    assert items[0].how == "new" and not changed
    assert new[0].tags["gtfs:stop_id"] == "s1"
    assert new[0].tags["highway"] == "bus_stop" and new[0].id < 0
    assert new[0].tags["ref"] == "A9"


def test_no_create_leaves_it_out():
    items, new, _ = _run([_p("s1", "A9")], [], create=False)
    assert items[0].how == "none" and not new


def test_ref_is_only_a_short_platform_code():
    _, new, _ = _run([_p("s1", "A9"), _p("s2", "Norte")], [])
    assert new[0].tags["ref"] == "A9" and "ref" not in new[1].tags


def test_no_ref_flag():
    _, new, _ = _run([_p("s1", "A9")], [], ref=False)
    assert "ref" not in new[0].tags


def test_stop_code_goes_to_gtfs_stop_code():
    p = _p("s1", "A9")
    p.stop_code = "TALA09"
    _, new, _ = _run([p], [], ref=False)
    assert new[0].tags["gtfs:stop_code"] == "TALA09" and "ref" not in new[0].tags
    _, new, _ = _run([_p("s2", "A9")], [])
    assert "gtfs:stop_code" not in new[0].tags  # the feed has none


def test_existing_platform_keeps_its_ref_and_gets_the_missing_ones():
    p = _p("s1", "A9")
    p.stop_code = "TALA09"
    mine = _n(1, 1.0, highway="bus_stop", ref="A9")  # same ref: not touched
    _run([p], [mine])
    assert mine.tags["ref"] == "A9" and mine.tags["gtfs:stop_code"] == "TALA09"
    bare = _n(2, 1.0, highway="bus_stop")
    _run([p], [bare])
    assert bare.tags["ref"] == "A9" and bare.tags["gtfs:stop_code"] == "TALA09"


def test_existing_node_gets_the_stop_id_and_is_moved():
    node = _n(1, 5.0, highway="bus_stop", name="X")
    items, new, changed = _run([_p("s1", "A9")], [node])
    assert items[0].how == "proximity" and not new and changed == [node]
    assert node.tags["gtfs:stop_id"] == "s1" and node.tags["bus"] == "yes"
    assert node.tags["name"] == "Terminal :: Plataforma A9"  # the GTFS name replaces "X"
    assert any("name 'X' -> 'Terminal :: Plataforma A9'" in a for a in items[0].actions)
    assert abs(node.lat - LAT) < 1e-9  # moved to the GTFS position


def test_a_vertex_of_a_way_is_not_moved():
    node = _n(1, 5.0, highway="bus_stop")
    items, _, _ = _run([_p("s1", "A9")], [node], vertices={1})
    assert node.lat != LAT and any("NOT moved" in a for a in items[0].actions)


def test_no_move_and_max_move():
    node = _n(1, 5.0, highway="bus_stop")
    _run([_p("s1", "A9")], [node], move=False)
    assert node.lat != LAT
    far = _n(2, 30.0, highway="bus_stop", ref="A9")
    items, _, _ = _run([_p("s1", "A9")], [far], max_move=20.0)
    assert far.lat != LAT and any("NOT moved" in a for a in items[0].actions)


def test_stop_id_beats_ref_beats_proximity():
    by_id = _n(1, 30.0, **{"gtfs:stop_id": "s1"})
    by_ref = _n(2, 20.0, ref="A9")
    nearest = _n(3, 1.0)
    items, _, _ = _run([_p("s1", "A9")], [nearest, by_ref, by_id])
    assert items[0].element is by_id and items[0].how == "gtfs:stop_id"
    items, _, _ = _run([_p("s1", "A9")], [_n(3, 1.0), _n(2, 20.0, ref="A9")])
    assert items[0].how == "ref" and items[0].element.id == 2


def test_a_neighbour_with_another_ref_is_not_adopted():
    other = _n(1, 1.0, highway="bus_stop", ref="A10")
    items, new, _ = _run([_p("s1", "A9")], [other])
    assert items[0].how == "new" and len(new) == 1
    assert "gtfs:stop_id" not in other.tags


def test_the_skipped_neighbour_is_pointed_out_and_loose_adopts_it():
    other = _n(1, 2.0, highway="bus_stop", ref="D4")
    items, new, _ = _run([_p("s1", "D16")], [other])
    assert items[0].how == "new" and any("node/1" in a and "--loose" in a for a in items[0].actions)
    assert not any("--loose" in a for a in _run([_p("s1", "C9")], [_way_line()])[0][0].actions)
    items, new, changed = _run([_p("s1", "D16")], [other], loose=True)
    assert items[0].how == "proximity" and not new and other.tags["gtfs:stop_id"] == "s1"


def _way_line():
    line = OSMWay(id=9, version=1, nodes=[1, 2], geometry=[(LAT, LON), (LAT, LON - 0.00004)],
                  tags={"public_transport": "platform", "ref": "C"})
    line.original_tags = dict(line.tags)
    return line


def test_loose_never_adopts_a_way_with_another_ref():
    line = _way_line()
    items, new, _ = _run([_p("s1", "C9")], [line], loose=True)
    assert items[0].how == "new" and "gtfs:stop_id" not in line.tags


def test_each_osm_element_is_used_once():
    node = _n(1, 1.0, highway="bus_stop")
    items, new, _ = _run([_p("s1", "A9", 0.0), _p("s2", "A10", 2.0)], [node])
    assert sorted(i.how for i in items) == ["new", "proximity"] and len(new) == 1


def test_a_way_gets_tags_but_is_never_moved():
    way = OSMWay(id=9, version=1, nodes=[1, 2],
                 geometry=[(LAT, LON), (LAT, LON - 0.00004)], tags={"public_transport": "platform"})
    way.original_tags = dict(way.tags)
    items, _, changed = _run([_p("s1", "A9")], [way])
    assert changed == [way] and way.tags["highway"] == "platform"
    assert way.geometry[0] == (LAT, LON)


def test_the_name_is_escaped_for_the_xml():
    _, new, _ = _run([_p("s1", "A9", name='A & "B"')], [])
    assert new[0].tags["name"] == "A &amp; &quot;B&quot;"


FOOTWAY = {"highway": "footway", "public_transport": "platform"}
ROAD = {"highway": "service", "oneway": "yes"}


def test_stop_positions_are_told_apart_from_platforms():
    is_sp = ts.is_stop_position
    stop = {"public_transport": "stop_position", "highway": "bus_stop"}
    bare = {"highway": "bus_stop", "bus": "yes"}
    # on a road: a stop position, unless it says it is a platform
    assert is_sp(stop, [ROAD]) and is_sp(bare, [ROAD])
    assert not is_sp({"highway": "bus_stop", "public_transport": "platform"}, [ROAD])
    # on a footway: the platform, even when tagged stop_position
    assert not is_sp(stop, [FOOTWAY]) and not is_sp(bare, [FOOTWAY])
    # on a footway AND a road (a junction): the road wins
    assert is_sp(bare, [FOOTWAY, ROAD])
    # on no way: only an explicit stop_position is one
    assert is_sp(stop, []) and not is_sp(bare, [])


def test_what_is_a_road():
    assert ts.is_road({"highway": "service"}) and ts.is_road({"highway": "primary"})
    assert ts.is_road({"railway": "tram"})
    assert not any(ts.is_road({"highway": h}) for h in ("footway", "pedestrian", "path", "steps"))
    assert not ts.is_road({"building": "yes"}) and not ts.is_road({})


def test_gtfs_tags_are_taken_off_stop_positions_and_nothing_else():
    marked = _n(1, public_transport="stop_position", bus="yes", name="Ponto",
                **{"gtfs:stop_id": "s1", "gtfs:stop_code": "TAL1"})
    clean = _n(2, public_transport="stop_position")
    cleaned = ts.strip_gtfs_tags([marked, clean])
    assert [n.id for n, _ in cleaned] == [1]
    assert cleaned[0][1] == {"gtfs:stop_id": "s1", "gtfs:stop_code": "TAL1"}
    assert marked.tags == {"public_transport": "stop_position", "bus": "yes", "name": "Ponto"}
    assert marked.tags != marked.original_tags  # so the .osc carries the change
    assert clean.tags == clean.original_tags


def test_the_cleaned_node_is_written_as_a_modify(tmp_path):
    node = _n(5, public_transport="stop_position", **{"gtfs:stop_id": "s1"})
    ts.strip_gtfs_tags([node])
    path = tmp_path / "x.osc"
    ts.write_osc(str(path), [], [node])
    text = path.read_text()
    assert "<modify>" in text and 'id="5"' in text and 'k="gtfs:' not in text
    assert 'k="public_transport" v="stop_position"' in text


def _fetch(elements):
    from unittest.mock import patch

    with patch.object(ts.overpass, "query", return_value={"elements": elements}):
        return ts.fetch_candidates([_p("s1", "A9")], 50.0)


def _node_el(node_id, **tags):
    return {"type": "node", "id": node_id, "version": 1, "lat": LAT, "lon": LON, "tags": tags}


def test_fetch_ignores_stop_positions_on_roads():
    elements = [
        _node_el(1, highway="bus_stop", public_transport="stop_position"),  # on no way
        _node_el(2, highway="bus_stop"),  # on the road below
        _node_el(3, highway="bus_stop", public_transport="platform"),
        {"type": "way", "id": 50, "nodes": [2, 9], "tags": ROAD},  # parent, no version
    ]
    candidates, vertices, ignored = _fetch(elements)
    assert [c.id for c in candidates] == [3]
    assert sorted(n.id for n in ignored) == [1, 2] and vertices == {2, 9}


def test_a_node_on_a_footway_is_a_platform_even_if_tagged_stop_position():
    elements = [
        _node_el(1, highway="bus_stop", public_transport="stop_position", bus="yes"),
        _node_el(2, highway="bus_stop"),
        {"type": "way", "id": 50, "nodes": [1, 2], "tags": {"highway": "footway"}},
    ]
    candidates, _, ignored = _fetch(elements)
    assert sorted(c.id for c in candidates) == [1, 2] and not ignored


def test_the_wrong_tag_of_such_a_node_is_fixed_by_the_plan():
    node = _n(1, 0.5, highway="bus_stop", public_transport="stop_position", bus="yes")
    items, _, changed = _run([_p("s1", "A9")], [node], vertices={1})
    assert node.tags["public_transport"] == "platform"
    assert changed == [node] and "public_transport" in "".join(items[0].actions)


def test_a_name_matching_several_terminals_gives_them_all_together():
    terminals = [
        ts.Terminal("a", "Terminal Mato Alto", [_p("s1", "A1")]),
        ts.Terminal("b", "Terminal Mato Alto - Norte", [_p("s2", "N1"), _p("s3", "N2")]),
        ts.Terminal("c", "Terminal Mato Alto - Sul", [_p("s4", "S1")]),
        ts.Terminal("d", "Terminal Alvorada", [_p("s5", "C1")]),
    ]
    both = ts.find_terminal(terminals, "mato alto")
    assert [p.stop_id for p in both.platforms] == ["s1", "s2", "s3", "s4"]
    assert both.stop_id == "a,b,c"
    assert both.name == "Terminal Mato Alto + Terminal Mato Alto - Norte + Terminal Mato Alto - Sul"
    # an exact stop_id still picks just one, and a unique name is unchanged
    assert ts.find_terminal(terminals, "b").platforms == terminals[1].platforms
    assert ts.find_terminal(terminals, "alvorada") is terminals[3]


def test_no_terminal_found_lists_the_options(capsys):
    import pytest

    with pytest.raises(SystemExit) as exit_info:
        ts.find_terminal([ts.Terminal("a", "Terminal Alvorada")], "xyz")
    assert "matches no terminal" in str(exit_info.value) and "Terminal Alvorada" in str(exit_info.value)


def test_find_terminal_ignores_accents_and_case():
    terminals = [ts.Terminal("t1", "Terminal Jardim Oceânico"), ts.Terminal("t2", "Terminal Alvorada")]
    assert ts.find_terminal(terminals, "oceanico").stop_id == "t1"
    assert ts.find_terminal(terminals, "t2").name == "Terminal Alvorada"


def _line(way_id=9, **tags):
    line = OSMWay(id=way_id, version=1, nodes=[1, 2], geometry=[(LAT, LON), (LAT, LON - 0.00004)],
                  tags={"public_transport": "platform", "ref": "C", **tags})
    line.original_tags = dict(line.tags)
    return line


def test_a_stamped_platform_line_loses_the_id_when_a_node_is_created():
    line = _line(**{"gtfs:stop_id": "s1", "gtfs:stop_code": "TALC09"})
    items, new, changed = _run([_p("s1", "C9")], [line])
    assert items[0].how == "new" and len(new) == 1  # the line is not taken for the stop
    assert "gtfs:stop_id" not in line.tags and "gtfs:stop_code" not in line.tags
    assert line.tags["ref"] == "C" and line in changed  # the rest stays, and it is written
    assert any("way/9" in a for a in items[0].actions)


def test_a_stamped_line_loses_the_id_when_an_existing_node_is_edited():
    line = _line(**{"gtfs:stop_id": "s1"})
    node = _n(1, 1.0, highway="bus_stop", ref="C9")
    items, new, changed = _run([_p("s1", "C9")], [line, node])
    assert items[0].element is node and not new
    assert "gtfs:stop_id" not in line.tags and line in changed
    assert node.tags["gtfs:stop_id"] == "s1"


def test_a_way_that_is_the_stops_own_element_keeps_its_id():
    way = OSMWay(id=7, version=1, nodes=[1, 2], geometry=[(LAT, LON), (LAT, LON - 0.00004)],
                 tags={"public_transport": "platform", "gtfs:stop_id": "s1"})  # no ref: not a line
    way.original_tags = dict(way.tags)
    items, new, _ = _run([_p("s1", "C9")], [way])
    assert items[0].element is way and way.tags["gtfs:stop_id"] == "s1" and not new


def test_other_stops_ids_on_a_way_are_left_alone():
    line = _line(**{"gtfs:stop_id": "other"})
    _run([_p("s1", "C9")], [line])
    assert line.tags["gtfs:stop_id"] == "other"


def test_a_name_that_already_matches_is_not_a_change():
    node = _n(1, 0.0, highway="bus_stop", public_transport="platform", bus="yes",
              name="Terminal :: Plataforma A9", **{"gtfs:stop_id": "s1"})
    items, _, changed = _run([_p("s1", "A9")], [node], ref=False)
    assert changed == [] and not any("name" in a for a in items[0].actions)


def test_a_missing_name_is_added():
    node = _n(1, 1.0, highway="bus_stop")
    items, _, _ = _run([_p("s1", "A9")], [node])
    assert node.tags["name"] == "Terminal :: Plataforma A9" and "name added" in items[0].actions


def test_a_name_with_xml_characters_is_escaped_when_it_replaces():
    node = _n(1, 1.0, highway="bus_stop", name="old")
    _run([_p("s1", "A9", name='A & "B"')], [node])
    assert node.tags["name"] == "A &amp; &quot;B&quot;"


def test_no_ways_never_matches_a_way():
    way = OSMWay(id=7, version=1, nodes=[1, 2], geometry=[(LAT, LON), (LAT, LON - 0.00004)],
                 tags={"public_transport": "platform", "gtfs:stop_id": "s1"})  # would match by id
    way.original_tags = dict(way.tags)
    items, new, _ = _run([_p("s1", "A9")], [way], ways=False)
    assert items[0].how == "new" and len(new) == 1
    items, new, _ = _run([_p("s1", "A9")], [way])  # default: the way is the stop
    assert items[0].element is way and not new


def test_no_ways_still_matches_nodes_and_takes_the_id_off_a_stamped_way():
    line = _line(**{"gtfs:stop_id": "s1"})
    node = _n(1, 1.0, highway="bus_stop")
    items, new, changed = _run([_p("s1", "A9")], [line, node], ways=False)
    assert items[0].element is node and not new
    assert "gtfs:stop_id" not in line.tags and line in changed
    assert node.tags["gtfs:stop_id"] == "s1"


def test_no_ways_does_not_point_at_a_way_as_a_rival():
    line = _line()
    items, new, _ = _run([_p("s1", "C9")], [line], ways=False)
    assert items[0].how == "new" and items[0].actions == ["create"]
