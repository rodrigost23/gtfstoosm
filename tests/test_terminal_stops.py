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
    assert node.tags["name"] == "X"  # never overwritten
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


def test_stop_positions_are_told_apart_from_platforms():
    is_sp = ts.is_stop_position
    assert is_sp({"public_transport": "stop_position", "highway": "bus_stop"}, on_way=False)
    assert is_sp({"highway": "bus_stop", "bus": "yes"}, on_way=True)  # on a way, not a platform
    assert not is_sp({"highway": "bus_stop", "public_transport": "platform"}, on_way=True)
    assert not is_sp({"highway": "bus_stop"}, on_way=False)  # alone, off any way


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


def test_fetch_ignores_stop_positions():
    elements = [
        {"type": "node", "id": 1, "version": 1, "lat": LAT, "lon": LON,
         "tags": {"highway": "bus_stop", "public_transport": "stop_position"}},
        {"type": "node", "id": 2, "version": 1, "lat": LAT, "lon": LON,
         "tags": {"highway": "bus_stop"}},  # a vertex of a way below
        {"type": "node", "id": 3, "version": 1, "lat": LAT, "lon": LON,
         "tags": {"highway": "bus_stop", "public_transport": "platform"}},
        {"type": "way", "id": 50, "nodes": [2, 9]},  # skeleton only: lists the vertices
    ]
    from unittest.mock import patch

    with patch.object(ts.overpass, "query", return_value={"elements": elements}):
        candidates, vertices, ignored = ts.fetch_candidates([_p("s1", "A9")], 50.0)
    assert [c.id for c in candidates] == [3]
    assert sorted(n.id for n in ignored) == [1, 2] and vertices == {2, 9}


def test_find_terminal_ignores_accents_and_case():
    terminals = [ts.Terminal("t1", "Terminal Jardim Oceânico"), ts.Terminal("t2", "Terminal Alvorada")]
    assert ts.find_terminal(terminals, "oceanico").stop_id == "t1"
    assert ts.find_terminal(terminals, "t2").name == "Terminal Alvorada"
