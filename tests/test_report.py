"""The HTML report: geometry fetching, page rendering and the --html-report option."""

import json
import re

import pytest

from gtfstoosm import report
from gtfstoosm.cli import parse_args


def fake_api(ways_by_id: dict[int, dict], nodes_by_id: dict[int, tuple[float, float]], calls: list):
    """A get_json stand-in for ways.json / nodes.json that records each URL."""

    def get_json(url: str) -> dict:
        calls.append(url)
        if "/ways.json?ways=" in url:
            ids = [int(i) for i in url.split("ways=")[1].split(",")]
            elements = []
            for i in ids:
                if i in ways_by_id:
                    elements.append({"type": "way", "id": i, **ways_by_id[i]})
            return {"elements": elements}
        if "/nodes.json?nodes=" in url:
            ids = [int(i) for i in url.split("nodes=")[1].split(",")]
            return {
                "elements": [
                    {"type": "node", "id": i, "lat": nodes_by_id[i][0], "lon": nodes_by_id[i][1]}
                    for i in ids
                ]
            }
        raise AssertionError(f"unexpected URL {url}")

    return get_json


@pytest.fixture
def api():
    ways = {
        10: {"nodes": [1, 2], "tags": {"highway": "busway", "name": "Transoeste", "oneway": "yes"}},
        11: {"nodes": [2, 3], "tags": {"highway": "trunk", "name": "Via <b>x</b>"}},
        12: {"nodes": [3, 4], "tags": {"highway": "trunk"}},
    }
    nodes = {1: (-22.90, -43.60), 2: (-22.91, -43.61), 3: (-22.92, -43.62), 4: (-22.93, -43.63)}
    calls: list[str] = []
    return ways, nodes, calls


class TestRoles:
    def test_stop_and_platform_roles_are_not_road_ways(self):
        for role in ("platform", "platform_entry_only", "platform_exit_only", "stop", "stop_entry_only"):
            assert report.is_stop_or_platform(role)
        for role in ("", "forward", "backward", "route"):
            assert not report.is_stop_or_platform(role)


class TestFetchWays:
    def test_geometry_and_tags(self, api):
        ways, nodes, calls = api
        geom = report.fetch_ways([10, 11], fake_api(ways, nodes, calls))
        assert geom[10]["coords"] == [nodes[1], nodes[2]]
        assert geom[10]["tags"]["highway"] == "busway"
        assert geom[11]["coords"] == [nodes[2], nodes[3]]

    def test_one_way_request_and_one_node_request_for_a_small_set(self, api):
        ways, nodes, calls = api
        report.fetch_ways([10, 11, 12], fake_api(ways, nodes, calls))
        assert len(calls) == 2
        assert calls[0].startswith(report.API + "/ways.json?ways=")
        assert calls[1].startswith(report.API + "/nodes.json?nodes=")

    def test_batches_of_100_ids(self):
        ways = {i: {"nodes": [i, i + 1000000], "tags": {}} for i in range(1, 251)}
        nodes = {}
        for i in range(1, 251):
            nodes[i] = (-22.9, -43.6)
            nodes[i + 1000000] = (-22.8, -43.5)
        calls: list[str] = []
        geom = report.fetch_ways(list(ways), fake_api(ways, nodes, calls))
        assert len(geom) == 250
        way_calls = [c for c in calls if "/ways.json" in c]
        assert len(way_calls) == 3  # 100 + 100 + 50

    def test_duplicates_are_asked_for_once(self, api):
        ways, nodes, calls = api
        report.fetch_ways([10, 10, 10], fake_api(ways, nodes, calls))
        assert calls[0].count(",") == 0


class TestRender:
    def route(self, **kw):
        base = dict(
            name="BRT 10: Santa Cruz → Alvorada",
            ref="10",
            existing_id=5946265,
            shape=[(-22.90, -43.60), (-22.93, -43.63)],
            stops=[("s1", -22.90, -43.60), ("s2", -22.93, -43.63)],
            live_ways=[10, 11],
            graph_ways=[10, 12],
        )
        base.update(kw)
        return report.ReportRoute(**base)

    def embedded(self, html: str) -> dict:
        match = re.search(r"const DATA = (.*?);\n", html, re.S)
        assert match, "no embedded data"
        return json.loads(match.group(1))

    def test_data_is_embedded_and_parses(self, api):
        ways, nodes, calls = api
        geom = report.fetch_ways([10, 11, 12], fake_api(ways, nodes, calls))
        html = report.render_html([self.route()], geom, "Test")
        data = self.embedded(html)
        assert data["routes"][0]["live"] == [10, 11]
        assert data["routes"][0]["graph"] == [10, 12]
        assert data["routes"][0]["kind"] == "matched existing relation 5946265"
        assert set(data["ways"]) == {"10", "11", "12"}

    def test_new_route_is_labelled_new(self, api):
        ways, nodes, calls = api
        geom = report.fetch_ways([10, 12], fake_api(ways, nodes, calls))
        html = report.render_html([self.route(existing_id=None, live_ways=[])], geom, "T")
        assert self.embedded(html)["routes"][0]["kind"] == "new relation"

    def test_way_ids_missing_from_geometry_are_left_out(self, api):
        ways, nodes, calls = api
        geom = report.fetch_ways([10], fake_api(ways, nodes, calls))
        data = self.embedded(report.render_html([self.route()], geom, "T"))
        assert data["routes"][0]["live"] == [10]
        assert data["routes"][0]["graph"] == [10]

    def test_script_in_data_cannot_close_the_tag(self, api):
        ways, nodes, calls = api
        route = self.route(name="</script><script>alert(1)</script>")
        html = report.render_html([route], {}, "T")
        assert "</script><script>alert" not in html
        assert self.embedded(html)["routes"][0]["name"] == "</script><script>alert(1)</script>"

    def test_title_is_escaped(self):
        html = report.render_html([], {}, "A <b> & B")
        assert "<title>A &lt;b&gt; &amp; B</title>" in html

    def test_write_report_writes_the_file(self, api, tmp_path):
        ways, nodes, calls = api
        out = tmp_path / "run.html"
        path = report.write_report(
            str(out), [self.route()], "T", fake_api(ways, nodes, calls)
        )
        assert path == str(out)
        text = out.read_text(encoding="utf-8")
        assert "maplibre-gl" in text and "tiles.versatiles.org" in text
        assert self.embedded(text)["routes"][0]["ref"] == "10"


class TestOption:
    def test_off_by_default(self):
        args = parse_args(["--input", "in.zip", "--output", "out.osc"])
        assert args.html_report is False

    def test_flag_turns_it_on(self):
        args = parse_args(["--input", "in.zip", "--output", "out.osc", "--html-report"])
        assert args.html_report is True
