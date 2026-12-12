"""
Interactive HTML report of the routes a run built.

For each route variant it shows the ways of the existing OSM relation (when the
route matched one) next to the ways the run generated, with the GTFS shape and the
stops. The page is a single file: the data is embedded, the base map comes from
OpenFreeMap and the drawing from MapLibre GL.

Geometry comes from the OSM API's JSON endpoints (``ways.json``, ``nodes.json``),
in batches of 100 ids.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import requests

logger = logging.getLogger(__name__)

API = "https://api.openstreetmap.org/api/0.6"
HEADERS = {"User-Agent": "gtfstoosm (https://github.com/whubsch/gtfstoosm)"}
BATCH = 100
GetJson = Callable[[str], dict[str, Any]]


def is_stop_or_platform(role: str) -> bool:
    """Members that are stops or platforms, not road ways (``platform_entry_only`` too)."""
    return role.startswith(("platform", "stop"))


def default_get_json(url: str) -> dict[str, Any]:
    response = requests.get(url, headers=HEADERS, timeout=120)
    response.raise_for_status()
    return response.json()


@dataclass(slots=True)
class ReportRoute:
    """One route variant in the report."""

    name: str
    ref: str
    # OSM relation id when the route matched an existing relation, None when new
    existing_id: int | None
    shape: list[tuple[float, float]]
    stops: list[tuple[str, float, float]]  # (stop id, lat, lon)
    live_ways: list[int] = field(default_factory=list)
    graph_ways: list[int] = field(default_factory=list)


def fetch_ways(way_ids: Iterable[int], get_json: GetJson = default_get_json) -> dict[int, dict]:
    """Geometry and tags of the ways: {way id: {"coords": [(lat, lon)...], "tags": {...}}}."""
    ids = list(dict.fromkeys(way_ids))
    geom: dict[int, dict] = {}
    for i in range(0, len(ids), BATCH):
        ways = get_json(f"{API}/ways.json?ways=" + ",".join(map(str, ids[i : i + BATCH])))[
            "elements"
        ]
        node_ids = sorted({n for w in ways for n in w.get("nodes", [])})
        nodes: list[dict] = []
        for j in range(0, len(node_ids), BATCH):
            part = node_ids[j : j + BATCH]
            nodes += get_json(f"{API}/nodes.json?nodes=" + ",".join(map(str, part)))["elements"]
        xy = {n["id"]: (n["lat"], n["lon"]) for n in nodes if n["type"] == "node"}
        for w in ways:
            if w["type"] != "way":
                continue
            geom[w["id"]] = {
                "coords": [xy[n] for n in w.get("nodes", []) if n in xy],
                "tags": w.get("tags", {}),
            }
    return geom


def render_html(routes: list[ReportRoute], ways: dict[int, dict], title: str) -> str:
    """The page for ``routes``; ``ways`` must hold every way the routes reference."""
    data = {
        "title": title,
        "ways": {str(k): v for k, v in ways.items()},
        "routes": [
            {
                "name": r.name,
                "ref": r.ref,
                "kind": "matched existing relation "
                + str(r.existing_id)
                if r.existing_id
                else "new relation",
                "shape": [list(p) for p in r.shape],
                "stops": [{"id": s, "lat": la, "lon": lo} for s, la, lo in r.stops],
                "live": [w for w in r.live_ways if w in ways],
                "graph": [w for w in r.graph_ways if w in ways],
            }
            for r in routes
        ],
    }
    return HTML.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace(
        "__TITLE__", _escape_html(title)
    )


def write_report(
    path: str,
    routes: list[ReportRoute],
    title: str,
    get_json: GetJson = default_get_json,
) -> str:
    """Fetch the geometry of ``routes`` and write the page to ``path``."""
    needed = [w for r in routes for w in (*r.live_ways, *r.graph_ways)]
    ways = fetch_ways(needed, get_json)
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_html(routes, ways, title))
    return path


def _escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css">
<style>
  html, body, #map { height: 100%; margin: 0; }
  .panel { position: absolute; top: 10px; right: 10px; z-index: 1000; background: white;
           padding: 10px 14px; border-radius: 6px; box-shadow: 0 1px 6px rgba(0,0,0,.3);
           font: 14px/1.4 sans-serif; max-width: 320px; }
  .panel h1 { font-size: 16px; margin: 0 0 6px; }
  .panel select { width: 100%; font-size: 14px; margin-bottom: 6px; }
  .panel label { display: block; cursor: pointer; }
  .swatch { display: inline-block; width: 22px; height: 6px; vertical-align: middle; margin-right: 6px; }
  .stats { margin-top: 8px; color: #444; font-size: 13px; }
</style>
</head>
<body>
<div id="map"></div>
<div class="panel">
  <h1>__TITLE__</h1>
  <select id="route"></select>
  <label><input type="checkbox" id="t-live" checked>
    <span class="swatch" style="background:#1f77ff;height:10px;opacity:.6"></span>Existing OSM relation</label>
  <label><input type="checkbox" id="t-graph" checked>
    <span class="swatch" style="background:#ff7f0e"></span>Generated ways</label>
  <label><input type="checkbox" id="t-shape" checked>
    <span class="swatch" style="background:repeating-linear-gradient(90deg,#000 0 4px,transparent 4px 7px)"></span>GTFS shape</label>
  <label><input type="checkbox" id="t-stops" checked>
    <span class="swatch" style="background:#000;border-radius:50%;width:8px;height:8px"></span>Stops</label>
  <div class="stats" id="stats"></div>
  <div class="stats">Click a line for its way ID and name. Scroll or use the buttons to zoom, drag to pan.</div>
</div>
<script src="https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js"></script>
<script>
const DATA = __DATA__;

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

function wayFeatures(ids, role) {
  return ids.filter(id => DATA.ways[id]).map(id => {
    const w = DATA.ways[id];
    return {
      type: 'Feature',
      properties: {id: id, role: role, name: w.tags.name || '', highway: w.tags.highway || '', oneway: w.tags.oneway || ''},
      geometry: {type: 'LineString', coordinates: w.coords.map(([lat, lon]) => [lon, lat])}
    };
  });
}

function collection(features) { return {type: 'FeatureCollection', features: features}; }

const map = new maplibregl.Map({
  container: 'map',
  style: 'https://tiles.versatiles.org/assets/styles/colorful/style.json',
  center: [-43.5, -22.98],
  zoom: 11
});
map.addControl(new maplibregl.NavigationControl(), 'top-left');

function wayPopup(e) {
  const p = e.features[0].properties;
  const html = `<b>way ${esc(p.id)}</b> (${p.role === 'live' ? 'existing relation' : 'generated'})<br>` +
    `${esc(p.name || '(no name)')}<br>` +
    `highway=${esc(p.highway || '-')}${p.oneway ? ', oneway=' + esc(p.oneway) : ''}<br>` +
    `<a href="https://www.openstreetmap.org/way/${esc(p.id)}" target="_blank" rel="noopener">open on osm.org</a>`;
  new maplibregl.Popup().setLngLat(e.lngLat).setHTML(html).addTo(map);
}

function show(index) {
  const r = DATA.routes[index];
  const live = r.live.filter(id => DATA.ways[id]);
  const graph = r.graph.filter(id => DATA.ways[id]);
  map.getSource('live').setData(collection(wayFeatures(live, 'live')));
  map.getSource('graph').setData(collection(wayFeatures(graph, 'graph')));
  map.getSource('shape').setData({type: 'Feature', properties: {},
    geometry: {type: 'LineString', coordinates: r.shape.map(([lat, lon]) => [lon, lat])}});
  map.getSource('stops').setData(collection(r.stops.map(s => ({type: 'Feature', properties: {id: s.id},
    geometry: {type: 'Point', coordinates: [s.lon, s.lat]}}))));

  const all = r.shape.concat(live.flatMap(id => DATA.ways[id].coords), graph.flatMap(id => DATA.ways[id].coords));
  if (all.length) {
    const lats = all.map(p => p[0]), lons = all.map(p => p[1]);
    map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
      {padding: 40, duration: 0});
  }

  const onlyLive = live.filter(id => !graph.includes(id)).length;
  const onlyGraph = graph.filter(id => !live.includes(id)).length;
  const shared = live.filter(id => graph.includes(id)).length;
  document.getElementById('stats').innerHTML =
    `${esc(r.kind)}<br>Existing ways: ${live.length}, generated ways: ${graph.length}<br>` +
    `Shared: ${shared}, only existing: ${onlyLive}, only generated: ${onlyGraph}`;
}

const select = document.getElementById('route');
DATA.routes.forEach((r, i) => {
  const opt = document.createElement('option');
  opt.value = i;
  opt.textContent = `${r.ref} ${r.name}`;
  select.appendChild(opt);
});
select.addEventListener('change', e => show(Number(e.target.value)));

map.on('load', () => {
  map.addSource('live', {type: 'geojson', data: collection([])});
  map.addLayer({id: 'live', type: 'line', source: 'live',
    layout: {'line-cap': 'round', 'line-join': 'round'},
    paint: {'line-color': '#1f77ff', 'line-width': 9, 'line-opacity': 0.55}});

  map.addSource('graph', {type: 'geojson', data: collection([])});
  map.addLayer({id: 'graph', type: 'line', source: 'graph',
    layout: {'line-cap': 'round', 'line-join': 'round'},
    paint: {'line-color': '#ff7f0e', 'line-width': 4, 'line-opacity': 0.95}});

  map.addSource('shape', {type: 'geojson', data: {type: 'Feature', properties: {}, geometry: {type: 'LineString', coordinates: []}}});
  map.addLayer({id: 'shape', type: 'line', source: 'shape',
    layout: {'line-cap': 'round'},
    paint: {'line-color': '#000', 'line-width': 2, 'line-dasharray': [2, 1.5]}});

  map.addSource('stops', {type: 'geojson', data: collection([])});
  map.addLayer({id: 'stops', type: 'circle', source: 'stops',
    paint: {'circle-radius': 5, 'circle-color': '#000', 'circle-stroke-width': 1, 'circle-stroke-color': '#fff'}});

  for (const id of ['live', 'graph']) {
    map.on('click', id, wayPopup);
    map.on('mouseenter', id, () => map.getCanvas().style.cursor = 'pointer');
    map.on('mouseleave', id, () => map.getCanvas().style.cursor = '');
  }
  map.on('click', 'stops', e => {
    new maplibregl.Popup().setLngLat(e.lngLat).setText('stop ' + e.features[0].properties.id).addTo(map);
  });

  if (DATA.routes.length) show(0);
});

for (const [checkbox, layer] of [['t-live', 'live'], ['t-graph', 'graph'], ['t-shape', 'shape'], ['t-stops', 'stops']]) {
  document.getElementById(checkbox).addEventListener('change', e => {
    map.setLayoutProperty(layer, 'visibility', e.target.checked ? 'visible' : 'none');
  });
}
</script>
</body>
</html>
"""
