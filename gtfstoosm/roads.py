"""
Road network for the graph way matcher.

Fetches the OSM ways a bus can use around a route and turns them into a directed
graph on OSM node ids: one edge per pair of consecutive nodes of a way, in the
directions a bus may drive it. Everything is in local metres (see
:class:`Projection`) so shapely distances mean something.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import networkx as nx

from gtfstoosm import overpass

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]  # south, west, north, east

# Roads a bus can be mapped on
BUS_HIGHWAYS = frozenset(
    {
        "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
        "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
        "residential", "living_street", "service", "road", "busway", "bus_guideway",
    }
)  # fmt: skip
# Services a route never runs on
SKIPPED_SERVICES = frozenset({"driveway", "parking_aisle", "alley", "emergency_access"})
NO_ACCESS = frozenset({"no", "private", "customers"})
YES = frozenset({"yes", "designated", "permissive", "official", "destination", "delivery"})
EARTH_M_PER_DEG = 111_320.0


@dataclass(frozen=True, slots=True)
class Projection:
    """Equirectangular projection around a reference latitude (metres)."""

    lat0: float
    lon0: float

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        return (
            (lon - self.lon0) * math.cos(math.radians(self.lat0)) * EARTH_M_PER_DEG,
            (lat - self.lat0) * EARTH_M_PER_DEG,
        )


def bbox_of(points: Iterable[tuple[float, float]], margin_m: float) -> BBox:
    """Bounding box of (lat, lon) points, grown by ``margin_m`` on every side."""
    pts = list(points)
    lats = [p[0] for p in pts]
    lons = [p[1] for p in pts]
    dlat = margin_m / EARTH_M_PER_DEG
    dlon = margin_m / (EARTH_M_PER_DEG * math.cos(math.radians(sum(lats) / len(lats))))
    return min(lats) - dlat, min(lons) - dlon, max(lats) + dlat, max(lons) + dlon


# ---------------------------------------------------------------------------
# Tag rules
# ---------------------------------------------------------------------------


def bus_access(tags: dict[str, str]) -> str:
    """
    "designated" (made for buses), "yes" (open to buses) or "no".

    The most specific key decides: bus, then psv, then motor_vehicle, vehicle and
    access. ``highway=busway`` is a bus road even without tags.
    """
    for key in ("bus", "psv"):
        value = tags.get(key)
        if value is not None:
            if value == "designated":
                return "designated"
            return "no" if value in NO_ACCESS else "yes"
    if tags.get("highway") in ("busway", "bus_guideway"):
        return "designated"
    for key in ("motor_vehicle", "vehicle", "access"):
        value = tags.get(key)
        if value is not None:
            return "no" if value in NO_ACCESS else "yes"
    return "yes"


def is_routable(tags: dict[str, str]) -> bool:
    """Can a bus drive this way?"""
    if tags.get("highway") not in BUS_HIGHWAYS:
        return False
    if tags.get("area") == "yes":
        return False
    if tags.get("bus:conditional") or tags.get("psv:conditional"):
        return True
    access = bus_access(tags)
    if access == "no":
        return False
    if tags.get("service") in SKIPPED_SERVICES and access != "designated":
        return False
    return True


def is_bus_only(tags: dict[str, str]) -> bool:
    """A road made for buses (BRT lane, bus street): where a route should stay."""
    return bus_access(tags) == "designated" and (
        tags.get("highway") in ("busway", "bus_guideway")
        or any(tags.get(k) in NO_ACCESS for k in ("access", "motor_vehicle", "vehicle"))
    )


def oneway_direction(tags: dict[str, str]) -> int:
    """1: only first→last node, -1: only last→first, 0: both."""
    for key in ("oneway:bus", "oneway:psv", "oneway"):
        value = tags.get(key)
        if value is None:
            continue
        if value in ("yes", "true", "1"):
            return 1
        if value in ("-1", "reverse"):
            return -1
        if value in ("no", "false", "0"):
            return 0
    if tags.get("junction") in ("roundabout", "circular"):
        return 1
    return 0


# ---------------------------------------------------------------------------
# Overpass
# ---------------------------------------------------------------------------


def build_query(bbox: BBox, timeout: int = 90) -> str:
    s, w, n, e = bbox
    return (
        f"[out:json][timeout:{timeout}];"
        f'way["highway"]({s:.6f},{w:.6f},{n:.6f},{e:.6f});'
        "out geom;"
    )


class RoadFetcher:
    """Overpass downloads of the roads in a box, reused by every route of a run."""

    def __init__(self, query: Callable[..., dict] | None = None) -> None:
        self._query = query or overpass.query
        self._cache: list[tuple[BBox, list[dict]]] = []
        self._lock = threading.Lock()

    def get(self, bbox: BBox) -> list[dict]:
        """Way elements (with geometry) inside ``bbox``; raises on Overpass failure."""
        with self._lock:
            for have, elements in self._cache:
                if (
                    have[0] <= bbox[0]
                    and have[1] <= bbox[1]
                    and have[2] >= bbox[2]
                    and have[3] >= bbox[3]
                ):
                    return elements
        elements = self._query(build_query(bbox), timeout=90)["elements"]
        with self._lock:
            self._cache.append((bbox, elements))
        return elements


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


def build_graph(elements: Iterable[dict], projection: Projection) -> nx.DiGraph:
    """
    Directed graph of the ways a bus can use.

    Nodes are OSM node ids with an ``xy`` attribute (metres). Edges carry ``way``
    (OSM way id), ``length`` (m), ``bus_only`` and ``highway``.
    """
    graph = nx.DiGraph()
    for el in elements:
        if el.get("type") != "way":
            continue
        tags = el.get("tags") or {}
        nodes = el.get("nodes") or []
        geometry = el.get("geometry") or []
        if len(nodes) < 2 or len(nodes) != len(geometry) or not is_routable(tags):
            continue
        if any(g is None for g in geometry):  # node outside the requested box
            continue
        direction = oneway_direction(tags)
        bus_only = is_bus_only(tags)
        highway = tags.get("highway", "")
        points = [projection.xy(g["lat"], g["lon"]) for g in geometry]
        for node, point in zip(nodes, points):
            graph.add_node(node, xy=point)
        for (a, pa), (b, pb) in zip(zip(nodes, points), zip(nodes[1:], points[1:])):
            if a == b:
                continue
            length = math.dist(pa, pb)
            attrs = {
                "way": el["id"],
                "length": length,
                "bus_only": bus_only,
                "highway": highway,
            }
            if direction >= 0:
                _add_edge(graph, a, b, attrs)
            if direction <= 0:
                _add_edge(graph, b, a, attrs)
    return graph


def _add_edge(graph: nx.DiGraph, a: int, b: int, attrs: dict) -> None:
    """Keep the bus-only edge when two ways share the same pair of nodes."""
    if graph.has_edge(a, b) and (graph[a][b]["bus_only"] or not attrs["bus_only"]):
        return
    graph.add_edge(a, b, **attrs)
