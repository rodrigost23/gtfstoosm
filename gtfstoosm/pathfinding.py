"""
Pick the ways of a route: stop by stop, along the cheapest legal path.

The GTFS shape is not matched point by point. It only prices the roads: an edge
far from the shape is expensive, one on it is cheap, and a road made for buses is
cheaper still, within a band of the shape. The stops are the waypoints. Each stop
is snapped to an edge that
runs the way the shape runs, and the route is the cheapest path from one stop's
edge to the next, over edges a bus may drive in the direction it may drive them.

That makes the result connected and one-directional by construction, and a path
never visits a node twice, so it cannot contain a stub that goes in and comes
back. Everything is on the current OSM roads, so ways split after a map was
built are not a problem.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import networkx as nx
import shapely
from shapely.geometry import LineString, Point

logger = logging.getLogger(__name__)

XY = tuple[float, float]


@dataclass(frozen=True, slots=True)
class MatchParams:
    # cost of an edge = length × (floor + (distance to the shape / tau)²) × road factor.
    # A small floor makes the shape decide and length only break ties, so a shorter
    # road that runs a few metres off the shape does not beat the one the shape follows
    floor: float = 0.1
    tau: float = 10.0
    # Roads further than this from the shape are not considered at all
    corridor: float = 150.0
    # How far a stop may be from the edge it is snapped to
    snap_radius: float = 40.0
    # An edge must run within this angle of the shape to take a stop
    max_bearing_diff: float = 60.0
    # How much an edge's distance from the shape counts against it when it takes a stop,
    # next to the stop's own distance from it. Stops often sit by a bus bay or a side
    # track the route does not enter; the shape says which edge the route is on
    snap_shape_weight: float = 3.0
    # A road made for buses (see roads.is_bus_only) within this distance of the shape
    # costs as if it were on the shape, and a stop on it snaps to it, when that leaves
    # no gap in the route. Further away it costs like any other road
    designated_band: float = 25.0
    # Between two stops the route may not go back along the shape by more than this.
    # A stop's nearer road that can only be reached by a loop back is not used
    max_backtrack: float = 50.0
    # The edge that runs closest to the shape is also tried for a stop, if it is within
    # this distance of the shape. It wins only where the stop's nearest road would leave
    # a gap or a loop back, e.g. when two roads sit side by side and do not meet
    max_anchor_shape_distance: float = 25.0
    # Cost multipliers per kind of road
    bus_only_factor: float = 0.7
    service_factor: float = 1.5
    # A way used for less than this share of its length needs splitting in OSM
    partial_below: float = 0.8


@dataclass(slots=True)
class MatchResult:
    ways: list[int] = field(default_factory=list)
    # stop-to-stop stretches where no legal path exists
    broken: int = 0
    # stops that no road could take
    unanchored: int = 0
    # ways used only in part: the relation will hold more road than the route drives
    partial: list[int] = field(default_factory=list)


def _class_factor(attrs: dict, params: MatchParams) -> float:
    if attrs["bus_only"]:
        return params.bus_only_factor
    if attrs["highway"] in ("service", "living_street"):
        return params.service_factor
    return 1.0


def _corridor_graph(
    graph: nx.DiGraph, shape: LineString, params: MatchParams
) -> tuple[nx.DiGraph, list[tuple[int, int]], list[LineString]]:
    """Edges near the shape, each with its cost ``w``; plus their geometry."""
    edges = [(a, b, d) for a, b, d in graph.edges(data=True)]
    if not edges:
        return nx.DiGraph(), [], []
    xy = graph.nodes
    starts = [xy[a]["xy"] for a, _, _ in edges]
    ends = [xy[b]["xy"] for _, b, _ in edges]
    mids = [((p[0] + q[0]) / 2, (p[1] + q[1]) / 2) for p, q in zip(starts, ends)]

    d_mid = shapely.distance(shape, shapely.points(mids))
    d_start = shapely.distance(shape, shapely.points(starts))
    d_end = shapely.distance(shape, shapely.points(ends))
    # how far along the shape each edge lies
    along = shapely.line_locate_point(shape, shapely.points(mids))

    sub = nx.DiGraph()
    keys: list[tuple[int, int]] = []
    lines: list[LineString] = []
    for i, (a, b, attrs) in enumerate(edges):
        if d_mid[i] > params.corridor:
            continue
        d = (d_start[i] + d_mid[i] + d_end[i]) / 3
        # a bus-only road within the band costs as if it were on the shape
        cost_d = max(0.0, d - params.designated_band) if attrs["bus_only"] else d
        weight = (
            attrs["length"]
            * (params.floor + (cost_d / params.tau) ** 2)
            * _class_factor(attrs, params)
        )
        sub.add_node(a, xy=starts[i])
        sub.add_node(b, xy=ends[i])
        sub.add_edge(a, b, **attrs, w=max(weight, 1e-6), dshape=float(d), along=float(along[i]))
        keys.append((a, b))
        lines.append(LineString([starts[i], ends[i]]))
    return sub, keys, lines


def _shape_direction(shape: LineString, point: Point) -> XY | None:
    """Unit vector of the shape where it passes closest to ``point``."""
    at = shape.project(point)
    a = shape.interpolate(max(0.0, at - 15.0))
    b = shape.interpolate(min(shape.length, at + 15.0))
    dx, dy = b.x - a.x, b.y - a.y
    norm = math.hypot(dx, dy)
    return (dx / norm, dy / norm) if norm > 0 else None


def _snap_candidates(
    stop: XY,
    shape: LineString,
    keys: Sequence[tuple[int, int]],
    lines: Sequence[LineString],
    tree: shapely.STRtree,
    graph: nx.DiGraph,
    params: MatchParams,
) -> list[tuple[int, int]]:
    """
    The edges that may take a stop: close to it and running the way the shape runs.

    The first is the preferred one; a bus-only road within the band counts as if it
    were on the shape. The next, when they differ, are the edge the shape alone would
    pick and the edge that runs closest to the shape within
    ``max_anchor_shape_distance``, even when the stop sits nearer to another road. The
    search uses them only where the preferred edge leaves a gap or a loop back.
    """
    point = Point(stop)
    direction = _shape_direction(shape, point)
    min_cos = math.cos(math.radians(params.max_bearing_diff))
    preferred: tuple[float, tuple[int, int]] | None = None
    by_shape: tuple[float, tuple[int, int]] | None = None
    on_shape: tuple[float, tuple[int, int]] | None = None
    for i in tree.query(point.buffer(params.snap_radius)):
        distance = lines[i].distance(point)
        if distance > params.snap_radius:
            continue
        a, b = keys[i]
        (ax, ay), (bx, by) = graph.nodes[a]["xy"], graph.nodes[b]["xy"]
        ex, ey = bx - ax, by - ay
        norm = math.hypot(ex, ey)
        if direction is not None and norm > 0:
            cos = (ex * direction[0] + ey * direction[1]) / norm
            if cos < min_cos:
                continue
        else:
            cos = 1.0
        d = graph[a][b]["dshape"]
        on_bus_road = graph[a][b]["bus_only"] and d <= params.designated_band
        # an edge beside the shape (a bus bay, a station's side track) loses to the
        # one the shape runs on, even when the stop sits nearer to it
        base = distance + 20.0 * (1.0 - cos)
        score = base + params.snap_shape_weight * (0.0 if on_bus_road else d)
        shape_score = base + params.snap_shape_weight * d
        if preferred is None or score < preferred[0]:
            preferred = (score, (a, b))
        if by_shape is None or shape_score < by_shape[0]:
            by_shape = (shape_score, (a, b))
        if d <= params.max_anchor_shape_distance and (on_shape is None or d < on_shape[0]):
            on_shape = (d, (a, b))
    if preferred is None:
        return []
    found = [preferred[1]]
    for other in (by_shape, on_shape):
        if other is not None and other[1] not in found:
            found.append(other[1])
    return found


def _backtrack(
    corridor: nx.DiGraph, last: tuple[int, int], driven: Sequence[tuple[int, int]]
) -> float:
    """The most the edges ``driven`` fall back along the shape, from ``last`` on."""
    peak = corridor[last[0]][last[1]]["along"]
    worst = 0.0
    for a, b in driven:
        at = corridor[a][b]["along"]
        worst = max(worst, peak - at)
        peak = max(peak, at)
    return worst


def _step(
    corridor: nx.DiGraph,
    last: tuple[int, int],
    edge: tuple[int, int],
    params: MatchParams,
) -> tuple[list[tuple[int, int]], float, int, int]:
    """
    The edges driven from the edge ``last`` to the edge ``edge`` (``edge`` included),
    their cost, 1 when no legal path exists (then only ``edge`` is driven), and 1 when
    the way goes back along the shape by more than ``params.max_backtrack``.
    """
    if edge == last:
        return [], 0.0, 0, 0
    anchor_cost = corridor[edge[0]][edge[1]]["w"]
    start, goal = last[1], edge[0]
    if start == goal:
        driven = [edge]
        detour = int(_backtrack(corridor, last, driven) > params.max_backtrack)
        return driven, anchor_cost, 0, detour
    # no turning round on the edge just driven, nor onto the one about to be
    hidden = [(last[1], last[0]), (edge[1], edge[0])]
    view = nx.restricted_view(corridor, [], hidden)
    try:
        path = nx.shortest_path(view, start, goal, weight="w")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        logger.debug(f"No path between the edges {last} and {edge}")
        return [edge], anchor_cost, 1, 0
    driven = list(zip(path, path[1:])) + [edge]
    cost = sum(corridor[a][b]["w"] for a, b in driven[:-1]) + anchor_cost
    detour = int(_backtrack(corridor, last, driven) > params.max_backtrack)
    return driven, cost, 0, detour


def _cheapest_anchors(
    corridor: nx.DiGraph,
    candidates: list[list[tuple[int, int]]],
    params: MatchParams | None = None,
) -> tuple[list[tuple[int, int]], int, list[int]]:
    """
    One edge per stop, out of its candidates (in trip order), and the way between them.

    Fewest gaps first, then fewest stretches that go back along the shape, then fewest
    stops that take their second candidate, then the cheapest way. Returns (driven
    edges, gaps, indexes of the stops that fell back).
    """
    params = params or MatchParams()
    # best[k][c]: (gaps, detours, fallbacks, cost) of the way that ends at candidate c
    # of stop k
    first = candidates[0]
    best = [[(0, 0, int(c > 0), corridor[e[0]][e[1]]["w"]) for c, e in enumerate(first)]]
    came_from: list[list[tuple[int, list[tuple[int, int]]]]] = [[(0, [])] * len(first)]
    for k in range(1, len(candidates)):
        row, origin = [], []
        for c, edge in enumerate(candidates[k]):
            choice = None
            for p, last in enumerate(candidates[k - 1]):
                driven, cost, gap, detour = _step(corridor, last, edge, params)
                gaps, detours, falls, total = best[k - 1][p]
                option = (gaps + gap, detours + detour, falls + int(c > 0), total + cost)
                if choice is None or option < choice[0]:
                    choice = (option, p, driven)
            assert choice is not None  # every stop has at least one candidate
            row.append(choice[0])
            origin.append((choice[1], choice[2]))
        best.append(row)
        came_from.append(origin)

    chosen = [0] * len(candidates)
    steps: list[list[tuple[int, int]]] = [[]] * len(candidates)
    c = min(range(len(best[-1])), key=lambda i: best[-1][i])
    for k in range(len(candidates) - 1, 0, -1):
        chosen[k] = c
        c, steps[k] = came_from[k][c]
    chosen[0] = c

    used = [candidates[0][chosen[0]]]
    for k in range(1, len(candidates)):
        used.extend(steps[k])
    gaps = best[-1][chosen[-1]][0]
    fallbacks = [k for k, c in enumerate(chosen) if c > 0]
    return used, gaps, fallbacks


def _partial_ways(
    full: nx.DiGraph, used: list[tuple[int, int]], params: MatchParams
) -> list[int]:
    total_len: dict[int, float] = defaultdict(float)
    seen: set[tuple[int, frozenset]] = set()
    for a, b, d in full.edges(data=True):
        key = (d["way"], frozenset((a, b)))
        if key not in seen:
            seen.add(key)
            total_len[d["way"]] += d["length"]
    used_len: dict[int, float] = defaultdict(float)
    seen = set()
    for a, b in used:
        d = full[a][b]
        key = (d["way"], frozenset((a, b)))
        if key not in seen:
            seen.add(key)
            used_len[d["way"]] += d["length"]
    return [
        way
        for way, length in used_len.items()
        if total_len[way] > 0 and length / total_len[way] < params.partial_below
    ]


def match_ways(
    graph: nx.DiGraph,
    shape_xy: Sequence[XY],
    stops_xy: Sequence[XY],
    params: MatchParams | None = None,
) -> MatchResult:
    """
    Ways of the route that serves ``stops_xy`` in order along ``shape_xy``.

    Args:
        graph: from :func:`gtfstoosm.roads.build_graph`
        shape_xy: the GTFS shape in the graph's metres
        stops_xy: the stops in trip order, same metres
    """
    params = params or MatchParams()
    result = MatchResult()
    if len(shape_xy) < 2 or not stops_xy:
        return result

    shape = LineString(shape_xy)
    corridor, keys, lines = _corridor_graph(graph, shape, params)
    if not keys:
        return result
    tree = shapely.STRtree(lines)

    # the edges that may take each stop, in trip order; a stop with none is unanchored
    candidates: list[list[tuple[int, int]]] = []
    for stop in stops_xy:
        found = _snap_candidates(stop, shape, keys, lines, tree, corridor, params)
        if not found:
            result.unanchored += 1
            continue
        candidates.append(found)
    if not candidates:
        return result

    used, result.broken, fallbacks = _cheapest_anchors(corridor, candidates, params)
    for k in fallbacks:
        logger.debug(
            f"Anchored stop {k}: the nearest road leaves a gap, the shape's road is used"
        )

    for a, b in used:
        way = corridor[a][b]["way"]
        if not result.ways or result.ways[-1] != way:
            result.ways.append(way)
    result.partial = _partial_ways(graph, used, params)
    return result
