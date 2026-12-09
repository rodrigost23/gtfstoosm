#!/usr/bin/env python3
"""
Throwaway helper: create/fix the platforms of ONE terminal (Alvorada, Jardim
Oceânico...) from the GTFS, one terminal per run.

For each platform the GTFS lists under the terminal (stops with that
`parent_station`):
  - finds the platform already in OSM (node or way), by, in this order:
      1. gtfs:stop_id already on it
      2. ref equal to the GTFS platform_code/stop_code, within --ref-radius
      3. nearest one within --radius
    (one OSM element per platform, the best pairs first)
  - existing one: adds gtfs:stop_id (and the missing public_transport/bus/highway/
    name tags) and moves a node to the GTFS position
  - none found: creates a node there

Nothing is written without -o, so the first run is just the report.

    python scripts/terminal_stops.py -i gtfs.zip --list
    python scripts/terminal_stops.py -i gtfs.zip -t alvorada
    python scripts/terminal_stops.py -i gtfs.zip -t alvorada -o alvorada.osc
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import math
import re
import sys
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field

from rich.console import Console
from rich.table import Table

from gtfstoosm import overpass
from gtfstoosm.convert import OSMRelationBuilder
from gtfstoosm.osm import OSMNode, OSMWay

console = Console()
SHORT_REF = re.compile(r"^[A-Za-z]{0,2}\d+[A-Za-z]?$")  # A9, C14, 12 (not "Norte")


# ---------------------------------------------------------------- GTFS ----


@dataclass
class Platform:
    stop_id: str
    name: str
    lat: float
    lon: float
    platform_code: str = ""
    stop_code: str = ""

    @property
    def refs(self) -> set[str]:
        return {
            c.strip().casefold() for c in (self.platform_code, self.stop_code) if c.strip()
        }

    @property
    def short_ref(self) -> str:
        code = self.platform_code.strip()
        return code if SHORT_REF.match(code) else ""

    def descriptive_tags(self, ref: bool = True) -> dict[str, str]:
        """
        Tags the GTFS can fill besides the basic ones, from what the feed has:
        ref (platform_code, only when it looks like one: A9, not "Norte") and
        gtfs:stop_code (the wiki's key for the feed's stop_code column).
        """
        tags = {}
        if ref and self.short_ref:
            tags["ref"] = self.short_ref
        if self.stop_code.strip():
            tags["gtfs:stop_code"] = self.stop_code.strip()
        return tags


@dataclass
class Terminal:
    stop_id: str
    name: str
    platforms: list[Platform] = field(default_factory=list)


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).casefold()


def read_terminals(feed: str) -> list[Terminal]:
    with zipfile.ZipFile(feed) as z, z.open("stops.txt") as f:
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")))
    children: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("parent_station"):
            children[row["parent_station"]].append(row)
    terminals = []
    for row in rows:
        if row.get("location_type") != "1" or row["stop_id"] not in children:
            continue
        terminal = Terminal(row["stop_id"], row["stop_name"])
        for child in children[row["stop_id"]]:
            try:
                lat, lon = float(child["stop_lat"]), float(child["stop_lon"])
            except (KeyError, ValueError):
                continue
            terminal.platforms.append(
                Platform(
                    child["stop_id"],
                    child["stop_name"],
                    lat,
                    lon,
                    child.get("platform_code", "") or "",
                    child.get("stop_code", "") or "",
                )
            )
        terminals.append(terminal)
    return terminals


def find_terminal(terminals: list[Terminal], query: str) -> Terminal:
    """
    The terminal asked for. A name that matches several ("mato alto": Mato Alto,
    Mato Alto - Norte, Mato Alto - Sul) gives all of them as one terminal, so they
    are done in a single run and their platforms are paired together.
    """
    exact = [t for t in terminals if t.stop_id == query]
    found = exact or [t for t in terminals if norm(query) in norm(t.name)]
    if not found:
        listing = "\n".join(f"  {t.stop_id}  {t.name}" for t in terminals)
        sys.exit(f"'{query}' matches no terminal:\n{listing}")
    if len(found) == 1:
        return found[0]
    return Terminal(
        ",".join(t.stop_id for t in found),
        " + ".join(t.name for t in found),
        [p for t in found for p in t.platforms],
    )


# ----------------------------------------------------------------- OSM ----


PEDESTRIAN = {"footway", "pedestrian", "path", "steps", "corridor"}


def is_road(way_tags: dict[str, str]) -> bool:
    """A way vehicles run on (or a railway): a node on it can be a stop position."""
    return way_tags.get("highway", "") not in PEDESTRIAN | {""} or "railway" in way_tags


def is_stop_position(tags: dict[str, str], parent_ways: list[dict[str, str]]) -> bool:
    """
    A node that marks where the bus stops on the road, not the platform. Which one
    it is depends on the way it sits on:
      - on a road: a stop position, unless it is tagged public_transport=platform
      - only on pedestrian ways/areas (a footway along the platform): it is the
        platform, whatever its public_transport tag says (it is fixed later)
      - on no way at all: a stop position only if it is tagged as one
    Stop positions are never platforms, so they are left alone.
    """
    kind = tags.get("public_transport")
    if any(is_road(w) for w in parent_ways):
        return kind != "platform"
    if parent_ways:
        return False
    return kind == "stop_position"


GTFS_KEYS = ("gtfs:stop_id", "gtfs:stop_code")


def strip_gtfs_tags(
    stop_positions: list[OSMNode],
) -> list[tuple[OSMNode, dict[str, str]]]:
    """
    Remove gtfs:stop_id / gtfs:stop_code from stop positions, in place. Returns the
    nodes that changed with the tags taken off each; the rest of their tags stay.
    """
    cleaned = []
    for node in stop_positions:
        removed = {k: node.tags.pop(k) for k in GTFS_KEYS if k in node.tags}
        if removed:
            cleaned.append((node, removed))
    return cleaned


def fetch_candidates(
    platforms: list[Platform], margin_m: float
) -> tuple[list[OSMNode | OSMWay], set[int], list[OSMNode]]:
    """
    Existing platforms around the terminal, the ids of nodes that are vertices of
    ways, and the stop positions found (ignored: not platforms).
    """
    lats = [p.lat for p in platforms]
    lons = [p.lon for p in platforms]
    dlat = margin_m / 111_000
    dlon = margin_m / (111_000 * math.cos(math.radians(sum(lats) / len(lats))))
    s, w, n, e = min(lats) - dlat, min(lons) - dlon, max(lats) + dlat, max(lons) + dlon
    box = f"({s},{w},{n},{e})"
    query = f"""
    [out:json][timeout:60];
    (
      node["highway"="bus_stop"]{box};
      node["public_transport"="platform"]{box};
      way["highway"="bus_stop"]{box};
      way["public_transport"="platform"]{box};
      way["highway"="platform"]["bus"="yes"]{box};
    )->.c;
    .c out meta geom;
    node.c->.n;
    way(bn.n);
    out body;
    """
    elements = overpass.query(query, timeout=60).get("elements", [])

    candidates: list[OSMNode | OSMWay] = []
    stop_positions: list[OSMNode] = []
    # the tags of every way a node sits on: they tell a footway platform from a road
    parents: dict[int, list[dict[str, str]]] = {}
    for el in elements:
        if el.get("type") == "way":
            way_tags = {str(k): str(v) for k, v in el.get("tags", {}).items()}
            for n in el.get("nodes", []):
                parents.setdefault(int(n), []).append(way_tags)
    vertices = set(parents)
    for el in elements:
        tags = {str(k): str(v) for k, v in el.get("tags", {}).items()}
        if "version" not in el or OSMRelationBuilder._is_station(tags):
            continue  # a way only listed to know its vertices, or a station building
        meta = {
            "id": int(el["id"]),
            "version": el["version"],
            "changeset": el.get("changeset"),
            "timestamp": el.get("timestamp"),
            "user": el.get("user"),
            "uid": el.get("uid"),
            "tags": tags,
        }
        if el["type"] == "node":
            candidate: OSMNode | OSMWay = OSMNode(lat=el["lat"], lon=el["lon"], **meta)
            if is_stop_position(tags, parents.get(int(el["id"]), [])):
                stop_positions.append(candidate)
                continue
        else:
            geometry = [(p["lat"], p["lon"]) for p in el.get("geometry", []) if p]
            if not geometry:
                continue
            candidate = OSMWay(nodes=[int(x) for x in el["nodes"]], geometry=geometry, **meta)
        candidate.original_tags = tags.copy()
        candidates.append(candidate)
    return candidates, vertices, stop_positions


# ---------------------------------------------------------------- plan ----


@dataclass
class Item:
    platform: Platform
    element: OSMNode | OSMWay | None
    how: str  # gtfs:stop_id | ref | proximity | new
    dist: float = 0.0
    actions: list[str] = field(default_factory=list)


def plan(
    platforms: list[Platform],
    candidates: list[OSMNode | OSMWay],
    vertices: set[int],
    *,
    radius: float = 15.0,
    ref_radius: float = 40.0,
    move: bool = True,
    max_move: float = 60.0,
    ref: bool = True,
    create: bool = True,
    loose: bool = False,
    ways: bool = True,
) -> tuple[list[Item], list[OSMNode], list[OSMNode | OSMWay]]:
    """
    Pair platforms with existing elements and apply the changes in place.
    Returns the items, the new nodes, and the existing elements that were changed.
    """
    distance = OSMRelationBuilder()._distance_to
    # ways=False (--no-ways): platform lines are never matched, only nodes are; they are
    # still looked at below, to take a stamped gtfs:stop_id off them
    every_candidate = candidates
    if not ways:
        candidates = [c for c in candidates if not isinstance(c, OSMWay)]
    pairs = []
    for i, p in enumerate(platforms):
        for j, c in enumerate(candidates):
            d = distance(c, p.lat, p.lon)
            other_ref = c.tags.get("ref", "").strip()
            # platforms are side by side: one with a different ref is another platform,
            # not this one mapped badly. For a way it means the whole platform line "C",
            # shared by many stops, never one of them (even if an earlier run stamped
            # a gtfs:stop_id on it: that id is taken off it below)
            conflict = bool(other_ref and p.refs and other_ref.casefold() not in p.refs)
            is_way = isinstance(c, OSMWay)
            if c.tags.get("gtfs:stop_id") == p.stop_id and not (conflict and is_way):
                how = 0
            elif d <= ref_radius and other_ref.casefold() in p.refs:
                how = 1
            elif d <= radius and not (conflict and (is_way or not loose)):  # --loose: nodes only
                how = 2
            else:
                continue
            pairs.append((how, d, isinstance(c, OSMWay), i, j))
    pairs.sort()

    matched: dict[int, tuple[int, int, float]] = {}
    taken: set[int] = set()
    for how, d, _, i, j in pairs:
        if i not in matched and j not in taken:
            matched[i] = (j, how, d)
            taken.add(j)

    used_ids = {id(candidates[j]) for j, _, _ in matched.values()}
    items: list[Item] = []
    new_nodes: list[OSMNode] = []
    changed: list[OSMNode | OSMWay] = []
    names = ["gtfs:stop_id", "ref", "proximity"]
    for i, p in enumerate(platforms):
        if i not in matched:
            if not create:
                items.append(Item(p, None, "none"))
                continue
            tags = {
                "public_transport": "platform",
                "highway": "bus_stop",
                "bus": "yes",
                "name": p.name,
                "gtfs:stop_id": p.stop_id,
            }
            tags.update(p.descriptive_tags(ref))
            node = OSMNode(id=-(len(new_nodes) + 1), lat=p.lat, lon=p.lon, tags=_escape(tags))
            new_nodes.append(node)
            item = Item(p, node, "new", actions=["create"])
            # the closest existing platform it did not adopt, so a duplicate is easy to spot
            rival = min(
                (c for c in candidates if id(c) not in used_ids),
                key=lambda c: distance(c, p.lat, p.lon),
                default=None,
            )
            if rival is not None and distance(rival, p.lat, p.lon) <= radius:
                is_way = isinstance(rival, OSMWay)
                item.actions.append(
                    f"near {'way' if is_way else 'node'}/{rival.id} "
                    f"ref={rival.tags.get('ref', '-')} ({distance(rival, p.lat, p.lon):.1f} m): "
                    + ("a platform line, not used" if is_way else "another ref, not used (--loose adopts it)")
                )
            items.append(item)
            continue

        j, how, d = matched[i]
        el = candidates[j]
        item = Item(p, el, names[how], d)
        wanted = {"gtfs:stop_id": p.stop_id, "public_transport": "platform", "bus": "yes"}
        if not any(k in el.tags for k in ("highway", "railway")):
            wanted["highway"] = "platform" if isinstance(el, OSMWay) else "bus_stop"
        # the GTFS name replaces whatever name the platform has
        wanted["name"] = p.name
        old_name = el.tags.get("name")
        # ref and gtfs:stop_code only fill a gap: what is already there stays
        for key, value in p.descriptive_tags(ref).items():
            if key not in el.tags:
                wanted[key] = value
        tag_changes = [k for k, v in _escape(wanted).items() if el.tags.get(k) != v]
        for k in tag_changes:
            el.tags[k] = _escape({k: wanted[k]})[k]
        if tag_changes:
            others = [k for k in tag_changes if k != "name"]
            if others:
                item.actions.append("tags: " + ", ".join(others))
            if "name" in tag_changes:
                item.actions.append(
                    f"name '{old_name}' -> '{p.name}'" if old_name else "name added"
                )

        if move and isinstance(el, OSMNode) and d > 0.5:
            if el.id in vertices:
                item.actions.append(f"NOT moved ({d:.1f} m): the node is part of a way")
            elif d > max_move:
                item.actions.append(f"NOT moved ({d:.1f} m > {max_move:g} m): check by hand")
            else:
                el.lat, el.lon = p.lat, p.lon
                item.actions.append(f"move {d:.1f} m")
                if el not in changed:
                    changed.append(el)
        if tag_changes and el not in changed:
            changed.append(el)
        items.append(item)

    # A stop served by a node (created or edited) cannot also be on a way: a way that
    # still carries that gtfs:stop_id (the whole platform line, stamped by mistake by
    # an earlier run) loses it. A way that is itself the stop's element keeps it.
    for item in items:
        if not isinstance(item.element, OSMNode):
            continue
        for way in every_candidate:
            if (
                isinstance(way, OSMWay)
                and way.tags.get("gtfs:stop_id") == item.platform.stop_id
            ):
                removed = {k: way.tags.pop(k) for k in GTFS_KEYS if k in way.tags}
                item.actions.append(
                    f"removed {', '.join(removed)} from way/{way.id} (the stop is a node)"
                )
                if way not in changed:
                    changed.append(way)
    return items, new_nodes, changed


def _escape(tags: dict[str, str]) -> dict[str, str]:
    """Tag values are written to the XML as they are."""
    return {k: html.escape(v, quote=True) for k, v in tags.items()}


# -------------------------------------------------------------- output ----


def write_osc(path: str, create: list[OSMNode], modify: list[OSMNode | OSMWay]) -> None:
    with open(path, "w") as f:
        f.write("<?xml version='1.0' encoding='UTF-8'?>\n")
        f.write("<osmChange version='0.6' generator='gtfstoosm terminal_stops'>\n")
        if create:
            f.write("<create>\n" + "\n".join(n.to_xml() for n in create) + "\n</create>\n")
        if modify:
            f.write("<modify>\n" + "\n".join(e.to_xml() for e in modify) + "\n</modify>\n")
        f.write("</osmChange>\n")


def report(
    terminal: Terminal,
    items: list[Item],
    candidates: list[OSMNode | OSMWay],
) -> None:
    table = Table(title=terminal.name, show_lines=False)
    for column in ("stop_id", "GTFS", "ref", "match", "dist", "OSM", "what happens"):
        table.add_column(column)
    for it in items:
        el = it.element
        osm = "" if el is None else ("new" if el.id < 0 else f"{type(el).__name__[3:].lower()}/{el.id}")
        table.add_row(
            it.platform.stop_id,
            it.platform.name.split("::")[-1].strip(),
            it.platform.platform_code,
            it.how,
            f"{it.dist:.1f} m" if it.how not in ("new", "none") else "",
            osm,
            "; ".join(it.actions) or ("nothing" if el is not None else "no platform in OSM"),
        )
    console.print(table)
    used = {id(it.element) for it in items if it.element is not None}
    left = [c for c in candidates if id(c) not in used]
    if left:
        console.print(f"[yellow]{len(left)} existing platform(s) near the terminal matched no GTFS stop:[/]")
        for c in left:
            kind = type(c).__name__[3:].lower()
            console.print(f"  {kind}/{c.id}  ref={c.tags.get('ref', '-')}  name={c.tags.get('name', '-')}")


# ------------------------------------------------------------------ cli ----


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True, help="GTFS zip")
    ap.add_argument("--list", action="store_true", help="list the terminals of the feed and exit")
    ap.add_argument("-t", "--terminal", help="terminal name (part of it, no accents/case) or its stop_id")
    ap.add_argument("-o", "--output", help="write the .osc here (without it, only the report)")
    ap.add_argument("--radius", type=float, default=15.0, help="match by proximity within this many metres (15)")
    ap.add_argument("--ref-radius", type=float, default=40.0, help="match by ref within this many metres (40)")
    ap.add_argument("--no-move", action="store_true", help="do not move existing nodes to the GTFS position")
    ap.add_argument("--max-move", type=float, default=60.0, help="never move a node farther than this (60 m)")
    ap.add_argument("--no-ref", action="store_true", help="do not add ref=<platform_code> (gtfs:stop_code is still added)")
    ap.add_argument("--no-ways", action="store_true",
                    help="never match a way (platform lines, e.g. Terminal Gentileza): only nodes")
    ap.add_argument("--loose", action="store_true",
                    help="match by proximity even if the OSM platform has a different ref")
    ap.add_argument("--no-create", action="store_true", help="do not create nodes for platforms missing in OSM")
    args = ap.parse_args(argv)

    terminals = read_terminals(args.input)
    if args.list:
        for t in sorted(terminals, key=lambda t: t.name):
            console.print(f"{t.stop_id:<16} {len(t.platforms):>3} platforms  {t.name}")
        return 0
    if not args.terminal:
        ap.error("give -t TERMINAL (or --list)")

    terminal = find_terminal(terminals, args.terminal)
    console.print(f"{terminal.name}: {len(terminal.platforms)} platforms in the GTFS")
    margin = max(args.radius, args.ref_radius, args.max_move) + 20
    try:
        candidates, vertices, stop_positions = fetch_candidates(terminal.platforms, margin)
    except overpass.OverpassError as e:
        console.print(f"[red]Could not fetch the existing platforms from Overpass:[/] {e}")
        return 1
    # A stop position never carries the GTFS stop (an earlier run, or a person, took it
    # for a platform): take those tags off. Everything else on it is left alone.
    cleaned = strip_gtfs_tags(stop_positions)
    console.print(
        f"{len(candidates)} existing platforms found in OSM around it; "
        f"{len(stop_positions)} stop positions ignored, "
        f"{len(cleaned)} of them with gtfs tags to remove"
    )
    for sp, removed in cleaned:
        console.print(
            f"[yellow]node/{sp.id} is a stop position: removing "
            + ", ".join(f"{k}={v}" for k, v in removed.items())
            + "[/]"
        )

    items, new_nodes, changed = plan(
        terminal.platforms,
        candidates,
        vertices,
        radius=args.radius,
        ref_radius=args.ref_radius,
        move=not args.no_move,
        max_move=args.max_move,
        ref=not args.no_ref,
        create=not args.no_create,
        loose=args.loose,
        ways=not args.no_ways,
    )
    # with --no-ways the ways were not in the running, so they are not "left over" either
    left_pool = [c for c in candidates if not (args.no_ways and isinstance(c, OSMWay))]
    report(terminal, items, left_pool)
    changed = changed + [sp for sp, _ in cleaned if sp not in changed]
    console.print(f"{len(new_nodes)} to create, {len(changed)} existing to modify")
    if args.output:
        write_osc(args.output, new_nodes, changed)
        console.print(f"Written to {args.output}")
    else:
        console.print("(no -o: nothing written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
