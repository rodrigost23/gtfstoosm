"""
Core module for converting GTFS feeds to OSM relations.

This module contains the main functionality for reading GTFS data and
converting it to OSM relations that can be imported into OpenStreetMap.
"""

import html
import logging
import math
import os
import random
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed

import polars as pl
import requests

from gtfstoosm import overpass
from gtfstoosm.gtfs import GTFSFeed
from gtfstoosm.logs import contextual, print_summary
from gtfstoosm.osm import OSMElement, OSMNode, OSMRelation, OSMWay, RelationMember
from gtfstoosm.schedule import (
    DAY_ORDER,
    DayData,
    build_schedule_tags,
    parse_minutes,
)
from gtfstoosm.utils import (
    Progress,
    Trip,
    calculate_direction,
    deduplicate_trips,
    format_name,
    name_similarity,
    string_to_unique_int,
)

logger = logging.getLogger(__name__)


def _element_to_relation(el: dict) -> OSMRelation:
    """Create an OSMRelation (with its original state captured) from an Overpass element."""
    tags = {str(k): str(v) for k, v in el.get("tags", {}).items()}
    rel = OSMRelation(
        id=el["id"],
        version=el.get("version", 1),
        changeset=el.get("changeset"),
        timestamp=el.get("timestamp"),
        user=el.get("user"),
        uid=el.get("uid"),
        tags=tags,
    )
    # Capture original state from Overpass for functional comparison
    rel.original_tags = tags.copy()
    for member in el.get("members", []):
        rel.add_member(member["type"], member["ref"], member.get("role", ""))
    rel.original_members = [
        RelationMember(type=m.type, ref=m.ref, role=m.role) for m in rel.members
    ]
    return rel


# How the ways of a route are found (--way-matcher)
WAY_MATCHERS = ("valhalla", "graph")


class OSMRelationBuilder:
    """Class for building OSM relations from GTFS data."""

    USER_AGENT = "gtfstoosm/1.0 (https://github.com/whubsch/gtfstoosm)"
    # Above this many routes, existing relations come from one bulk Overpass query
    BULK_QUERY_MIN_ROUTES = 15

    def __init__(
        self,
        exclude_stops: bool = False,
        exclude_routes: bool = False,
        add_missing_stops: bool = False,
        route_types: list[int] | None = None,
        agency_id: str | None = None,
        search_radius: float = 10.0,
        route_direction: bool = False,
        route_id_pattern: str | None = None,
        route_ref_pattern: str | None = None,
        relation_tags: dict[str, str] | None = None,
        force_conflict: bool = False,
        tags_only: bool = False,
        overwrite: bool = False,
        jobs: int = 2,
        show_progress: bool = False,
        split: int | None = None,
        way_matcher: str = "graph",
        html_report: bool = False,
    ):
        """
        Initialize the OSM relation builder.

        When ``tags_only`` is set, no stops or ways are processed. Only relations
        that already exist in OSM are updated (tags only); their members are kept.

        ``way_matcher`` picks how the ways of a route are found: ``graph`` (default)
        searches the current OSM roads stop by stop (see :mod:`gtfstoosm.pathfinding`),
        ``valhalla`` map-matches the GTFS shape on Valhalla's road network.
        """
        if way_matcher not in WAY_MATCHERS:
            raise ValueError(
                f"Unknown way matcher '{way_matcher}', expected one of: "
                + ", ".join(WAY_MATCHERS)
            )
        self.exclude_stops: bool = exclude_stops
        self.exclude_routes: bool = exclude_routes
        self.add_missing_stops: bool = add_missing_stops
        self.route_types: list[int] | None = route_types
        self.agency_id: str | None = agency_id
        self.relations: list[OSMRelation] = []
        self.nodes: list[OSMNode] = []
        self.new_stops: list[OSMNode] = []
        # Existing platforms (nodes or ways) that got GTFS tags and go in <modify>
        self.modified_stops: list[OSMNode | OSMWay] = []
        self.written_files: list[str] = []
        # sort key of each variant relation (by object identity) for its master
        self._variant_order: dict[int, tuple[int, int, str]] = {}
        # (min_lat, min_lon, max_lat, max_lon) of the stops of every variant of a
        # ref, so the lookup of existing relations covers the line and not the city
        self._route_extent: dict[str, tuple[float, float, float, float]] = {}
        self.search_radius: float = search_radius
        self.route_direction: bool = route_direction
        self.route_id_pattern: str | None = route_id_pattern
        self.route_ref_pattern: str | None = route_ref_pattern
        self.relation_tags: dict[str, str] | None = relation_tags
        # --force-conflict: existing relations are written with an older version, so
        # JOSM shows a conflict instead of applying them
        self.force_conflict: bool = force_conflict
        self.tags_only: bool = tags_only
        # --overwrite: every tag GTFS gives replaces the one in OSM (names included)
        self.overwrite: bool = overwrite
        self.jobs: int = max(1, jobs)
        self.show_progress: bool = show_progress
        self.split: int | None = split
        self.way_matcher: str = way_matcher
        # Route variants for the HTML report: (relation, shape points, stop rows)
        self.html_report: bool = html_report
        self._report_routes: list[tuple[OSMRelation, list, list]] = []
        # Roads downloaded for the graph matcher, shared by every route of the run
        self._road_fetcher = None
        # Per-run caches so big lazy CSVs are scanned once, not once per trip
        self._trip_times_cache: tuple[int, dict] | None = None
        self._variant_trips_cache: tuple[int, dict] | None = None
        self._freq_cache: tuple[int, dict] | None = None
        if tags_only:
            self.exclude_stops = True
            self.exclude_routes = True
            self.add_missing_stops = False

    def __str__(self) -> str:
        # Exclude None values and internal collections
        exclude_attrs = {"relations", "nodes", "new_stops"}
        attrs = [
            f"{k}={v!r}"
            for k, v in vars(self).items()
            if v is not None and not k.startswith("_") and k not in exclude_attrs
        ]
        return f"OSMRelationBuilder({', '.join(attrs)})"

    def __repr__(self) -> str:
        attrs = dict(vars(self).items())
        return (
            f"OSMRelationBuilder({', '.join(f'{k}={v!r}' for k, v in attrs.items())})"
        )

    def build_relations(self, gtfs_data: dict[str, pl.DataFrame | pl.LazyFrame]) -> None:
        """
        Build OSM relations from GTFS data.

        Args:
            gtfs_data: The GTFS data as returned by GTFSFeed.load()
        """
        logger.info("Building OSM relations from GTFS data")

        self._process_routes(gtfs_data)

        logger.info(
            f"Built {len(self.relations)} route relations and {len(self.nodes) + len(self.new_stops)} nodes"
        )

    def _merge_tags(self, existing_tags: dict[str, str], gtfs_tags: dict[str, str]) -> dict[str, str]:
        """
        Merge GTFS tags into existing OSM tags using a 'Faithful Editor' strategy.
        """
        merged = existing_tags.copy()

        if self.overwrite:
            # Everything GTFS gives replaces what is in OSM. Tags GTFS does not give
            # are kept: no tag is ever deleted
            merged.update(gtfs_tags)
            return merged

        # Tags that we ALWAYS overwrite (linkage/metadata)
        always_overwrite = {
            "gtfs:route_id",
            "gtfs:shape_id",
            "gtfs:trip_id:sample",
            "gtfs:feed",
        }

        # Tags that we only ADD if they are missing
        add_if_missing = {
            "operator",
            "network",
            "colour",
            "public_transport:version",
        }

        # Never overwritten, but added when the relation has none
        schedule_tags = {"opening_hours", "interval", "interval:conditional"}

        # Tags that we NEVER overwrite (manual curation)
        never_overwrite = {
            "name",
            "description",
            "from",
            "to",
            "opening_hours",
            "interval",
            "interval:conditional",
        }

        if self.tags_only:
            # Tags-only mode refreshes only what GTFS actually computed, key by
            # key, and never deletes a tag: a schedule tag that GTFS did not
            # produce (e.g. a hand-mapped interval) stays as it is.
            # operator is NOT overwritten: GTFS gives the agency, which is
            # usually the network, not the company that runs the line.
            always_overwrite = always_overwrite | {
                "from",
                "to",
                "network",
                "colour",
                "opening_hours",
                "interval",
                "interval:conditional",
            }

        for k, v in gtfs_tags.items():
            if k in always_overwrite:
                merged[k] = v
            elif k in add_if_missing or k in schedule_tags:
                # a hand-mapped schedule is kept, but an empty one is filled in
                if k not in merged:
                    merged[k] = v
            elif k not in never_overwrite:
                # Default behavior for other tags: update if missing
                if k not in merged:
                    merged[k] = v

        return merged

    @staticmethod
    def _feed_name_comment(kept_name: str | None, feed_name: str | None) -> str:
        """
        The XML comment that records the feed's name when the OSM name is kept and
        differs from it, or an empty string.
        """
        if not feed_name or not kept_name or kept_name == html.unescape(feed_name):
            return ""
        return f"GTFS name: {feed_name}"

    def _filter_routes(self, routes_lf: pl.LazyFrame) -> pl.LazyFrame:
        """
        Apply --route-id-pattern (GTFS route_id) and --route-ref-pattern (ref, i.e.
        route_short_name). With both, a route has to match both.
        """
        if self.route_id_pattern is not None:
            routes_lf = routes_lf.filter(
                pl.col("route_id").cast(pl.Utf8).str.contains(self.route_id_pattern)
            )
        if self.route_ref_pattern is not None:
            routes_lf = routes_lf.filter(
                pl.col("route_short_name")
                .cast(pl.Utf8)
                .str.contains(self.route_ref_pattern)
            )
        return routes_lf

    @staticmethod
    def _route_name(
        ref: object, long_name: object, desc: object = "", direction: str = ""
    ) -> str:
        """
        Name straight from the GTFS: "<ref> <long name> [direction] (<description>)",
        e.g. "11 Santa Cruz - Terminal Alvorada (Parador)". Parts that are empty
        are left out. The texts are the feed's own, only with the spaces tidied
        (format_name would drop the spaces around "-" and turn "Av." into "Avenue").
        """

        def clean(text: object) -> str:
            text = " ".join(str(text or "").split())
            # tag values are written to the XML as they are
            for char, entity in (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ('"', "&quot;")):
                text = text.replace(char, entity)
            return text

        base = " ".join(
            part for part in (clean(ref), clean(long_name), direction) if part
        )
        description = clean(desc)
        return f"{base} ({description})" if description else base

    @staticmethod
    def _as_direction(value: object) -> int | None:
        try:
            return int(str(value))
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _direction_rank(direction_id: int | None) -> int:
        """Outbound (0) first, then inbound (1), then unknown."""
        return direction_id if direction_id in (0, 1) else 2

    # Up to this many selected routes are listed one per line
    SELECTION_LIST_MAX = 15

    def _active_filters(self) -> list[str]:
        filters = []
        if self.route_ref_pattern is not None:
            filters.append(f"ref ~ '{self.route_ref_pattern}'")
        if self.route_id_pattern is not None:
            filters.append(f"route_id ~ '{self.route_id_pattern}'")
        if self.route_types:
            filters.append(f"route_type in {sorted(self.route_types)}")
        return filters

    def _selection_summary(self, routes: pl.DataFrame, total: int) -> list[str]:
        """Lines telling how many routes were selected and, if few, which."""
        filters = self._active_filters()
        applied = f" (filters: {', '.join(filters)})" if filters else ""
        if routes.is_empty():
            lines = [f"No route selected out of {total}{applied}"]
            if self.route_ref_pattern is not None or self.route_id_pattern is not None:
                lines.append(
                    "  --route-ref-pattern matches the ref (route_short_name, e.g. '^11$'); "
                    "--route-id-pattern matches the GTFS route_id"
                )
            return lines

        lines = [f"Selected {routes.height} of {total} routes{applied}"]
        if routes.height <= self.SELECTION_LIST_MAX:
            rows = sorted(
                routes.iter_rows(named=True),
                key=lambda r: str(r.get("route_short_name") or ""),
            )
            ref_width = max(len(str(r.get("route_short_name") or "-")) for r in rows)
            for r in rows:
                ref = str(r.get("route_short_name") or "-")
                name = str(r.get("route_long_name") or "").strip()
                desc = str(r.get("route_desc") or "").strip()
                label = f"{name} ({desc})" if name and desc else name or desc
                lines.append(f"  {ref:<{ref_width}}  {label}  [route_id {r['route_id']}]")
        return lines

    def build_route_masters(self, gtfs_data: dict[str, pl.DataFrame | pl.LazyFrame]) -> None:
        """
        Create route_master relations for routes with the same ref.
        """
        logger.info("Creating route_master relations")

        # Get bbox for Overpass queries
        bbox = self._get_bbox(gtfs_data["stops"])

        # Get unique route short names that have been processed as variants
        # Routes without a route_short_name have no "ref" tag and can't be grouped
        made_refs = {
            variant.tags["ref"]
            for variant in self.relations
            if variant.tags.get("type") == "route" and variant.tags.get("ref")
        }
        
        # Filter routes and ensure uniqueness by route_short_name (ref)
        # Handle both DF and LF
        routes_table = gtfs_data["routes"]
        if isinstance(routes_table, pl.LazyFrame):
            unique_routes = (
                routes_table
                .filter(pl.col("route_short_name").cast(pl.Utf8).is_in(list(made_refs)))
                .unique(subset=["route_short_name"])
                .collect()
            )
        else:
            unique_routes = (
                routes_table
                .filter(pl.col("route_short_name").cast(pl.Utf8).is_in(list(made_refs)))
                .unique(subset=["route_short_name"])
            )

        route_rows = list(unique_routes.iter_rows(named=True))

        prefetched: dict[str, dict] = {}

        # One Overpass query for every existing relation in the feed area; the
        # per-route matching then happens in memory.
        osm_types = {
            self._get_osm_route_type(row.get("route_type", 3)) for row in route_rows
        }
        bulk_index = None
        # The bulk query downloads every route relation in the feed's bbox
        # (all of Rio: ~2400 relations), which public mirrors often answer with
        # 502/504. Only worth it when many routes are being processed; for a
        # handful, small per-route queries (filtered by ref / gtfs:route_id) are
        # far lighter.
        if len(route_rows) > self.BULK_QUERY_MIN_ROUTES:
            try:
                bulk_index = self._fetch_existing_index(bbox, osm_types)
            except Exception as e:
                logger.warning(
                    f"Bulk Overpass query failed ({e}); falling back to one query per route"
                )

        if bulk_index is not None:
            for row in route_rows:
                prefetched[str(row["route_short_name"])] = self._match_existing(
                    bulk_index, str(row["route_short_name"]), str(row["route_id"])
                )
        else:
            # Fallback: independent per-route queries, in parallel. Kept small by
            # default to be gentle on the public mirrors.
            def _lookup(row: dict) -> dict:
                name = self._route_name(
                    row["route_short_name"], row["route_long_name"], row.get("route_desc")
                )
                ref = str(row["route_short_name"])
                return self._find_existing_routes(
                    ref, name, self._route_bbox(ref, bbox), str(row["route_id"])
                )

            lookup_progress = Progress(
                len(route_rows), "Overpass", enabled=self.show_progress
            )
            # No `with`: leaving it would wait for every query in flight (up to a
            # minute each, per mirror), which is what made Ctrl+C look dead
            pool = ThreadPoolExecutor(max_workers=self.jobs)
            try:
                futures = {
                    pool.submit(_lookup, row): str(row["route_short_name"])
                    for row in route_rows
                }
                for future in as_completed(futures):
                    # Without the existing relations the run would create duplicates
                    # of routes already in OSM: any failure stops it (and so does Ctrl+C)
                    prefetched[futures[future]] = future.result()
                    lookup_progress.update()
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
                lookup_progress.close()

        for unique_route in route_rows:
            route_ref = str(unique_route["route_short_name"])
            gtfs_route_id = str(unique_route["route_id"])
            master_name = self._route_name(
                unique_route["route_short_name"],
                unique_route["route_long_name"],
                unique_route.get("route_desc"),
            )
            osm_route_type = self._get_osm_route_type(unique_route.get("route_type", 3))

            # Existing relations in OSM (fetched above)
            existing = prefetched.get(route_ref, {"master": None, "routes": []})

            route_master_tags = {
                "type": "route_master",
                "route_master": osm_route_type,
                "ref": route_ref,
                "name": master_name,
                "public_transport:version": "2",
                "gtfs:route_id": gtfs_route_id,
            }

            if "agency" in gtfs_data:
                agency_table = gtfs_data["agency"]
                agency_data = agency_table if isinstance(agency_table, pl.DataFrame) else agency_table.collect()
                
                if not agency_data.is_empty():
                    agency_id = unique_route.get("agency_id")
                    agency_row = None
                    if agency_id is not None:
                        agency_matches = agency_data.filter(pl.col("agency_id") == agency_id)
                        if not agency_matches.is_empty():
                            agency_row = agency_matches.row(0, named=True)
                    if not agency_row:
                        agency_row = agency_data.row(0, named=True)
                    if agency_row and "agency_name" in agency_row and agency_row["agency_name"]:
                        route_master_tags["operator"] = str(agency_row["agency_name"])
                        route_master_tags["network"] = str(agency_row["agency_name"])

            if unique_route.get("route_color"):
                route_master_tags["colour"] = "#" + str(
                    unique_route["route_color"]
                ).strip("#")

            if self.relation_tags:
                route_master_tags.update(self.relation_tags)

            route_master_tags = {
                str(k): str(v) for k, v in route_master_tags.items() if v is not None
            }

            # Create candidate master relation (GTFS Truth)
            master = OSMRelation(
                id=-1 * random.randint(1, 10**6),
                tags=route_master_tags,
            )

            # Reuse existing master ID and tags if found
            if existing["master"]:
                master.id = existing["master"].id
                master.version = existing["master"].version
                master.changeset = existing["master"].changeset
                master.timestamp = existing["master"].timestamp
                master.user = existing["master"].user
                master.uid = existing["master"].uid
                
                # Store original state for functional comparison
                master.original_tags = existing["master"].original_tags.copy()
                # Store original members from the matched relation (hashing type/ref/role for memory safety?)
                # Actually, let's just use what we have in OSMRelation
                master.original_members = existing["master"].members.copy()
                
                # Use Faithful Editor merging strategy for tags
                feed_name = master.tags.get("name")
                master.tags = self._merge_tags(existing["master"].tags, master.tags)
                master.xml_comment = self._feed_name_comment(
                    master.tags.get("name"), feed_name
                )

                if self.tags_only:
                    # Keep the master's members exactly as they are in OSM
                    master.members = existing["master"].members.copy()

                master.force_conflict = self.force_conflict

            # Match variants to this master by searching CURRENT relations list
            # We ONLY look for type=route to avoid recursive master nesting
            available_existing = list(existing["routes"])
            
            # Identify all variants that belong to this master (same ref)
            master_variants = [r for r in self.relations if r.tags.get("type") == "route" and r.tags.get("ref") == route_ref]
            # members of the master: fullest variant first, outbound then inbound
            master_variants.sort(
                key=lambda r: self._variant_order.get(id(r), (1, 2, ""))
            )

            # Pair variants with existing relations all at once (best pair first),
            # so two variants never claim the same relation and opposite
            # directions are never paired.
            assignments = self._assign_existing_routes(
                master_variants, available_existing, gtfs_route_id
            )

            for route in master_variants:
                logger.debug(
                    f"Attempting to match GTFS route '{route.tags.get('name')}' "
                    f"(shape_id: {route.tags.get('gtfs:shape_id')}, "
                    f"from '{route.tags.get('from')}' to '{route.tags.get('to')}')"
                )
                match = assignments.get(id(route))
                if not match:
                    logger.info(
                        f"No existing OSM relation for '{route.tags.get('name')}' "
                        f"(shape {route.tags.get('gtfs:shape_id')}): "
                        + ("not created (--tags-only)" if self.tags_only else "will be created")
                    )
                else:
                    logger.info(
                        f"Matching GTFS route '{route.tags.get('name')}' to existing OSM relation {match.id}"
                    )
                    # Update existing relation with GTFS identity metadata
                    # but KEEP the GTFS-generated member list (GTFS Truth)
                    route.id = match.id
                    route.version = match.version
                    route.changeset = match.changeset
                    route.timestamp = match.timestamp
                    route.user = match.user
                    route.uid = match.uid

                    # Store original state for functional comparison
                    route.original_tags = match.tags.copy()
                    route.original_members = match.members.copy()

                    # Use Faithful Editor merging strategy for tags
                    feed_name = route.tags.get("name")
                    route.tags = self._merge_tags(match.tags, route.tags)
                    route.xml_comment = self._feed_name_comment(
                        route.tags.get("name"), feed_name
                    )

                    if self.tags_only:
                        # Keep the route's members exactly as they are in OSM
                        route.members = match.members.copy()

                    route.force_conflict = self.force_conflict

                # Only add as member if not already present (never in tags-only mode:
                # an existing master keeps its members, a new one is not emitted)
                if not self.tags_only and not any(
                    m.type == "relation" and m.ref == route.id for m in master.members
                ):
                    master.add_member(osm_type="relation", ref=route.id)

            # Every variant is already a member of the existing master: keep its members
            # in their current order (a reordering alone is not a change)
            if existing["master"] and not self.tags_only:
                in_master = {m.ref for m in existing["master"].members if m.type == "relation"}
                if all(route.id in in_master for route in master_variants):
                    master.members = existing["master"].members.copy()

            self.relations.append(master)

        logger.info(
            f"Built {len([i for i in self.relations if i.tags.get('route_master')])} route_master relations"
        )

    def _process_routes(self, gtfs_data: dict[str, pl.DataFrame | pl.LazyFrame]) -> None:
        """
        Process GTFS routes and convert them to OSM relations.

        Args:
            gtfs_data: Complete GTFS data dictionary
        """
        routes_table = gtfs_data["routes"]
        trips_table = gtfs_data["trips"]
        stop_times_table = gtfs_data["stop_times"]
        stops_table = gtfs_data["stops"]
        shapes_table = gtfs_data["shapes"]
        frequencies_table = gtfs_data.get("frequencies")
        calendar_table = gtfs_data.get("calendar")

        # Start lazy where possible
        routes_lf = routes_table if isinstance(routes_table, pl.LazyFrame) else routes_table.lazy()
        trips_lf = trips_table if isinstance(trips_table, pl.LazyFrame) else trips_table.lazy()
        stop_times_lf = stop_times_table if isinstance(stop_times_table, pl.LazyFrame) else stop_times_table.lazy()

        # Filter routes by type if specified
        if self.route_types:
            routes_lf = routes_lf.filter(pl.col("route_type").is_in(self.route_types))

        total_routes = routes_lf.select(pl.len()).collect().item()
        routes_lf = self._filter_routes(routes_lf)

        # Collect routes to process
        routes_to_process = routes_lf.collect()
        selection = self._selection_summary(routes_to_process, total_routes)
        # one record, so the list is not broken up by a timestamp on every line
        report = "\n".join(selection)
        if routes_to_process.is_empty():
            logger.warning(report)
        else:
            logger.info(report)

        if routes_to_process.is_empty():
            return

        # Perform massive join lazily and only for target routes
        # This is the heavy lifting
        aggregations = [pl.col("stop_id").alias("stops")]
        if "direction_id" in trips_lf.collect_schema().names():
            aggregations.append(pl.col("direction_id").first())
        route_trip_stops = (
            trips_lf.join(stop_times_lf, on="trip_id")
            .filter(pl.col("route_id").is_in(routes_to_process["route_id"].to_list()))
            .sort(["route_id", "trip_id", "stop_sequence"])
            .group_by(["route_id", "trip_id", "shape_id"], maintain_order=True)
            .agg(aggregations)
            .collect()
        )

        # Process all routes at once instead of looping
        route_groups = list(route_trip_stops.group_by("route_id"))
        progress = Progress(len(route_groups), "Routes", enabled=self.show_progress)
        for route_data in progress.wrap(route_groups):
            route_ref = str(route_data[0][0])  # route_id
            route_trips_data = route_data[1]  # DataFrame for this route

            try:
                route_info = routes_to_process.filter(
                    pl.col("route_id").cast(pl.Utf8) == route_ref
                ).row(0, named=True)
                logger.info(
                    f"Processing route {route_info.get('route_short_name') or '-'}"
                    f" {route_info.get('route_long_name') or ''} (route_id {route_ref})"
                )
            except pl.exceptions.OutOfBoundsError:
                continue

            # Create Trip objects from the grouped data
            trip_sequences = [
                Trip(
                    trip_id=row["trip_id"],
                    route_id=route_ref,
                    shape_id=row["shape_id"],
                    stops=row["stops"],
                    direction_id=self._as_direction(row.get("direction_id")),
                )
                for row in route_trips_data.iter_rows(named=True)
            ]

            # Deduplicate stop sets
            trip_sequences = deduplicate_trips(trip_sequences)

            # Process each unique stop pattern
            # Each variant's log lines are tagged "[ref · shape_id]"
            ref_label = str(route_info.get("route_short_name") or route_ref)
            for trip_sequence in contextual(
                trip_sequences, lambda t: f"{ref_label} · {t.shape_id}"
            ):
                # Get the stop locations (with lat and long)
                stop_locations = self._get_stop_locations(trip_sequence.stops, stops_table)
                self._note_route_extent(
                    str(route_info.get("route_short_name", "")), stop_locations
                )

                # Fetch the route's ways (Valhalla or the graph matcher)
                osm_way_ids = []
                if not self.exclude_routes:
                    osm_way_ids = self._get_route_ways(
                        trip_sequence.shape_id, shapes_table, stop_locations
                    )
                report_points = None
                if self.html_report:
                    report_points = self._shape_and_stops(
                        trip_sequence.shape_id, shapes_table, stop_locations
                    )
                
                stop_objects = []
                if not self.exclude_stops:
                    stop_objects = self._get_stop_objects(
                        stop_locations, self.add_missing_stops, self.search_radius
                    )

                # Calculate direction
                direction = ""
                if self.route_direction:
                    first_stop = stop_locations.head(1).select(["lat", "lon"]).row(0)
                    last_stop = stop_locations.tail(1).select(["lat", "lon"]).row(0)
                    direction = calculate_direction(first_stop, last_stop)
                
                # Get From and To names
                from_name = stop_locations.head(1).select(["name"]).row(0)[0] if not stop_locations.is_empty() else ""
                to_name = stop_locations.tail(1).select(["name"]).row(0)[0] if not stop_locations.is_empty() else ""

                route_tags = {
                    "type": "route",
                    "public_transport:version": "2",
                    "route": self._get_osm_route_type(route_info.get("route_type", 3)),
                    "ref": route_info.get("route_short_name", ""),
                    "from": format_name(from_name),
                    "to": format_name(to_name),
                    "name": self._route_name(
                        route_info.get("route_short_name"),
                        route_info.get("route_long_name"),
                        route_info.get("route_desc"),
                        direction,
                    ),
                    "gtfs:shape_id": str(trip_sequence.shape_id),
                    "gtfs:route_id": str(route_info.get("route_id", "")),
                }
                
                # Add Duration
                duration = self._calculate_duration(trip_sequence.trip_id, stop_times_table)
                if duration:
                    route_tags["duration"] = duration
                    
                # Add Schedule Tags
                schedule_tags = self._calculate_schedule_tags(
                    route_info.get("route_id", ""),
                    trip_sequence.shape_id,
                    trips_table,
                    stop_times_table,
                    calendar_table,
                    frequencies_table
                )
                route_tags.update(schedule_tags)
                
                if "agency" in gtfs_data:
                    agency_table = gtfs_data["agency"]
                    agency_data = agency_table if isinstance(agency_table, pl.DataFrame) else agency_table.collect()
                    if not agency_data.is_empty():
                        agency_id = route_info.get("agency_id")
                        agency_row = None
                        if agency_id is not None:
                            agency_matches = agency_data.filter(pl.col("agency_id") == agency_id)
                            if not agency_matches.is_empty():
                                agency_row = agency_matches.row(0, named=True)
                        if not agency_row:
                            agency_row = agency_data.row(0, named=True)
                        if agency_row and "agency_name" in agency_row and agency_row["agency_name"]:
                            route_tags["operator"] = str(agency_row["agency_name"])
                            route_tags["network"] = str(agency_row["agency_name"])

                route_color = route_info.get("route_color")
                if route_color and len(str(route_color).strip("#")) in (3, 6):
                    route_tags["colour"] = "#" + str(route_color).strip("#")

                if self.relation_tags:
                    route_tags.update(self.relation_tags)

                route_tags = {
                    str(k): str(v) for k, v in route_tags.items() if v is not None
                }

                # Create OSM relation
                relation = OSMRelation(
                    id=-1 * random.randint(1, string_to_unique_int(route_ref)),
                    tags=route_tags,
                    members=[],
                )
                # Order of the variants in the route_master: the fullest pattern
                # first, outbound before inbound, so the pairs alternate
                self._variant_order[id(relation)] = (
                    -len(trip_sequence.stops),
                    self._direction_rank(trip_sequence.direction_id),
                    str(trip_sequence.shape_id),
                )

                # Add platforms as members
                for stop_obj, stop_loc in zip(stop_objects, stop_locations.iter_rows(named=True)):
                    gtfs_stop_id = str(stop_loc["stop_id"])
                    
                    # Make sure the platform has the gtfs:stop_id so later matches can use it
                    stop_obj.tags["gtfs:stop_id"] = gtfs_stop_id
                    
                    # A platform can be mapped as a node or as a way
                    relation.add_member(
                        osm_type="way" if isinstance(stop_obj, OSMWay) else "node",
                        ref=stop_obj.id,
                        role="platform",
                    )

                # Add ways as members
                for way_id in osm_way_ids:
                    relation.add_member(osm_type="way", ref=way_id)

                self.relations.append(relation)
                if report_points is not None:
                    self._report_routes.append((relation, *report_points))

    def _get_trip_times(
        self, stop_times: pl.DataFrame | pl.LazyFrame
    ) -> dict[str, tuple[str | None, str | None]]:
        """
        Map trip_id -> (first departure_time, last arrival_time) for trips that
        have at least two stop_times. Computed in a single pass over stop_times
        and cached, instead of re-reading the CSV for every trip.
        """
        key = id(stop_times)
        if self._trip_times_cache is None or self._trip_times_cache[0] != key:
            logger.info("Indexing trip start/end times (single pass over stop_times)")
            st_lf = stop_times if isinstance(stop_times, pl.LazyFrame) else stop_times.lazy()
            seq = pl.col("stop_sequence").cast(pl.Int64)
            df = (
                st_lf.group_by(pl.col("trip_id").cast(pl.Utf8))
                .agg(
                    pl.col("departure_time").sort_by(seq).first().alias("first_dep"),
                    pl.col("arrival_time").sort_by(seq).last().alias("last_arr"),
                    pl.len().alias("n"),
                )
                .filter(pl.col("n") >= 2)
                .collect(engine="streaming")
            )
            times = {
                tid: (dep, arr)
                for tid, dep, arr in zip(
                    df["trip_id"], df["first_dep"], df["last_arr"], strict=True
                )
            }
            self._trip_times_cache = (key, times)
        return self._trip_times_cache[1]

    def _get_variant_trips(
        self, trips: pl.DataFrame | pl.LazyFrame, route_id: str | int, shape_id: str | int
    ) -> pl.DataFrame:
        """Trips of one (route_id, shape_id) variant, from an in-memory index."""
        key = id(trips)
        if self._variant_trips_cache is None or self._variant_trips_cache[0] != key:
            t_df = trips if isinstance(trips, pl.DataFrame) else trips.collect()
            groups = t_df.with_columns(
                pl.col("route_id").cast(pl.Utf8).alias("_rid"),
                pl.col("shape_id").cast(pl.Utf8).alias("_sid"),
            ).partition_by(["_rid", "_sid"], as_dict=True, include_key=False)
            self._variant_trips_cache = (
                key,
                {(str(k[0]), str(k[1])): g for k, g in groups.items()},
            )
        empty = self._variant_trips_cache[1].get((str(route_id), str(shape_id)))
        return empty if empty is not None else pl.DataFrame()

    def _get_frequency_windows(
        self, frequencies: pl.DataFrame | pl.LazyFrame | None
    ) -> dict[str, list[tuple[int, int, int]]]:
        """Map trip_id -> [(start_min, end_min, headway_min)] from frequencies.txt."""
        if frequencies is None:
            return {}
        key = id(frequencies)
        if self._freq_cache is None or self._freq_cache[0] != key:
            freq_data = (
                frequencies
                if isinstance(frequencies, pl.DataFrame)
                else frequencies.collect()
            )
            windows: dict[str, list[tuple[int, int, int]]] = {}
            for row in freq_data.iter_rows(named=True):
                start = parse_minutes(row.get("start_time"))
                end = parse_minutes(row.get("end_time"))
                try:
                    headway = int(row["headway_secs"]) // 60
                except (KeyError, TypeError, ValueError):
                    continue
                if start is None or end is None or headway <= 0:
                    continue
                windows.setdefault(str(row["trip_id"]), []).append(
                    (start, end, headway)
                )
            self._freq_cache = (key, windows)
        return self._freq_cache[1]

    def _calculate_duration(self, trip_id: str | int, stop_times: pl.DataFrame | pl.LazyFrame) -> str | None:
        """Calculate duration for a trip formatted as HH:MM."""
        times = self._get_trip_times(stop_times).get(str(trip_id))

        if times is not None:
            first_time, last_time = times
            if first_time and last_time:
                try:
                    def parse_time(t: str) -> int:
                        h, m, s = map(int, t.split(':'))
                        return h * 3600 + m * 60 + s
                    
                    duration_secs = parse_time(last_time) - parse_time(first_time)
                    if duration_secs > 0:
                        h = duration_secs // 3600
                        m = (duration_secs % 3600) // 60
                        return f"{h:02d}:{m:02d}"
                except Exception:
                    pass
        return None

    def _calculate_schedule_tags(
        self,
        route_id: str | int,
        shape_id: str | int,
        trips: pl.DataFrame | pl.LazyFrame,
        stop_times: pl.DataFrame | pl.LazyFrame,
        calendar: pl.DataFrame | pl.LazyFrame | None,
        frequencies: pl.DataFrame | pl.LazyFrame | None
    ) -> dict[str, str]:
        """Calculate interval and opening_hours tags based on trip variants and calendar."""
        variant_trips = self._get_variant_trips(trips, route_id, shape_id)

        if variant_trips.is_empty():
            return {}

        tags = {}
        
        cal_data = None
        if calendar is not None:
            cal_data = calendar if isinstance(calendar, pl.DataFrame) else calendar.collect()

        if cal_data is not None and not cal_data.is_empty():
            day_mapping = {
                "monday": "Mo", "tuesday": "Tu", "wednesday": "We",
                "thursday": "Th", "friday": "Fr", "saturday": "Sa", "sunday": "Su"
            }
            day_data = {day: DayData() for day in DAY_ORDER}
            
            trip_times = self._get_trip_times(stop_times)

            # service_id -> active OSM days (first calendar row wins, as before)
            active_by_service: dict = {}
            for cal_row_data in cal_data.iter_rows(named=True):
                sid_key = cal_row_data["service_id"]
                if sid_key in active_by_service:
                    continue
                active_by_service[sid_key] = [
                    osm_day
                    for gtfs_day, osm_day in day_mapping.items()
                    if cal_row_data.get(gtfs_day) == 1
                ]

            freq_windows_by_trip = self._get_frequency_windows(frequencies)

            for trip_row in variant_trips.iter_rows(named=True):
                tid = str(trip_row["trip_id"])
                active_days = active_by_service.get(trip_row["service_id"], [])
                if not active_days:
                    continue

                times = trip_times.get(tid)
                if times is None:
                    continue
                start = parse_minutes(times[0])
                end = parse_minutes(times[1])
                if start is None or end is None:
                    continue

                windows = freq_windows_by_trip.get(tid)
                for day in active_days:
                    data = day_data[day]
                    if windows:
                        # Frequency-based trip: stop_times is only a template,
                        # so service runs for the window itself
                        for w_start, w_end, headway in windows:
                            data.spans.append((w_start, w_end))
                            data.freq_windows.append((w_start, w_end, headway))
                    else:
                        data.spans.append((start, end))
                        data.departures.append(start)
            
            tags.update(build_schedule_tags(day_data))
        else:
            # Fallback to simple interval if no calendar is available
            trip_ids = variant_trips["trip_id"].to_list()
            freq_data = None
            if frequencies is not None:
                freq_data = frequencies if isinstance(frequencies, pl.DataFrame) else frequencies.collect()
                
            if trip_ids and freq_data is not None and not freq_data.is_empty():
                trip_freq = freq_data.filter(pl.col("trip_id") == trip_ids[0])
                if not trip_freq.is_empty():
                    headway_secs = trip_freq.select("headway_secs").row(0)[0]
                    try:
                        tags["interval"] = str(int(headway_secs) // 60)
                    except Exception:
                        pass
                        
        return tags

    def _get_bbox(
        self, 
        stops: pl.DataFrame | pl.LazyFrame, 
        buffer_meters: float = 50.0,
        lat_col: str = "stop_lat",
        lon_col: str = "stop_lon"
    ) -> tuple[float, float, float, float]:
        """Calculate the bounding box of all stops with a safety buffer."""
        # Handle both DF and LF
        stops_lf = stops if isinstance(stops, pl.LazyFrame) else stops.lazy()
        
        # Cast to Float64 before aggregation to ensure schema works even with infer_schema_length=0
        stops_stats = stops_lf.select([
            pl.col(lat_col).cast(pl.Float64).min().alias("min_lat"),
            pl.col(lon_col).cast(pl.Float64).min().alias("min_lon"),
            pl.col(lat_col).cast(pl.Float64).max().alias("max_lat"),
            pl.col(lon_col).cast(pl.Float64).max().alias("max_lon"),
            pl.col(lat_col).cast(pl.Float64).mean().alias("avg_lat"),
            pl.len().alias("count")
        ]).collect()

        if stops_stats["count"][0] == 0:
            return (0.0, 0.0, 0.0, 0.0)

        # Approximation: 1 degree ~= 111km
        lat_buffer = buffer_meters / 111000.0
        avg_lat = stops_stats["avg_lat"][0]
        lon_buffer = buffer_meters / (111000.0 * abs(math.cos(math.radians(avg_lat))))

        return (
            stops_stats["min_lat"][0] - lat_buffer,
            stops_stats["min_lon"][0] - lon_buffer,
            stops_stats["max_lat"][0] + lat_buffer,
            stops_stats["max_lon"][0] + lon_buffer,
        )

    # An existing relation is found if any of its members falls in the box, so
    # the margin only has to cover a line mapped a bit past the GTFS terminals
    ROUTE_BBOX_MARGIN_M = 1000.0

    def _note_route_extent(self, ref: str, stop_locations: pl.DataFrame) -> None:
        """Grow the extent of `ref` with the stops of one variant."""
        if not ref or stop_locations.is_empty():
            return
        lat = stop_locations["lat"].cast(pl.Float64)
        lon = stop_locations["lon"].cast(pl.Float64)
        new = (
            float(lat.min()),  # type: ignore[arg-type]
            float(lon.min()),  # type: ignore[arg-type]
            float(lat.max()),  # type: ignore[arg-type]
            float(lon.max()),  # type: ignore[arg-type]
        )
        old = self._route_extent.get(ref)
        if old is not None:
            new = (
                min(old[0], new[0]), min(old[1], new[1]),
                max(old[2], new[2]), max(old[3], new[3]),
            )
        self._route_extent[ref] = new

    def _route_bbox(
        self, ref: str, fallback: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        """Box around the stops of a line (plus margin), or `fallback` if unknown."""
        extent = self._route_extent.get(ref)
        if extent is None:
            return fallback
        min_lat, min_lon, max_lat, max_lon = extent
        lat_buffer = self.ROUTE_BBOX_MARGIN_M / 111000.0
        mid_lat = (min_lat + max_lat) / 2
        lon_buffer = self.ROUTE_BBOX_MARGIN_M / (
            111000.0 * max(abs(math.cos(math.radians(mid_lat))), 0.01)
        )
        return (
            min_lat - lat_buffer,
            min_lon - lon_buffer,
            max_lat + lat_buffer,
            max_lon + lon_buffer,
        )

    PLATFORM_ROLES = ("platform", "platform_entry_only", "platform_exit_only")

    @staticmethod
    def _loosely_same(a: str | None, b: str | None) -> bool:
        """Terminal names differ in detail ("Alvorada" vs "Terminal Alvorada :: A16")."""
        a, b = (a or "").strip().casefold(), (b or "").strip().casefold()
        return bool(a) and bool(b) and (a == b or a in b or b in a)

    def _route_affinity(self, route: OSMRelation, existing: OSMRelation) -> float | None:
        """How likely `existing` (OSM) is the same line variant as `route` (GTFS).

        None means the two run in opposite directions and must never be paired.
        0 means no evidence either way; higher means more shared stops (Jaccard)
        plus a bonus for each terminal that agrees (from and to are scored
        separately, since GTFS and OSM often name only one end the same way).
        Express and local services of one line share most stops, so the
        variant with the larger overlap wins.
        """
        mine = [
            (m.type, m.ref) for m in route.members if m.role in self.PLATFORM_ROLES
        ]
        theirs = [
            (m.type, m.ref) for m in existing.members if m.role in self.PLATFORM_ROLES
        ]
        score = 0.0
        if mine and theirs:
            position = {}
            for i, key in enumerate(theirs):
                position.setdefault(key, i)
            shared = [position[key] for key in mine if key in position]
            # the stops they share, visited in the opposite order = opposite direction
            ahead = sum(b > a for a, b in zip(shared, shared[1:]))
            behind = sum(b < a for a, b in zip(shared, shared[1:]))
            if behind > ahead:
                return None
            score = len(set(mine) & set(theirs)) / len(set(mine) | set(theirs))

        r_from, r_to = route.tags.get("from"), route.tags.get("to")
        e_from, e_to = existing.tags.get("from"), existing.tags.get("to")
        start = self._loosely_same(r_from, e_from)
        end = self._loosely_same(r_to, e_to)
        rev_start = self._loosely_same(r_from, e_to)
        rev_end = self._loosely_same(r_to, e_from)
        if rev_start and rev_end and not (start and end):
            return None
        if not (mine and theirs) and (rev_start or rev_end) and not (start or end):
            # no stops to tell the direction apart: a reversed terminal vetoes the pair
            return None
        return score + (0.25 if start else 0.0) + (0.25 if end else 0.0)

    def _assign_existing_routes(
        self,
        routes: list[OSMRelation],
        candidates: list[OSMRelation],
        gtfs_route_id: str,
    ) -> dict[int, OSMRelation]:
        """Pair each GTFS variant with at most one existing OSM relation.

        All the variants of a route share gtfs:route_id and a similar name, so
        those only count as a last resort; the pairs are made by the same
        gtfs:shape_id first, then by the best stop overlap and direction.
        Variants left without a pair become new relations.
        """
        def describe(rel: OSMRelation) -> str:
            return f"from '{rel.tags.get('from')}' to '{rel.tags.get('to')}'"

        pairs: list[tuple[float, int, int]] = []
        for i, route in enumerate(routes):
            shape = route.tags.get("gtfs:shape_id")
            for j, existing in enumerate(candidates):
                if shape and existing.tags.get("gtfs:shape_id") == shape:
                    pairs.append((10.0, i, j))
                    continue
                score = self._route_affinity(route, existing)
                if score is None:
                    logger.debug(
                        f"  '{shape}' ({describe(route)}) vs {existing.id} "
                        f"({describe(existing)}): opposite direction, not paired"
                    )
                    continue
                if score == 0:
                    # no stops or from/to to compare: only the weak identity tags
                    weak = (
                        existing.tags.get("gtfs:route_id") == gtfs_route_id
                        or existing.tags.get("name") == route.tags.get("name")
                        or str(existing.tags.get("gtfs:shape_id", "")).startswith(
                            gtfs_route_id
                        )
                    )
                    if not weak:
                        logger.debug(
                            f"  '{shape}' ({describe(route)}) vs {existing.id} "
                            f"({describe(existing)}): no shared stops, from/to or "
                            f"identity tag, not paired"
                        )
                        continue
                    score = 0.01
                pairs.append((score, i, j))

        assignments: dict[int, OSMRelation] = {}
        taken: set[int] = set()
        for score, i, j in sorted(pairs, key=lambda p: -p[0]):
            if id(routes[i]) in assignments:
                continue
            if j in taken:
                logger.debug(
                    f"  '{routes[i].tags.get('gtfs:shape_id')}' vs {candidates[j].id} "
                    f"(score {score:.2f}): relation already taken by another variant"
                )
                continue
            logger.debug(
                f"  '{routes[i].tags.get('gtfs:shape_id')}' ({describe(routes[i])}) -> "
                f"{candidates[j].id} ({describe(candidates[j])}) (score {score:.2f})"
            )
            assignments[id(routes[i])] = candidates[j]
            taken.add(j)
        return assignments

    def _find_existing_routes(
        self, ref: str, name: str, bbox: tuple[float, float, float, float], gtfs_route_id: str | None = None
    ) -> dict:
        """Query Overpass for existing route_master and its route members."""
        s, w, n, e = bbox
        
        # Build query searching by ref OR gtfs:route_id
        # We also look for route_masters directly by ref/id
        query = f"""
        [out:json][timeout:60];
        (
          rel["type"="route"]["route"="bus"]["ref"="{ref}"]({s},{w},{n},{e});
          rel["type"="route_master"]["ref"="{ref}"]({s},{w},{n},{e});
        """
        
        if gtfs_route_id:
            query += f"""
          rel["type"="route"]["route"="bus"]["gtfs:route_id"="{gtfs_route_id}"]({s},{w},{n},{e});
          rel["type"="route_master"]["gtfs:route_id"="{gtfs_route_id}"]({s},{w},{n},{e});
            """
            
        query += f"""
        )->.all_matches;

        (
          .all_matches;
          rel(br.all_matches)["type"="route_master"];
          rel(r.all_matches)["type"="route"];
        );
        out meta;
        """

        logger.debug(f"Overpass query for existing routes (ref={ref}, id={gtfs_route_id}):\n{query}")

        # "Nothing found" and "could not ask" are different: when every mirror
        # fails we stop, otherwise the route would be created again as a new relation.
        try:
            elements = overpass.query(query, timeout=60)["elements"]
        except (overpass.OverpassError, KeyError) as e:
            raise overpass.OverpassError(
                f"Could not fetch the existing relations of route '{ref}' from Overpass, "
                f"aborting: {e}"
            ) from e

        logger.debug(f"Overpass returned {len(elements)} elements")
        return self._match_existing(
            self._index_elements(elements), ref, gtfs_route_id
        )

    @staticmethod
    def _index_elements(elements: list[dict]) -> dict:
        """Index raw Overpass relation elements for in-memory matching."""
        index: dict = {
            "routes": {},
            "masters": {},
            "routes_by_ref": {},
            "routes_by_gid": {},
            "masters_by_ref": {},
            "masters_by_gid": {},
        }
        for el in elements:
            if el.get("type") != "relation":
                continue
            tags = el.get("tags", {})
            kind = tags.get("type")
            if kind == "route":
                bucket, by_ref, by_gid = "routes", "routes_by_ref", "routes_by_gid"
            elif kind == "route_master":
                bucket, by_ref, by_gid = "masters", "masters_by_ref", "masters_by_gid"
            else:
                continue
            index[bucket][el["id"]] = el
            if tags.get("ref"):
                index[by_ref].setdefault(tags["ref"], []).append(el)
            if tags.get("gtfs:route_id"):
                index[by_gid].setdefault(tags["gtfs:route_id"], []).append(el)
        return index

    @staticmethod
    def _match_existing(index: dict, ref: str, gtfs_route_id: str | None) -> dict:
        """
        Pick the existing master and route relations for one GTFS route from an
        index, mirroring what the per-route Overpass query returns: routes and
        masters matching by ref or gtfs:route_id, plus the routes that are
        members of those masters.
        """
        matched_masters: dict[int, dict] = {}
        matched_routes: dict[int, dict] = {}

        for el in index["masters_by_ref"].get(ref, []):
            matched_masters[el["id"]] = el
        for el in index["routes_by_ref"].get(ref, []):
            matched_routes[el["id"]] = el
        if gtfs_route_id:
            for el in index["masters_by_gid"].get(gtfs_route_id, []):
                matched_masters[el["id"]] = el
            for el in index["routes_by_gid"].get(gtfs_route_id, []):
                matched_routes[el["id"]] = el

        # Variants that belong to a matched master are candidates too
        for master_el in matched_masters.values():
            for member in master_el.get("members", []):
                child = index["routes"].get(member["ref"])
                if member.get("type") == "relation" and child is not None:
                    matched_routes.setdefault(child["id"], child)

        master_el = next(iter(matched_masters.values()), None)
        return {
            "master": _element_to_relation(master_el) if master_el else None,
            "routes": [_element_to_relation(el) for el in matched_routes.values()],
        }

    def _fetch_existing_index(
        self,
        bbox: tuple[float, float, float, float],
        osm_route_types: set[str],
    ) -> dict:
        """
        Fetch every existing route relation (and its masters) inside the feed's
        bbox with a single Overpass query, so matching happens in memory instead
        of one query per GTFS route.

        Raises:
            overpass.OverpassError: if every mirror failed
        """
        s, w, n, e = bbox
        types = "|".join(sorted(re.escape(t) for t in osm_route_types)) or "bus"
        query = f"""
        [out:json][timeout:180];
        rel["type"="route"]["route"~"^({types})$"]({s},{w},{n},{e})->.routes;
        rel(br.routes)["type"="route_master"]->.masters;
        (
          .routes;
          .masters;
          rel(r.masters)["type"="route"];
        );
        out meta;
        """
        logger.info("Querying Overpass once for all existing route relations in the feed area")
        logger.debug(f"Bulk Overpass query:\n{query}")
        elements = overpass.query(query, timeout=200)["elements"]
        logger.info(f"Overpass returned {len(elements)} relations")
        return self._index_elements(elements)

    @staticmethod
    def _is_station(tags: dict[str, str]) -> bool:
        """A terminal building: it is not a platform, so it never matches a stop."""
        return (
            tags.get("public_transport") == "station"
            or tags.get("amenity") == "bus_station"
        )

    @staticmethod
    def _describe(element: OSMNode | OSMWay) -> str:
        return f"{'Way' if isinstance(element, OSMWay) else 'Node'} {element.id}"

    def _distance_to(self, element: OSMNode | OSMWay, lat: float, lon: float) -> float:
        """Metres from a point to a node, or to the nearest point of a way."""
        if isinstance(element, OSMNode):
            return self._calculate_distance(lat, lon, element.lat, element.lon)
        return self._distance_to_polyline(element.geometry, lat, lon)

    @staticmethod
    def _distance_to_polyline(
        points: Sequence[tuple[float, float]], lat: float, lon: float
    ) -> float:
        """
        Metres from a point to the nearest point of a line, or 0 when the point is
        inside a closed way (an area). Local equirectangular projection, which is
        accurate to centimetres at platform scale.
        """
        if not points:
            return float("inf")
        m_per_deg = 111_320.0
        cos_lat = math.cos(math.radians(lat))

        def xy(p: tuple[float, float]) -> tuple[float, float]:
            return ((p[1] - lon) * m_per_deg * cos_lat, (p[0] - lat) * m_per_deg)

        pts = [xy(p) for p in points]
        if len(pts) == 1:
            return math.hypot(*pts[0])

        best = float("inf")
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy
            # the point is the origin, so its projection on the segment is -a.d / |d|^2
            t = 0.0 if length2 == 0 else max(0.0, min(1.0, -(ax * dx + ay * dy) / length2))
            best = min(best, math.hypot(ax + t * dx, ay + t * dy))

        # a closed way is an area: inside it the stop is on the platform
        if len(pts) >= 4 and points[0] == points[-1]:
            inside = False
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                if (ay > 0) != (by > 0) and ax + (0 - ay) * (bx - ax) / (by - ay) > 0:
                    inside = not inside
            if inside:
                return 0.0
        return best

    def _match_by_ref(
        self,
        candidates: list[OSMNode | OSMWay],
        stop_row: dict,
        max_distance: float,
    ) -> OSMNode | OSMWay | None:
        """
        The nearest candidate (within `max_distance`) whose `ref` equals the stop's
        platform_code or stop_code, ignoring case and spaces. A node wins a tie.
        """
        refs = {
            str(stop_row[c]).strip().casefold()
            for c in ("platform_code", "stop_code")
            if stop_row.get(c) not in (None, "") and str(stop_row[c]).strip()
        }
        if not refs:
            return None
        best: tuple[tuple[float, bool], OSMNode | OSMWay] | None = None
        for candidate in candidates:
            ref = candidate.tags.get("ref", "").strip().casefold()
            if not ref or ref not in refs:
                continue
            key = (
                self._distance_to(candidate, stop_row["lat"], stop_row["lon"]),
                isinstance(candidate, OSMWay),
            )
            if key[0] <= max_distance and (best is None or key < best[0]):
                best = (key, candidate)
        return best[1] if best else None

    # A name match needs at least this similarity (0 to 1); a second candidate that is
    # within NAME_MATCH_MARGIN of the best makes the match ambiguous, so it is dropped
    NAME_MATCH_THRESHOLD = 0.85
    NAME_MATCH_MARGIN = 0.05

    def _match_by_name(
        self,
        candidates: list[OSMNode | OSMWay],
        stop_row: dict,
        max_distance: float,
    ) -> OSMNode | OSMWay | None:
        """
        The existing platform whose name is alike the stop's, within `max_distance`.
        Only for stops that matched neither by gtfs:stop_id nor by ref. A GTFS name
        such as "Terminal Alvorada :: Plataforma C9" is also tried as "Plataforma C9".
        Returns None when nothing is similar enough, or when two candidates are
        about equally similar (then the nearest-platform step decides).
        """
        stop_name = str(stop_row.get("name") or "")
        if not stop_name.strip():
            return None
        variants = [stop_name]
        if "::" in stop_name:
            variants.append(stop_name.rsplit("::", 1)[-1])

        scored: list[tuple[float, float, bool, OSMNode | OSMWay]] = []
        for candidate in candidates:
            name = candidate.tags.get("name", "")
            if not name:
                continue
            distance = self._distance_to(candidate, stop_row["lat"], stop_row["lon"])
            if distance > max_distance:
                continue
            score = max(name_similarity(v, name) for v in variants)
            if score >= self.NAME_MATCH_THRESHOLD:
                scored.append((score, distance, isinstance(candidate, OSMWay), candidate))
        if not scored:
            return None

        scored.sort(key=lambda s: (-s[0], s[1], s[2]))
        if len(scored) > 1 and scored[0][0] - scored[1][0] < self.NAME_MATCH_MARGIN:
            logger.debug(
                f"  Stop {stop_row['stop_id']}: {len(scored)} platforms with a similar "
                f"name, not matching by name"
            )
            return None
        return scored[0][3]

    def _apply_faithful_stop_tags(self, node: OSMNode | OSMWay, stop_row: dict) -> bool:
        """
        Apply GTFS tags to an existing OSM platform (node or way) using a
        selective merging strategy. Returns True if it was modified.
        """
        modified = False

        forced_tags = {
            "bus": "yes",
            "gtfs:stop_id": str(stop_row["stop_id"])
        }
        for k, v in forced_tags.items():
            if node.tags.get(k) != v:
                node.tags[k] = v
                modified = True

        if node.tags.get("public_transport") != "platform":
            node.tags["public_transport"] = "platform"
            modified = True

        # highway=bus_stop is for a node (the pole). A platform drawn as a way gets no
        # highway tag from us, public_transport=platform is enough. An existing
        # highway/railway tag is kept.
        has_infrastructure_tag = any(k in ["highway", "railway"] for k in node.tags)
        if not has_infrastructure_tag and not isinstance(node, OSMWay):
            node.tags["highway"] = "bus_stop"
            modified = True

        gtfs_name = str(stop_row["name"])
        if self.overwrite and node.tags.get("name") != gtfs_name:
            node.tags["name"] = gtfs_name
            modified = True
        elif "name" not in node.tags:
            node.tags["name"] = gtfs_name
            modified = True
        # the name in OSM is kept; when it differs, the feed's one is recorded in a comment
        node.xml_comment = self._feed_name_comment(node.tags.get("name"), gtfs_name)

        return modified

    def _get_stop_objects(
        self, stops: pl.DataFrame, add_missing_stops: bool, max_distance: float = 5
    ) -> list[OSMNode | OSMWay]:
        """
        Get OSM elements for stops by querying nearby bus stops from OpenStreetMap.
        An existing platform can be a node or a way; a missing one becomes a new node.

        Args:
            stops: DataFrame containing stop information with lat, lon, name, and stop_id columns
            add_missing_stops: Whether to add stops missing from the database to the output

        Returns:
            List of OSMElement objects representing nearby bus stops, ordered to match input stops
        """
        if stops.is_empty():
            return []

        osm_elements: list[OSMNode | OSMWay] = []
        unmatched: list[str] = []  # names of the stops with no platform in OSM

        # Calculate BBox from the stops with a buffer
        s, w, n, e = self._get_bbox(
            stops, 
            buffer_meters=max_distance * 2,
            lat_col="lat",
            lon_col="lon"
        )

        # Platforms can be mapped as a node or as a way (a line along the kerb or
        # an area); `geom` gives the ways' points so distances are measured to the
        # line itself. Stations (terminal buildings) are filtered out below.
        query = f"""
        [out:json][timeout:60];
        (
          node["highway"="bus_stop"]({s},{w},{n},{e});
          node["public_transport"="platform"]({s},{w},{n},{e});
          way["highway"="bus_stop"]({s},{w},{n},{e});
          way["public_transport"="platform"]({s},{w},{n},{e});
          way["highway"="platform"]["bus"="yes"]({s},{w},{n},{e});
        );
        out meta geom;
        """

        logger.debug(f"Overpass query for stops in BBox:\n{query}")

        logger.info("Querying Overpass API for stops in route BBox")
        # Every mirror is tried once. If all fail we stop: carrying on with "no
        # stops found" would drop the existing stops from the relations (and,
        # with --add-missing-stops, duplicate every stop).
        try:
            result = overpass.query(query, timeout=60)
        except overpass.OverpassError as e:
            raise overpass.OverpassError(
                f"Could not fetch the existing stops from Overpass, aborting: {e}"
            ) from e

        # Existing platforms: nodes and ways (stations are not platforms)
        candidates: list[OSMNode | OSMWay] = []
        for element in result.get("elements", []):
            el_type = element.get("type")
            el_id = element.get("id")
            if not el_id or el_type not in ("node", "way"):
                continue

            # Forces tags to be strings
            tags = {
                str(k): str(v)
                for k, v in element.get("tags", {}).items()
                if v is not None
            }
            # A stop position (where the bus stops on the road) is not a platform:
            # making it one would break it, so it is never a candidate
            if self._is_station(tags) or tags.get("public_transport") == "stop_position":
                continue

            meta = {
                "id": int(el_id),
                "version": element.get("version", 1),
                "changeset": element.get("changeset"),
                "timestamp": element.get("timestamp"),
                "user": element.get("user"),
                "uid": element.get("uid"),
                "tags": tags,
            }
            candidate: OSMNode | OSMWay
            if el_type == "node":
                candidate = OSMNode(lat=element["lat"], lon=element["lon"], **meta)
            else:
                geometry = [
                    (p["lat"], p["lon"]) for p in element.get("geometry", []) if p
                ]
                if not geometry:
                    continue  # no line to measure the distance to
                candidate = OSMWay(
                    nodes=[int(n) for n in element.get("nodes", [])],
                    geometry=geometry,
                    **meta,
                )
            # Capture original state from Overpass for functional comparison
            candidate.original_tags = tags.copy()
            candidates.append(candidate)

        logger.debug(f"Overpass returned {len(candidates)} candidate platforms in BBox")

        # Now match each input stop to its nearest OSM platform
        for stop_row in stops.iter_rows(named=True):
            stop_lat = stop_row["lat"]
            stop_lon = stop_row["lon"]
            gtfs_stop_id = str(stop_row["stop_id"])

            closest_node: OSMNode | OSMWay | None = None

            # Priority match: check if any platform already has the gtfs:stop_id
            id_match = next((c for c in candidates if c.tags.get("gtfs:stop_id") == gtfs_stop_id), None)
            if id_match:
                dist = self._distance_to(id_match, stop_lat, stop_lon)
                if dist <= max_distance * 2: # Loose distance check for ID matches
                    closest_node = id_match
                    logger.debug(f"  Stop {gtfs_stop_id} matched by gtfs:stop_id to {self._describe(id_match)}")

            if not closest_node:
                # Next: an existing platform whose ref equals the stop's short ref
                # (platform_code/stop_code). It wins over a nearer platform, node or
                # way, but must still be close: refs like "A9" repeat across terminals.
                ref_match = self._match_by_ref(candidates, stop_row, max_distance * 2)
                if ref_match:
                    closest_node = ref_match
                    logger.debug(
                        f"  Stop {gtfs_stop_id} matched by ref={ref_match.tags.get('ref')} "
                        f"to {self._describe(ref_match)}"
                    )

            if not closest_node:
                # Last resort before plain proximity, for stops with no id and no ref in
                # OSM: a platform with a very similar name, in the same wider area as ref
                name_match = self._match_by_name(candidates, stop_row, max_distance * 2)
                if name_match:
                    closest_node = name_match
                    logger.debug(
                        f"  Stop {gtfs_stop_id} matched by name "
                        f"'{name_match.tags.get('name')}' to {self._describe(name_match)}"
                    )

            if not closest_node:
                # Nearest by distance to the node, or to the way's line itself (never its
                # centre: a long platform, or a stop at the corner of a terminal, would be far
                # from it). On a tie a node wins over a way.
                best: tuple[tuple[float, bool], OSMNode | OSMWay] | None = None
                for candidate in candidates:
                    key = (
                        self._distance_to(candidate, stop_lat, stop_lon),
                        isinstance(candidate, OSMWay),
                    )
                    if key[0] <= max_distance and (best is None or key < best[0]):
                        best = (key, candidate)

                if best:
                    closest_node = best[1]
                    logger.debug(f"  Stop {gtfs_stop_id} matched by proximity ({best[0][0]:.1f}m) to {self._describe(closest_node)}")

            # Add the closest platform (or None if no match within radius)
            if closest_node:
                if self._apply_faithful_stop_tags(closest_node, stop_row):
                    if not any(
                        type(n) is type(closest_node) and n.id == closest_node.id
                        for n in self.modified_stops
                    ):
                        self.modified_stops.append(closest_node)

                osm_elements.append(closest_node)
                # Remove from pool to avoid duplicate matches
                candidates.remove(closest_node)
            else:
                logger.debug(
                    f"No OSM stop found within {max_distance}m of GTFS stop at {stop_lat}, {stop_lon}"
                )
                unmatched.append(str(stop_row.get("name") or gtfs_stop_id))
                if add_missing_stops:
                    new_stop = OSMNode(
                        id=-1 * string_to_unique_int(str(stop_row["stop_id"])),
                        lat=stop_lat,
                        lon=stop_lon,
                        tags={
                            "name": stop_row["name"],
                            "public_transport": "platform",
                            "highway": "bus_stop",
                            "bus": "yes",
                            "gtfs:stop_id": str(stop_row["stop_id"])
                        },
                    )
                    if not self.is_stop_duplicate(new_stop):
                        logger.debug(f"Adding new stop {new_stop.id}")
                        self.new_stops.append(new_stop)
                    else:
                        logger.debug(
                            f"Skipping duplicate stop {new_stop.id}"
                        )
                    osm_elements.append(new_stop)

        # After processing all stops, batch check for duplicates
        if add_missing_stops:
            existing_stop_ids = {stop.id for stop in self.new_stops}
            new_stops_to_add = []

            for element in osm_elements:
                if element.id < 0 and element.id not in existing_stop_ids:
                    new_stops_to_add.append(element)
                    existing_stop_ids.add(
                        element.id
                    )  # Prevent duplicates within this batch

            self.new_stops.extend(new_stops_to_add)
            logger.debug(f"Added {len(new_stops_to_add)} new stops")

        matched = len([i for i in osm_elements if i.id > 0])
        created = len([i for i in osm_elements if i.id < 0])
        logger.info(
            f"Stops: {matched} of {stops.height} matched in OSM"
            + (f", {created} created" if add_missing_stops else "")
        )
        if unmatched and not add_missing_stops:
            shown = ", ".join(unmatched[:5]) + (
                f" (+{len(unmatched) - 5} more)" if len(unmatched) > 5 else ""
            )
            logger.warning(
                f"{len(unmatched)} stop(s) without a match in OSM, left out of the "
                f"route (--add-missing-stops creates them): {shown}"
            )
        return osm_elements

    def _calculate_distance(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """
        Calculate the distance between two points using Haversine formula.

        Returns:
            Distance in meters
        """
        import math

        # Convert latitude and longitude from degrees to radians
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        )
        c = 2 * math.asin(math.sqrt(a))

        # Radius of earth in meters
        r = 6371000

        return c * r

    def _get_stop_locations(
        self, stop_ids: list[str | int], stops: pl.DataFrame | pl.LazyFrame
    ) -> pl.DataFrame:
        """
        Get location information for a list of stop IDs.

        Args:
            stop_ids: List of stop IDs to get locations for
            stops: Complete list of GTFS stops data

        Returns:
            DataFrame containing stop information with lat and lon
        """
        # Create a DataFrame from stop_ids to preserve order
        stop_ids_df = pl.DataFrame({"stop_id": [str(s) for s in stop_ids], "order": range(len(stop_ids))}).lazy()

        # Join with stops data and sort by original order
        # Ensure stops is lazy
        stops_lf = stops if isinstance(stops, pl.LazyFrame) else stops.lazy()

        # Short refs of the stop (e.g. platform A9): used only to match existing
        # OSM platforms, never written. Optional columns of the feed.
        available = stops_lf.collect_schema().names()
        ref_columns = [c for c in ("platform_code", "stop_code") if c in available]

        stop_locations = (
            stop_ids_df.join(
                stops_lf.select(
                    [
                        pl.col("stop_id").cast(pl.Utf8),
                        "stop_lat",
                        "stop_lon",
                        "stop_name",
                        *[pl.col(c).cast(pl.Utf8) for c in ref_columns],
                    ]
                ),
                on="stop_id",
                how="inner",
            )
            .sort("order")
            .select(
                [
                    "stop_id",
                    pl.col("stop_lat").cast(pl.Float64).alias("lat"),
                    pl.col("stop_lon").cast(pl.Float64).alias("lon"),
                    pl.col("stop_name").alias("name"),
                    *ref_columns,
                ]
            )
        ).collect()

        return stop_locations

    def _get_route_ways(
        self,
        shape_id: str | int,
        shapes: pl.DataFrame | pl.LazyFrame,
        stop_locations: pl.DataFrame,
    ) -> list[int]:
        """OSM way IDs of a route, found by the matcher chosen with ``way_matcher``."""
        if self.way_matcher == "graph":
            return self._get_route_ways_graph(shape_id, shapes, stop_locations)
        return self._get_route_ways_valhalla(shape_id, shapes)

    @staticmethod
    def _shape_and_stops(
        shape_id: str | int,
        shapes: pl.DataFrame | pl.LazyFrame,
        stop_locations: pl.DataFrame,
    ) -> tuple[list[tuple[float, float]], list[tuple[str, float, float]]]:
        """The GTFS shape (lat, lon points) and the stops (id, lat, lon) of a trip pattern."""
        shapes_lf = shapes if isinstance(shapes, pl.LazyFrame) else shapes.lazy()
        shape_points = (
            shapes_lf.filter(pl.col("shape_id").cast(pl.Utf8) == str(shape_id))
            .sort("shape_pt_sequence")
            .select(
                pl.col("shape_pt_lat").cast(pl.Float64).alias("lat"),
                pl.col("shape_pt_lon").cast(pl.Float64).alias("lon"),
            )
            .collect()
            .rows()
        )
        stop_rows = [
            (str(stop_id), float(lat), float(lon))
            for stop_id, lat, lon in stop_locations.select(["stop_id", "lat", "lon"]).rows()
        ]
        return [(float(a), float(b)) for a, b in shape_points], stop_rows

    def write_html_report(self, path: str) -> None:
        """
        Write the interactive HTML report of the built routes to ``path``.

        Each route shows its existing OSM relation's ways (when it matched one) next
        to the ways generated here, with the GTFS shape and the stops.
        """
        from gtfstoosm import report

        routes = []
        for relation, shape, stops in self._report_routes:
            existing = relation.id if relation.id > 0 else None
            live = []
            if existing is not None:
                live = [
                    m.ref
                    for m in relation.original_members
                    if m.type == "way" and not report.is_stop_or_platform(m.role)
                ]
            graph = [
                m.ref
                for m in relation.members
                if m.type == "way" and not report.is_stop_or_platform(m.role)
            ]
            routes.append(
                report.ReportRoute(
                    name=relation.tags.get("name", ""),
                    ref=relation.tags.get("ref", ""),
                    existing_id=existing,
                    shape=shape,
                    stops=stops,
                    live_ways=live,
                    graph_ways=graph,
                )
            )
        report.write_report(path, routes, title="GTFS routes: existing OSM vs generated")
        logger.info(f"Wrote the HTML report to {path}")

    def _get_route_ways_graph(
        self,
        shape_id: str | int,
        shapes: pl.DataFrame | pl.LazyFrame,
        stop_locations: pl.DataFrame,
    ) -> list[int]:
        """
        Get OSM way IDs for a route by searching the current OSM roads stop by stop.

        The roads come from Overpass; the GTFS shape only prices them. If Overpass
        cannot be reached the route gets no ways (and a warning), never a guess.
        """
        # Imported here so Valhalla keeps working where these libraries are missing
        from gtfstoosm import pathfinding, roads

        if not shape_id or stop_locations.is_empty():
            return []

        shape_points, stop_rows = self._shape_and_stops(shape_id, shapes, stop_locations)
        stop_points = [(lat, lon) for _, lat, lon in stop_rows]
        if len(shape_points) < 2:
            return []

        logger.info(f"Searching the OSM roads for route {shape_id}")
        if self._road_fetcher is None:
            self._road_fetcher = roads.RoadFetcher()
        bbox = roads.bbox_of(shape_points + stop_points, margin_m=200)
        try:
            elements = self._road_fetcher.get(bbox)
        except (overpass.OverpassError, KeyError) as e:
            logger.warning(f"Could not download the roads for route {shape_id}, no ways: {e}")
            return []

        projection = roads.Projection(
            lat0=(bbox[0] + bbox[2]) / 2, lon0=(bbox[1] + bbox[3]) / 2
        )
        graph = roads.build_graph(elements, projection)
        result = pathfinding.match_ways(
            graph,
            [projection.xy(*p) for p in shape_points],
            [projection.xy(*p) for p in stop_points],
        )

        if result.broken:
            logger.warning(
                f"Route {shape_id}: {result.broken} stretch(es) between stops have no "
                "legal path on the roads, the ways there are missing"
            )
        if result.unanchored:
            logger.info(f"Route {shape_id}: {result.unanchored} stop(s) have no road nearby")
        if result.partial:
            logger.warning(
                f"Route {shape_id}: ways used only in part, they may need splitting: "
                + ", ".join(map(str, result.partial))
            )
        logger.info(f"Found {len(result.ways)} ways for route {shape_id} variant")
        return result.ways

    def _get_route_ways_valhalla(
        self,
        shape_id: str | int,
        shapes: pl.DataFrame | pl.LazyFrame,
        costing: str = "bus",
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> list[int]:
        """
        Get OSM way IDs for a route using Valhalla API.

        Args:
            shape_id: GTFS shape ID
            shapes: Complete list of GTFS shapes data
            costing: Valhalla costing model to use (bus, auto, pedestrian, etc.)
            max_retries: Maximum number of retry attempts if request fails
            retry_delay: Delay in seconds between retry attempts

        Returns:
            List of unique OSM way IDs that make up the route
        """
        if not shape_id:
            return []

        logger.info(f"Getting OSM ways for route {shape_id}")

        shapes_lf = shapes if isinstance(shapes, pl.LazyFrame) else shapes.lazy()
        filtered_shapes = shapes_lf.filter(pl.col("shape_id").cast(pl.Utf8) == str(shape_id)).sort(
            "shape_pt_sequence"
        ).collect()

        route_ways = []

        # Get the input data for the request
        valhalla_url = "https://valhalla1.openstreetmap.de/trace_attributes"
        
        # We trace the detailed shape points to get the exact road ways
        request_json = {
            "shape": filtered_shapes.select(
                [
                    pl.col("shape_pt_lat").cast(pl.Float64).alias("lat"),
                    pl.col("shape_pt_lon").cast(pl.Float64).alias("lon"),
                ]
            ).to_dicts(),
            "costing": costing,
            "costing_options": {
                "maneuver_penalty": 10,
                "ignore_access": True,
                "ignore_restrictions": True,
            },
            "format": "default",
            "shape_match": "map_snap",
            "filters": {"attributes": ["edge.way_id"]},
        }

        # Try the request with retries
        retry_count = 0
        while retry_count <= max_retries:
            try:
                response = requests.post(
                    valhalla_url,
                    json=request_json,
                    headers={
                        "User-Agent": "gtfstoosm (https://github.com/whubsch/gtfstoosm)"
                    },
                ).json()

                # Check if the response contains the expected data
                if "edges" in response:
                    # Extract the way IDs
                    for edge in response.get("edges", []):
                        if "way_id" in edge:
                            way_id = edge["way_id"]
                            # Prevent repeated way IDs
                            if not route_ways or way_id != route_ways[-1]:
                                route_ways.append(way_id)

                    logger.info(
                        f"Found {len(route_ways)} total ways for route {shape_id} variant"
                    )
                    break
                else:
                    logger.warning(
                        f"Invalid response from Valhalla (attempt {retry_count + 1}/{max_retries + 1})"
                    )

            except Exception as e:
                logger.warning(
                    f"Error getting ways between stops (attempt {retry_count + 1}/{max_retries + 1}): {str(e)}"
                )

            # If we get here, the request failed or the response was invalid
            if retry_count < max_retries:
                logger.info(f"Retrying in {retry_delay} seconds...")
                time.sleep(retry_delay)
                retry_count += 1
            else:
                logger.error(f"Failed to get ways after {max_retries + 1} attempts")
                break

        return route_ways

    def _get_osm_route_type(self, gtfs_route_type: int | str) -> str:
        """
        Convert GTFS route_type to OSM route tag value.

        Args:
            gtfs_route_type: GTFS route_type value

        Returns:
            Corresponding OSM route tag value
        """
        # Convert to int if it's a string
        try:
            route_type = int(gtfs_route_type)
        except (ValueError, TypeError):
            return "bus"  # Default to bus if conversion fails

        # GTFS route types mapping to OSM route values
        route_type_map = {
            0: "tram",
            1: "subway",
            2: "train",
            3: "bus",
            4: "ferry",
            5: "trolleybus",
            6: "cable_car",
            7: "gondola",
            11: "trolleybus",
            12: "monorail",
        }

        return route_type_map.get(route_type, "bus")

    def is_stop_duplicate(self, new_stop: OSMNode) -> bool:
        """Check if a stop is already in self.new_stops."""
        for existing_stop in self.new_stops:
            # Check if ID matches
            if existing_stop.id == new_stop.id:
                return True

        return False

    def write_to_file(self, output_path: str) -> None:
        """
        Write the OSM data to a file.

        Args:
            output_path: Path to write the OSM XML file
        """
        logger.info(f"Writing OSM data to {output_path}")
        self.written_files = []

        try:
            to_create, modified_relations, modified_nodes = self._collect_changes()

            if not self.split or not modified_relations:
                self._write_osc(
                    output_path, to_create, modified_relations + modified_nodes
                )
                self.written_files.append(output_path)
                logger.info(f"Successfully wrote OSM data to {output_path}")
                return

            chunks = self._split_relations(modified_relations, self.split)
            for i, chunk in enumerate(chunks, start=1):
                path = self._numbered_path(output_path, i)
                # New elements and modified nodes go in the first file only
                first = i == 1
                self._write_osc(
                    path,
                    to_create if first else [],
                    chunk + (modified_nodes if first else []),
                )
                self.written_files.append(path)
                logger.info(f"Wrote {len(chunk)} relations to {path}")
            logger.info(
                f"Successfully wrote {len(modified_relations)} relations "
                f"to {len(chunks)} files"
            )

        except Exception as e:
            logger.error(f"Error writing OSM file: {str(e)}")
            raise OSError(f"Failed to write OSM file: {str(e)}") from e

    def _collect_changes(
        self,
    ) -> tuple[list, list[OSMRelation], list[OSMNode | OSMWay]]:
        """What goes in <create>, and the relations and stops that go in <modify>."""
        if self.tags_only:
            # Relations that don't exist in OSM would be created empty
            to_create = []
        else:
            to_create = (
                [s for s in self.new_stops]
                + [n for n in self.nodes]
                + [r for r in self.relations if r.id < 0]
            )
        # Only include modified elements that have actual functional changes
        modified_relations = [
            r for r in self.relations if r.id > 0 and r.is_functionally_changed()
        ]
        modified_nodes = [n for n in self.modified_stops if n.is_functionally_changed()]
        return to_create, modified_relations, modified_nodes

    def summary(self) -> list[tuple[str, str]]:
        """(label, value) rows describing what the run produced."""
        to_create, modified_relations, modified_stops = self._collect_changes()

        def split_by_kind(relations: list[OSMRelation]) -> tuple[int, int]:
            masters = sum(1 for r in relations if r.tags.get("type") == "route_master")
            return len(relations) - masters, masters

        new_routes, new_masters = split_by_kind(
            [r for r in to_create if isinstance(r, OSMRelation)]
        )
        mod_routes, mod_masters = split_by_kind(modified_relations)
        matched = [r for r in self.relations if r.id > 0]
        unchanged = len(matched) - len(modified_relations)
        new_nodes = [e for e in to_create if isinstance(e, OSMNode)]
        mod_ways = sum(1 for s in modified_stops if isinstance(s, OSMWay))

        rows = [
            ("Routes", f"{new_routes} new, {mod_routes} modified"),
            ("Route masters", f"{new_masters} new, {mod_masters} modified"),
        ]
        if unchanged:
            rows.append(("Already up to date", f"{unchanged} matched relation(s) with no change"))
        if not self.exclude_stops and not self.tags_only:
            rows.append(
                (
                    "Stops",
                    f"{len(new_nodes)} new, {len(modified_stops)} modified"
                    + (f" ({mod_ways} mapped as ways)" if mod_ways else ""),
                )
            )
        files = self.written_files
        if len(files) == 1:
            rows.append(("Output", files[0]))
        elif files:
            rows.append(("Output", f"{len(files)} files, from {files[0]} to {files[-1]}"))
        return rows

    @staticmethod
    def _numbered_path(output_path: str, index: int) -> str:
        """rio.osc -> rio-001.osc"""
        base, ext = os.path.splitext(output_path)
        return f"{base}-{index:03d}{ext}"

    @staticmethod
    def _split_relations(
        relations: list[OSMRelation], size: int
    ) -> list[list[OSMRelation]]:
        """
        Split relations into chunks of about ``size``, ordered by ref.

        Relations sharing a ref (a route_master and its variants) are never
        separated, so a chunk can exceed ``size`` when one ref has more
        relations than that.
        """
        groups: dict[str, list[OSMRelation]] = {}
        for rel in sorted(relations, key=lambda r: (r.tags.get("ref") is None, r.id)):
            # Relations without a ref are never grouped together
            key = rel.tags.get("ref") or f"\0{rel.id}"
            groups.setdefault(key, []).append(rel)

        chunks: list[list[OSMRelation]] = []
        current: list[OSMRelation] = []
        for key in sorted(groups, key=lambda k: (k.startswith("\0"), k)):
            group = groups[key]
            if current and len(current) + len(group) > size:
                chunks.append(current)
                current = []
            current.extend(group)
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _write_osc(
        path: str,
        to_create: Sequence[OSMNode | OSMRelation],
        to_modify: Sequence[OSMNode | OSMWay | OSMRelation],
    ) -> None:
        """Write one osmChange file."""
        with open(path, "w") as f:
            f.write("<?xml version='1.0' encoding='UTF-8'?>\n")
            f.write("<osmChange version='0.6' generator='gtfstoosm'>\n")

            if to_create:
                f.write("<create>\n")
                for element in to_create:
                    f.write(element.to_xml() + "\n")
                f.write("</create>\n")

            if to_modify:
                f.write("<modify>\n")
                for element in to_modify:
                    f.write(element.to_xml() + "\n")
                f.write("</modify>\n")

            f.write("</osmChange>\n")


def convert_gtfs_to_osm(
    gtfs_path: str, osm_path: str, **options: dict[str, bool | int | str]
) -> bool:
    """
    Convert a GTFS feed to OSM relations.

    Args:
        gtfs_path: Path to the GTFS feed zip file
        osm_path: Path to write the OSM XML file
        **options: Additional options for the conversion
            - exclude_stops: Whether to include stops (default: False)
            - exclude_routes: Whether to include routes (default: False)
            - add_missing_stops: Whether to add stops missing from the database to the output (default: False)
            - stop_search_radius: Radius in meters to search for stops (default: 10)
            - add_route_direction: Whether to add route direction to the output (default: False)
            - route_id_pattern: Regex pattern to filter routes by GTFS route_id (default: None)
            - route_ref_pattern: Regex pattern to filter routes by ref, i.e. route_short_name (default: None)
            - relation_tags: Dict of tags to add to the route and route_master relations (default: None)
            - way_matcher: "graph" or "valhalla", how the ways of a route are found (default: "graph")

    Returns:
        True if conversion was successful

    Raises:
        FileNotFoundError: If the GTFS feed is not found
        ValueError: If the GTFS feed is invalid
        IOError: If writing the OSM file fails
    """
    try:
        # Load GTFS data
        loader = GTFSFeed(feed_dir=gtfs_path)
        loader.load()

        # Build OSM relations
        builder = OSMRelationBuilder(
            exclude_stops=options.get("exclude_stops", False),
            exclude_routes=options.get("exclude_routes", False),
            add_missing_stops=options.get("add_missing_stops", False),
            # route_types=options.get("route_types"),
            # agency_id=options.get("agency_id"),
            search_radius=options.get("stop_search_radius", 10.0),
            route_direction=options.get("route_direction", False),
            route_id_pattern=options.get("route_id_pattern"),
            route_ref_pattern=options.get("route_ref_pattern"),
            relation_tags=options.get("relation_tags"),
            force_conflict=options.get("force_conflict", False),
            tags_only=options.get("tags_only", False),
            overwrite=options.get("overwrite", False),
            jobs=options.get("jobs", 2),
            show_progress=options.get("show_progress", False),
            split=options.get("split"),
            way_matcher=options.get("way_matcher", "graph"),
            html_report=bool(options.get("html_report", False)),
        )

        logger.debug(f"OSMRelationBuilder options: {builder}")

        builder.build_relations(loader.tables)
        builder.build_route_masters(loader.tables)

        # Write to file
        builder.write_to_file(osm_path)
        print_summary(builder.summary())

        if options.get("html_report"):
            # next to the .osc, same base name: out.osc -> out.html
            report_path = os.path.splitext(osm_path)[0] + ".html"
            try:
                builder.write_html_report(report_path)
            except Exception as e:  # the report is extra: the .osc is already written
                logger.warning(f"Could not write the HTML report: {e}")

        return True

    except Exception as e:
        # reported once, by whoever called us (the CLI); the traceback is for -v
        logger.debug(f"Conversion failed: {e}", exc_info=True)
        raise
