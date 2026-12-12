"""
Command-line interface for the GTFS to OSM converter.

This module provides a CLI for converting GTFS feeds to OSM relations.
"""

import argparse
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable
from typing import Any

from gtfstoosm.convert import convert_gtfs_to_osm
from gtfstoosm.errors import ExpectedError
from gtfstoosm.gtfs import cleanup_temp_dirs
from gtfstoosm.logs import setup_logging
from gtfstoosm.utils import Progress, parse_tag_string

INTERRUPTED = 130  # the exit code a shell reports for Ctrl+C
# Largest --stop-search-radius accepted, in metres: a bigger one makes the Overpass
# box and the number of candidate platforms too large to match reliably
MAX_STOP_SEARCH_RADIUS = 100.0


def _run_interruptibly(func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """
    Run `func` in a daemon thread while the main thread waits for it.

    Ctrl+C is only handled by the main thread, and only when it runs Python code:
    the heavy parts (polars in native code, a request waiting for Overpass) would
    otherwise keep it from reacting until they finish, minutes later. Waiting here
    in short slices keeps the main thread ready. An error in `func` is raised here.
    """
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = func(*args, **kwargs)
        except BaseException as error:  # handed to the main thread below
            outcome["error"] = error

    worker = threading.Thread(target=target, name="convert", daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(0.2)
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _exit_now(code: int) -> None:
    """Leave without waiting for the worker thread or for requests in flight."""
    os._exit(code)


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """
    Parse command-line arguments.

    Args:
        args: Command-line arguments (defaults to sys.argv[1:])

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Convert GTFS transit feeds to OpenStreetMap relations"
    )

    parser.add_argument(
        "--input",
        "-i",
        dest="input_feed",
        required=True,
        help="Path to the GTFS feed zip file",
    )

    parser.add_argument(
        "--output",
        "-o",
        dest="output_file",
        required=True,
        help="Path to write the OSM XML file",
    )

    parser.add_argument(
        "--exclude-stops",
        dest="exclude_stops",
        action="store_true",
        default=False,
        help="Exclude stops from the output",
    )

    parser.add_argument(
        "--exclude-routes",
        dest="exclude_routes",
        action="store_true",
        default=False,
        help="Exclude routes from the output",
    )

    parser.add_argument(
        "--way-matcher",
        dest="way_matcher",
        choices=["valhalla", "graph"],
        default="graph",
        help=(
            "How the ways of each route are found. 'graph' (default) searches the "
            "current OSM roads (downloaded from Overpass) stop by stop, so the ways "
            "are connected, follow one-way streets and prefer bus-only roads. "
            "'valhalla' map-matches the GTFS shape on the public Valhalla server's "
            "road network instead"
        ),
    )

    parser.add_argument(
        "--html-report",
        dest="html_report",
        action="store_true",
        default=False,
        help=(
            "Also write an interactive HTML report next to the output file (same name, "
            ".html): each route's existing OSM ways against the generated ones, with the "
            "GTFS shape and stops. Downloads the geometry from the OSM API"
        ),
    )

    parser.add_argument(
        "--add-missing-stops",
        dest="add_missing_stops",
        action="store_true",
        default=False,
        help="Add stops missing from the database to the output (default: False)",
    )

    parser.add_argument(
        "--tags-only",
        dest="tags_only",
        action="store_true",
        default=False,
        help=(
            "Only update tags (colour, network, operator, opening_hours, interval, "
            "duration...) of relations that already exist in OSM. Stops and ways are "
            "not processed, members are left untouched, and no new relations are created"
        ),
    )

    # parser.add_argument(
    #     "--route-types",
    #     dest="route_types",
    #     type=int,
    #     nargs="+",
    #     help="Only include routes with these GTFS route_type values (space-separated). Only bus routes are currently supported.",
    # )

    # parser.add_argument(
    #     "--agency",
    #     dest="agency_id",
    #     type=str,
    #     help="Only include routes for this agency ID",
    # )

    parser.add_argument(
        "--stop-search-radius",
        dest="stop_search_radius",
        type=float,
        default=10.0,
        help="Radius to search for stops (in meters)",
    )

    parser.add_argument(
        "--add-route-direction",
        dest="add_route_direction",
        action="store_true",
        default=False,
        help="Add route direction to the output (default: False)",
    )

    parser.add_argument(
        "--route-id-pattern",
        dest="route_id_pattern",
        type=str,
        help="Regex pattern to filter routes by their GTFS route_id (e.g., '^[0-9]+$' for numeric ids only)",
    )

    parser.add_argument(
        "--route-ref-pattern",
        dest="route_ref_pattern",
        type=str,
        help="Regex pattern to filter routes by their ref, i.e. the GTFS route_short_name "
        "(e.g., '^11$' for line 11, '^1[0-5]$' for lines 10 to 15). "
        "Combined with --route-id-pattern, a route must match both",
    )

    parser.add_argument(
        "--relation-tags",
        dest="relation_tags",
        type=str,
        help="Semicolon-separated list of tags to add to the route and route_master relations (e.g., 'operator=TransitCenter;network=Whoville Bus;network:wikidata=Q123')",
    )

    parser.add_argument(
        "--force-conflict",
        dest="force_conflict",
        action="store_true",
        default=False,
        help=(
            "Write existing relations with the version before the current one (never "
            "below 1), so JOSM shows a conflict to resolve instead of applying them "
            "directly. A relation at version 1 still applies without one"
        ),
    )

    parser.add_argument(
        "--overwrite",
        dest="overwrite",
        action="store_true",
        default=False,
        help=(
            "Overwrite every tag GTFS gives on existing relations and platforms, names "
            "included (from, to, name, opening_hours, interval...). Tags GTFS does not "
            "give are kept. Without it, names and from/to are never changed"
        ),
    )

    parser.add_argument(
        "--split",
        dest="split",
        type=int,
        default=None,
        help=(
            "Write at most N modified relations per file (out-001.osc, out-002.osc, ...). "
            "A route_master and its variants (same ref) always stay in the same file"
        ),
    )

    parser.add_argument(
        "--jobs",
        "-j",
        dest="jobs",
        type=int,
        default=2,
        help="Parallel Overpass requests, only used if the single bulk query fails (default: 2)",
    )

    parser.add_argument(
        "--no-progress",
        dest="no_progress",
        action="store_true",
        default=False,
        help="Disable the progress bars",
    )

    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose logging",
    )

    return parser.parse_args(args)


def main(args: list[str] | None = None) -> int:
    """
    Main entry point for the CLI.

    Args:
        args: Command-line arguments (defaults to sys.argv[1:])

    Returns:
        Exit code (0 for success, non-zero for failure)
    """
    parsed_args = parse_args(args)
    setup_logging(parsed_args.verbose)

    logger = logging.getLogger(__name__)
    logger.info("Starting GTFS to OSM conversion")

    try:
        # Validate input file
        if not os.path.exists(parsed_args.input_feed):
            logger.error(f"Input GTFS feed not found: {parsed_args.input_feed}")
            return 1

        if parsed_args.tags_only and (
            parsed_args.add_missing_stops
            or parsed_args.exclude_stops
            or parsed_args.exclude_routes
        ):
            logger.error(
                "--tags-only cannot be combined with --add-missing-stops, "
                "--exclude-stops or --exclude-routes"
            )
            return 1

        # Validate add missing stops
        if parsed_args.add_missing_stops and parsed_args.exclude_stops:
            logger.error("Cannot add missing stops without including stops")
            return 1

        # Validate something is included
        if parsed_args.exclude_stops and parsed_args.exclude_routes:
            logger.error("Nothing to convert")
            return 1

        if parsed_args.split is not None and parsed_args.split < 1:
            logger.error("--split must be at least 1")
            return 1

        if parsed_args.stop_search_radius < 0:
            logger.error("Stop search radius must be a positive number")
            return 1

        if parsed_args.stop_search_radius > MAX_STOP_SEARCH_RADIUS:
            logger.error(
                f"Stop search radius above {MAX_STOP_SEARCH_RADIUS:g} meters is not allowed "
                f"(got {parsed_args.stop_search_radius:g})"
            )
            return 1

        # Validate output directory
        output_dir = os.path.dirname(parsed_args.output_file)
        if output_dir and not os.path.exists(output_dir):
            logger.info(f"Creating output directory: {output_dir}")
            os.makedirs(output_dir, exist_ok=True)

        # Convert GTFS to OSM
        options = {
            "exclude_stops": parsed_args.exclude_stops,
            "exclude_routes": parsed_args.exclude_routes,
            "add_missing_stops": parsed_args.add_missing_stops,
            "stop_search_radius": parsed_args.stop_search_radius,
            "add_route_direction": parsed_args.add_route_direction,
            "route_id_pattern": parsed_args.route_id_pattern,
            "route_ref_pattern": parsed_args.route_ref_pattern,
            "relation_tags": parse_tag_string(parsed_args.relation_tags)
            if parsed_args.relation_tags
            else None,
            "force_conflict": parsed_args.force_conflict,
            "tags_only": parsed_args.tags_only,
            "overwrite": parsed_args.overwrite,
            "split": parsed_args.split,
            "way_matcher": parsed_args.way_matcher,
            "html_report": parsed_args.html_report,
            "jobs": parsed_args.jobs,
            "show_progress": not parsed_args.no_progress,
            # "route_types": parsed_args.route_types,
            # "agency_id": parsed_args.agency_id,
        }

        logger.debug(f"CLI options: {options}")

        _run_interruptibly(
            convert_gtfs_to_osm, parsed_args.input_feed, parsed_args.output_file, **options
        )

        logger.info("Conversion completed successfully")
        return 0

    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl+C must not interrupt the cleanup
        Progress.close_all()
        logger.warning("Interrupted (Ctrl+C), cleaning up and exiting")
        cleanup_temp_dirs()
        logging.shutdown()
        _exit_now(INTERRUPTED)
        return INTERRUPTED

    except ExpectedError as e:
        # Raised on purpose to stop the run: not a bug, so no traceback (unless -v)
        logger.error(f"Conversion failed: {e}", exc_info=parsed_args.verbose)
        return 1
    except Exception as e:
        # Not one of ours: this is probably a bug, so the traceback is kept
        logger.error(f"Conversion failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
