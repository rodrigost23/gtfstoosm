import random
import re
import unicodedata
from collections.abc import Iterable, Iterator
from difflib import SequenceMatcher
from typing import TypeVar

import atlus
from pydantic import BaseModel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.progress import Progress as RichProgress

from gtfstoosm.logs import console

T = TypeVar("T")


class Progress:
    """
    Progress bar on the shared console, so log lines appear above it instead of
    breaking it. Off a terminal rich prints the final state once.
    """

    _active: "set[Progress]" = set()

    @classmethod
    def close_all(cls) -> None:
        """Stop every bar still showing, so the terminal is left usable."""
        for bar in list(cls._active):
            bar.close()

    def __init__(self, total: int, desc: str = "", enabled: bool = True):
        self.enabled = enabled and total > 0
        self._bar: RichProgress | None = None
        if not self.enabled:
            return
        bar = RichProgress(
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self._task = bar.add_task(desc, total=total)
        bar.start()
        self._bar = bar
        Progress._active.add(self)

    def update(self, n: int = 1) -> None:
        if self._bar is not None:
            self._bar.advance(self._task, n)

    def close(self) -> None:
        Progress._active.discard(self)
        if self._bar is not None:
            self._bar.stop()
            self._bar = None

    def wrap(self, items: Iterable[T]) -> Iterator[T]:
        try:
            for item in items:
                yield item
                self.update()
        finally:
            self.close()


class Trip(BaseModel):
    trip_id: str | int
    route_id: str | int
    shape_id: str | int
    stops: list[str | int]
    direction_id: int | None = None  # GTFS direction_id (0 outbound, 1 inbound)


def string_to_unique_int(text: str, max_int: int = 2**31 - 1) -> int:
    """
    Convert any string to a unique positive integer.

    Args:
        text: The input string
        max_int: Maximum integer value (default is max 32-bit signed integer)
    """
    if not text:
        text = str(random.randint(0, max_int))
    # Create a positive integer hash
    hash_value = hash(text) & 0x7FFFFFFF  # Mask to ensure positive value
    return hash_value % max_int  # Ensure it's within range


def deduplicate_trips(trips: list[Trip]) -> list[Trip]:
    """
    Remove duplicate trips based on their stops attribute.

    Args:
        trips: List of Trip objects to deduplicate

    Returns:
        List of unique Trip objects (first occurrence kept for each unique stops sequence)
    """
    seen_stops: set[tuple[str | int, ...]] = set()
    unique_trips: list[Trip] = []

    for trip in trips:
        # Convert stops list to tuple for hashing
        stops_tuple = tuple(trip.stops)
        if stops_tuple not in seen_stops:
            seen_stops.add(stops_tuple)
            unique_trips.append(trip)

    return unique_trips


def calculate_direction(
    start_coordinate: tuple[float, float], end_coordinate: tuple[float, float]
) -> str:
    """
    Calculate the direction of a route based on its start and end coordinates.

    Args:
        start_coordinate: Tuple of start latitude and longitude
        end_coordinate: Tuple of end latitude and longitude

    Returns:
        String representing the direction of the route
    """
    # Convert coordinates to floats
    start_latitude, start_longitude = (
        float(start_coordinate[0]),
        float(start_coordinate[1]),
    )
    end_latitude, end_longitude = float(end_coordinate[0]), float(end_coordinate[1])

    lat_diff = end_latitude - start_latitude
    lon_diff = end_longitude - start_longitude

    # Compare absolute differences to determine primary direction
    if abs(lat_diff) > abs(lon_diff):
        # Movement is primarily north-south
        if lat_diff > 0:
            return "Northbound"
        else:
            return "Southbound"
    else:
        # Movement is primarily east-west
        if lon_diff > 0:
            return "Eastbound"
        else:
            return "Westbound"


# Use a capturing group to keep the separators in the result
split_compile = re.compile(r"([/\-–—|\\~])")


def format_name(name: str) -> str:
    """
    Format a name for use in OSM.

    Args:
        name: The input name
    """
    # Remove leading and trailing whitespace
    name = name.strip(" ,;").replace("  ", " ").replace("_", " ")

    # Split the text while capturing the separators
    parts = split_compile.split(name)

    processed_parts: list[str] = []

    for i, part in enumerate(parts):
        # If this is a separator (which will be at odd indices after the split)
        if i % 2 == 1:
            # This is a separator, keep it as is
            processed_parts.append(part)
        elif part.strip():  # Non-empty text part
            # Process through atlus.abbrs and clean up whitespace
            part = part.strip()
            abbreviated = atlus.abbrs(
                atlus.get_title(part, single_word=bool(" " not in part))
            )
            processed_parts.append(abbreviated)

    return (
        "".join(processed_parts)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# Brazilian street-name abbreviations, expanded before names are compared
NAME_ABBREVIATIONS = {
    "av": "avenida",
    "r": "rua",
    "pc": "praca",
    "pca": "praca",
    "estr": "estrada",
    "trav": "travessa",
    "tv": "travessa",
    "al": "alameda",
    "dr": "doutor",
    "dra": "doutora",
    "prof": "professor",
    "profa": "professora",
    "cel": "coronel",
    "gen": "general",
    "pres": "presidente",
    "sta": "santa",
    "sto": "santo",
    "est": "estacao",
}
# Words that carry no identity and often come and go ("Rua da Paz" / "Rua Paz")
NAME_STOPWORDS = {"a", "o", "e", "de", "da", "do", "das", "dos"}


def normalize_name(name: str) -> list[str]:
    """
    A name as comparable words: no accents or case, punctuation as spaces,
    abbreviations expanded ("R." -> "rua"), stopwords dropped.
    """
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    words = re.sub(r"[^a-z0-9]+", " ", text).split()
    return [
        NAME_ABBREVIATIONS.get(w, w) for w in words if w not in NAME_STOPWORDS
    ]


def _identifying(words: list[str]) -> set[str]:
    """Short words and anything with a digit (C9, 4, A): they tell stops apart."""
    return {w for w in words if len(w) <= 2 or any(c.isdigit() for c in w)}


def name_similarity(a: str, b: str) -> float:
    """
    How alike two names are, from 0 to 1, after normalizing them. It is 0 whenever
    the short words or numbers differ: "Plataforma C9" and "Plataforma C4" are 92 %
    alike as text but are different stops.
    """
    words_a, words_b = normalize_name(a), normalize_name(b)
    if not words_a or not words_b or _identifying(words_a) != _identifying(words_b):
        return 0.0
    in_order = SequenceMatcher(None, " ".join(words_a), " ".join(words_b)).ratio()
    any_order = SequenceMatcher(
        None, " ".join(sorted(words_a)), " ".join(sorted(words_b))
    ).ratio()
    return max(in_order, any_order)


def parse_tag_string(tag_string: str) -> dict[str, str]:
    """
    Parse a semicolon-separated key=value string into a dictionary.

    Args:
        tag_string: String in format "key1=value1;key2=value2"

    Returns:
        Dictionary of key-value pairs
    """
    result: dict[str, str] = {}
    for pair in tag_string.split(";"):
        pair = pair.strip()
        if "=" not in pair:
            continue
        key, value = pair.split("=", 1)
        result[key.strip()] = value.strip()
    return result
