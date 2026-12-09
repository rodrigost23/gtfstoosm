"""
Overpass API access with mirror fallback.

The public Overpass instances are unstable and heavy, so every query goes
through :func:`query`: each mirror is tried once, in order, and any failure
(network error, timeout, any HTTP status, or an Overpass ``runtime error``
remark) moves on to the next mirror. If every mirror fails the last error is
raised. There is deliberately no retry/backoff on a single mirror.
"""

import logging
from urllib.parse import urlparse

import requests

from gtfstoosm.errors import ExpectedError

logger = logging.getLogger(__name__)

ENDPOINTS: list[str] = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://lz4.overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

USER_AGENT = "gtfstoosm/1.0 (https://github.com/whubsch/gtfstoosm)"


class OverpassError(ExpectedError):
    """Raised when every Overpass endpoint failed."""

    def __init__(self, message: str, errors: list[str] | None = None):
        super().__init__(message)
        # one "host: reason" per mirror that failed
        self.errors: list[str] = errors or []


def _reason(error: Exception) -> str:
    """A short, readable cause (requests' own messages run to several lines)."""
    if isinstance(error, requests.Timeout):
        return "timed out"
    if isinstance(error, requests.ConnectionError):
        return "connection failed"
    if isinstance(error, ValueError):  # the body was not JSON
        return "invalid response (not JSON, usually an overloaded server)"
    text = str(error)
    return text if len(text) <= 120 else text[:117] + "..."


def query(
    data: str,
    timeout: float = 30.0,
    endpoints: list[str] | None = None,
) -> dict:
    """
    Run an Overpass query and return the decoded JSON.

    Args:
        data: Overpass QL query (should use ``[out:json]``)
        timeout: Seconds to wait for each mirror
        endpoints: Mirrors to try, in order (defaults to :data:`ENDPOINTS`)

    Raises:
        OverpassError: if all mirrors failed
    """
    errors: list[str] = []
    urls = endpoints or ENDPOINTS

    for url in urls:
        try:
            # POST keeps large queries out of the URL (GET would hit length limits)
            response = requests.post(
                url,
                data=data,
                headers={"User-Agent": USER_AGENT},
                timeout=timeout,
            )
            if response.status_code != 200:
                raise OverpassError(f"HTTP {response.status_code}")

            result = response.json()
            # Overpass answers 200 with a remark when it ran out of time/memory
            remark = result.get("remark", "")
            if "runtime error" in remark and not result.get("elements"):
                raise OverpassError(remark)

            logger.debug(f"Overpass OK via {url}")
            return result
        except Exception as e:
            host = urlparse(url).hostname or url
            logger.warning(f"Overpass mirror {host} failed: {_reason(e)}")
            logger.debug(f"Overpass mirror {url} failed", exc_info=True)
            errors.append(f"{host}: {_reason(e)}")

    raise OverpassError(f"all {len(urls)} Overpass mirrors failed", errors=errors)
