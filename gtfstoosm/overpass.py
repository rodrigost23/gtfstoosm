"""
Overpass API access with mirror fallback.

The public Overpass instances are unstable and heavy, so every query goes
through :func:`query`: each mirror is tried once, in order, and any failure
(network error, timeout, any HTTP status, or an Overpass ``runtime error``
remark) moves on to the next mirror. If every mirror fails the last error is
raised. There is deliberately no retry/backoff on a single mirror.
"""

import logging

import requests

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


class OverpassError(Exception):
    """Raised when every Overpass endpoint failed."""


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

    for url in endpoints or ENDPOINTS:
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
            logger.warning(f"Overpass mirror failed ({url}): {e}")
            errors.append(f"{url}: {e}")

    raise OverpassError("All Overpass endpoints failed: " + "; ".join(errors))
