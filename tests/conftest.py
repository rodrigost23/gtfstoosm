"""Shared test configuration."""

from unittest.mock import patch

import pytest


@pytest.fixture(autouse=True)
def no_real_network():
    """
    Keep the suite hermetic: any HTTP call (Overpass, Valhalla) fails fast
    instead of hitting the real services and waiting on timeouts/retries.
    Tests that need a response patch ``requests.post`` themselves, which
    takes precedence over this default.
    """
    with (
        patch("requests.post", side_effect=ConnectionError("network disabled in tests")),
        patch("time.sleep"),
    ):
        yield
