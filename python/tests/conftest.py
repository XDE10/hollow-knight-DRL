"""Shared pytest fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def schema_version() -> int:
    from hkrl.protocol import SCHEMA_VERSION

    return SCHEMA_VERSION
