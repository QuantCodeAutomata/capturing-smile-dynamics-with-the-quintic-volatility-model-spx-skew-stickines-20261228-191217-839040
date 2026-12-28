"""Shared pytest configuration: the market_data marker."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Register the marker of tests that download market data."""
    config.addinivalue_line("markers", "market_data: test loads a market-data slice through data/data_loader.py")
