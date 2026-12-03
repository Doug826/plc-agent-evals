"""Placeholder test so the CI pipeline has something to run."""

import importlib

import pytest


@pytest.mark.parametrize("package", ["sim", "agent", "evals", "analysis", "ci"])
def test_package_imports(package: str) -> None:
    assert importlib.import_module(package) is not None
