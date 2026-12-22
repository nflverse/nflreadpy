"""Test that the documentation is complete."""

from pathlib import Path

import pytest

import nflreadpy as nfl

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("export", nfl.__all__)
def test_exports_are_documented(export):
    """Test that everything in `__all__` is in the README and on a reference page."""
    pages = [path.read_text("utf-8") for path in (ROOT / "docs" / "api").glob("*.md")]
    assert f"::: nflreadpy.{export}" in "\n".join(pages).splitlines()
    assert f"- `{export}()`" in (ROOT / "README.md").read_text("utf-8")
