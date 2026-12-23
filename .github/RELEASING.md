# Releasing nflreadpy

Publishing a GitHub release runs `ci-publish.yaml`, which builds the package and
uploads it to PyPI.

1. On a branch `release-<version>`, open a PR that
   - sets `version` in `pyproject.toml` and runs `uv lock` (uv 0.14 or newer) to update `uv.lock`
   - replaces the `nflreadpy devel` heading in `CHANGELOG.md` with
     `nflreadpy v<version>` and the release date
2. Run all tests on the final commit (`uv run pytest`) and merge the PR when CI is green.
3. Create a GitHub release from `main` with the new tag `v<version>` and the
   CHANGELOG section as text. **This publishes to PyPI.** PyPI never accepts the same
   version twice, so a broken release needs a new version number.
4. Check that the "Publish package to PyPI" workflow succeeded and that
   `uv run --no-project --refresh --with nflreadpy==<version> python -c "import nflreadpy; print(nflreadpy.__version__)"`
   prints the new version.
5. Start a new `# nflreadpy devel` section in `CHANGELOG.md` with the next change.

Don't run the publish workflow manually to test it: a manual run uploads to PyPI, too.
