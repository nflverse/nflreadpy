# CLAUDE.md - Development Guidelines

This file contains guidelines and patterns for maintaining and extending the nflreadpy package.

## Project Overview

nflreadpy is a Python port of the R package nflreadr, providing access to NFL data from nflverse repositories. The package uses modern Python conventions with Polars DataFrames, intelligent caching, and comprehensive type hints.

## Key Architecture Decisions

### Core Technologies
- **Python 3.10+** (not 3.9 - it's nearly end of life)
- **Polars** as the default DataFrame library (not pandas - much faster for large datasets)
- **uv** for package management and build system (not pip/setuptools)
- **Ruff** for both linting and formatting (not Black + separate linter)

### Lightweight by Design
- nflreadpy aims to be lightweight: keep the number of dependencies small
- Don't add runtime or optional dependencies without a maintainer's explicit agreement. Use the standard library or an existing dependency instead
- When reviewing PRs, check `pyproject.toml` for new dependencies and question each one

### Package Structure
- Modular design with separate `load_*.py` files matching nflreadr's structure
- Separated utility modules (`utils_date.py`, not monolithic `utils.py`)
- Source layout: `src/nflreadpy/` (not flat package structure)

## Development Patterns

### Load Functions
When adding new load functions, follow this pattern:

1. **File Structure**: Create `src/nflreadpy/load_[function_name].py`
2. **Import Pattern**:
   ```python
   from .utils_date import get_current_season  # NOT from .utils
   ```
3. **Season Logic**:
   - Use `get_current_season()` for game data
   - Use `get_current_season(roster=True)` for roster/depth chart data
4. **URL Structure**: Check the actual nflreadr R files for correct paths
5. **Format Preference**: Default to Parquet, explicitly use CSV only where needed

### Data Format Preferences
- **Default**: Parquet (fastest, most efficient)
- **Fallback**: CSV (when Parquet unavailable)
- **Never**: RDS (R-specific format, not readable by Python)

### Season Validation
Use the helpers in `utils_seasons.py` instead of handling `seasons` in each loader:
```python
# One file per season
seasons = resolve_seasons(seasons, get_current_season(), min_season=MIN_YEAR)
return download_seasons("nflverse-data", "category/name_{season}", seasons)
```
For one file with all seasons, use `filter_seasons(df, seasons)` after the download.

### Testing
- Update `tests/test_integration.py` when adding new functions
- Add import tests for all new load functions
- Export tests derive from `nfl.__all__`, so add new functions there
- Mark tests that download data with `@pytest.mark.network` (others fail on network access)
- `tests/conftest.py` gives each test the default config and an empty temporary cache

## Common Mistakes to Avoid

1. **Import Paths**: Use `from .utils_date import get_current_season`, not `from .utils import`
2. **Data Formats**: Don't default to CSV globally - only use it where Parquet isn't available
3. **R Dependencies**: Don't try to read RDS files - they're R-specific format

## URL Pattern Examples

Common nflverse data URL patterns:
- **Seasonal data**: `{repo}/releases/download/{category}/{name}_{season}.{format}`
- **Static data**: `{repo}/releases/download/{category}/{name}.{format}`
- **CSV files**: Use `format_preference=DataFormat.CSV` for known CSV-only sources

## Repository Structure

```
nflreadpy/
├── src/nflreadpy/
│   ├── __init__.py           # Main exports
│   ├── config.py             # Configuration management
│   ├── cache.py              # Caching system
│   ├── downloader.py         # HTTP client and data fetching
│   ├── utils_date.py         # Date utilities (separated)
│   └── load_*.py             # Individual load functions
├── tests/                    # Test suite
├── pyproject.toml           # uv + modern Python packaging
└── README.md                # User documentation
```

## Development Commands

```bash
# Install dependencies
uv sync --dev

# Format code
uv run ruff format

# Lint code
uv run ruff check --fix

# Type check
uv run mypy src

# Run tests
uv run pytest

# Serve docs site for local devel
uv run mkdocs serve

# Build docs site
uv run mkdocs build

# Build package
uv build
```

## When Adding New Load Functions

1. **Research**: Check the corresponding R file in nflreadr for URL patterns
2. **Validate**: Ensure minimum season years are correct
3. **Test**: Add to integration tests
4. **Export**: Add to `__init__.py` imports and `__all__`
5. **Document**: Add the function to the list in README.md and to a page in `docs/api/`
   (`::: nflreadpy.<function>`). A test checks both

### Docstrings
- Google style, because mkdocstrings builds the reference pages from the docstrings
- Sections: `Args`, `Returns`, `Raises` (if any), `See Also` with the link to the nflreadr
  reference, and `Data Dictionary` with its link for load functions that have one

## Performance Considerations

- Polars is much faster than pandas for large NFL datasets
- Use filesystem caching by default (configurable via environment)
- Implement progress bars for large downloads
- Batch multiple seasons efficiently with `pl.concat()`

This package aims to provide a modern, fast, and maintainable Python interface to NFL data while preserving API compatibility with the original nflreadr R package.
