# nflreadpy devel

* **Breaking change:** `load_ff_playerids()` and `load_ff_rankings()` now return all IDs as strings, matching nflreadr, and `birthdate` and `scrape_date` of the csv files as dates. Before, most IDs were integers, so 225 `mfl_id`s lost their leading zeros. Compare IDs with strings now, e.g. `pl.col("espn_id") == "3139477"`. The draft and weekly rankings also return `best`, `worst`, `rank_delta` (draft only) and the `player_owned_*` columns as floats, like `type="all"`. (#23, #25)

---

# nflreadpy v0.2.1
Release date: 2026-12-29

* Added `load_transactions()` to load player transactions since 1990: signings, trades, waivers, reserve list moves, terminations and others, matching nflreadr. (nflverse/nflreadr#355)
* Downloads now retry network errors and the HTTP status codes 404, 408, 429, 500, 502, 503 and 504, with up to three tries by default, matching nflreadr. GitHub sometimes answers 404 for a release asset for a moment, e.g. while it is replaced. Change the number of tries with `update_config(retry_max_tries=...)` or `NFLREADPY_RETRY_MAX_TRIES`. (nflverse/nflreadr#332)
* `clean_player_names()` now also removes the suffixes "Jr" and "Sr" without a period, and curly apostrophes (e.g. in "Le’Veon Bell"), matching nflreadr. (nflverse/nflreadr#351)
* `clean_player_names()` now converts "Elerson G. Smith" to "Elerson Smith", matching nflreadr. The period kept the name from matching its entry in `player_name_mapping()`. (nflverse/nflreadr#353)
* `cache_dir` now expands `~` to the home directory. The filesystem cache now counts and clears only files with names that match the cache key format. (#111)

---

# nflreadpy v0.2.0
Release date: 2026-12-22

* **Breaking change:** `load_teams()` gains the argument `current` and now returns only the current teams with standardized abbreviations by default, matching nflreadr. Use `load_teams(current=False)` to keep historical and alternate abbreviations. (#48)
* **Breaking change:** `clear_cache()` no longer has the argument `pattern`, matching nflreadr. It never worked: with a pattern, nothing was removed. (#74)
* **Breaking change:** `load_nextgen_stats()` now loads all seasons by default, matching nflreadr. Use `load_nextgen_stats(seasons=None)` to load only the current season.
* `load_trades()` gains the argument `seasons`. It still loads all seasons by default.
* nflreadpy now requires Polars 1.0.0 or newer. (#89)
* `load_participation()` gains the argument `include_pbp` to join play-by-play data, matching nflreadr.
* Added `load_espn_qbr()` to load ESPN's Total QBR by season or week. (#91)
* Added `clean_team_abbrs()` to standardize team abbreviations, team names and nicknames. (#36)
* `team_abbr_mapping()` and `team_abbr_mapping_norelocate()` now include `"AZ"` for Arizona.
* Added `clean_player_names()` to clean player names for joins. (#36)
* `player_name_mapping()` now includes 14 more names, matching nflreadr.
* Added `nflverse_game_id()` to build nflverse game IDs from season, week and teams. (#40)
* Added `clean_homeaway()` to convert data with one row per game to one row per team. (#35)
* Added `get_metadata()` to get the data type and last update time that nflverse parquet files store. Requires Polars 1.30 or newer. (#14)
* `load_rosters_weekly()` now switches to the new season on March 15 like `load_rosters()`, matching nflreadr. Before, it rejected the new season until the season started.
* `load_player_stats()` and `load_team_stats()` now raise an error for seasons before 1999 or after the current season.
* Load functions now raise a clear error for invalid or empty `seasons`.
* Changing a loaded data frame in place no longer changes the data in the memory cache.
* nflreadpy now warns if it can't read or write a file in the filesystem cache. A cache directory that can't be created no longer stops the download.
* Downloads with `verbose=True` are faster for large files.
* The filesystem cache uses new file names, so data is downloaded once more. Use `clear_cache()` to remove the old files.
* `load_schedules()` now keeps the `roof` value `"retractable"`, matching nflreadr. Before, it was replaced with a missing value.

---

# nflreadpy v0.1.6
Release date: 2026-12-22

* `update_config()` now validates and converts values (e.g. a `str` `cache_dir` becomes a `Path`), and `NflreadpyConfig` can be built by field name. (#75)
* update `load_participation()` season assertions to use improved week-level logic.
* Added `team_abbr_mapping()`, `team_abbr_mapping_norelocate()`, and `player_name_mapping()`
* Adjust season start date calculation to be the Wednesday after Labor Day instead of Thursday.
* `get_current_week(use_date=True)` now counts weeks from the same season start as `get_current_season()` (the Wednesday after Labor Day). It was one week ahead in years where the first Thursday of September comes before Labor Day, such as 2026. (#76)
* `load_officials()` accepts seasons from 2001 (before: 2015). The officials data now comes from the NFL's official game reports: `game_id` is the nflverse game ID, `game_key` is gone, and the new `official_id` (e.g. `"OFF0001"`) identifies one spelling of a name.
* nflreadpy no longer reads `NFLREADPY_*` settings from a `.env` file in the working directory. Use environment variables or `update_config()`, or load the file yourself before importing nflreadpy, e.g. with `dotenv.load_dotenv()`. (#75)
* nflreadpy now ships its type hints (`py.typed`), so type checkers can use them.
* Python 3.14 is now tested and officially supported.

---
# nflreadpy v0.1.5
Release date: 2025-11-19

* Adds `load_pfr_advstats()`
* Added argument `use_date` to get_current_week() to implement both, a date based approach and a schedules based approach to current week caluclations. (#39)

---

# nflreadpy v0.1.4
Release date: 2025-10-19

Changes:

* load_teams() now points to nflverse-data@teams for compat with nflreadr (breaking change)
* load_schedules() now points to nflverse-data@schedules to access parquet version of file
* load_trades() now points to nflverse-data@trades to access parquet version of file

---

# nflreadpy v0.1.3
Release date: 2025-09-20

Minor tweaks:

* config defaults to verbose = FALSE
* load_nextgen_stats() argument order updated for consistency
* summary_level arg in stats functions now a Literal type instead of a plain string

---

# nflreadpy v0.1.2
Release date: 2025-09-15

First version of nflreadpy, a port of nflreadr and a successor to nfl_data_py,
with the goal of starting fresh and maintaining API compatibility with nflreadr
so that it's easier for nflverse maintainers to keep it in parallel with nflreadr
updates. This first version was mostly written with the help of Claude Code.

## New functions
The following functions are included in this release:

- load_pbp() - play-by-play data
- load_player_stats() - player game or season statistics
- load_team_stats() - team game or season statistics
- load_schedules() - game schedules and results
- load_players() - player information
- load_rosters() - team rosters
- load_rosters_weekly() - team rosters by season-week
- load_snap_counts() - snap counts
- load_nextgen_stats() - advanced stats from nextgenstats.nfl.com
- load_ftn_charting() - charted stats from ftnfantasy.com/data
- load_participation() - participation data (historical)
- load_draft_picks() - nfl draft picks
- load_injuries() - injury statuses and practice participation
- load_contracts() - historical contract data from OTC
- load_officials() - officials for each game
- load_combine() - nfl combine results
- load_depth_charts() - depth charts
- load_trades() - trades
- load_ff_playerids() - ffverse/dynastyprocess player ids
- load_ff_rankings() - fantasypros rankings
- load_ff_opportunity() - expected yards, touchdowns, and fantasy points
- clear_cache() - Clear cached data
- get_current_season() - Get current NFL season
- get_current_week() - Get current NFL week

## Feature comparisons

- [feature comparison with nflreadr](https://github.com/nflverse/nflreadpy/issues/2)
- [feature comparison with nfl_data_py](https://github.com/nflverse/nflreadpy/issues/6)

## Acknowledgements

Thanks to @mrcaseb, @guga31bb, @guidopetri, and @akeaswaran for reviewing the
code in this release, and to @alecglen and @cooperdff for their stewardship of
the nfl_data_py package.
