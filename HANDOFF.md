# Handoff: phys-ai-dataprofiler

Status as of 2026-12-03. Scope: this file covers `phys-ai-dataprofiler` only — not
`phys-ai-dataconverter` (a separate project; see below for why it came up).

## Current state

- Released: `v0.7.0` (per-stratum report totals via `--group-by-depth`), published to PyPI.
- **Uncommitted on disk right now**: a follow-up fix, "stratified `--max-files` sampling," is
  implemented and tested but not yet committed/released. See "In progress" below.

## Recent history (most recent first)

1. **Local filesystem connector** (`v0.6.0`) — `phys-ai-dataprofiler <path>` profiles a local
   directory/file the same way it profiles a Hub repo, via `LocalRangeFile` byte-range reads.
2. **S3 connector** (`v0.6.0`) — `phys-ai-dataprofiler s3://bucket/prefix`, via `S3RangeFile`
   (`GetObject` + `Range` header) and `boto3`. Both connectors reuse a shared interface in
   `connectors/base.py` (`RemoteFile`, `select_files`, `load_video_info`).
3. **README/package description fix** (`v0.6.1`, `v0.6.2`) — the README and PyPI description still
   said "Hugging Face Hub" only after the S3/local work shipped; fixed to mention all three sources.
4. **Per-stratum report totals, `--group-by-depth N`** (`v0.7.0`) — breaks the report's totals down
   by the first `N` path segments (e.g. `data/<split>/<task>/<episode>/episode.mcap` at depth 3 groups
   by split+task), so a report can show "task X: 3/5 episodes failed" instead of one blended average
   across the whole dataset. Pure reporting feature — did not touch which files get selected/sampled.

## Why this matters: the ABC-130k case study

We used `phys-ai-dataprofiler` to profile `XDOF/ABC-130k` on the Hub (23.3 TB, 130,703 episodes,
MCAP, 404,224 total files). This surfaced a real bug:

`phys-ai-dataprofiler XDOF/ABC-130k --max-files 30` silently sampled **29 of 30 files from a single
task** (`data/dagger/fold_the_paper_box`), because the existing `--max-files` sampling
(`_interleave_kinds` in `connectors/base.py`) only load-balances across top-level folders and MP4
camera subfolders — not across task-level folders. The resulting report made a task-specific finding
(a `/control-state` "dropped frames" warning, confirmed by decoding the actual protobuf payload to be
a DAgger session-phase marker, not a real sensor issue) look like it could be dataset-wide. We only
caught this by manually re-sampling four other tasks with `--include` and comparing by hand.

This is the motivating case for both `--group-by-depth` (so the report itself would show the skew)
and the in-progress stratified-sampling fix (so the *sample* is fair in the first place, not just the
report built from whatever sample happened to land).

## In progress: stratified `--max-files` sampling (uncommitted)

**What it does:** `--group-by-depth N`, given together with `--max-files`, now also makes the
*sample* round-robin across the same `N`-segment path-prefix groups instead of taking files in plain
path order (which drains whichever group sorts first). One flag, two effects — report breakdown and
fair sampling both keyed off the same path depth. No new flag introduced.

**Code changes** (not yet committed):
- `phys_ai_dataprofiler/connectors/base.py`:
  - `_interleave_kinds`'s round-robin loop generalized into `_interleave(files, key_fn)`.
  - New `group_key(path, depth)` (moved here from `huggingface.py`, where it was private as
    `_group_key` — fixes the dependency direction: `base.py` no longer needs anything from
    `huggingface.py`).
  - New `_interleave_by_key(files, depth)` = `_interleave` keyed by `group_key`.
  - `select_files(...)` gained an optional `group_by_depth: int | None = None` parameter; when set
    together with `max_files`, uses `_interleave_by_key` instead of `_interleave_kinds`.
- `phys_ai_dataprofiler/connectors/huggingface.py`:
  - Imports `group_key` from `base.py` as `_group_key` (re-exported under the old private name so
    nothing else needed to change).
  - `_select_and_prepare` forwards `group_by_depth=args.group_by_depth` into `select_files`.
  - `HuggingFaceConnector.select_files` static shim updated to match.
  - `--group-by-depth`'s help text corrected (it previously said "does not affect which files are
    selected," which stopped being true) and moved from the "storage and output" argument group to
    "file selection," since it now affects selection too.
- Tests: `tests/test_connector.py` (`test_select_files_group_by_depth`) and
  `tests/test_localfs_connector.py` (`test_group_by_depth_stratifies_max_files`) both demonstrate the
  before/after directly — an ABC-130k-shaped fixture (one big group, several small ones) shows the
  unstratified sample dominated by the big group, and the stratified one spread evenly.
- `README.md`: corrected the `--group-by-depth` usage note to describe the new dual behavior.

**Verification done:** `python tests/run_all.py` passes (11/11 scripts) in a clean-room install.
Manually reran the real `XDOF/ABC-130k --max-files 40 --group-by-depth 3` profile against a venv with
this code *actually installed* (caught and fixed a mistake mid-session: a separately `pip install`ed
copy was stale and silently ignoring the new parameter until reinstalled as editable from this
checkout) — confirmed the fix works: the sample went from 39/40 files in one task to 40 files spread
across 40 distinct groups, spanning all four of ABC-130k's splits (`train`, `val`, `dagger`, `eval`,
`sim`).

**Not yet done:**
- Commit and release (next version would be `0.7.1` or `0.8.0`, depending on how you want to bucket a
  bug-fix-shaped feature extension — no version bump has been chosen yet).
- Equal-vs-proportional sampling is still an open design question we only partly addressed: the
  current round-robin gives every group an equal shot per round, which is right for "does every task
  meet the bar" style checks but will under-represent a dataset's true episode-length/hours
  distribution if used for aggregate `dataset.*` stats. Not changed in this pass.
- With only 1 file per group at typical `--max-files` budgets, each group's own finding rate is a
  sample size of 1 — good for "where to look," not for per-task rates. No `--max-files-per-group` or
  similar knob exists yet.

## Other open ideas discussed, not started

- **Auto-detecting the stratification depth/key** instead of requiring the user to know `--group-by-depth
  3` is the right number for a given dataset's layout — flagged as real design risk (wrong guesses need a
  manual override anyway) and deliberately deferred in favor of the simpler explicit-depth approach.
- **Physical-AI data producer/collector specification** — a cross-cutting brainstorm (not profiler
  code) about standardizing what a recording declares about its own clock domains, timestamp
  semantics, and sync provenance, so the profiler could move findings like "`/control-state` gaps"
  from a heuristic guess to a verified fact. No code or concrete design yet, just the brainstorm.
- Listing cost on very large repos (ABC-130k's 404,224-file tree needs full enumeration before
  `--max-files` can even apply, and we hit real Hub rate-limiting on anonymous access doing this) is
  still unaddressed — stratified sampling makes the *result* fairer but doesn't make the *listing*
  step any cheaper or faster.

## Repo pointers

- `phys_ai_dataprofiler/connectors/base.py` — shared connector interface, file selection/sampling.
- `phys_ai_dataprofiler/connectors/huggingface.py` — Hub connector, CLI, run orchestration, reports.
- `phys_ai_dataprofiler/connectors/{localfs,s3}.py` — the other two connectors.
- `tests/run_all.py` — runs every `tests/test_*.py`; offline by default, `--hub` for live Hub checks.
- Editable dev install: `pip install -e ".[rosbag,s3,dev]"` (add `mat73` for MAT v7.3/h5py support).
