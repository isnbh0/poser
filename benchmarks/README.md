# Render benchmarks

`run.py` measures poser's own render and analysis pipeline through its real commands. It builds
a scratch studio, generates deterministic scenario songs into its `songs/`, and times, per
scenario:

| Step | Command | What it measures |
| --- | --- | --- |
| `cold_render` | `render-song` | Every track, into a fresh (deleted) render store: plugin start plus all rendering. |
| `warm_render` | `render-song` | An immediate re-render: every stem is cached, so `rendered 0 units`. This is the store-lookup and process overhead floor. |
| `edit_rerender` | `render-song` | After one track's notes are transposed an octave: only that track's unit re-renders; the other tracks' stems stay cached. |
| `analyze` | `analyze-song` | Mix, measure, and write the record, after the edit: the mix re-renders, and a fresh record is stored. |
| `analyze_again` | `analyze-song` | The same inputs again: the stored record is reused and `analysis unchanged (record …)` prints. |

Each step's wall time comes from `time.perf_counter` around the subprocess; the render steps
also parse the summary line (`rendered N units (X.Xs audio) in Y.Ys (Z.Zx realtime)`) for the
render's own seconds, audio seconds, and realtime ratio, and sum the `timing` entries of the
units that step newly wrote into the store's `meta.json` files.

## Usage

```bash
uv run benchmarks/run.py --profile quick
```

Options:

- `--profile quick|full` (default `quick`): quick runs one variant, `[render] pool = true` with
  poser's default concurrency. Full adds three sweeps of the studio's `[render]` table:
  `pool = false`, `concurrency = 1`, and `concurrency = 4`.
- `--out PATH`: where the JSON goes. Default:
  `benchmarks/results/<UTC timestamp>-<profile>.json`. That directory is git-ignored; the
  committed baseline files live beside it.
- `--repo PATH`: the poser checkout whose environment runs the commands (default: the
  repository holding this file).
- `--studio-dir PATH`: use an existing directory as the studio instead of a fresh temp one.
- `--scenarios SUBSTRING`: only run scenarios whose name contains the substring.
- `--keep-studio`: keep the scratch studio and print its path, so a run can be replayed or
  inspected.

The studio is a temp directory holding a copy of the repository's `poser.toml` (with this
machine's resolved plugin paths), so the scenario songs play through the real instrument. The
instrument is the first config instrument whose plugin exists, preferring Pedalboard ones, and
its name is what every track's `sound` names. Every command runs as
`uv run --project <repo> <command>` with the studio as the working directory, sequentially.

## Scenarios

| Scenario | Tracks | Notes | Length |
| --- | --- | --- | --- |
| `sparse-1-track-short` | 1 | few long overlapping notes | 60 beats = 30 s at 120 BPM |
| `dense-1-track-short` | 1 | many short notes | 60 beats = 30 s |
| `sparse-4-track-short` | 4 | few long notes | 60 beats = 30 s |
| `dense-4-track-short` | 4 | many short notes | 60 beats = 30 s |
| `dense-1-track-long` | 1 | many short notes | 360 beats = 180 s |
| `dense-4-track-long` | 4 | many short notes | 360 beats = 180 s |

Songs are built with poser's core API (`poser.core.rules.Note`, `poser.core.song.Song` and
`Track`) from a fixed seed per scenario name, in the style of `tests/generated_songs.py`, on
whole MIDI pitches, which the Pedalboard instruments play: every beat and length is a multiple
of 0.25, so note values are exact in binary floating point, and the same scenario builds
byte-identical songs every time. Every track beyond the first carries −6 dB of gain, so a
many-track mix peaks below the −1 dBFS ceiling the analysis enforces, and multi-track analyses
pass with no `headroom` defect. The runner also writes each song as a Python script whose
`build()` returns the same song from literal note values; `tests/test_bench_scenarios.py`
checks the round trip.

## Reading the JSON

Each result file holds the profile, a `machine` note (operating system, architecture,
instrument, and plugin file), the poser version and git revision, the studio path when kept,
and one entry per scenario run: its definition (tracks, density, length, seed, note counts),
the `[render]` variant it ran under, and each step's:

- `wall_seconds`: the whole subprocess, including `uv run`'s own overhead;
- `poser_seconds` / `audio_seconds` / `realtime_ratio`: from the summary line, render steps
  only;
- `units_rendered`: how many units that run rendered (`0` on a full cache hit);
- `unit_render_seconds`: the store's own per-unit timings, summed over the units that step
  wrote;
- `reused`: whether the step was a full cache hit (render steps) or reused the stored analysis
  record (analyze steps);
- `exit_code` and, for analyze steps, the short `record` key.

The runner checks its own expectations (a cold render renders one unit per track, a warm render
renders none, an edit re-renders exactly one, the first analysis stores, the second reuses) and
exits nonzero, listing `PROBLEM:` lines, when any is violated.

## Results are machine-specific

Numbers compare runs on one machine only: they depend on the plugins installed here, this
machine's cores, and whatever else the machine was doing. `benchmarks/baseline-surge-macos.json`
is a committed quick-profile baseline from one macOS machine with Surge XT; rerun the quick
profile and diff against it to see whether a change moved render performance on the same
machine.
