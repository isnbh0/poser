"""Render benchmarks for poser: run generated scenarios through the real commands, timed.

For each scenario this builds a seeded song with poser's core API, writes it as a script into a
scratch studio's `songs/`, and times, as subprocesses of this checkout's poser:

- a cold render, into a fresh render store;
- a warm render, which should render no units (every stem the store holds is reused);
- a render after one track's notes change, which should render only that track's unit;
- an analysis of the edited song, and a second analysis, which should reuse the stored record.

The quick profile runs one variant (pooled workers, poser's default concurrency). The full
profile adds `pool = false` and `concurrency = 1` versus `4`, rewriting the studio's `[render]`
table between runs. Each command runs as `uv run --project <repo> <command>` with the studio as
the working directory, so the step's wall time includes `uv run`'s own overhead; the summary
line's time is the render's own.

Run from the repository: `uv run benchmarks/run.py --profile quick`. Results are
machine-specific: they measure this checkout's poser, this machine's plugins, and whatever else
this machine was doing.
"""

import argparse
import json
import platform
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version as package_version
from pathlib import Path
from tempfile import TemporaryDirectory  # noqa: TID251 -- tooling outside poser's own I/O rules
from typing import Literal

from poser.core.rules import Note
from poser.core.song import Song, Track
from poser.core.timeline import duration_to_data, position_to_data

PROG = "benchmarks/run.py"
CONFIG_NAME = "poser.toml"
SUMMARY_PATTERN = re.compile(
    r"^rendered (?P<units>\d+) units \((?P<audio>[0-9.]+)s audio\) "
    r"in (?P<seconds>[0-9.]+)s \((?P<ratio>[0-9.]+)x realtime\)$",
    re.MULTILINE,
)
RECORD_PATTERN = re.compile(r"^record: (?P<record>\S+)$", re.MULTILINE)
REUSED_PATTERN = re.compile(r"^analysis unchanged \(record (?P<record>[0-9a-f]+)\)$", re.MULTILINE)
SUBPROCESS_TIMEOUT_S = 1800.0
COLD_RENDER = "cold_render"
WARM_RENDER = "warm_render"
EDIT_RERENDER = "edit_rerender"
ANALYZE = "analyze"
ANALYZE_AGAIN = "analyze_again"
RENDER_STEPS = (COLD_RENDER, WARM_RENDER, EDIT_RERENDER)
ANALYZE_STEPS = (ANALYZE, ANALYZE_AGAIN)


# Scenarios


type Density = Literal["sparse", "dense"]
type Length = Literal["short", "long"]

BPM = 120.0
SCENARIO_BEATS: dict[Length, int] = {"short": 60, "long": 360}
"""Beats from the first note to the song's end; at 120 BPM, 60 beats are 30 s and 360 are 180 s."""

SPARSE_LENGTHS = (8.0, 12.0, 16.0)
SPARSE_OVERLAPS = (0.0, 2.0, 4.0)
DENSE_LENGTHS = (0.25, 0.5, 1.0)
DENSE_STEPS = (0.25, 0.5, 0.75, 1.0)
PITCH_LOW = 24
PITCH_HIGH = 103
TRACK_GAIN_DB_PER_EXTRA_TRACK = -6.0
"""Per-track gain beyond the first, so a many-track mix peaks below the analysis's ceiling."""


@dataclass(frozen=True)
class Scenario:
    """One benchmark case: how many tracks, how dense their notes, and how long the song."""

    name: str
    tracks: int
    density: Density
    length: Length
    seed: int

    @property
    def beats(self) -> int:
        return SCENARIO_BEATS[self.length]


SCENARIOS: tuple[Scenario, ...] = (
    Scenario("sparse-1-track-short", 1, "sparse", "short", 101),
    Scenario("dense-1-track-short", 1, "dense", "short", 202),
    Scenario("sparse-4-track-short", 4, "sparse", "short", 303),
    Scenario("dense-4-track-short", 4, "dense", "short", 404),
    Scenario("dense-1-track-long", 1, "dense", "long", 505),
    Scenario("dense-4-track-long", 4, "dense", "long", 606),
)


def scenario(name: str) -> Scenario:
    """Return the scenario called `name`, matching exactly."""
    for item in SCENARIOS:
        if item.name == name:
            return item
    known = ", ".join(item.name for item in SCENARIOS)
    raise KeyError(f"unknown scenario {name!r}; scenarios are {known}")


def track_notes(rng: random.Random, *, dense: bool, beats: int) -> tuple[Note, ...]:
    """One track's notes from beat 0 to beat `beats`, whose last note ends exactly at `beats`.

    Sparse tracks hold a few long overlapping notes; dense tracks hold many short ones, on
    whole MIDI pitches, which the Pedalboard instruments play. Every beat and length is a
    multiple of 0.25, so every value is exact in binary floating point, the way
    `tests/generated_songs.py` builds its cases.
    """
    notes: list[Note] = []
    beat = 0.0
    while beat < beats:
        if dense:
            length = rng.choice(DENSE_LENGTHS)
            step = rng.choice(DENSE_STEPS)
        else:
            length = rng.choice(SPARSE_LENGTHS)
            step = length - rng.choice(SPARSE_OVERLAPS)
        length = min(length, beats - beat)
        pitch = float(rng.randint(PITCH_LOW, PITCH_HIGH))
        notes.append(Note(beat, pitch, length, rng.randint(1, 127)))
        beat += step
    return tuple(notes)


def build_scenario_song(item: Scenario, instrument: str) -> Song:
    """Build the scenario's song, deterministic from its fixed seed."""
    rng = random.Random(item.seed)
    gain = TRACK_GAIN_DB_PER_EXTRA_TRACK * (item.tracks - 1)
    tracks = tuple(
        Track(
            f"t{index}",
            instrument,
            track_notes(rng, dense=item.density == "dense", beats=item.beats),
            gain=gain,
        )
        for index in range(item.tracks)
    )
    return Song(BPM, tracks)


def instrument_tracks(song: Song) -> list[Track]:
    """The song's tracks; the benchmark songs have no audio tracks."""
    tracks = [track for track in song.tracks if isinstance(track, Track)]
    if len(tracks) != len(song.tracks):
        raise ValueError("a benchmark song has an audio track")
    return tracks


def edited_song(song: Song) -> Song:
    """Return the song with its first track's every note transposed an octave up.

    The transpose changes every note of that track, so the track's render unit and everything
    downstream of it recompute, and no other unit's key changes.
    """
    tracks = instrument_tracks(song)
    first = tracks[0]
    notes = tuple(
        Note(note.at, note.pitch + 12.0, note.length, note.velocity) for note in first.notes
    )
    tracks[0] = Track(
        first.name,
        first.sound,
        notes,
        gain=first.gain,
        automation=first.automation,
        effects=first.effects,
        pitched=first.pitched,
    )
    return Song(song.bpm, tuple(tracks), regions=song.regions, meter=song.meter)


def scenario_script_text(song: Song) -> str:
    """Return the song as a Python script whose `build()` rebuilds it from literal notes.

    `repr` of a float round-trips exactly, so the loaded script's song equals the one built in
    memory.
    """
    lines = [
        '"""A benchmark scenario song, generated by benchmarks/run.py; deterministic."""',
        "",
        "from poser.core.rules import Note",
        "from poser.core.song import Song, Track",
        "",
        "",
        "def build():",
        '    """Return the scenario\'s song."""',
        "    return Song(",
        f"        {song.bpm!r},",
        "        (",
    ]
    for track in instrument_tracks(song):
        lines += [
            "            Track(",
            f"                {track.name!r},",
            f"                {track.sound!r},",
            "                (",
        ]
        lines += [
            f"                    Note(at={position_to_data(note.at)!r}, pitch={note.pitch!r}, "
            f"length={duration_to_data(note.length)!r}, velocity={note.velocity!r}),"
            for note in track.notes
        ]
        lines += ["                ),"]
        if track.gain != 0:
            lines.append(f"                gain={track.gain!r},")
        lines.append("            ),")
    lines += ["        ),", "    )"]
    return "\n".join(lines) + "\n"


# Studio config variants


@dataclass(frozen=True)
class Variant:
    """One `[render]` table the studio runs under; None leaves poser's default for that key."""

    name: str
    pool: bool | None
    concurrency: int | None


QUICK_VARIANTS: tuple[Variant, ...] = (Variant("default", pool=True, concurrency=None),)
FULL_VARIANTS: tuple[Variant, ...] = (
    Variant("default", pool=True, concurrency=None),
    Variant("pool-off", pool=False, concurrency=None),
    Variant("concurrency-1", pool=True, concurrency=1),
    Variant("concurrency-4", pool=True, concurrency=4),
)


def variants_for(profile: str) -> tuple[Variant, ...]:
    """The variants a profile runs."""
    return QUICK_VARIANTS if profile == "quick" else FULL_VARIANTS


def _without_render_table(lines: list[str]) -> list[str]:
    """Drop one top-level `[render]` table, staying out of the file's multi-line strings."""
    kept: list[str] = []
    skipping = False
    multiline = False
    for line in lines:
        if not multiline and not skipping and line.strip() == "[render]":
            skipping = True
        elif skipping and not multiline and line.startswith("["):
            skipping = False
        if line.count('"""') % 2 == 1:
            multiline = not multiline
        if not skipping:
            kept.append(line)
    return kept


def config_text_with_variant(text: str, variant: Variant) -> str:
    """Return the studio config with any `[render]` table replaced by the variant's."""
    lines = _without_render_table(text.splitlines())
    table = ["", "[render]"]
    if variant.pool is not None:
        table.append(f"pool = {str(variant.pool).lower()}")
    if variant.concurrency is not None:
        table.append(f"concurrency = {variant.concurrency}")
    if len(table) > 2:
        lines += table
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class InstrumentInfo:
    """The instrument the scenarios play through, read from the studio's config."""

    name: str
    plugin: str


def instrument_from_config(text: str, config_path: Path) -> InstrumentInfo:
    """Return the first instrument whose plugin path exists, preferring Pedalboard ones.

    The benchmark needs a plugin that actually loads on this machine, not merely one the config
    names, so a studio that lists an uninstalled instrument alongside an installed one still
    benchmarks the installed one.
    """
    data = tomllib.loads(text)
    instruments = data.get("instruments")
    if not isinstance(instruments, dict) or not instruments:
        raise RuntimeError(f"{config_path}: no [instruments] table to benchmark")
    candidates: list[tuple[bool, bool, str, str]] = []
    for name, table in instruments.items():
        if not isinstance(table, dict):
            continue
        path = table.get("path")
        plugin = path if isinstance(path, str) else ""
        pedalboard = table.get("adapter") == "pedalboard"
        installed = bool(plugin) and Path(plugin).exists()
        candidates.append((pedalboard, installed, name, plugin))
    for prefer_installed in (True, False):
        for pedalboard, installed, name, plugin in candidates:
            if installed == prefer_installed and (pedalboard or not prefer_installed):
                if not installed:
                    names = ", ".join(candidate[2] for candidate in candidates)
                    raise RuntimeError(
                        f"{config_path}: no instrument whose plugin path exists ({names})"
                    )
                return InstrumentInfo(name, plugin)
    names = ", ".join(candidate[2] for candidate in candidates)
    raise RuntimeError(f"{config_path}: no instrument to benchmark ({names})")


# Running the commands


@dataclass(frozen=True)
class StepResult:
    """What one step measured, from the summary line it prints and the wall clock around it."""

    step: str
    exit_code: int
    wall_seconds: float
    poser_seconds: float | None
    audio_seconds: float | None
    realtime_ratio: float | None
    units_rendered: int | None
    unit_render_seconds: float | None
    reused: bool
    record: str | None

    def to_json(self) -> dict[str, object]:
        return {
            "step": self.step,
            "exit_code": self.exit_code,
            "wall_seconds": round(self.wall_seconds, 3),
            "poser_seconds": self.poser_seconds,
            "audio_seconds": self.audio_seconds,
            "realtime_ratio": self.realtime_ratio,
            "units_rendered": self.units_rendered,
            "unit_render_seconds": (
                None if self.unit_render_seconds is None else round(self.unit_render_seconds, 3)
            ),
            "reused": self.reused,
            "record": self.record,
        }


def run_command(
    argv: list[str], *, repo: Path, cwd: Path
) -> tuple[subprocess.CompletedProcess[str] | None, float]:
    """Run `uv run --project <repo> <argv>` in the studio, returning it with its wall time.

    Returns None when the command ran past the timeout.
    """
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is not on PATH; the benchmark runs poser's commands through it")
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            [uv, "run", "--project", str(repo), *argv],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - started
    return completed, time.perf_counter() - started


def _timed_out(step: str, wall_seconds: float) -> StepResult:
    return StepResult(
        step,
        exit_code=-1,
        wall_seconds=wall_seconds,
        poser_seconds=None,
        audio_seconds=None,
        realtime_ratio=None,
        units_rendered=None,
        unit_render_seconds=None,
        reused=False,
        record=None,
    )


def parse_render_step(step: str, stdout: str, wall_seconds: float, exit_code: int) -> StepResult:
    """Read the one summary line a render prints, tolerating a render that printed none."""
    found = SUMMARY_PATTERN.search(stdout)
    if found is None:
        return StepResult(
            step,
            exit_code=exit_code,
            wall_seconds=wall_seconds,
            poser_seconds=None,
            audio_seconds=None,
            realtime_ratio=None,
            units_rendered=None,
            unit_render_seconds=None,
            reused=False,
            record=None,
        )
    units, audio, seconds, ratio = (float(item) for item in found.groups())
    return StepResult(
        step,
        exit_code=exit_code,
        wall_seconds=wall_seconds,
        poser_seconds=seconds,
        audio_seconds=audio,
        realtime_ratio=ratio,
        units_rendered=int(units),
        unit_render_seconds=None,
        reused=int(units) == 0,
        record=None,
    )


def parse_analyze_step(step: str, stdout: str, wall_seconds: float, exit_code: int) -> StepResult:
    """Read an analysis's record key and whether it reused the stored record."""
    reused = REUSED_PATTERN.search(stdout)
    record = reused.group("record") if reused else None
    if record is None and (found := RECORD_PATTERN.search(stdout)) is not None:
        # The table prints the record's path; the key is its last component.
        record = Path(found.group("record")).name
    return StepResult(
        step,
        exit_code=exit_code,
        wall_seconds=wall_seconds,
        poser_seconds=None,
        audio_seconds=None,
        realtime_ratio=None,
        units_rendered=None,
        unit_render_seconds=None,
        reused=reused is not None,
        record=record,
    )


def unit_keys(store_dir: Path) -> set[str]:
    """The render store's unit keys for one song."""
    objects = store_dir / "objects"
    if not objects.is_dir():
        return set()
    return {entry.name for entry in objects.iterdir() if entry.is_dir()}


def timed_units_seconds(store_dir: Path, keys: set[str]) -> float:
    """How long the named units' own renders took, summed from their `meta.json` timings."""
    total = 0.0
    for key in sorted(keys):
        path = store_dir / "objects" / key / "meta.json"
        try:
            data: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        timing = data.get("timing")
        seconds = timing.get("seconds") if isinstance(timing, dict) else None
        if isinstance(seconds, int | float):
            total += float(seconds)
    return total


def write_song_script(songs_dir: Path, name: str, song: Song) -> Path:
    """Write one scenario's song script, whole."""
    path = songs_dir / f"{name}.py"
    path.write_text(scenario_script_text(song), encoding="utf-8", newline="\n")
    return path


# The run


@dataclass(frozen=True)
class ScenarioResult:
    """One scenario's steps under one variant, with its expectation checks."""

    scenario: Scenario
    variant: Variant
    notes_per_track: tuple[int, ...]
    steps: tuple[StepResult, ...]

    def by_step(self) -> dict[str, StepResult]:
        return {result.step: result for result in self.steps}

    def failed_expectations(self) -> list[str]:
        """Every way the run did not behave, empty when it behaved."""
        steps = self.by_step()
        problems: list[str] = []
        for name, result in steps.items():
            if result.exit_code != 0:
                problems.append(f"{self.scenario.name}/{name}: exit code {result.exit_code}")
        cold = steps[COLD_RENDER]
        if cold.units_rendered != self.scenario.tracks:
            problems.append(
                f"{self.scenario.name}/{COLD_RENDER}: rendered {cold.units_rendered} units, "
                f"expected {self.scenario.tracks} (one per track)"
            )
        if steps[WARM_RENDER].units_rendered != 0:
            problems.append(
                f"{self.scenario.name}/{WARM_RENDER}: rendered "
                f"{steps[WARM_RENDER].units_rendered} units, expected 0 (every stem cached)"
            )
        edited = steps[EDIT_RERENDER]
        if edited.units_rendered != 1:
            problems.append(
                f"{self.scenario.name}/{EDIT_RERENDER}: rendered {edited.units_rendered} units, "
                "expected 1 (only the edited track)"
            )
        if steps[ANALYZE].reused:
            problems.append(f"{self.scenario.name}/{ANALYZE}: reused a record on fresh inputs")
        if not steps[ANALYZE_AGAIN].reused:
            problems.append(f"{self.scenario.name}/{ANALYZE_AGAIN}: did not reuse the record")
        return problems

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.scenario.name,
            "tracks": self.scenario.tracks,
            "density": self.scenario.density,
            "length": self.scenario.length,
            "seed": self.scenario.seed,
            "beats": self.scenario.beats,
            "notes_per_track": list(self.notes_per_track),
            "variant": {
                "name": self.variant.name,
                "pool": self.variant.pool,
                "concurrency": self.variant.concurrency,
            },
            "steps": {result.step: result.to_json() for result in self.steps},
        }


def run_scenario(
    item: Scenario,
    variant: Variant,
    *,
    studio: Path,
    instrument: InstrumentInfo,
    repo: Path,
) -> ScenarioResult:
    """Run every step of one scenario under one variant, timing each command."""
    song = build_scenario_song(item, instrument.name)
    songs_dir = studio / "songs"
    songs_dir.mkdir(parents=True, exist_ok=True)
    song_path = write_song_script(songs_dir, item.name, song)
    # A song's id is its path below the studio, suffix included, and that id names its directory
    # in the store.
    store_dir = studio / "renders" / "songs" / f"{item.name}.py"
    arguments = [str(song_path)]
    steps: list[StepResult] = []

    def step(name: str, command: list[str]) -> None:
        before = unit_keys(store_dir)
        completed, wall = run_command(command, repo=repo, cwd=studio)
        if completed is None:
            steps.append(_timed_out(name, wall))
            return
        if completed.returncode != 0:
            print(completed.stdout, completed.stderr, file=sys.stderr)
        if name in ANALYZE_STEPS:
            steps.append(parse_analyze_step(name, completed.stdout, wall, completed.returncode))
            return
        result = parse_render_step(name, completed.stdout, wall, completed.returncode)
        fresh = unit_keys(store_dir) - before
        steps.append(
            StepResult(
                result.step,
                exit_code=result.exit_code,
                wall_seconds=result.wall_seconds,
                poser_seconds=result.poser_seconds,
                audio_seconds=result.audio_seconds,
                realtime_ratio=result.realtime_ratio,
                units_rendered=result.units_rendered,
                unit_render_seconds=timed_units_seconds(store_dir, fresh),
                reused=result.reused,
                record=result.record,
            )
        )

    # Cold: wipe the whole render store, so every track renders from nothing.
    shutil.rmtree(studio / "renders", ignore_errors=True)
    step(COLD_RENDER, ["render-song", *arguments])
    step(WARM_RENDER, ["render-song", *arguments])
    # Edit: rewrite the same song file with one track's notes transposed, then render again.
    write_song_script(songs_dir, item.name, edited_song(song))
    step(EDIT_RERENDER, ["render-song", *arguments])
    step(ANALYZE, ["analyze-song", *arguments])
    step(ANALYZE_AGAIN, ["analyze-song", *arguments])
    notes = tuple(len(track.notes) for track in instrument_tracks(song))
    return ScenarioResult(item, variant, notes, tuple(steps))


def machine_note(instrument: InstrumentInfo) -> str:
    """One line about what produced the numbers, for result files committed as baselines."""
    system = "macOS" if sys.platform == "darwin" else platform.system()
    return f"{system} ({platform.machine()}), {instrument.name} via {instrument.plugin}"


def git_revision(repo: Path) -> str | None:
    """The checkout's revision, or None outside a repository."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = completed.stdout.strip()
    return revision or None


def run_benchmarks(
    profile: str,
    *,
    repo: Path,
    config_text: str,
    studio: Path,
    scenario_filter: str | None,
) -> list[ScenarioResult]:
    """Run every selected scenario under the profile's variants, rewriting the config between
    variants."""
    instrument = instrument_from_config(config_text, repo / CONFIG_NAME)
    selected = [
        item for item in SCENARIOS if scenario_filter is None or scenario_filter in item.name
    ]
    if not selected:
        raise RuntimeError(f"no scenario name contains {scenario_filter!r}")
    results: list[ScenarioResult] = []
    for variant in variants_for(profile):
        (studio / CONFIG_NAME).write_text(
            config_text_with_variant(config_text, variant), encoding="utf-8", newline="\n"
        )
        for item in selected:
            print(f"benchmark: {item.name} under {variant.name} ...", file=sys.stderr, flush=True)
            results.append(
                run_scenario(item, variant, studio=studio, instrument=instrument, repo=repo)
            )
    return results


# Reporting


def _number(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def print_table(results: list[ScenarioResult]) -> None:
    """Print one row per scenario step: poser's own seconds, the wall clock, and reuse."""
    rows = [("SCENARIO", "VARIANT", "STEP", "POSER S", "WALL S", "RT", "UNITS", "REUSED")]
    rows.extend(
        (
            result.scenario.name,
            result.variant.name,
            step.step,
            _number(step.poser_seconds, 1),
            _number(step.wall_seconds, 1),
            "-" if step.realtime_ratio is None else f"{step.realtime_ratio:.1f}x",
            "-" if step.units_rendered is None else str(step.units_rendered),
            "yes" if step.reused else "no",
        )
        for result in results
        for step in result.steps
    )
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)))


def result_json(
    profile: str,
    *,
    repo: Path,
    results: list[ScenarioResult],
    instrument: InstrumentInfo,
    studio: Path | None,
) -> dict[str, object]:
    """Assemble one run's whole result."""
    return {
        "schema": "poser-benchmark-results/1",
        "profile": profile,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "poser_version": package_version("poser"),
        "git_revision": git_revision(repo),
        "machine": machine_note(instrument),
        "instrument": {"name": instrument.name, "plugin": instrument.plugin},
        "studio": None if studio is None else str(studio),
        "scenarios": [result.to_json() for result in results],
    }


def default_out_path(repo: Path, profile: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return repo / "benchmarks" / "results" / f"{stamp}-{profile}.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__)
    parser.add_argument("--profile", choices=("quick", "full"), default="quick")
    parser.add_argument(
        "--out",
        type=Path,
        help="where the JSON goes (default: benchmarks/results/<stamp>-<profile>.json)",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="the poser checkout whose environment runs the commands",
    )
    parser.add_argument(
        "--studio-dir", type=Path, help="a studio directory to use (default: a fresh temp one)"
    )
    parser.add_argument("--scenarios", help="only scenarios whose name contains this substring")
    parser.add_argument("--keep-studio", action="store_true", help="keep the studio directory")
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    config_path = repo / CONFIG_NAME
    config_text = config_path.read_text(encoding="utf-8")
    instrument = instrument_from_config(config_text, config_path)

    temporary: TemporaryDirectory[str] | None = None
    if args.studio_dir is not None:
        studio = args.studio_dir.resolve()
        studio.mkdir(parents=True, exist_ok=True)
    elif args.keep_studio:
        studio = Path(tempfile.mkdtemp(prefix="poser-bench-"))
    else:
        temporary = TemporaryDirectory(prefix="poser-bench-")
        studio = Path(temporary.name)
    try:
        results = run_benchmarks(
            args.profile,
            repo=repo,
            config_text=config_text,
            studio=studio,
            scenario_filter=args.scenarios,
        )
    finally:
        if temporary is not None:
            temporary.cleanup()

    print_table(results)
    out_path = args.out if args.out is not None else default_out_path(repo, args.profile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document = result_json(
        args.profile,
        repo=repo,
        results=results,
        instrument=instrument,
        studio=studio if args.keep_studio or args.studio_dir is not None else None,
    )
    out_path.write_text(
        json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    problems = [problem for result in results for problem in result.failed_expectations()]
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print(f"wrote {out_path}")
    print(f"kept studio {studio}" if args.keep_studio or args.studio_dir is not None else "")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
