"""The timeline: the one place a song position becomes seconds or a sample.

A position is `Beats`, `Seconds`, or `FromMarker`, a named marker with an offset. The parsers at
the boundary turn numbers and text such as `"-170ms"` or `"slam + 2"` into positions, and `shift`
moves one by an amount.

Tempo is one `bpm`. A tempo map (a DAW tempo track) changes only the beats-and-seconds conversions
here: `seconds_at`, `Timeline.seconds`, and `Timeline.beats`.

A `Timeline` is built from a song's or graph's tempo, markers, window, preroll, and the extents of
its events, by `Song.timeline` and `Graph.timeline`. Every position lands on one absolute sample
grid anchored at timeline 0, so the rounding rules live together: a position rounds to the
nearest sample of that grid, and the render span, the window offset, and the window length are
differences of absolute indices. The render span runs from the render start to the window's end;
the window is what the mix and every delivered file hold.

`SAMPLE_RATE` is the stem format's rate. `poser.core.audio` declares it for the audio modules,
which import no core module, and a test pins the two together. It is repeated here so that
loading a song loads no numpy.
"""

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from itertools import pairwise
from typing import cast, override

from poser.core.errors import SongError

SAMPLE_RATE = 48000

# The silence after the last event that every stem keeps, so a release or reverb can ring out.
TAIL_S = 2.0

# The longest a song may render, from the render start to the window's end. Every frame count of
# a valid song fits in an int.
MAX_SONG_S = 3600.0

MARKER_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")

_NUMBER = r"\d+(?:\.\d+)?"
_DURATION = re.compile(rf"(-?{_NUMBER})(ms|s)")
_UNSIGNED_DURATION = re.compile(rf"({_NUMBER})(ms|s)")
_AMOUNT = re.compile(rf"({_NUMBER})(ms|s)?")
_RELATIVE = re.compile(rf"({MARKER_PATTERN.pattern}) ([+-]) (\S+)")


def seconds_at(bpm: float, beat: float) -> float:
    """Return the time in seconds of a beat at a tempo."""
    return beat * 60 / bpm


def _finite(owner: str, value: object) -> float:
    """Return a finite number as a float, or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{owner} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{owner} must be a finite number, got {value!r}")
    return number


@dataclass(frozen=True)
class Beats:
    """A position or amount in beats, of any sign."""

    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite("Beats.value", self.value))


@dataclass(frozen=True)
class Seconds:
    """A position or amount in seconds, of any sign. Written `"1.5s"` or `"1500ms"`."""

    value: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _finite("Seconds.value", self.value))


type Duration = Beats | Seconds


@dataclass(frozen=True)
class FromMarker:
    """A position relative to a named marker. Written `"slam"`, `"slam + 2"`, or `"slam - 69ms"`;
    `offset` is signed."""

    marker: str
    offset: Beats | Seconds = Beats(0.0)

    def __post_init__(self) -> None:
        if not (isinstance(self.marker, str) and MARKER_PATTERN.fullmatch(self.marker)):
            raise ValueError(
                f"FromMarker.marker must be a marker name, a letter then letters, digits, _ or -, "
                f"got {self.marker!r}"
            )
        if not isinstance(self.offset, Beats | Seconds):
            raise ValueError(f"FromMarker.offset must be Beats or Seconds, got {self.offset!r}")


type Position = Beats | Seconds | FromMarker
type PositionLike = Position | float | str
type DurationLike = Duration | float | str

_POSITION_FORMS = (
    'a number of beats, a duration such as "250ms" or "1.5s", a marker name, or a marker name '
    'with " + " or " - " and an amount'
)


def _unsigned_amount(text: str) -> Duration | None:
    """Parse an unsigned number (beats) or unsigned duration, or None when it is neither."""
    found = _AMOUNT.fullmatch(text)
    if found is None:
        return None
    number, unit = float(found.group(1)), found.group(2)
    if unit is None:
        return Beats(number)
    return Seconds(number / 1000 if unit == "ms" else number)


def _read_position(value: object) -> Position | str:
    """Return the position `value` stands for, or why it is none."""
    try:
        match value:
            case Beats() | Seconds() | FromMarker():
                return value
            case bool():
                return f"must be a position, got {value!r}"
            case int() | float():
                return Beats(value)
            case str():
                return _read_position_text(value)
            case _:
                return f"must be a position, got {value!r}"
    except ValueError as error:
        return f"must be a finite position: {error}"


def _read_position_text(text: str) -> Position | str:
    if found := _DURATION.fullmatch(text):
        number, unit = float(found.group(1)), found.group(2)
        return Seconds(number / 1000 if unit == "ms" else number)
    if MARKER_PATTERN.fullmatch(text):
        return FromMarker(text)
    if found := _RELATIVE.fullmatch(text):
        marker, operator, amount_text = found.groups()
        amount = _unsigned_amount(amount_text)
        if amount is not None:
            signed = amount.value if operator == "+" else -amount.value
            offset = Beats(signed) if isinstance(amount, Beats) else Seconds(signed)
            return FromMarker(marker, offset)
    return f"must be a position, {_POSITION_FORMS}, got {text!r}"


def position_problem(value: object, where: str) -> str | None:
    """Return why `value` is not a position, or None when it is one."""
    read = _read_position(value)
    return None if not isinstance(read, str) else f"{where}: {read}"


def parse_position(value: object, where: str) -> Position:
    """Return the position `value` stands for: a number of beats, a position object, or text.

    Raises SongError naming `where` for anything else. YAML and Python share this parser.
    """
    read = _read_position(value)
    if isinstance(read, str):
        raise SongError([f"{where}: {read}"])
    return read


def _read_duration(value: object) -> Duration | str:
    """Return the duration `value` stands for, or why it is none."""
    try:
        match value:
            case Beats() | Seconds():
                read: Duration | str = value
            case FromMarker() | bool():
                return f"must be a duration, got {value!r}"
            case int() | float():
                read = Beats(value)
            case str():
                found = _UNSIGNED_DURATION.fullmatch(value)
                if found is None:
                    return (
                        'must be a duration: a number of beats or text such as "250ms" or "1.5s", '
                        f"got {value!r}"
                    )
                number = float(found.group(1))
                read = Seconds(number / 1000 if found.group(2) == "ms" else number)
            case _:
                return f"must be a duration, got {value!r}"
    except ValueError as error:
        return f"must be a finite duration: {error}"
    if read.value < 0:
        return f"must not be negative, got {value!r}"
    return read


def duration_problem(value: object, where: str) -> str | None:
    """Return why `value` is not a duration, or None when it is one."""
    read = _read_duration(value)
    return None if not isinstance(read, str) else f"{where}: {read}"


def parse_duration(value: object, where: str) -> Duration:
    """Return the duration `value` stands for: an unsigned number of beats, a `Beats` or `Seconds`
    that is not negative, or unsigned duration text. Raises SongError naming `where` otherwise."""
    read = _read_duration(value)
    if isinstance(read, str):
        raise SongError([f"{where}: {read}"])
    return read


def _unit(value: Position) -> str:
    match value:
        case Beats():
            return "beats"
        case Seconds():
            return "seconds"
        case FromMarker(marker, offset):
            return f"{_unit(offset)} from marker {marker!r}"


def shift(position: Position, amount: Duration) -> Position:
    """Return the position moved by an amount in the same unit.

    `Beats` plus `Beats` and `Seconds` plus `Seconds` stay in their unit, and a `FromMarker`
    whose offset has the amount's unit keeps its marker and gains the amount. Any other pair
    raises ValueError naming both units.
    """
    match position, amount:
        case Beats(a), Beats(b):
            return Beats(a + b)
        case Seconds(a), Seconds(b):
            return Seconds(a + b)
        case FromMarker(marker, Beats(a)), Beats(b):
            return FromMarker(marker, Beats(a + b))
        case FromMarker(marker, Seconds(a)), Seconds(b):
            return FromMarker(marker, Seconds(a + b))
        case _:
            raise ValueError(f"cannot shift a position in {_unit(position)} by {_unit(amount)}")


def _plain(value: float) -> float:
    return int(value) if float(value).is_integer() else float(value)


def _fixed(value: float) -> str:
    """Return a float in fixed notation that reads back as the same float."""
    return format(Decimal(repr(float(value))), "f")


def _amount_text(amount: Duration) -> str:
    if isinstance(amount, Beats):
        return (
            _fixed(amount.value) if not float(amount.value).is_integer() else str(int(amount.value))
        )
    return f"{_fixed(amount.value)}s"


def position_to_data(position: Position) -> float | str:
    """Return a position as the song format writes it: beats as a number, anything else as text.
    `parse_position` reads the result back to an equal position."""
    match position:
        case Beats(value):
            return _plain(value)
        case Seconds(value):
            return f"{_fixed(value)}s"
        case FromMarker(marker, offset):
            if isinstance(offset, Beats) and offset.value == 0:
                return marker
            operator = "-" if offset.value < 0 else "+"
            return f"{marker} {operator} {_amount_text(type(offset)(abs(offset.value)))}"


def position_text(position: Position) -> str:
    """Return a position for a message: `beat 4` for beats, the song format's text otherwise."""
    if isinstance(position, Beats):
        return f"beat {_plain(position.value)}"
    return repr(position_to_data(position))


def duration_to_data(duration: Duration) -> float | str:
    """Return a duration as the song format writes it."""
    return position_to_data(duration)


def compare_positions(first: Position, second: Position) -> int | None:
    """Return -1, 0, or 1 for the order of two positions that compare without a timeline: the same
    unit, or the same marker with offsets in one unit. Return None for any other pair."""
    match first, second:
        case Beats(a), Beats(b):
            pass
        case Seconds(a), Seconds(b):
            pass
        case FromMarker(m, Beats(a)), FromMarker(n, Beats(b)) if m == n:
            pass
        case FromMarker(m, Seconds(a)), FromMarker(n, Seconds(b)) if m == n:
            pass
        case _:
            return None
    return (a > b) - (a < b)


# Markers


def _marker_value_problem(value: object, where: str) -> str | None:
    read = _read_position(value)
    if isinstance(read, str):
        return f"{where}: {read}"
    if isinstance(read, FromMarker):
        return f"{where}: must be an absolute position, not relative to marker {read.marker!r}"
    return None


def markers_problems(value: object, where: str) -> list[str]:
    """Check a marker mapping: valid names, each valued by an absolute position."""
    if not isinstance(value, Mapping):
        return [f"{where}: must be a mapping of marker names to positions, got {value!r}"]
    problems: list[str] = []
    for name, marker in cast("Mapping[object, object]", value).items():
        if not (isinstance(name, str) and MARKER_PATTERN.fullmatch(name)):
            problems.append(
                f"{where}.{name}: marker names are lowercase letters, digits, _ and -, starting "
                f"with a letter, got {name!r}"
            )
            continue
        if (problem := _marker_value_problem(marker, f"{where}.{name}")) is not None:
            problems.append(problem)
    return problems


@dataclass(frozen=True, init=False)
class Markers(Mapping[str, Beats | Seconds]):
    """A song's named absolute positions, in authored order. A marker holds no marker, so the
    names never form a chain."""

    pairs: tuple[tuple[str, Beats | Seconds], ...]

    def __init__(self, markers: Mapping[str, object] | None = None) -> None:
        items: Mapping[str, object] = {} if markers is None else markers
        if problems := markers_problems(items, "Markers"):
            raise SongError(problems)
        pairs: list[tuple[str, Beats | Seconds]] = []
        for name, value in items.items():
            read = _read_position(value)
            if isinstance(read, Beats | Seconds):
                pairs.append((name, read))
        object.__setattr__(self, "pairs", tuple(pairs))

    @override
    def __getitem__(self, name: str) -> Beats | Seconds:
        for key, value in self.pairs:
            if key == name:
                return value
        raise KeyError(name)

    @override
    def __iter__(self) -> Iterator[str]:
        return iter(name for name, _ in self.pairs)

    @override
    def __len__(self) -> int:
        return len(self.pairs)


NO_MARKERS = Markers()


def markers_to_data(markers: Markers) -> dict[str, float | str]:
    """Return the markers as plain data, in authored order."""
    return {name: position_to_data(value) for name, value in markers.pairs}


# The window, and the extents the timeline derives its span from


@dataclass(frozen=True, init=False)
class Window:
    """The delivered span: the mix and every delivered file hold the samples from `start` up to
    `end`."""

    start: Position
    end: Position

    def __init__(self, start: PositionLike, end: PositionLike) -> None:
        object.__setattr__(self, "start", parse_position(start, "Window.start"))
        object.__setattr__(self, "end", parse_position(end, "Window.end"))


@dataclass(frozen=True)
class Extent:
    """Where something happens, with the location a problem names. A note has a `length`; a point
    such as a controller change has none."""

    where: str
    at: Position
    length: Duration | None = None
    # A clip is audio already in progress: it may start before the render start, where it is
    # trimmed, but it must end after the render start.
    clip: bool = False


@dataclass(frozen=True)
class Span:
    """A labeled stretch of the timeline, such as a region, with the location a problem names."""

    where: str
    start: Position
    end: Position


@dataclass(frozen=True)
class Step:
    """One point of a series that must run forward, such as an automation lane's points, with the
    location a problem names. A step that `ramps` runs to the next point of its series."""

    where: str
    at: Position
    ramps: bool = False


def _path(where: str, name: str) -> str:
    return f"{where}.{name}" if where else name


def _instant(bpm: float, markers: Mapping[str, Duration], position: Position) -> Duration:
    """Return the position with its marker resolved, in beats when everything is, else seconds."""
    if not isinstance(position, FromMarker):
        return position
    base, offset = markers[position.marker], position.offset
    if isinstance(base, Beats) and isinstance(offset, Beats):
        return Beats(base.value + offset.value)
    return Seconds(_seconds(bpm, base) + _seconds(bpm, offset))


def _seconds(bpm: float, instant: Duration) -> float:
    return seconds_at(bpm, instant.value) if isinstance(instant, Beats) else instant.value


def _end(
    bpm: float, markers: Mapping[str, Duration], at: Position, length: Duration | None
) -> Duration:
    start = _instant(bpm, markers, at)
    if length is None:
        return start
    if isinstance(start, Beats) and isinstance(length, Beats):
        return Beats(start.value + length.value)
    return Seconds(_seconds(bpm, start) + _seconds(bpm, length))


@dataclass(frozen=True)
class _Span:
    """A timeline's derived seconds, instants, and extremes."""

    render_start_s: float
    window_start: Duration
    window_end: Duration
    last_end: Duration


def _compute_span(
    bpm: float,
    markers: Mapping[str, Duration],
    window: Window | None,
    preroll: Duration | None,
    extents: Sequence[Extent],
) -> _Span:
    """Resolve the window and render start from the inputs. Raises ValueError or OverflowError
    when a position is too far out to convert."""
    starts = [_seconds(bpm, _instant(bpm, markers, extent.at)) for extent in extents]
    ends = [(_end(bpm, markers, e.at, e.length)) for e in extents]
    last_end: Duration = Beats(0.0)
    for end in ends:
        if _seconds(bpm, end) > _seconds(bpm, last_end):
            last_end = end
    window_start: Duration = Seconds(0.0)
    if window is not None:
        window_start = _instant(bpm, markers, window.start)
    window_start_s = _seconds(bpm, window_start)
    if window is not None:
        window_end = _instant(bpm, markers, window.end)
    else:
        floor = last_end if _seconds(bpm, last_end) > window_start_s else window_start
        window_end = Seconds(_seconds(bpm, floor) + TAIL_S)
    if preroll is not None:
        render_start_s = window_start_s - _seconds(bpm, preroll)
    else:
        render_start_s = min([window_start_s, *starts])
    for number in (render_start_s, window_start_s, _seconds(bpm, window_end)):
        if not math.isfinite(number):
            raise ValueError("a position is too far from the timeline's start")
    return _Span(render_start_s, window_start, window_end, last_end)


def _order(bpm: float, markers: Mapping[str, Duration], first: Position, second: Position) -> int:
    one, two = _instant(bpm, markers, first), _instant(bpm, markers, second)
    if isinstance(one, Beats) and isinstance(two, Beats):
        a, b = one.value, two.value
    else:
        a, b = _seconds(bpm, one), _seconds(bpm, two)
    return (a > b) - (a < b)


def _bpm_problem(bpm: object) -> str | None:
    if isinstance(bpm, bool) or not isinstance(bpm, int | float):
        return f"bpm must be a finite number above 0, got {bpm!r}"
    if not (math.isfinite(bpm) and bpm > 0):
        return f"bpm must be a finite number above 0, got {bpm!r}"
    return None


def timeline_problems(
    bpm: float,
    markers: Markers,
    window: Window | None,
    preroll: Duration | None,
    extents: Sequence[Extent],
    where: str,
    positions: Sequence[tuple[str, Position]] = (),
) -> list[str]:
    """Check what a timeline needs before one exists. `extents` are the events, each located;
    `positions` are other located positions, such as region bounds, whose markers must exist.

    Rejects a reference to an undeclared marker in any position, a window whose end is not after
    its start, and a render span over `MAX_SONG_S`. The tempo must be valid.
    """
    named: list[tuple[str, Position]] = [(extent.where, extent.at) for extent in extents]
    named += list(positions)
    if window is not None:
        named += [
            (_path(where, "window.start"), window.start),
            (_path(where, "window.end"), window.end),
        ]
    problems = [
        f"{location}: unknown marker {position.marker!r}"
        for location, position in named
        if isinstance(position, FromMarker) and position.marker not in markers
    ]
    if problems or _bpm_problem(bpm) is not None:
        return problems
    try:
        if window is not None and (_order(bpm, markers, window.end, window.start) <= 0):
            where_end = _path(where, "window.end")
            got = position_to_data(window.end)
            return [f"{where_end}: must be after the window's start, got {got!r}"]
        span = _compute_span(bpm, markers, window, preroll, extents)
        length = _seconds(bpm, span.window_end) - span.render_start_s
    except (ValueError, OverflowError):
        return [f"{where or 'song'}: a position is too far from the timeline's start to convert"]
    if length > MAX_SONG_S:
        subject = where or "song"
        message = (
            f"{subject}: must render within {MAX_SONG_S:.0f} seconds, "
            f"but its render span is {length:.3f} seconds; the span runs from the earliest note "
            "or clip, or the preroll before the window, to the window's end or the last event's "
            "end plus a tail, so shorten or move events, or declare a window"
        )
        return [message]
    window_frames = abs_sample(_seconds(bpm, span.window_end)) - abs_sample(
        _seconds(bpm, span.window_start)
    )
    if window_frames < 1:
        return [f"{_path(where, 'window')}: must span at least one sample"]
    return []


def abs_sample(seconds: float) -> int:
    """Return the index on the absolute grid of a time in seconds from timeline 0."""
    return round(seconds * SAMPLE_RATE)


def abs_seconds(sample: int) -> float:
    """Return the time in seconds from timeline 0 of an index on the absolute grid, the inverse of
    `abs_sample`: `abs_sample(abs_seconds(n)) == n`."""
    return sample / SAMPLE_RATE


@dataclass(frozen=True)
class Timeline:
    """A song's tempo, markers, window, and preroll, and every conversion from a position to a
    time or sample.

    `extents` are the song's events: note extents and points such as controller changes. They set
    the defaults. Without a window, it starts at 0 s and ends two seconds (`TAIL_S`) after the
    latest event end. Without a preroll, the render starts at the earlier of the window's start
    and the earliest event. Raises ValueError for an invalid timeline; one built from a valid song
    or graph never raises.
    """

    bpm: float
    markers: Markers = NO_MARKERS
    window: Window | None = None
    preroll: Duration | None = None
    extents: tuple[Extent, ...] = ()

    # What the inputs derive, all on the absolute grid.
    render_start_s: float = field(init=False, compare=False, repr=False)
    window_start_s: float = field(init=False, compare=False, repr=False)
    window_end_s: float = field(init=False, compare=False, repr=False)
    render_start: int = field(init=False, compare=False)
    window_start: int = field(init=False, compare=False)
    window_end: int = field(init=False, compare=False)
    _window_start_at: Duration = field(init=False, compare=False, repr=False)
    _window_end_at: Duration = field(init=False, compare=False, repr=False)
    _last_end: Duration = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if (problem := _bpm_problem(self.bpm)) is not None:
            raise ValueError(f"Timeline.{problem}")
        try:
            markers = Markers(self.markers)
        except SongError as error:
            raise ValueError(str(error)) from error
        extents = tuple(self.extents)
        if problems := timeline_problems(
            self.bpm, markers, self.window, self.preroll, extents, "Timeline"
        ):
            raise ValueError("\n".join(problems))
        object.__setattr__(self, "markers", markers)
        object.__setattr__(self, "extents", extents)
        span = _compute_span(self.bpm, markers, self.window, self.preroll, extents)
        window_start_s = _seconds(self.bpm, span.window_start)
        window_end_s = _seconds(self.bpm, span.window_end)
        object.__setattr__(self, "render_start_s", span.render_start_s)
        object.__setattr__(self, "window_start_s", window_start_s)
        object.__setattr__(self, "window_end_s", window_end_s)
        object.__setattr__(self, "render_start", abs_sample(span.render_start_s))
        object.__setattr__(self, "window_start", abs_sample(window_start_s))
        object.__setattr__(self, "window_end", abs_sample(window_end_s))
        object.__setattr__(self, "_window_start_at", span.window_start)
        object.__setattr__(self, "_window_end_at", span.window_end)
        object.__setattr__(self, "_last_end", span.last_end)

    # Positions

    def instant(self, position: Position) -> Beats | Seconds:
        """Return the position with its marker resolved. A marker value and an offset in the same
        unit sum in that unit; otherwise the result is in seconds."""
        return _instant(self.bpm, self.markers, position)

    def seconds(self, position: Position) -> float:
        """Return the time in seconds of a position."""
        return _seconds(self.bpm, self.instant(position))

    def beats(self, position: Position) -> float:
        """Return the position in beats, the inverse of the tempo for a position in seconds."""
        instant = self.instant(position)
        if isinstance(instant, Beats):
            return instant.value
        return instant.value * self.bpm / 60

    def end(self, at: Position, length: Duration) -> Beats | Seconds:
        """Return a note's end: its start plus its length, in beats when both are beats and in
        seconds otherwise."""
        return _end(self.bpm, self.markers, at, length)

    def interpolate(self, first: Position, second: Position, fraction: float) -> Beats | Seconds:
        """Return the point `fraction` of the way from `first` to `second`, interpolated in beats
        when both instants are beats and in seconds otherwise."""
        one, two = self.instant(first), self.instant(second)
        if isinstance(one, Beats) and isinstance(two, Beats):
            return Beats(one.value + fraction * (two.value - one.value))
        start = _seconds(self.bpm, one)
        return Seconds(start + fraction * (_seconds(self.bpm, two) - start))

    def order(self, first: Position, second: Position) -> int:
        """Return -1, 0, or 1 for the order of two positions on the timeline, compared in beats
        when both instants are beats and in seconds otherwise."""
        return _order(self.bpm, self.markers, first, second)

    # The absolute sample grid

    def sample(self, position: Position) -> int:
        """Return the sample a position falls on, relative to the render start."""
        return abs_sample(self.seconds(position)) - self.render_start

    def samples(self, at: Position, length: Duration) -> int:
        """Return a duration that starts at a position as a sample count: the difference of the
        absolute indices of its end and its start, so it never drifts from where the position
        lands."""
        return abs_sample(self.seconds(self.end(at, length))) - abs_sample(self.seconds(at))

    @property
    def frames(self) -> int:
        """The render span in samples: from the render start to the window's end."""
        return self.window_end - self.render_start

    @property
    def window_offset(self) -> int:
        """The window's first sample, relative to the render start."""
        return self.window_start - self.render_start

    @property
    def window_frames(self) -> int:
        """The window's length in samples."""
        return self.window_end - self.window_start

    def window_bounds(self, start: Position, end: Position) -> tuple[int, int]:
        """Return the sample bounds of a span relative to the window's first sample, clipped to the
        window. A span wholly outside it comes back empty."""
        first = min(max(self.sample(start) - self.window_offset, 0), self.window_frames)
        last = min(max(self.sample(end) - self.window_offset, 0), self.window_frames)
        return first, last

    def file_sample(self, position: Position, sample_rate: int) -> int:
        """Return the sample a position falls on in a file at `sample_rate` whose first sample is
        the window's start, which may be negative or past the file's end. At 48 kHz it equals
        `sample(position) - window_offset`; at another rate it rounds the instant's own seconds, so
        a span's length never drifts from the file's rate."""
        return round(self.seconds(position) * sample_rate) - round(
            self.window_start_s * sample_rate
        )

    # Beat views, for readings, meter, and the piano roll

    @property
    def end_beat(self) -> float:
        """The beat the music ends at: the latest event end, or the window's end when that comes
        first, and at least 0."""
        end = self._last_end
        if _seconds(self.bpm, self._window_end_at) < _seconds(self.bpm, end):
            end = self._window_end_at
        beats = end.value if isinstance(end, Beats) else end.value * self.bpm / 60
        return max(beats, 0.0)


def placement_problems(
    timeline: Timeline,
    extents: Sequence[Extent],
    layers: Sequence[tuple[str, Sequence[Span]]] = (),
    series: Sequence[Sequence[Step]] = (),
) -> list[str]:
    """Check what needs a built timeline: where the notes start, the series' order, and the
    regions' order.

    Rejects a note that starts before the render start or at or after the window's end; a series
    whose points do not strictly increase, or whose last point ramps; a region that ends at or
    before its start; and regions that overlap within one layer. `layers` pairs each layer's
    location with its spans. A note's `length` marks its extent as a note. Points such as
    automation points may lie anywhere.
    """
    problems: list[str] = []
    for steps in series:
        for previous, step in pairwise(steps):
            if timeline.order(step.at, previous.at) <= 0:
                problems.append(
                    f"{step.where}.at: must be after the previous point at "
                    f"{position_to_data(previous.at)!r}, got {position_to_data(step.at)!r}"
                )
        if steps and steps[-1].ramps:
            problems.append(f"{steps[-1].where}.shape: linear needs a later point to ramp to")
    for extent in extents:
        if extent.length is None:
            continue
        sample = timeline.sample(extent.at)
        if extent.clip:
            if timeline.sample(timeline.end(extent.at, extent.length)) <= 0:
                problems.append(
                    f"{extent.where}: ends at or before the render start, "
                    f"{timeline.render_start_s:g} seconds; move the clip or declare a longer "
                    "preroll"
                )
            elif sample >= timeline.frames:
                problems.append(
                    f"{extent.where}: starts at or after the window's end, "
                    f"{timeline.window_end_s:g} seconds"
                )
        elif sample < 0:
            problems.append(
                f"{extent.where}: starts before the render start, {timeline.render_start_s:g} "
                "seconds; move the note or declare a longer preroll"
            )
        elif sample >= timeline.frames:
            problems.append(
                f"{extent.where}: starts at or after the window's end, "
                f"{timeline.window_end_s:g} seconds"
            )
    for _, spans in layers:
        previous: Span | None = None
        for span in spans:
            if timeline.order(span.end, span.start) <= 0:
                problems.append(f"{span.where}: must end after its start")
            if previous is not None and timeline.order(span.start, previous.end) < 0:
                problems.append(
                    f"{span.where}: must start at or after the previous region's end, "
                    f"{position_to_data(previous.end)!r}, got {position_to_data(span.start)!r}"
                )
            previous = span
    return problems


def timing_field_problems(
    markers: object, window: object, preroll: object, where: str
) -> list[str]:
    """Check that a song's or graph's `markers`, `window`, and `preroll` have the model types."""
    problems: list[str] = []
    if not isinstance(markers, Markers):
        problems.append(f"{_path(where, 'markers')}: must be Markers, got {markers!r}")
    if window is not None and not isinstance(window, Window):
        problems.append(f"{_path(where, 'window')}: must be a Window or None, got {window!r}")
    if preroll is not None and not isinstance(preroll, Beats | Seconds):
        problems.append(
            f"{_path(where, 'preroll')}: must be Beats, Seconds, or None, got {preroll!r}"
        )
    elif isinstance(preroll, Beats | Seconds) and preroll.value < 0:
        problems.append(f"{_path(where, 'preroll')}: must not be negative, got {preroll!r}")
    return problems


def read_preroll(preroll: object, where: str) -> object:
    """Return a Python-built song's or graph's `preroll` as a duration, reading a number of beats
    or text such as `"250ms"` as a `Note`'s length is read. Anything else comes back unchanged,
    for `timing_field_problems` to refuse. Raises SongError naming `where` for bad text."""
    if isinstance(preroll, str | int | float) and not isinstance(preroll, bool):
        return parse_duration(preroll, _path(where, "preroll"))
    return preroll


def timing_problems(
    bpm: float,
    markers: Markers,
    window: Window | None,
    preroll: Duration | None,
    extents: Sequence[Extent],
    layers: Sequence[tuple[str, Sequence[Span]]],
    where: str,
    series: Sequence[Sequence[Step]] = (),
    gain_series: Sequence[Sequence[Step]] = (),
) -> list[str]:
    """Check a song's or graph's timing laws: `timeline_problems` first, and `placement_problems`
    once a timeline can be built. `layers` pairs each region layer's location with its spans, and
    `series` holds the automation lanes' points. `gain_series` holds gain lanes' points, which
    are ordered and need their markers declared but do not set the render span."""
    positions = [
        (f"{span.where}.{name}", position)
        for _, spans in layers
        for span in spans
        for name, position in (("start", span.start), ("end", span.end))
    ]
    positions += [(f"{step.where}.at", step.at) for steps in gain_series for step in steps]
    problems = timeline_problems(bpm, markers, window, preroll, extents, where, positions)
    if problems:
        return problems
    timeline = Timeline(bpm, markers, window, preroll, tuple(extents))
    return placement_problems(timeline, extents, layers, [*series, *gain_series])
