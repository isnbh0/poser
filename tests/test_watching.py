"""The watching policy: quiet limits per phase, a total cap, and watched time."""

import itertools
import math

import pytest

from poser.core.watching import (
    MAX_STEP_S,
    START,
    Stopwatch,
    TimedOut,
    Watch,
    Watcher,
    timed_out_detail,
)

WATCH = Watch(start_s=5.0, phases=(("a", 10.0), ("b", 20.0)), total_s=1000.0)


@pytest.mark.parametrize("bad", [0, -1.0, math.inf, math.nan, True])
def test_watch_refuses_an_allowance_that_is_not_a_finite_number_above_zero(bad: float) -> None:
    with pytest.raises(ValueError, match="start_s"):
        Watch(start_s=bad, phases=(("a", 1.0),), total_s=1.0)
    with pytest.raises(ValueError, match="total_s"):
        Watch(start_s=1.0, phases=(("a", 1.0),), total_s=bad)
    with pytest.raises(ValueError, match="phase 'a'"):
        Watch(start_s=1.0, phases=(("a", bad),), total_s=1.0)


def test_watch_refuses_a_bad_phase_name() -> None:
    with pytest.raises(ValueError, match="twice"):
        Watch(start_s=1.0, phases=(("a", 1.0), ("a", 2.0)), total_s=1.0)
    with pytest.raises(ValueError, match="non-empty"):
        Watch(start_s=1.0, phases=(("", 1.0),), total_s=1.0)
    with pytest.raises(ValueError, match="start"):
        Watch(start_s=1.0, phases=((START, 1.0),), total_s=1.0)


def test_scaled_multiplies_every_allowance() -> None:
    assert WATCH.scaled(3) == Watch(start_s=15.0, phases=(("a", 30.0), ("b", 60.0)), total_s=3000.0)
    assert WATCH.scaled(0.5).phases == (("a", 5.0), ("b", 10.0))


def test_a_worker_without_a_marker_is_stopped_in_start() -> None:
    watcher = Watcher(WATCH, 100.0)
    assert watcher.check(105.0) is None
    assert watcher.check(105.01) == TimedOut("quiet", START, 0, None, 5.0)


def test_every_short_marker_sequence_is_accepted_or_refused_by_the_laws() -> None:
    """Enumerate every sequence up to length 4 over two phases and `done` in 0..2."""
    allowance = dict(WATCH.phases)
    order = [name for name, _ in WATCH.phases]
    markers = list(itertools.product(order, range(3)))
    for length in range(1, 5):
        for sequence in itertools.product(markers, repeat=length):
            watcher = Watcher(WATCH, 0.0)
            # The model: the current phase's index, its `done`, and the last progress time.
            index, done, progressed = -1, 0, 0.0
            refused = False
            for step, (phase, marker_done) in enumerate(sequence, start=1):
                now = float(step)
                marker_index = order.index(phase)
                backwards = marker_index < index or (marker_index == index and marker_done < done)
                if backwards:
                    with pytest.raises(ValueError, match=r"before the current|backwards"):
                        watcher.mark(phase, marker_done, None, now)
                    refused = True
                    break
                watcher.mark(phase, marker_done, None, now)
                if marker_index > index or marker_done > done:
                    index, done, progressed = marker_index, marker_done, now
            if refused:
                continue
            quiet_s = allowance[order[index]]
            assert watcher.check(progressed + quiet_s) is None, sequence
            assert watcher.check(progressed + quiet_s + 0.01) == TimedOut(
                "quiet", order[index], done, None, quiet_s
            ), sequence


def test_a_repeated_marker_does_not_restart_the_quiet_clock() -> None:
    watcher = Watcher(WATCH, 0.0)
    watcher.mark("a", 1, 4, 1.0)
    for now in (5.0, 9.0, 11.0):
        watcher.mark("a", 1, 4, now)
    assert watcher.check(11.0) is None
    assert watcher.check(11.01) == TimedOut("quiet", "a", 1, 4, 10.0)


@pytest.mark.parametrize(
    ("phase", "done", "total"),
    [
        ("c", 0, None),
        (START, 0, None),
        ("a", -1, None),
        ("a", 3, 2),
        ("a", True, None),
        ("a", 1, True),
        ("a", 1.0, None),
    ],
)
def test_a_marker_that_is_not_declared_or_not_a_count_is_refused(
    phase: str, done: int, total: int | None
) -> None:
    with pytest.raises(ValueError, match=r"not declared|must be an integer"):
        Watcher(WATCH, 0.0).mark(phase, done, total, 1.0)


def test_a_total_that_changes_within_a_phase_is_refused() -> None:
    watcher = Watcher(WATCH, 0.0)
    watcher.mark("a", 0, 4, 1.0)
    watcher.mark("a", 1, 4, 2.0)
    with pytest.raises(ValueError, match="total changed"):
        watcher.mark("a", 2, 5, 3.0)
    with pytest.raises(ValueError, match="total changed"):
        watcher.mark("a", 2, None, 3.0)
    # A later phase starts its own total.
    watcher.mark("b", 0, 9, 4.0)


def test_steady_progress_is_stopped_by_the_total_limit() -> None:
    watch = Watch(start_s=5.0, phases=(("a", 10.0),), total_s=100.0)
    watcher = Watcher(watch, 0.0)
    for step in range(1, 101):
        watcher.mark("a", step, None, float(step))
        assert watcher.check(float(step)) is None
    assert watcher.check(100.5) == TimedOut("total", "a", 100, None, 100.0)


def test_the_quiet_limit_is_reported_before_the_total_limit() -> None:
    watch = Watch(start_s=5.0, phases=(("a", 10.0),), total_s=12.0)
    watcher = Watcher(watch, 0.0)
    watcher.mark("a", 1, None, 1.0)
    timed_out = watcher.check(50.0)
    assert timed_out is not None
    assert timed_out.limit == "quiet"


def test_timed_out_detail_words_both_limits() -> None:
    quiet = TimedOut("quiet", "render", 3, 9, 60.0)
    assert timed_out_detail(quiet, "rendering", "3.0 of 9.0 s of audio", 1.0) == (
        "timed out rendering: no progress for 60 s, after 3.0 of 9.0 s of audio; if nothing is "
        "hung and this machine is slow, raise [render] patience in poser.toml (now 1)"
    )
    total = TimedOut("total", "load", 0, None, 450.5)
    assert timed_out_detail(total, "loading the plugin", None, 2.5) == (
        "timed out loading the plugin: ran past the 450.5 s allowed in total; if nothing is hung "
        "and this machine is slow, raise [render] patience in poser.toml (now 2.5)"
    )


def test_stopwatch_sums_short_steps_exactly() -> None:
    stopwatch = Stopwatch(50.0)
    watched = 0.0
    for step in range(1, 31):
        watched = stopwatch.read(50.0 + step * 0.1)
    assert watched == pytest.approx(3.0)


def test_stopwatch_counts_a_long_gap_as_one_step() -> None:
    stopwatch = Stopwatch(0.0)
    watcher = Watcher(WATCH, stopwatch.read(0.0))
    watcher.mark("a", 1, None, stopwatch.read(0.1))
    # The machine sleeps for an hour between two readings.
    watched = stopwatch.read(3600.1)
    assert watched == pytest.approx(0.1 + MAX_STEP_S)
    assert watcher.check(watched) is None
    # Time the watcher did see still counts: 8 more seconds stay inside the allowance.
    for step in range(1, 81):
        watched = stopwatch.read(3600.1 + step * 0.1)
    assert watcher.check(watched) is None
    for step in range(81, 100):
        watched = stopwatch.read(3600.1 + step * 0.1)
    assert watcher.check(watched) == TimedOut("quiet", "a", 1, None, 10.0)


def test_stopwatch_never_runs_backwards() -> None:
    stopwatch = Stopwatch(10.0)
    assert stopwatch.read(9.0) == 0.0
    assert stopwatch.read(9.5) == 0.5
