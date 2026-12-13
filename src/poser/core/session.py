"""One uninterrupted song-store lock lifetime, shared by use cases.

The session is also the run's lifetime owner for its pooled workers (poser principle 2.2.6:
the owner governs completion and resource release). It holds one registry for the span of the
lock; a render use case that was given a worker-pool factory registers the factory's pool
there, once per run, and the session closes it when the session exits, whatever the outcome.
The registry itself is lazy: a run given no factory, or one that renders nothing, starts no
worker. The core cannot start plugin processes -- only an adapter's pool can -- so the
composition root builds the factory, the render use case registers its product inside the
session that owns the result, and a caller outside the commands passes its own pool to the
use case explicitly instead. The session also holds the one capture a failed run's
`latest` restore reads (`captured_latest`, `restore_latest`).
"""

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager

from poser.core.names import SongId
from poser.core.ports import RenderStore, SongStore, WorkerPool


class _Run:
    """One song session's run-owned state: its pooled-worker registry, and the `latest` record
    key the store named when the session opened, which a failed run that publishes nothing
    restores, and the revision baseline's key."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.workers: WorkerPool | None = None
        self.latest: str | None = None
        self.baseline: str | None = None
        self.outer: _Run | None = None


class _RunStack:
    """The process's song-session stack.

    The song lock allows one holder, so sessions do not nest in practice; the stack keeps an
    outer session's registry intact if one ever does, instead of letting an inner session's
    exit close it.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._top: _Run | None = None

    def push(self) -> _Run:
        with self._lock:
            run = _Run()
            run.outer = self._top
            self._top = run
            return run

    def pop(self, run: _Run) -> None:
        with self._lock:
            self._top = run.outer

    def top(self) -> _Run | None:
        with self._lock:
            return self._top


_runs = _RunStack()


def run_workers() -> WorkerPool | None:
    """The run's registered worker pool, or None outside a session or with none registered.

    The core-internal accessor the render use cases read where they build render requests, so
    an adapter serves them through the run's workers; a None result renders through the fresh
    one-shot path. A caller outside the commands passes its own pool to the use case instead
    of registering one.
    """
    run = _runs.top()
    return None if run is None else run.workers


def register_workers(make: Callable[[], WorkerPool]) -> WorkerPool | None:
    """Register the run's pooled workers, making them with `make` on the run's first
    registration, and return them; None outside a session, where no owner would close them.

    The render use cases call this once per run, inside `song_session`: only the factory's
    product is registered, and the session closes it when the session exits, whatever the
    outcome. Later registrations of one session return the first pool, and `make` runs at
    most once per session.
    """
    run = _runs.top()
    if run is None:
        return None
    with run.lock:
        if run.workers is None:
            run.workers = make()
        return run.workers


@contextmanager
def song_session(renders: RenderStore, song_id: SongId) -> Generator[SongStore]:
    """Hold the song lock until all operations, including publication, have finished, and own
    the run's pooled workers for the same span: the registry appears when the render use case
    registers its factory's pool, and every worker it started is terminated when the session
    exits, whatever the outcome. The session also remembers the record `latest` named when it
    opened, so a run that fails after clearing it can put it back (`restore_latest`)."""
    store = renders.song(song_id)
    with store.lock():
        run = _runs.push()
        try:
            run.latest = store.latest_key()
            # A `latest` whose record is gone names nothing to compare with.
            named = run.latest if run.latest and store.record_path(run.latest).is_dir() else None
            run.baseline = named or store.newest_record_key()
            yield store
        finally:
            workers = run.workers
            _runs.pop(run)
            if workers is not None:
                workers.close()


def captured_latest() -> str | None:
    """The record key `latest` named when the song session opened, or None outside a session
    or when the store had none.

    The capture sits at the session's open, before any use case clears `latest`, so every use
    case of one session restores the same key: a render that clears it and fails, and an
    analysis that fails after that render, both put back the one record that was current when
    the run began.
    """
    run = _runs.top()
    return None if run is None else run.latest


def captured_baseline() -> str | None:
    """The key of the record the run's revision accounting compares with, captured when the song
    session opened: the record `latest` named then, or, when a render had cleared it, the most
    recently written keyed record. None outside a session or when the song holds no record.

    Captured at the open, before any use case writes a record, so it never names a record this
    run publishes.
    """
    run = _runs.top()
    return None if run is None else run.baseline


def restore_latest(store: SongStore, notify: Callable[[str], None]) -> None:
    """Relink `latest` to the key the session opened with, after a run that failed or reported
    failures and published no record.

    The restore is inert whenever `latest` already leads somewhere: a completing analysis owns
    the relink, and a run that never cleared has nothing to repair. When the captured record
    is gone -- pruned, or removed by hand -- `latest` stays absent and the run says so; the
    law that `latest`, whenever it exists, leads to a complete record is never broken, for the
    captured record was complete when the session opened. The caller holds the lock.
    """
    captured = captured_latest()
    if captured is None or store.latest_key() is not None:
        return
    if not store.record_path(captured).is_dir():
        notify(f"latest stays absent: the record it named ({captured[:8]}) is gone")
        return
    store.point_latest(captured)
