"""One uninterrupted song-store lock lifetime, shared by use cases.

The session is also the run's lifetime owner for its pooled workers (poser principle 2.2.6:
the owner governs completion and resource release). It holds one registry for the span of the
lock; a render use case that was given a worker-pool factory registers the factory's pool
there, once per run, and the session closes it when the session exits, whatever the outcome.
The registry itself is lazy: a run given no factory, or one that renders nothing, starts no
worker. The core cannot start plugin processes -- only an adapter's pool can -- so the
composition root builds the factory, the render use case registers its product inside the
session that owns the result, and a caller outside the commands passes its own pool to the
use case explicitly instead.
"""

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager

from poser.core.names import SongId
from poser.core.ports import RenderStore, SongStore, WorkerPool


class _Run:
    """One song session's run-owned state: today, its pooled-worker registry."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.workers: WorkerPool | None = None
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
    exits, whatever the outcome."""
    store = renders.song(song_id)
    with store.lock():
        run = _runs.push()
        try:
            yield store
        finally:
            workers = run.workers
            _runs.pop(run)
            if workers is not None:
                workers.close()
