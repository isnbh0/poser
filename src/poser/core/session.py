"""One uninterrupted song-store lock lifetime, shared by use cases.

The session is also the run's lifetime owner for its pooled workers (poser principle 2.2.6:
the owner governs completion and resource release). It holds one registry for the span of the
lock; an adapter that renders through persistent workers puts the pool it builds there, and
the session closes it when the session exits, whatever the outcome. The registry itself is
lazy: a run that renders nothing starts no worker. The core cannot build the workers -- only
an adapter can start plugin processes -- so creation happens on the first render's offer,
inside the session that owns the result.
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
    """The song session's pooled-worker registry, or None outside a session.

    The render use case passes this into the render requests it builds, so an adapter serves
    them through the run's workers; a None result renders through the fresh one-shot path.
    """
    run = _runs.top()
    return None if run is None else run.workers


def offer_workers(make: Callable[[], WorkerPool]) -> WorkerPool | None:
    """Return the session's pooled-worker registry, making it with `make` on the session's
    first offer; None outside a session.

    A render that names no registry of its own calls this: only an adapter can build the
    workers, since building one starts processes, and the session owns their lifetime. Outside
    a session there is no owner to close a pool, so the offer returns None and the render
    takes the fresh one-shot path. Later offers of one session return the first pool, and
    `make` runs at most once per session.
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
    the run's pooled workers for the same span: the registry appears when a render first asks
    for it, and every worker it started is terminated when the session exits, whatever the
    outcome."""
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
