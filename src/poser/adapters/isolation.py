"""Run a function in a subprocess, so a crash or hang in plugin code cannot stop poser.

Process isolation protects poser from plugin code, which only adapters run. The child process
inherits the environment but not the changes the parent made to `sys.path` at run time, so a
target must live in an installed module or in one on `PYTHONPATH`. Isolation uses process groups
and descriptor passing on macOS and Linux, and a Job Object on Windows (`isolation_windows`);
`check_platform` names other platforms.

A worker is timed out when it stops making progress, or runs past a loose cap
(`poser.core.watching`). The target reports progress through the `report` it is given, after each
unit of its own work; every call appends one line to a progress file that the parent reads while
it waits. No side thread reports, because one would keep reporting while the work is stuck.

A one-shot worker is the reference: one process per job, spawned fresh and thrown away. A
`WorkerPool` keeps serve-mode workers alive between jobs of one run, so interpreter startup,
imports, and a plugin's load are paid once per worker instead of once per job; its workers
speak the same per-job protocol (job, result, and progress files, watched by the same policy)
and are replaced through the fresh path when they die. The pool is a session's, closed by the
session that owns it, and a key's workers spawn on the threads that need them: the key's
first acquire, and, when its jobs would wait, the contenders that reserve the key's spare
capacity -- up to the pool's width.
"""

import contextlib
import importlib
import io
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, TypeGuard

from poser.adapters.filesystem import FileScratch, native
from poser.adapters.loading import refuse_options
from poser.adapters.windows_host import check_windows_host
from poser.core.jsonvalue import JsonValue, is_json_value, json_object
from poser.core.paths import child_cwd
from poser.core.ports import (
    PREREQUISITES_URL,
    AdapterContext,
    UnsupportedPlatformError,
    WorkerPool,
    WorkerTarget,
)
from poser.core.watching import Stopwatch, TimedOut, Watch, Watcher

# The worker speaks UTF-8, whatever the locale, UTF-8 mode, or PYTHONIOENCODING: it writes its
# stderr as UTF-8 with escapes for what is not, and reads the pool's job specs, which the
# parent writes as UTF-8, strictly as UTF-8 -- on Windows, pipe stdio would otherwise decode
# them as the ANSI code page, and a non-ASCII path in a job spec would break a pooled render.
CHILD_CODE = (
    "import sys; sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace'); "
    "sys.stdin.reconfigure(encoding='utf-8', errors='strict') if sys.stdin else None; "
    "from poser.adapters.isolation import child_main; child_main()"
)
CREATE_SUSPENDED = 0x00000004
WAIT_SLICE_S = 0.1
PROGRESS_KEYS = {"phase", "done", "total"}

# Marks the serve mode of `CHILD_CODE`, whose child reads job specs on stdin instead of taking
# one job from its argv, and stays alive between them.
SERVE_FLAG = "--serve"
# One serve job spec: the three files the job uses, exactly as a one-shot worker's argv names
# them.
SERVE_KEYS = {"job_path", "result_path", "progress_path"}


def create_pool(
    options: Mapping[str, JsonValue], context: AdapterContext
) -> Callable[[], WorkerPool]:
    """The pooled-worker factory a composition root names: each pool it builds serves every
    plugin-set key through `context.concurrency` workers, so units that share one key render
    side by side.

    Building the factory builds no pool and starts no process: the factory runs when a render
    use case registers it, inside the song session that owns whatever the pool starts. Takes
    no options.
    """
    refuse_options(options)
    return lambda: WorkerPool(width=context.concurrency)


class WorkerLifetime(Protocol):
    """What holds a serve worker's processes for its whole life: a Windows Job Object
    (`isolation_windows.WorkerJob`), typed here so the pool's parent-side code names no
    Windows module. A worker on macOS or Linux has none; its group is killed directly."""

    def kill(self) -> None:
        """Terminate every process the lifetime holds."""
        ...

    def close(self) -> None:
        """Release the lifetime, killing whatever it still holds."""
        ...


class MalformedJobError(ValueError):
    """A worker's job does not hold the job the parent writes. The parent writes every job itself,
    so this is a bug, and the worker fails loudly."""

    def __init__(self, what: str, value: object) -> None:
        super().__init__(f"malformed {what}: {value!r}")


def job_fields(value: object, keys: set[str], what: str) -> Mapping[str, object]:
    """Return a job's JSON object, raising MalformedJobError unless it has exactly `keys`."""
    fields = json_object(value)
    if fields is None or set(fields) != keys:
        raise MalformedJobError(what, value)
    return fields


def optional_str(value: object) -> TypeGuard[str | None]:
    return value is None or isinstance(value, str)


def _write_job(directory: Path, job: JsonValue) -> tuple[Path, Path, Path]:
    """Write one job's spec and its empty progress file, and return their paths with the
    result's.

    The three names are a one-shot worker's argv and a serve job spec's fields, the one
    convention every job crosses by; the spec's bytes are the serve protocol's wire format.
    """
    job_path = directory / "job.json"
    result_path = directory / "result.json"
    progress_path = directory / "progress.jsonl"
    job_path.write_text(json.dumps(job, allow_nan=False), encoding="utf-8", newline="\n")
    progress_path.write_bytes(b"")
    return job_path, result_path, progress_path


def _run_job(target: WorkerTarget, job_path: Path, result_path: Path, progress_path: Path) -> None:
    """Run one job in the child and write its result: the tail `child_main` and `_serve_one_job`
    share, from the progress file's opener to the result's write."""
    with Path(progress_path).open("ab", buffering=0) as progress:

        def report(phase: str, done: int = 0, total: int | None = None) -> None:
            marker = {"phase": phase, "done": done, "total": total}
            progress.write(json.dumps(marker).encode("utf-8") + b"\n")

        job = json.loads(Path(job_path).read_text(encoding="utf-8"))
        result = target(job, report)
    Path(result_path).write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8", newline="\n"
    )


def check_platform() -> None:
    """Raise UnsupportedPlatformError unless the running platform has worker isolation.

    An adapter that runs work through `run_isolated` calls this when built, so the platform gate
    refuses it at build instead of at its first render. Reads `sys.platform` and, on Windows, the
    host machine type through one Win32 call about the current process
    (`windows_host.check_windows_host`), which refuses Windows on Arm.
    """
    platform = sys.platform
    if platform == "win32":
        check_windows_host()
        return
    if platform == "darwin" or platform.startswith("linux"):
        return
    raise UnsupportedPlatformError(
        f"poser's plugin worker isolation does not cover this platform ({platform}); it covers "
        f"macOS, Linux, and Windows. See {PREREQUISITES_URL}"
    )


class WorkerTimedOutError(Exception):
    """The worker passed a limit of its watch. `timed_out` says which limit and where the worker
    was; a caller words its failure from that, never from the message."""

    def __init__(self, timed_out: TimedOut) -> None:
        super().__init__(f"worker timed out: {timed_out.limit} limit in phase {timed_out.phase}")
        self.timed_out = timed_out


class WorkerCrashedError(Exception):
    """The worker exited nonzero, reported malformed progress, or wrote no readable result."""


class _WorkerDiedError(WorkerCrashedError):
    """A pooled worker ended, or its marker stream or result broke, before the job's result
    appeared. Its pool replaces it and gives the job one run through the fresh path; it never
    escapes the pool's `run`.
    """


def run_isolated(target: WorkerTarget, job: JsonValue, watch: Watch | None) -> JsonValue:
    """Call `target(job, report)` in a child process and return its JSON result.

    `target` must be a module-level function of an importable module. It calls
    `report(phase, done, total)` after each unit of work it completes. `watch` names the phases
    in the order they may occur and how long the worker may go without progress in each; a worker
    that passes a limit is killed and `WorkerTimedOutError` raised. A marker is progress when it
    names a later phase, or the same phase with a larger `done`; a repeated marker is not. A
    marker the watch does not allow, such as an undeclared phase or one that moves backwards, is
    a bug in the target: `WorkerCrashedError` is raised, whether the marker is read while the
    worker runs, which kills it, or after it exits, and whatever the exit code and the result.
    `watch=None` waits for as long as the child runs, as when it shows a plugin window; the
    target still reports, and nothing reads it.

    Each report appends one line to `progress.jsonl` beside the job, in one unbuffered write. The
    parent waits in slices of `WAIT_SLICE_S` seconds and reads the file's new complete lines
    after each. It measures time with a `Stopwatch`, so a stretch in which poser itself did not
    run, such as the machine sleeping, does not count against the worker.

    The result goes to a file because plugins may print to stdout. Stdout and stderr avoid pipes,
    so a helper process left running by a plugin cannot hold them open and make a finished worker
    look hung. `-P` keeps the working directory off the child's `sys.path`, and `-c` means no
    poser module runs as `__main__`, so none is loaded twice under two names.

    On macOS and Linux, the worker dies with poser, and so do its descendants that stay in its
    process group; a descendant that starts its own session or group escapes. The worker leads its
    own session and process group, so the terminal's interrupt reaches poser, not plugin code.
    When poser times the worker out or is interrupted or raises while waiting, it kills the
    worker's group before raising. A watcher process in that group holds the read end of a
    lifeline pipe whose write end only poser holds; however poser ends, even by SIGKILL, the
    kernel closes the write end, and the watcher kills the group. Being a separate process, the
    watcher works even while plugin code holds the worker's GIL. A worker whose target returns
    ends its watcher first, so helper processes it left running survive; after any other exit,
    the watcher kills the group once `run_isolated` closes the write end.

    On Windows, a Job Object that only poser holds contains the worker and every process it
    starts. The worker is created suspended and joins the job before it runs any code, because a
    virtual environment's `python.exe` is a launcher that starts the real interpreter at once.
    However poser ends, the system closes poser's handle to the job, and the job kills its
    processes. When poser times the worker out or is interrupted or raises while waiting, it
    kills the job and waits for its processes to end before raising. The worker starts in a new
    process group, whose processes ignore Ctrl+C, so Ctrl+C interrupts only poser; Ctrl+Break and
    closing the console end both. A worker that exits 0 after writing its result releases the
    job, so helper processes it left running survive, and the temporary files they hold stay
    behind; after any other exit, poser kills the job. The job controls lifetime and does not
    sandbox plugin code. Windows starts no child in a working directory of more than
    `poser.core.paths.CREATE_PROCESS_CWD_LIMIT` characters (`poser.core.paths.child_cwd`), so a
    worker poser runs from a longer directory starts in the directory that holds its job and
    result files.
    """
    module, qualname = _target_address(target)

    # A helper the worker left running may still hold stderr.txt, so cleanup makes one attempt
    # instead of waiting for it; a held directory is left and reported.
    with FileScratch(native(), patient=False).directory() as directory:
        stderr_path = Path(directory) / "stderr.txt"
        job_path, result_path, progress_path = _write_job(Path(directory), job)
        cwd = child_cwd(Path(directory))
        command = [
            sys.executable,
            "-P",
            "-c",
            CHILD_CODE,
            module,
            qualname,
            str(job_path),
            str(result_path),
            str(progress_path),
        ]
        with progress_path.open("rb", buffering=0) as progress_file:
            progress = None if watch is None else _Progress(progress_file, watch)
            if sys.platform == "win32":
                returncode = _run_in_job(command, stderr_path, result_path, progress, cwd)
            else:
                returncode = _run_in_group(command, stderr_path, progress, cwd)

        if returncode != 0:
            # Native code in the worker can write any bytes to its stderr.
            stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
            lines = stderr.strip().splitlines()
            last_line = lines[-1] if lines else "no error output"
            raise WorkerCrashedError(f"exit code {returncode}: {last_line}")

        try:
            result: object = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise WorkerCrashedError("worker wrote no readable result") from error
        if not is_json_value(result):
            raise WorkerCrashedError("worker wrote no readable result")
        return result


def _target_address(target: WorkerTarget) -> tuple[str, str]:
    """Return the module and qualified name a child imports `target` by, raising ValueError for
    a target a child cannot import."""
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", None)
    if not (isinstance(module, str) and isinstance(qualname, str)):
        raise ValueError(f"a child process cannot import {target!r}")  # noqa: TRY004
    if module == "__main__":
        raise ValueError(f"a child process cannot import {qualname} from __main__")
    if "." in qualname or "<" in qualname:
        raise ValueError(f"a child process cannot import {module}.{qualname}")
    return module, qualname


def _malformed(what: str) -> WorkerCrashedError:
    return WorkerCrashedError(f"worker reported malformed progress: {what}")


class _Progress:
    """The parent's view of one worker's progress: its markers so far, applied to its watch.

    Built just before the worker is spawned, which is when its watched time starts. It reads
    through `file`, the progress file opened once for the whole wait, so no wait slice opens a
    file that an interrupt could leave unclosed.
    """

    def __init__(self, file: io.FileIO, watch: Watch) -> None:
        self._file = file
        self._offset = 0
        self._stopwatch = Stopwatch(time.monotonic())
        self._watcher = Watcher(watch, 0.0)

    def _take(self, watched: float) -> None:
        """Give the watcher the file's new complete lines, as markers observed at `watched`. A
        trailing line without its newline waits for the next read."""
        self._file.seek(self._offset)
        new = self._file.readall()
        complete = new[: new.rfind(b"\n") + 1]
        self._offset += len(complete)
        for line in complete.splitlines():
            try:
                marker: object = json.loads(line)
            except ValueError as error:
                raise _malformed(repr(line)) from error
            fields = json_object(marker)
            if fields is None or set(fields) != PROGRESS_KEYS:
                raise _malformed(repr(line))
            phase, done, total = fields["phase"], fields["done"], fields["total"]
            if (
                not isinstance(phase, str)
                or not isinstance(done, int)
                or not (total is None or isinstance(total, int))
            ):
                raise _malformed(repr(line))
            try:
                self._watcher.mark(phase, done, total, watched)
            except ValueError as error:
                raise _malformed(str(error)) from error

    def observe(self) -> None:
        """Read the stopwatch once and the new markers, after one wait slice.

        Raises WorkerCrashedError for a malformed marker and WorkerTimedOutError when the worker
        has passed a limit.
        """
        watched = self._stopwatch.read(time.monotonic())
        self._take(watched)
        timed_out = self._watcher.check(watched)
        if timed_out is not None:
            raise WorkerTimedOutError(timed_out)

    def finish(self) -> None:
        """Read the file to its end once the worker has exited, so a malformed marker counts
        whether or not it was written just before the exit. Raises WorkerCrashedError for one."""
        self._take(self._stopwatch.read(time.monotonic()))


def _run_in_group(
    command: list[str], stderr_path: Path, progress: _Progress | None, cwd: str | None
) -> int:
    """Run the worker as the leader of a new session, passing it the lifeline's read end, and
    return its exit code."""
    assert sys.platform != "win32"  # noqa: S101 - narrows the platform for type checkers.
    read_fd, write_fd = os.pipe()
    try:
        try:
            with stderr_path.open("wb") as stderr:
                process = subprocess.Popen(
                    [*command, str(read_fd)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr,
                    cwd=cwd,
                    start_new_session=True,
                    pass_fds=(read_fd,),
                )
        finally:
            os.close(read_fd)
        try:
            returncode = _wait_in_slices(process, progress)
        except BaseException:
            _end_worker(process)
            raise
        # The worker is reaped, so its PID no longer names its group, and nothing here can kill
        # what it left there. A worker that failed left its watcher, which ends the group when
        # the lifeline closes below; one that wrote its result ended its watcher, so its helpers
        # outlive a malformed marker found now as they outlive a clean exit.
        if progress is not None:
            progress.finish()
        return returncode
    finally:
        os.close(write_fd)


def _run_in_job(
    command: list[str],
    stderr_path: Path,
    result_path: Path,
    progress: _Progress | None,
    cwd: str | None,
) -> int:
    """Run the worker in a Job Object, created suspended and assigned before it runs, and return
    its exit code."""
    assert sys.platform == "win32"  # noqa: S101 - narrows the platform for type checkers.
    from poser.adapters.isolation_windows import WorkerJob

    job = WorkerJob()
    process: subprocess.Popen[bytes] | None = None
    try:
        # One handler covers the worker from the moment `Popen` returns it, so an interrupt kills
        # it whether or not it has joined the job: the job's processes first, and then the
        # worker, which the job may not hold. An interrupt inside `Popen`, after the system
        # created the worker, leaves it suspended outside the job.
        try:
            with stderr_path.open("wb") as stderr:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr,
                    cwd=cwd,
                    creationflags=CREATE_SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP,
                )
            job.start(process.pid)
            returncode = _wait_in_slices(process, progress)
        except BaseException:
            if process is not None:
                try:
                    job.kill()
                finally:
                    process.kill()
                    process.wait()
            raise
        if progress is not None:
            try:
                progress.finish()
            except WorkerCrashedError:
                job.kill()
                raise
        if returncode == 0 and result_path.exists():
            job.release()
        else:
            job.kill()
        return returncode
    finally:
        job.close()


def _wait_in_slices(process: subprocess.Popen[bytes], progress: _Progress | None) -> int:
    """Wait for `process` in slices of `WAIT_SLICE_S` seconds, observing its progress after each,
    and return its exit code. Without `progress`, wait for as long as it runs.

    Raises what `_Progress.observe` raises, leaving the process running for the caller to kill.

    On Windows, `Popen.wait` makes one `WaitForSingleObject` call, and Python raises
    KeyboardInterrupt only once that call returns, so a single long wait would hold Ctrl+C back.
    """
    while True:
        try:
            return process.wait(timeout=WAIT_SLICE_S)
        except subprocess.TimeoutExpired:
            if progress is not None:
                progress.observe()


def _end_worker(process: subprocess.Popen[bytes]) -> None:
    """Kill the worker's process group: the worker, its watcher, and the descendants still in
    the group."""
    assert sys.platform != "win32"  # noqa: S101 - narrows the platform for type checkers.
    # The leader is unreaped, so its group exists. macOS refuses with EPERM when every member
    # is a zombie, which, like ESRCH, means nothing is left to kill.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class PooledWorker:
    """One serve-mode worker: its child process, its marker reader, and its files.

    Spawned warm, before any job: the child imports poser, the target's module, and whatever
    the target loads once, and keeps the target's state between jobs, as the pedalboard
    worker keeps one plugin per identity there. A job crosses as its three files and one JSON
    line on the child's stdin, the same fields a one-shot worker's argv names, and its result
    and progress land in files of their own, watched by the same policy. The child's markers
    come back on a pipe of their own, kept apart from the plugin's stdout, which the child
    joins to its stderr, so what a plugin prints cannot corrupt a marker.

    One job runs at a time: its set lends the worker to one caller, whose `run` reads the
    marker before it returns. A worker spawns on the thread that caused it -- the key's
    establishing thread, a contender's that reserved the width's spare capacity, or a job's
    thread retiring a lost worker -- and is killed on the thread that saw the loss or runs
    the close.
    """

    def __init__(self, target: WorkerTarget) -> None:
        self._killed = False
        self._owner: _WorkerSet | None = None  # The set that lends this worker; set at spawn.
        self._module, self._qualname = _target_address(target)
        self._files = FileScratch(native(), patient=False).directory()
        directory = self._files.__enter__()
        self._stderr_path = directory / "stderr.txt"
        self._lifeline: int | None = None
        self._job: WorkerLifetime | None = None
        try:
            self._stderr = self._stderr_path.open("wb")
            self._process = self._spawn(directory)
        except BaseException:
            self._teardown()
            raise
        assert self._process.stdout is not None  # noqa: S101 - stdout is a pipe by construction.
        self._markers: queue.Queue[str | None] = queue.Queue()
        self._reader = threading.Thread(
            target=self._read_markers, name=f"poser-worker-{self._process.pid}", daemon=True
        )
        self._reader.start()

    def _spawn(self, directory: Path) -> subprocess.Popen[bytes]:
        """Start the serve child, leaving nothing held if it cannot be started."""
        if sys.platform == "win32":
            return self._spawn_in_job(directory)
        return self._spawn_in_group(directory)

    def _spawn_in_group(self, directory: Path) -> subprocess.Popen[bytes]:
        """Start the worker as the leader of a new session, passing it the lifeline's read
        end, whose watcher kills the group if poser ends."""
        assert sys.platform != "win32"  # noqa: S101 - narrows the platform for type checkers.
        read_fd, write_fd = os.pipe()
        try:
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-P",
                        "-c",
                        CHILD_CODE,
                        SERVE_FLAG,
                        self._module,
                        self._qualname,
                        str(read_fd),
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self._stderr,
                    cwd=child_cwd(directory),
                    start_new_session=True,
                    pass_fds=(read_fd,),
                )
            except BaseException:
                os.close(write_fd)
                raise
        finally:
            os.close(read_fd)
        self._lifeline = write_fd
        return process

    def _spawn_in_job(self, directory: Path) -> subprocess.Popen[bytes]:
        """Start the worker suspended, assign it to a Job Object before it runs, and hold the
        job for the worker's whole life, so its processes end when the pool closes or poser
        ends. Helpers a plugin leaves running do not outlive the worker, as a serve worker has
        no clean exit to release them on."""
        assert sys.platform == "win32"  # noqa: S101 - narrows the platform for type checkers.
        from poser.adapters.isolation_windows import WorkerJob

        job = WorkerJob()
        process: subprocess.Popen[bytes] | None = None
        try:
            # One handler covers the worker from the moment `Popen` returns it, as the fresh
            # path's does: an interrupt kills it whether or not it has joined the job, and a
            # `Popen` that never returned one leaves nothing to kill, only the job to close.
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-P",
                        "-c",
                        CHILD_CODE,
                        SERVE_FLAG,
                        self._module,
                        self._qualname,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self._stderr,
                    cwd=child_cwd(directory),
                    creationflags=CREATE_SUSPENDED | subprocess.CREATE_NEW_PROCESS_GROUP,
                )
                job.start(process.pid)
            except BaseException:
                if process is not None:
                    try:
                        job.kill()
                    finally:
                        with contextlib.suppress(OSError):
                            process.kill()
                            process.wait()
                raise
            self._job = job
            return process
        finally:
            if self._job is not job:
                job.close()

    def _teardown(self) -> None:
        """Release what a worker whose spawn failed halfway holds. Whatever of the job and the
        lifeline exists is killed and closed; the rest was never opened."""
        self._killed = True
        if self._job is not None:
            with contextlib.suppress(OSError):
                self._job.kill()
            self._job.close()
        if self._lifeline is not None:
            with contextlib.suppress(OSError):
                os.close(self._lifeline)
        stderr = getattr(self, "_stderr", None)
        if stderr is not None:
            with contextlib.suppress(OSError):
                stderr.close()
        self._files.__exit__(None, None, None)

    def _read_markers(self) -> None:
        """Read the child's marker lines until its pipe closes, which is the child ending, and
        put each on the queue, then the None that ends every wait."""
        try:
            stdout = self._process.stdout
            assert stdout is not None  # noqa: S101
            text = io.TextIOWrapper(stdout, encoding="utf-8", errors="replace")
            try:
                for line in text:
                    marker = line.strip()
                    if marker:
                        self._markers.put(marker)
            finally:
                with contextlib.suppress(OSError):
                    text.close()
        except OSError:
            pass
        finally:
            self._markers.put(None)

    def run(self, job: JsonValue, watch: Watch | None) -> JsonValue:
        """Serve one job and return its result, or raise for a job the target failed.

        Raises WorkerTimedOutError when the job passes its watch, killing this worker, and
        WorkerCrashedError when the target raised, wording the failure from the worker's last
        stderr line, as the fresh path words a nonzero exit. Every other failure -- the child
        ending before the marker, a marker that is not `done` or `error`, progress the watch
        refuses, a result that cannot be read -- raises `_WorkerDiedError`, because a worker
        whose stream or result broke cannot be trusted with another job.
        """
        with FileScratch(native(), patient=False).directory() as directory:
            job_path, result_path, progress_path = _write_job(Path(directory), job)
            spec = json.dumps(
                {
                    "job_path": str(job_path),
                    "result_path": str(result_path),
                    "progress_path": str(progress_path),
                },
                allow_nan=False,
            )
            stdin = self._process.stdin
            assert stdin is not None  # noqa: S101 - stdin is a pipe by construction.
            stdin.write(spec.encode("utf-8") + b"\n")
            stdin.flush()
            with progress_path.open("rb", buffering=0) as progress_file:
                progress = None if watch is None else _Progress(progress_file, watch)
                try:
                    marker = self._await_marker(progress)
                except WorkerTimedOutError:
                    # The watch stopped this worker, as the fresh path stops one that passes its
                    # watch; its set replaces it.
                    self.kill()
                    raise
                except WorkerCrashedError as error:
                    raise _WorkerDiedError(str(error)) from error
            if marker == "error":
                raise WorkerCrashedError(self._crash_message("worker job failed"))
            result: object = self._read_result(result_path)
        return result

    def _await_marker(self, progress: _Progress | None) -> str:
        """Wait for the job's marker, observing its progress, and return its word.

        Raises WorkerTimedOutError when the job passes its watch, and `_WorkerDiedError` when
        the worker ends or its stream breaks before the marker, or reports one that is not
        `done` or `error`.
        """
        while True:
            try:
                marker = self._markers.get(timeout=WAIT_SLICE_S)
            except queue.Empty:
                if progress is not None:
                    progress.observe()
                continue
            if marker is None:
                raise _WorkerDiedError(self._crash_message())
            if marker not in ("done", "error"):
                raise _WorkerDiedError(f"worker reported a malformed marker: {marker!r}")
            if progress is not None:
                progress.finish()
            return marker

    def _read_result(self, result_path: Path) -> JsonValue:
        try:
            result: object = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise _WorkerDiedError("worker wrote no readable result") from error
        if not is_json_value(result):
            raise _WorkerDiedError("worker wrote no readable result")
        return result

    def _crash_message(self, lead: str | None = None) -> str:
        """Word a failure from the worker's exit and the last stderr line it wrote, as the
        fresh path words a nonzero exit."""
        code = self._process.poll()
        try:
            stderr = self._stderr_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            stderr = ""
        lines = stderr.strip().splitlines()
        tail = lines[-1] if lines else "no error output"
        if lead is not None:
            return f"{lead}: {tail}"
        return f"exit code {code}: {tail}"

    def kill(self) -> None:
        """Kill the worker, its watcher, and the descendants in its group, and release its
        files. Idempotent."""
        if self._killed:
            return
        self._killed = True
        stdin = getattr(self._process, "stdin", None)
        if stdin is not None:
            with contextlib.suppress(OSError):
                stdin.close()
        if sys.platform == "win32":
            if self._job is not None:
                with contextlib.suppress(OSError):
                    self._job.kill()
            with contextlib.suppress(OSError):
                self._process.kill()
                self._process.wait()
            if self._job is not None:
                self._job.close()
        else:
            _end_worker(self._process)
            if self._lifeline is not None:
                with contextlib.suppress(OSError):
                    os.close(self._lifeline)
        for stream in (self._process.stdout, self._process.stderr):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()
        with contextlib.suppress(OSError):
            self._stderr.close()
        self._files.__exit__(None, None, None)


class _WorkerSet:
    """One target and plugin-set key's workers: one worker at the key's establishment, grown
    on contention up to the key's width, lent one at a time, and replaced through a crash, a
    timeout, or a failed job.

    A contender that finds no idle worker reserves spawn capacity under the set's condition's
    lock -- a spawned-or-spawning counter against the width -- and spawns only while holding
    a reservation, so N contending threads cannot all see the set under its width and
    overshoot it. The key's first worker spawns on the thread that establishes the key, the
    first acquire's; each grown worker spawns on the thread that reserved for it, and each
    replacement on the thread that saw the loss. Growth from any contender's thread is safe
    as built: the parent's part of a spawn is a `Popen`, which is thread-safe (`preexec_fn`,
    the documented thread-unsafe member, is not used; `start_new_session` and `pass_fds`
    are), and the one fork, the watcher's, happens in the freshly-exec'd, single-threaded
    child -- an invariant to preserve, since `os.fork` in a multi-threaded process is
    deprecated (3.12+). Acquire and release may come from any thread.
    """

    def __init__(self, target: WorkerTarget, key: str, width: int) -> None:
        self._target = target
        self._key = key
        self._width = width
        module, qualname = _target_address(target)
        self._serves = f"{module}.{qualname}"
        self._changed = threading.Condition()
        self._closed = False
        self._reserved = 0  # Spawns started or starting, held against the width, under the lock.
        self._idle: deque[PooledWorker] = deque()
        self._live: set[PooledWorker] = set()
        # The key's first worker, on the establishing thread, before any job of the key runs;
        # it goes idle for that first acquire to take.
        self._spawn(lent=False)

    def _spawn(self, *, lent: bool) -> PooledWorker:
        """Spawn one worker on the calling thread and return it, lent to the caller or left
        idle for the next acquire.

        Raises WorkerCrashedError once the set is closed -- killing a child that started
        under a close, which the close's walk missed -- and waking whatever waits, so closing
        a set never strands an acquire on workers that will never come back."""
        with self._changed:
            if self._closed:
                raise WorkerCrashedError(f"the worker set for {self._key!r} is closed")
        worker = PooledWorker(self._target)
        worker._owner = self
        with self._changed:
            self._live.add(worker)
            closed = self._closed
            if not closed and not lent:
                self._idle.append(worker)
            self._changed.notify()
        if closed:
            with self._changed:
                self._live.discard(worker)
            worker.kill()
            raise WorkerCrashedError(f"the worker set for {self._key!r} is closed")
        return worker

    def acquire(self) -> PooledWorker:
        """Take an idle worker, waiting for one while every worker of the key is busy.

        A waiter that finds no idle worker reserves the width's spare capacity under the lock
        and grows the set on its own thread, so no job waits for a spawn it could have
        started; with the width reserved or reached, it waits for a release, a replacement,
        or the close that wakes it. Raises WorkerCrashedError once the set is closed, waking
        whatever waits, so closing a set never strands an acquire on workers that will never
        come back."""
        with self._changed:
            while True:
                if self._closed:
                    raise WorkerCrashedError(f"the worker set for {self._key!r} is closed")
                if self._idle:
                    return self._idle.popleft()
                if self._reserved < self._width - len(self._live):
                    self._reserved += 1
                    break
                self._changed.wait()
        try:
            return self._spawn(lent=True)
        finally:
            with self._changed:
                self._reserved -= 1
                self._changed.notify()

    def release(self, worker: PooledWorker) -> None:
        """Return a lent worker, for the next job of the key."""
        with self._changed:
            self._idle.append(worker)
            self._changed.notify()

    def retire(self, worker: PooledWorker) -> None:
        """Kill a worker that failed a job, and spawn its replacement -- none once the set is
        closed, where a spawned orphan would have nothing to reap it."""
        worker.kill()
        with self._changed:
            self._live.discard(worker)
            if self._closed:
                return
        # Spawned on this thread, the one that saw the loss, as every spawn of the set is.
        self._spawn(lent=False)

    def close(self) -> None:
        """Kill every live worker, whether lent or idle, and close the set: an acquire waiting
        for a worker wakes and raises, and a retire afterwards replaces nothing."""
        with self._changed:
            self._closed = True
            live = list(self._live)
            self._live.clear()
            self._idle.clear()
            self._changed.notify_all()
        for worker in live:
            worker.kill()


class WorkerPool:
    """A run's pool of serve-mode workers, keyed by plugin-set key.

    An adapter builds the pool inside a song session, and the session's exit closes it: no
    worker outlives the run that owns it. The width, an int, names how many workers a key
    grows to: a key's first job starts one worker, on the job's thread, and a job that would
    wait for a busy key reserves the width's spare capacity and starts another on its own
    thread, so steady-state processes track demand instead of the width times the keys;
    amortization is per worker, and every worker of a key is bound to one target. Growth from
    any contender's thread is safe as built -- the parent's part of a spawn is a `Popen`, and
    the only fork, the watcher's, happens in the single-threaded child -- and a worker lost
    to a crash, a timeout, or a failed job is replaced on the thread that saw the loss. Job
    submission may come from any thread; a job that cannot be served at once waits for a
    worker of its key. One key names one plugin set and one target; a second target under the
    same key is refused as the bug it is.
    """

    def __init__(self, width: int = 1) -> None:
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError(f"the pool width must be an int of at least 1, got {width!r}")
        self._width = width
        self._pools: dict[str, _WorkerSet] = {}
        self._closed = False
        self._lock = threading.Lock()

    def acquire(self, target: WorkerTarget, key: str) -> PooledWorker:
        """Return a worker serving `key`, establishing its set on the calling thread.

        The first acquire of a key starts the target's first worker before it returns; later
        acquires grow that set only when they would otherwise wait. Raises ValueError for a
        target a child cannot import, for a key another target already serves -- one key is
        one plugin set and one target -- and WorkerCrashedError after `close`.
        """
        module, qualname = _target_address(target)
        set_key = f"{module}.{qualname}"
        with self._lock:
            if self._closed:
                raise WorkerCrashedError("the worker pool is closed")
            found = self._pools.get(key)
            if found is None:
                found = _WorkerSet(target, key, self._width)
                self._pools[key] = found
            elif found._serves != set_key:
                raise ValueError(
                    f"the key {key!r} is served by {found._serves}, not {set_key}; a pool key "
                    "names one plugin set and one target"
                )
        return found.acquire()

    def release(self, worker: PooledWorker) -> None:
        """Return a worker `acquire` lent."""
        owner = worker._owner
        if owner is not None:
            owner.release(worker)

    def run(self, target: WorkerTarget, key: str, job: JsonValue, watch: Watch | None) -> JsonValue:
        """Run one job on a worker serving `key`, and return its result.

        Holds the fresh path's contract, whatever happens behind it: the watch bounds every
        wait, and a worker that dies mid-job is replaced while its job re-runs once through
        the fresh one-shot path, whose result decides the job. A failure there is the render's
        own error, as a second failure must be. A job that passes its watch is not re-run --
        the watch is the diagnosis that the work itself is stuck -- but its worker is replaced.
        A job whose target raises is the render's own failure, reported as it is -- and its
        worker is retired all the same: a target that raised may leave poisoned in-process
        state, so a worker that failed a job is never re-lent, and every failed job costs one
        respawn. Anything else that unwinds the call mid-job -- a KeyboardInterrupt from the
        wait, an OSError writing the job -- kills the worker instead of lending a still-busy
        one out again, and its set replaces it, as a death does.
        """
        worker = self.acquire(target, key)
        retired = False
        try:
            try:
                return worker.run(job, watch)
            except _WorkerDiedError:
                found = worker._owner
                if found is not None:
                    found.retire(worker)
                retired = True
                return run_isolated(target, job, watch)
            except WorkerTimedOutError:
                found = worker._owner
                if found is not None:
                    found.retire(worker)
                retired = True
                raise
            except WorkerCrashedError:
                # The target failed on this worker. Expected domain errors pay the respawn
                # too: a failed instance is treated as poisoned, matching plugin-host
                # practice, so repeated failures never hide behind one broken carrier.
                found = worker._owner
                if found is not None:
                    found.retire(worker)
                retired = True
                raise
            except BaseException:
                found = worker._owner
                if found is not None:
                    found.retire(worker)
                retired = True
                raise
        finally:
            if not retired:
                self.release(worker)

    def close(self) -> None:
        """Terminate every worker the pool started, whether lent or idle. Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sets = list(self._pools.values())
            self._pools.clear()
        for found in sets:
            found.close()


def _start_watcher(lifeline: int) -> int:
    """Fork a process that kills this process group once the lifeline reaches EOF, which means
    poser has ended or closed it, and return its PID. Call only while single-threaded."""
    assert sys.platform != "win32"  # noqa: S101 - narrows the platform for type checkers.
    pid = os.fork()
    if pid == 0:
        try:
            # The watcher keeps the lifeline alone: a stdout it inherited would be a serve
            # worker's marker pipe, whose write end would outlive the worker's death and keep
            # the parent waiting for an EOF that never comes.
            with contextlib.suppress(OSError):
                os.close(1)
            os.read(lifeline, 1)
            os.killpg(0, signal.SIGKILL)
        finally:
            os._exit(0)
    os.close(lifeline)
    return pid


def _end_watcher(watcher: int) -> None:
    assert sys.platform != "win32"  # noqa: S101 - narrows the platform for type checkers.
    os.kill(watcher, signal.SIGKILL)
    os.waitpid(watcher, 0)


def child_main() -> None:
    """Run in the child: serve jobs on stdin, or call the target named on the command line and
    write its result.

    An exception propagates, so the child exits nonzero with the error as its last stderr line.
    The target's `report` appends one line per call to the progress file, in a single unbuffered
    write, so the parent never reads half a marker as a whole one. On macOS and Linux, the last
    argument is the lifeline. Before importing the target, while the
    worker is still single-threaded, it forks a watcher that keeps the lifeline and kills the
    group at EOF; the worker closes its own copy, so processes the target starts never hold it.
    After writing the result, the worker ends the watcher, so the EOF that follows leaves its
    helpers running. Any other exit leaves the watcher, which kills the group when `run_isolated`
    closes the lifeline. On Windows, the job `run_isolated` holds does this work, and there is no
    lifeline.

    With `--serve`, the child serves jobs until stdin closes instead of taking one: see
    `_serve`, which the pool's `PooledWorker` talks to.
    """
    if sys.argv[1] == SERVE_FLAG:
        _serve(sys.argv[2:])
        return
    if sys.platform == "win32":
        module_name, qualname, job_path, result_path, progress_path = sys.argv[1:]
        watcher = None
    else:
        module_name, qualname, job_path, result_path, progress_path, lifeline = sys.argv[1:]
        watcher = _start_watcher(int(lifeline))
    target = getattr(importlib.import_module(module_name), qualname)
    _run_job(target, Path(job_path), Path(result_path), Path(progress_path))
    if watcher is not None:
        _end_watcher(watcher)


def _serve(argv: list[str]) -> None:
    """Run in the serve child: read one job spec per line from stdin until it closes.

    The arguments name the target, and on macOS and Linux the lifeline, whose watcher forks
    before the target imports, while the child is still single-threaded. Each line is a JSON
    object with exactly `job_path`, `result_path`, and `progress_path`, the files of one job,
    as a one-shot worker's argv names them; `_serve_one` runs it and writes its result. For
    each job the child answers with one marker line on a channel of its own: `done` once the
    result file is complete, `error` when the target raised, whose traceback goes to the
    worker's stderr, where the parent words the failure from its last line, as it words a
    one-shot worker's. Stdout itself is not the channel: the child moves it to stderr before
    the first job, so what a plugin prints, and any helper it starts holding stdout, cannot
    corrupt a marker. A failed job does not end the worker; the loop serves the next line.
    When stdin closes the child ends its watcher and exits, leaving helpers the last plugin
    started running, as a one-shot worker's clean exit does; the pool normally kills the
    worker instead of waiting for this, and the watcher kills the group if poser ends first.
    On Windows, the pool's Job Object holds the child for its whole life, and there is no
    lifeline. Stdin is the UTF-8 `CHILD_CODE` left it: the specs the parent writes decode
    strictly, whatever the locale or `PYTHONIOENCODING` the child inherited.
    """
    if sys.platform == "win32":
        module_name, qualname = argv
        watcher = None
    else:
        module_name, qualname, lifeline = argv
        watcher = _start_watcher(int(lifeline))
    target = getattr(importlib.import_module(module_name), qualname)
    sys.stdout.flush()
    markers = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1, newline="")
    os.dup2(2, 1)  # Plugin stdout joins stderr; the duplicate keeps the markers' own channel.
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            markers.write("done\n" if _serve_one(target, line) else "error\n")
            markers.flush()
    finally:
        markers.close()
        if watcher is not None:
            _end_watcher(watcher)


def _serve_one(target: WorkerTarget, line: str) -> bool:
    """Read one job spec line, run the job, and write its result; return whether it wrote one.

    Every failure of the spec, the job's files, or the target prints like an escaped
    exception, so the parent's message is the last stderr line, as a one-shot worker's is.
    """
    try:
        return _serve_one_job(target, line)
    except Exception:  # noqa: BLE001 - every failure of the job is the marker's `error`.
        traceback.print_exc()
        sys.stderr.flush()
        return False


def _serve_one_job(target: WorkerTarget, line: str) -> bool:
    fields = job_fields(json.loads(line), SERVE_KEYS, "serve job spec")
    job_path, result_path, progress_path = (
        fields["job_path"],
        fields["result_path"],
        fields["progress_path"],
    )
    if not (
        isinstance(job_path, str)
        and isinstance(result_path, str)
        and isinstance(progress_path, str)
    ):
        raise MalformedJobError("serve job spec", line)
    _run_job(target, Path(job_path), Path(result_path), Path(progress_path))
    return True
