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
"""

import contextlib
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, TypeGuard

from poser.adapters.filesystem import FileScratch, native
from poser.adapters.windows_host import check_windows_host
from poser.core.jsonvalue import JsonValue, is_json_value, json_object
from poser.core.paths import child_cwd
from poser.core.ports import PREREQUISITES_URL, UnsupportedPlatformError
from poser.core.watching import Stopwatch, TimedOut, Watch, Watcher

# The worker writes its stderr as UTF-8, whatever the locale, UTF-8 mode, or PYTHONIOENCODING.
CHILD_CODE = (
    "import sys; sys.stderr.reconfigure(encoding='utf-8', errors='backslashreplace'); "
    "from poser.adapters.isolation import child_main; child_main()"
)
CREATE_SUSPENDED = 0x00000004
WAIT_SLICE_S = 0.1
PROGRESS_KEYS = {"phase", "done", "total"}


class Report(Protocol):
    """Reports a worker's progress: the phase it is in, and how much of that phase is done."""

    def __call__(self, phase: str, done: int = 0, total: int | None = None) -> None: ...


Target = Callable[[JsonValue, Report], JsonValue]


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


def run_isolated(target: Target, job: JsonValue, watch: Watch | None) -> JsonValue:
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
    module = getattr(target, "__module__", None)
    qualname = getattr(target, "__qualname__", None)
    if not (isinstance(module, str) and isinstance(qualname, str)):
        raise ValueError(f"a child process cannot import {target!r}")  # noqa: TRY004
    if module == "__main__":
        raise ValueError(f"a child process cannot import {qualname} from __main__")
    if "." in qualname or "<" in qualname:
        raise ValueError(f"a child process cannot import {module}.{qualname}")

    # A helper the worker left running may still hold stderr.txt, so cleanup makes one attempt
    # instead of waiting for it; a held directory is left and reported.
    with FileScratch(native(), patient=False).directory() as directory:
        job_path = Path(directory) / "job.json"
        result_path = Path(directory) / "result.json"
        progress_path = Path(directory) / "progress.jsonl"
        stderr_path = Path(directory) / "stderr.txt"
        job_path.write_text(json.dumps(job, allow_nan=False), encoding="utf-8", newline="\n")
        progress_path.write_bytes(b"")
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
        progress = None if watch is None else _Progress(progress_path, watch)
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


def _malformed(what: str) -> WorkerCrashedError:
    return WorkerCrashedError(f"worker reported malformed progress: {what}")


class _Progress:
    """The parent's view of one worker's progress: its markers so far, applied to its watch.

    Built just before the worker is spawned, which is when its watched time starts.
    """

    def __init__(self, path: Path, watch: Watch) -> None:
        self._path = path
        self._offset = 0
        self._stopwatch = Stopwatch(time.monotonic())
        self._watcher = Watcher(watch, 0.0)

    def _take(self, watched: float) -> None:
        """Give the watcher the file's new complete lines, as markers observed at `watched`. A
        trailing line without its newline waits for the next read."""
        with self._path.open("rb") as file:
            file.seek(self._offset)
            new = file.read()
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


def _start_watcher(lifeline: int) -> int:
    """Fork a process that kills this process group once the lifeline reaches EOF, which means
    poser has ended or closed it, and return its PID. Call only while single-threaded."""
    assert sys.platform != "win32"  # noqa: S101 - narrows the platform for type checkers.
    pid = os.fork()
    if pid == 0:
        try:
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
    """Run in the child: call the target named on the command line and write its result.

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
    """
    if sys.platform == "win32":
        module_name, qualname, job_path, result_path, progress_path = sys.argv[1:]
        watcher = None
    else:
        module_name, qualname, job_path, result_path, progress_path, lifeline = sys.argv[1:]
        watcher = _start_watcher(int(lifeline))
    target = getattr(importlib.import_module(module_name), qualname)
    with Path(progress_path).open("ab", buffering=0) as progress:

        def report(phase: str, done: int = 0, total: int | None = None) -> None:
            marker = {"phase": phase, "done": done, "total": total}
            progress.write(json.dumps(marker).encode("utf-8") + b"\n")

        result = target(json.loads(Path(job_path).read_text(encoding="utf-8")), report)
    Path(result_path).write_text(
        json.dumps(result, allow_nan=False), encoding="utf-8", newline="\n"
    )
    if watcher is not None:
        _end_watcher(watcher)
