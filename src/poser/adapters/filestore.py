"""The render store on the filesystem: one directory per song, units and records kept by key.

A song's directory is `<renders dir>/<song id>`, and it holds:

- `.lock`, held for a whole run;
- `objects/<key>/`, one render unit: `meta.json`, listing each stem's status and peak, and the
  stems `0<stem>`, `1<stem>`, ..., one per node of the unit in the unit's node order;
- `records/<key>/`, the records of complete analyses, each addressed by the digest of what the
  record holds: `song<record>`, `report.json`, `audio/mix<stem>`, and `images/`; all but the
  newest `keep_records` of them are deleted only at `prune_records`' direction, oldest first
  by directory mtime with the key as tie-break, never the `latest` target, a draft, or
  `history/`;
- `history/<n>/`, records of poser versions before records were keyed by content, kept as they
  are and never written again;
- `latest`, a directory link to the current record, present only while a complete analysis is
  the song's newest.

A unit or record is written in a `.tmp-<random>` directory beside its final place and renamed
into place when complete, so a reader sees each complete or not at all. Bytes under a key never
change: publishing identical bytes again is a no-op, and publishing different bytes raises, so
an analysis whose inputs are unchanged cannot corrupt its record. An incomplete analysis
publishes nothing: its report is left in a `.tmp-records-<key>` draft, which the next analysis's
`sweep` deletes along with the drafts an interrupted run left. `latest` is a link made at a draft
name and renamed into place: on POSIX the rename replaces the old link in one step, so whenever
it exists it leads to a complete record, and on Windows, whose renames never replace, the old
link is removed first and the brief gap is accepted. With a run's plan keys, `sweep` also
collects `objects/<key>/` directories that no keyed
record's report names and no plan key names: liveness is the keyed records' unit keys together
with the plan's keys, so a stem keeps as long as any record names it, and `history/`, which
holds no keyed records, is never read or pruned for, so its stems may dangle. The store upholds
that law itself: `remove_unit` refuses a unit a keyed record's report names -- every unit while
a report cannot be read -- naming the key, so no caller can dangle a record's stems. What a
report's fields mean, down to their names, is `poser.core.report`'s reader; the store parses no
report field of its own. Node names never appear in a path. Locking, syncing, links, writing
files, and renaming and removing entries go through the `FileSystem` facility the store is built
with, and every walk of the store enters no link.

Every run takes the lock, so every song directory that holds anything holds `.lock`, and
`song` refuses an id whose directory would be inside another song's, or hold one. `lock` checks
again before it creates a song's `.lock`, holding `.songs.lock` in the renders directory while
it does, so two handles taken before either locked cannot nest. Links under the renders directory
are followed as the filesystem follows them, and `protected_roots` names where they lead.
"""

import json
import os
import re
import tempfile
from collections.abc import Callable, Collection, Generator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path, PurePath

from poser.adapters.filesystem import FileSystem, native, write_text_file
from poser.adapters.loading import refuse_options
from poser.core.jsonvalue import JsonValue, json_object
from poser.core.names import Identifier, SongId, Suffix, is_inner_relative
from poser.core.paths import PathLimit, is_link, walk
from poser.core.ports import AdapterContext, SongBusyError, StemMeta
from poser.core.report import RecordReport, record_report
from poser.core.song import is_number
from poser.core.statuses import StemStatus

LOCK_NAME = ".lock"
SONGS_LOCK_NAME = ".songs.lock"  # The leading dot keeps it apart from every song's directory.
OBJECTS_DIR = "objects"
HISTORY_DIR = "history"
RECORDS_DIR = "records"
LATEST_NAME = "latest"
META_NAME = "meta.json"
REPORT_FILE = "report.json"
SONG_NAME = "song"
DRAFT_PREFIX = ".tmp-"
# An incomplete analysis's draft, named for the record it would have completed; the leading
# `.tmp-` puts it in the sweeper's reach.
RECORD_DRAFT_PREFIX = f"{DRAFT_PREFIX}records-"
PREVIEWS_DIR = ".sound-previews"  # The leading dot keeps it apart from every song's directory.

KEY_LENGTH = 64
_KEY = re.compile(rf"[0-9a-f]{{{KEY_LENGTH}}}")
SHORTEN_SONG = "move the studio or the song to a shorter path"
# The deepest directory a song's store makes, relative to the song's directory: an incomplete
# analysis's record draft, which holds `report.json` and the song file. `song` checks the
# deepest directory and its files against the path limit before any work, and each draft checks
# every path it names, both in the draft and as published.
DEEPEST_DIRECTORY = PurePath(RECORDS_DIR, f"{RECORD_DRAFT_PREFIX}{'0' * KEY_LENGTH}")

GUIDE = """\
## Where results are kept

Each song's results are under `renders/<song path>/`, such as `renders/songs/demo.yaml/` for
`songs/demo.yaml`:

- `latest`: a link to the current record, present only while the newest complete analysis is
  this song's. The mix is `latest/audio/mix{stem}`, and the images are in `latest/images/`. On
  Windows, `latest` is a directory junction, which holds an absolute path: after the studio
  moves, a song's `latest` leads to the old location until the song renders or analyzes again.
- `records/<key>/`: one record per complete analysis, addressed by a digest of the analysis
  definition — the adapters' names and the versions of the libraries they measure and draw
  with, so an upgrade stops every old key matching and each song re-analyzes once — the mix
  key, and the song snapshot the record holds — so a comment-only edit or a renamed song file
  is a new record, and re-analyzing unchanged inputs relinks `latest` to the record it names
  and writes nothing. A record holds the song as analyzed (`song` with the
  record's suffix, such as `song.yaml`), `report.json`, the mix in `audio/`, and an image per
  node and one for the mix in `images/`. Paths in a report are relative to the record's
  directory. Publishing refuses different bytes under a key and names the file that disagreed;
  `report.json` and the mix audio are compared, the images are not — the renderer is
  deterministic, and the key covers their inputs. A directory whose report cannot be read as
  JSON, or whose report names another key, is not a record: the next publish swaps it out, so
  a damaged record heals, and the refusal stays loud only where a readable record at its own
  key disagrees — nondeterminism or tampering, which a changed analysis cannot disguise, for
  it addresses a new record. An analysis that cannot complete leaves its
  report in a `.tmp-records-<key>` draft, which the next analysis sweeps; a key address holds
  exactly one complete record. A record pins the stems it analyzed: they keep as long as the
  record does, and poser deletes records only at `prune-records`' direction or an operator's
  hand: both leave whole, content-addressed, re-publishable records behind, and the stems a
  deleted record pinned are collected by the next store-changing run's walk.
- `history/<n>/`: records of poser versions before records were addressed by content. poser
  keeps them as they are: it never writes there again, and never prunes them.
- `objects/`: rendered stems, one directory per render unit, named by a digest of everything
  the unit's render reads. A later render reuses a unit whose digest is unchanged, and refuses
  different bytes under an existing one. poser owns this directory: it does not notice a stem
  edited in place, and `render-song --force` renders every unit again. A run that changes the
  store also collects every object that no keyed record's report names and no current plan's
  keys name: the live set is the records' unit keys together with the plan's keys, never the
  plan alone, so the stems a fresh render published survive their own run's walk, and keep
  only while a record or the newest store-changing plan still names them — analysis pins them
  for good once its record publishes, but an edit that renders again before analyzing stops
  naming them, and they are collected. A stem that was ever analyzed keeps until its record is
  deleted — `prune-records` keeps the newest `[store] keep_records` of them, ordered by
  directory mtime with the key as tie-break, never the `latest` target, a draft, or
  `history/`; relinking `latest` to a record, as a re-analysis of unchanged inputs does, and
  healing a record, which rewrites its directory, reset its mtime, so such a record counts as
  newly written, and a backup restore can scramble the order, after which prune
  keeps a newest-N set by whatever order it reads. poser has no other way to delete a record.
  A record whose report cannot be read pins every object until the record is
  repaired — a damaged one heals when the next analysis publishes its key again — and a
  forced render that fails deletes only units no keyed record pins, so a
  record's stems never dangle. The frozen `history/` records are never consulted: a stem only
  a legacy record used may be collected while the record keeps its own mix audio, which is
  embedded in it.
"""


def _sync_tree(fs: FileSystem, directory: Path) -> None:
    """Flush every file and directory under `directory`, and `directory` itself, to disk, so a
    rename publishes complete contents."""
    for path in walk(directory):
        if not is_link(path) and (path.is_file() or path.is_dir()):
            fs.sync(path)
    fs.sync(directory)


def _discard(fs: FileSystem, directory: Path) -> None:
    """Delete `directory` if it exists, leaving whatever cannot be deleted for `sweep`."""
    with suppress(OSError):
        fs.remove_tree(directory)


def _remove_tree(fs: FileSystem, directory: Path) -> None:
    """Delete `directory`, first renaming it to a draft name, so it is whole or gone under its
    own name and an interrupted deletion leaves only a draft for `sweep`."""
    doomed = directory.parent / f"{DRAFT_PREFIX}{os.urandom(8).hex()}"
    try:
        fs.rename_directory(directory, doomed)
    except FileNotFoundError:
        return
    _discard(fs, doomed)


def _draft_dir(parent: Path) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    draft = Path(tempfile.mkdtemp(dir=parent, prefix=DRAFT_PREFIX))
    # mkdtemp creates the directory owner-only; give it the usual umask-based mode.
    umask = os.umask(0)
    os.umask(umask)
    draft.chmod(0o777 & ~umask)
    return draft


def _check_key(key: str) -> None:
    if not (isinstance(key, str) and _KEY.fullmatch(key)):
        raise ValueError(f"a key must be {KEY_LENGTH} lowercase hex digits, got {key!r}")


def _is_stem(inner: PurePath) -> bool:
    """Whether a unit file is a stem: every file of a unit but its `meta.json` is compared."""
    return inner != PurePath(META_NAME)


def _is_compared_record_file(inner: PurePath) -> bool:
    """Whether a record file's bytes are compared when the record's key is already published.

    A record's `report.json` and mix audio are compared; the images are not — a named checked
    rule, since the renderer is deterministic and the key covers their inputs.
    """
    return inner == PurePath(REPORT_FILE) or (len(inner.parts) > 1 and inner.parts[0] == "audio")


def _differing_file(left: Path, right: Path, compared: Callable[[PurePath], bool]) -> str | None:
    """Return the relative path of the first compared file whose bytes differ between the two
    directories, counting a file one side lacks, or None when every compared file is identical.
    """
    names = {
        path.relative_to(root).as_posix()
        for root in (left, right)
        for path in walk(root)
        if path.is_file()
    }
    for name in sorted(names):
        if not compared(PurePath(name)):
            continue
        written, stored = left / name, right / name
        if (
            not written.is_file()
            or not stored.is_file()
            or written.read_bytes() != stored.read_bytes()
        ):
            return name
    return None


def _record_report(directory: Path) -> RecordReport | None:
    """A directory's report through the core reader, or None when its bytes cannot be read as
    one."""
    try:
        return record_report((directory / REPORT_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None


def _names_the_record(stored: Path, fresh: Path) -> bool:
    """Whether `stored` holds the record the `fresh` draft publishes at its address: a report
    that reads and names that address's key and, when the draft carries a report, its song
    digest -- the one that digests into the key, both as the core reader reads them. A report
    that lies about either is damaged, not a different analysis, and its directory swaps out; a
    whole report whose measured bytes differ under the same identity is compared and refused,
    as every byte under a key is.
    """
    stored_report = _record_report(stored)
    if stored_report is None or stored_report.record_key != stored.name:
        return False
    fresh_report = _record_report(fresh)
    return fresh_report is None or stored_report.song_sha256 == fresh_report.song_sha256


def _keyed_records(records: Path) -> list[Path]:
    """The keyed record directories under a song's `records` directory, sorted by key: no
    draft, no link, nothing that is not a key-named directory."""
    if not records.is_dir():
        return []
    return sorted(
        (
            entry
            for entry in records.iterdir()
            if not entry.name.startswith(DRAFT_PREFIX)
            and _KEY.fullmatch(entry.name)
            and not is_link(entry)
            and entry.is_dir()
        ),
        key=lambda entry: entry.name,
    )


def _inside_another_song(renders_dir: Path, song_id: SongId) -> str | None:
    """Return why a song's directory is inside another song's, or None."""
    parts = song_id.split("/")
    for depth in range(1, len(parts)):
        if (renders_dir.joinpath(*parts[:depth]) / LOCK_NAME).exists():
            return (
                f"song {song_id!r} would be inside the directory of the song "
                f"{'/'.join(parts[:depth])!r}"
            )
    return None


def _holding_another_song(song_id: SongId) -> str:
    return f"song {song_id!r} would hold other songs' directories"


def _is_unit_timing(value: object) -> bool:
    """Return whether the value is the optional `timing` object of a unit's `meta.json`: finite
    `seconds` and `audio_seconds`, and nothing else."""
    timing = json_object(value)
    if timing is None or set(timing) != {"seconds", "audio_seconds"}:
        return False
    return is_number(timing["seconds"]) and is_number(timing["audio_seconds"])


def _parse_meta(text: str) -> tuple[StemMeta, ...] | None:
    """Return the stems a unit's `meta.json` lists, or None if it is not a unit's metadata."""
    try:
        fields = json_object(json.loads(text))
    except ValueError:
        return None
    if fields is None or "stems" not in fields or not isinstance(fields["stems"], list):
        return None
    if not set(fields) <= {"stems", "timing"}:
        return None
    if "timing" in fields and not _is_unit_timing(fields["timing"]):
        return None
    stems: list[StemMeta] = []
    for entry in fields["stems"]:
        stem = json_object(entry)
        if stem is None or set(stem) != {"status", "peak_dbfs"}:
            return None
        status, peak = stem["status"], stem["peak_dbfs"]
        if not (isinstance(status, str) and status in StemStatus and is_number(peak)):
            return None
        stems.append(StemMeta(StemStatus(status), float(peak)))
    return tuple(stems) or None


class FileStoredUnit:
    """A published unit's directory."""

    def __init__(self, directory: Path, stem_suffix: Suffix, stems: tuple[StemMeta, ...]) -> None:
        self._directory = directory
        self._stem_suffix = stem_suffix
        self._stems = stems

    def stem_path(self, index: int) -> Path:
        if not 0 <= index < len(self._stems):
            raise IndexError(f"the unit has {len(self._stems)} stems, not one at {index}")
        return self._directory / f"{index}{self._stem_suffix}"

    def stems(self) -> tuple[StemMeta, ...]:
        return self._stems


class FileUnitDraft:
    """A unit being written in its draft directory, which publishes as `published`."""

    def __init__(
        self, directory: Path, stem_suffix: Suffix, published: Path, limit: PathLimit
    ) -> None:
        self.directory = directory
        self._stem_suffix = stem_suffix
        self._published = published
        self._limit = limit
        self.described: dict[int, StemMeta] = {}
        self.timing: tuple[float, float] | None = None

    def stem_path(self, index: int) -> Path:
        """The draft path of stem `index`. Raises ValueError when the stem's path, in the draft or
        as published, would pass the system's path limit."""
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"a stem index must be a non-negative integer, got {index!r}")
        name = f"{index}{self._stem_suffix}"
        for directory in (self.directory, self._published):
            if problem := self._limit.problem(directory, name, SHORTEN_SONG):
                raise ValueError(f"stem {index} cannot be kept: {problem}")
        return self.directory / name

    def describe(self, index: int, status: StemStatus, peak_dbfs: float) -> None:
        self.described[index] = StemMeta(status, peak_dbfs)

    def time(self, seconds: float, audio_seconds: float) -> None:
        for owner, value in (("seconds", seconds), ("audio_seconds", audio_seconds)):
            if not is_number(value) or value < 0.0:
                raise ValueError(
                    f"a unit timing's {owner} must be a finite number of seconds, got {value!r}"
                )
        self.timing = (float(seconds), float(audio_seconds))

    def meta_text(self) -> str:
        """Return `meta.json`'s text. Raises ValueError unless every index from 0 up has been
        described and written, and no other."""
        count = len(self.described)
        if count == 0 or set(self.described) != set(range(count)):
            raise ValueError(
                f"a unit must describe its stems from 0 up, got {sorted(self.described)}"
            )
        missing = [i for i in range(count) if not self.stem_path(i).is_file()]
        if missing:
            raise ValueError(f"the unit's draft has no stem at {missing}")
        stems = [
            {"status": str(meta.status), "peak_dbfs": meta.peak_dbfs}
            for _, meta in sorted(self.described.items())
        ]
        if self.timing is not None:
            seconds, audio_seconds = self.timing
            meta = {"stems": stems, "timing": {"seconds": seconds, "audio_seconds": audio_seconds}}
        else:
            meta = {"stems": stems}
        return json.dumps(meta, allow_nan=False) + "\n"


class FileRecordDraft:
    """A record being written in its draft directory, which publishes as `published`."""

    def __init__(self, directory: Path, published: Path, limit: PathLimit) -> None:
        self.directory = directory
        self._published = published
        self._limit = limit

    def path(self, relative: str) -> Path:
        # The platform's rules, so on Windows a backslash or a drive cannot leave the record.
        inner = PurePath(relative)
        if not is_inner_relative(inner):
            raise ValueError(f"a record path must stay inside the record, got {relative!r}")
        for root in (self.directory, self._published):
            kept = root.joinpath(*inner.parts)
            if problem := self._limit.problem(kept.parent, kept.name, SHORTEN_SONG):
                raise ValueError(f"the record's {inner.as_posix()} cannot be kept: {problem}")
        path = self.directory.joinpath(*inner.parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def relative(self, path: Path) -> str:
        return path.relative_to(self.directory).as_posix()


class FileSongStore:
    """Everything kept for one song, in its own directory."""

    def __init__(
        self, renders_dir: Path, song_id: SongId, stem_suffix: Suffix, fs: FileSystem
    ) -> None:
        self._renders_dir = renders_dir
        self._song_id = song_id
        self._directory = renders_dir / song_id
        self._stem_suffix = stem_suffix
        self._fs = fs
        self._nesting_ok = False

    @contextmanager
    def lock(self) -> Generator[None]:
        """Hold a song's lock for a run, or raise SongBusyError at once if another run holds it.

        Two runs on one song would publish over each other's units and number the same record.
        The lock ends when the run's process does, however it ends, so the lock file left on disk
        means nothing by itself.
        """
        self._renders_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as held:
            # The song's `.lock` is created while `.songs.lock` is held, as `_check_nesting`
            # needs. Its lock never waits, so taking it here cannot deadlock.
            with self._fs.lock(self._renders_dir / SONGS_LOCK_NAME, wait=True):
                self._check_nesting()
                self._directory.mkdir(parents=True, exist_ok=True)
                try:
                    held.enter_context(self._fs.lock(self._directory / LOCK_NAME, wait=False))
                except BlockingIOError as error:
                    raise SongBusyError(
                        f"another render-song or analyze-song is running on {self._directory.name}"
                    ) from error
            yield

    def _check_nesting(self) -> None:
        """Raise ValueError if another song's directory took this one's place since `song`.

        Once a song's `.lock` exists, no song can lock inside or around it, so only a song
        without one is searched for another song's `.lock` below it. A negative result holds for
        the store's lifetime, so one run walks its directory once.
        """
        if self._nesting_ok:
            return
        if problem := _inside_another_song(self._renders_dir, self._song_id):
            raise ValueError(problem)
        if (self._directory / LOCK_NAME).exists() or not self._directory.is_dir():
            return
        if any(path.name == LOCK_NAME for path in walk(self._directory)):
            raise ValueError(_holding_another_song(self._song_id))
        self._nesting_ok = True

    def sweep(self, plan_keys: Collection[str] | None = None) -> None:
        """Delete the drafts an interrupted run left; with the caller's plan keys, also collect
        every published object outside GC's live set, as the module docstring's liveness account
        has it.

        The caller holds the lock. Concurrent unit renders add no locking here: units publish to
        distinct `objects/<key>/` directories (write-temp, then rename), and the immutability
        refusal keeps a key two units share idempotent for identical bytes and loud for
        different ones — a bug, not a race to absorb. Both sweeps run inside the song lock after
        every unit of the run has joined, so no unit's draft is in flight while this walks.
        """
        for parent in (
            self._directory / OBJECTS_DIR,
            self._directory / HISTORY_DIR,
            self._directory / RECORDS_DIR,
        ):
            if parent.is_dir():
                for entry in parent.iterdir():
                    if entry.name.startswith(DRAFT_PREFIX):
                        _discard(self._fs, entry)
        if self._directory.is_dir():
            # Earlier versions built `latest` at a draft name; an interruption could leave one.
            for entry in self._directory.glob(f"{LATEST_NAME}{DRAFT_PREFIX}*"):
                if is_link(entry):
                    self._fs.remove_link(entry)
        if plan_keys is not None:
            self._collect(plan_keys)

    def _collect(self, plan_keys: Collection[str]) -> None:
        """Delete every `objects/<key>/` directory that is no plan key and no keyed record's
        unit key, leaving drafts and anything else the store does not own alone. An interrupted
        deletion leaves a draft for the next sweep, as any removal here does."""
        objects = self._directory / OBJECTS_DIR
        if not objects.is_dir():
            return
        recorded = self._recorded_unit_keys()
        if recorded is None:
            return
        live = recorded | set(plan_keys)
        for entry in objects.iterdir():
            if entry.name in live or not _KEY.fullmatch(entry.name):
                continue
            if is_link(entry) or not entry.is_dir():
                continue
            _remove_tree(self._fs, entry)

    def _recorded_unit_keys(self) -> set[str] | None:
        """Every unit key a keyed record's report names, as the core reader reads its nodes.

        None when a record's report cannot be read, so the caller collects nothing rather than
        risk deleting a stem a record names, and `remove_unit` refuses every key. Record drafts
        hold no published report and name nothing.
        """
        records = self._directory / RECORDS_DIR
        if not records.is_dir():
            return set()
        keys: set[str] = set()
        for entry in sorted(records.iterdir()):
            if (
                entry.name.startswith(DRAFT_PREFIX)
                or not _KEY.fullmatch(entry.name)
                or not entry.is_dir()
            ):
                continue
            report = _record_report(entry)
            if report is None or report.unit_keys is None:
                return None
            keys |= report.unit_keys
        return keys

    def find(self, key: str) -> FileStoredUnit | None:
        _check_key(key)
        directory = self._directory / OBJECTS_DIR / key
        try:
            text = (directory / META_NAME).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None
        stems = _parse_meta(text)
        if stems is None:
            return None
        names = {f"{index}{self._stem_suffix}" for index in range(len(stems))}
        held = {entry.name for entry in directory.iterdir() if entry.name != META_NAME}
        if held != names:
            return None
        return FileStoredUnit(directory, self._stem_suffix, stems)

    @contextmanager
    def write_unit(self, key: str) -> Generator[FileUnitDraft]:
        _check_key(key)
        objects = self._directory / OBJECTS_DIR
        draft = FileUnitDraft(
            _draft_dir(objects), self._stem_suffix, objects / key, self._fs.path_limit()
        )
        try:
            yield draft
            write_text_file(self._fs, draft.directory / META_NAME, draft.meta_text())
            _sync_tree(self._fs, draft.directory)
            self._publish(draft.directory, objects / key)
        finally:
            _discard(self._fs, draft.directory)

    def _publish(self, draft: Path, target: Path) -> None:
        """Rename the draft to `target`. Bytes under a key never change: a complete unit already
        there is kept when every stem is byte-identical and refused otherwise, and anything that
        is not a complete unit is swapped out, so a damaged object heals."""
        try:
            self._fs.rename_directory(draft, target)
        except FileExistsError:
            pass
        else:
            self._fs.sync(target.parent)
            return
        if self.find(target.name) is None:
            self._swap_out(draft, target)
            return
        disagreement = _differing_file(draft, target, _is_stem)
        if disagreement is not None:
            raise ValueError(
                f"unit {target.name} is already published with different bytes: "
                f"{disagreement} disagrees"
            )

    def _swap_out(self, draft: Path, target: Path) -> None:
        """Move what is at `target` aside and rename the draft into its place."""
        old = target.parent / f"{DRAFT_PREFIX}{os.urandom(8).hex()}"
        self._fs.rename_directory(target, old)
        try:
            self._fs.rename_directory(draft, target)
        finally:
            _discard(self._fs, old)
            self._fs.sync(target.parent)

    def remove_unit(self, key: str) -> None:
        """Delete the published unit with this key, unless the store's liveness law keeps it: a
        unit a keyed record's report names -- every unit while a report cannot be read -- raises
        ValueError naming the key, so a caller cannot dangle a record's stems."""
        _check_key(key)
        pinned = self._recorded_unit_keys()
        if pinned is None or key in pinned:
            raise ValueError(f"unit {key} is pinned by a keyed record and cannot be removed")
        _remove_tree(self._fs, self._directory / OBJECTS_DIR / key)

    @contextmanager
    def write_record(
        self, song_text: str, suffix: Suffix, *, record_key: str, latest: bool
    ) -> Generator[FileRecordDraft]:
        """Write the record addressed by `record_key`.

        With `latest`, the record publishes at its key address and becomes the current record;
        without, the analysis could not complete, so the report stays in a
        `.tmp-records-<key>` draft for the next analysis to sweep, and no key address is written.
        Either way `latest` is removed before the record is finished, so whenever it exists it
        leads to a complete record.
        """
        _check_key(record_key)
        records = self._directory / RECORDS_DIR
        records.mkdir(parents=True, exist_ok=True)
        draft = FileRecordDraft(_draft_dir(records), records / record_key, self._fs.path_limit())
        kept = False
        try:
            write_text_file(self._fs, draft.path(f"{SONG_NAME}{suffix}"), song_text)
            yield draft
            _sync_tree(self._fs, draft.directory)
            self.clear_latest()
            if latest:
                self._publish_record(draft.directory, records / record_key)
                self._point_latest(f"{RECORDS_DIR}/{record_key}")
            else:
                self._leave_draft(draft.directory, records / f"{RECORD_DRAFT_PREFIX}{record_key}")
                kept = True
        finally:
            if not kept:
                _discard(self._fs, draft.directory)

    def _publish_record(self, draft: Path, target: Path) -> None:
        """Rename the draft to `target`. Bytes under a key never change: a record already there
        is kept when its compared files are byte-identical and refused otherwise, and anything
        that is not a record is swapped out, so a damaged directory heals."""
        try:
            self._fs.rename_directory(draft, target)
        except FileExistsError:
            pass
        else:
            self._fs.sync(target.parent)
            return
        if not _names_the_record(target, draft):
            self._swap_out(draft, target)
            return
        disagreement = _differing_file(draft, target, _is_compared_record_file)
        if disagreement is not None:
            raise ValueError(
                f"record {target.name} is already published with different bytes: "
                f"{disagreement} disagrees"
            )

    def _leave_draft(self, draft: Path, named: Path) -> None:
        """Leave the draft under the record draft's name. When another draft holds it, the
        draft stays under its unique name, which the sweep takes too."""
        with suppress(OSError):
            self._fs.rename_directory(draft, named)
            self._fs.sync(named.parent)

    def _point_latest(self, target: str) -> None:
        """Make `latest` a link to `target`, relative to the song's directory, replacing anything
        at `latest`.

        The link is made at a draft name and renamed into place: a POSIX rename replaces the
        old link in one step, so `latest` leads to a complete record at every instant and
        today's remove-then-create gap is gone; a Windows rename never replaces, so the old
        link goes first and the brief gap stays, accepted. An interruption leaves only a
        `latest.tmp-` draft, which the sweep takes.
        """
        draft = self._directory / f"{LATEST_NAME}{DRAFT_PREFIX}{os.urandom(8).hex()}"
        self._fs.make_link(draft, target)
        try:
            self._fs.rename_directory(draft, self._directory / LATEST_NAME)
        except FileExistsError:
            # A Windows rename never replaces, so whatever is at `latest` goes first.
            self.clear_latest()
            self._fs.rename_directory(draft, self._directory / LATEST_NAME)

    def record_path(self, record_key: str) -> Path:
        _check_key(record_key)
        return self._directory / RECORDS_DIR / record_key

    def record_keys(self) -> tuple[str, ...]:
        """The published keyed records' keys, sorted. Drafts are none of them."""
        return tuple(entry.name for entry in _keyed_records(self._directory / RECORDS_DIR))

    def latest_key(self) -> str | None:
        """The record key the `latest` link resolves to, or None when there is no latest record.

        The store reads its own link, so the core never parses one: it follows the link the
        one way poser follows links, `resolve()`, and the key is the resolved record
        directory's final entry. A link whose target names no key is none; `clear_latest`
        removes it.
        """
        link = self._directory / LATEST_NAME
        if not is_link(link):
            return None
        name = link.resolve().name
        return name if _KEY.fullmatch(name) else None

    def point_latest(self, record_key: str) -> None:
        _check_key(record_key)
        # The record `latest` names is the newest, so it is the last the prune deletes and the one
        # a run with no `latest` compares with.
        os.utime(self._directory / RECORDS_DIR / record_key)
        self._point_latest(f"{RECORDS_DIR}/{record_key}")

    def clear_latest(self) -> None:
        link = self._directory / LATEST_NAME
        if is_link(link):
            self._fs.remove_link(link)
        elif link.is_file():
            self._fs.remove_file(link)
        elif link.is_dir():
            self._fs.remove_tree(link)  # Anything at `latest` that is not the link is removed.

    def prune_records(self, keep: int, protected: str | None = None) -> list[str]:
        """Delete all but the newest `keep` keyed records, oldest first, and return their keys.

        Records are ordered by their directory's mtime with the key as the tie-break, the
        recency order: a keyed record's contents are written once, and its mtime moves when
        the record is published and whenever `latest` is pointed at it, so the record `latest`
        names is the newest. Healing a damaged record rewrites its directory (swap-out), so a
        healed record counts as newly written, and a backup restore can scramble the order
        entirely, after which the order is arbitrary but every deleted record is still whole
        and re-publishable. `protected`
        names a key that survives even when oldest, normally the current `latest` target, and
        is not counted in `keep`; drafts and legacy `history/` are never touched, and no
        record carries a timestamp of its own -- no key or record content changes. A pruned
        record's stems keep until no record names them and the next store-changing walk
        collects them. Raises ValueError for a `keep` below one. The caller holds the lock.
        """
        if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
            raise ValueError(f"keep must be a whole number of at least one, got {keep!r}")
        if protected is not None:
            _check_key(protected)
        ordered = self._records_oldest_first()
        doomed = [key for key in ordered[: max(len(ordered) - keep, 0)] if key != protected]
        for key in doomed:
            _remove_tree(self._fs, self._directory / RECORDS_DIR / key)
        return doomed

    def newest_record_key(self) -> str | None:
        """The key of the most recent keyed record -- the last one published or pointed at by
        `latest` -- ordered as `prune_records` orders them, or None when the song holds none."""
        ordered = self._records_oldest_first()
        return ordered[-1] if ordered else None

    def _records_oldest_first(self) -> list[str]:
        """The keyed records' keys by their directory's mtime, the key breaking ties."""
        records = _keyed_records(self._directory / RECORDS_DIR)
        return [
            name for _, name in sorted((entry.stat().st_mtime_ns, entry.name) for entry in records)
        ]


class FileRenderStore:
    """Songs' results and saved sounds' previews under one renders directory."""

    def __init__(self, renders_dir: Path, stem_suffix: Suffix, fs: FileSystem) -> None:
        self._renders_dir = renders_dir
        self._stem_suffix = stem_suffix
        self._fs = fs

    @property
    def stem_suffix(self) -> Suffix:
        return self._stem_suffix

    @property
    def guide(self) -> str:
        return GUIDE.format(stem=self._stem_suffix)

    def protected_roots(self) -> tuple[Path, ...]:
        """The resolved renders directory, then the resolved target of each link the store can
        reach that leads outside every root found so far.

        The store writes through a link a user puts under the renders directory, so its target
        is protected too, and so are the targets of links under that target. A `latest` junction
        from before the studio moved leads to the old location, which is protected as well. The
        walk enters no link, so it reads each place once.
        """
        roots = [self._renders_dir.resolve()]
        pending = [roots[0]]
        while pending:
            for path in walk(pending.pop()):
                if not is_link(path):
                    continue
                target = path.resolve()
                if not any(target.is_relative_to(root) for root in roots):
                    roots.append(target)
                    pending.append(target)
        return tuple(roots)

    def song(self, song_id: SongId) -> FileSongStore:
        parts = SongId(song_id).split("/")
        if parts[0].startswith("."):
            raise ValueError(f"song {song_id!r}: names starting with '.' are the store's own")
        if problem := _inside_another_song(self._renders_dir, song_id):
            raise ValueError(problem)
        directory = self._renders_dir / song_id
        limit = self._fs.path_limit()
        for name in (META_NAME, f"0{self._stem_suffix}"):
            if problem := limit.problem(directory / DEEPEST_DIRECTORY, name, SHORTEN_SONG):
                raise ValueError(f"song {song_id!r} cannot keep its results: {problem}")
        if directory.is_dir() and not (directory / LOCK_NAME).exists() and any(directory.iterdir()):
            raise ValueError(_holding_another_song(song_id))
        return FileSongStore(self._renders_dir, song_id, self._stem_suffix, self._fs)

    def preview_path(self, instrument: Identifier, name: Identifier) -> Path:
        directory = self._renders_dir / PREVIEWS_DIR / instrument
        file_name = f"{name}{self._stem_suffix}"
        shorten = "move the studio to a shorter path"
        if problem := self._fs.path_limit().problem(directory, file_name, shorten):
            raise ValueError(f"the preview of {instrument}:{name} cannot be kept: {problem}")
        directory.mkdir(parents=True, exist_ok=True)
        return directory / file_name


def create(
    options: Mapping[str, JsonValue], context: AdapterContext, stem_suffix: Suffix
) -> FileRenderStore:
    """The factory for `files`: a store under the command's renders directory. Takes no options.

    Raises UnsupportedPlatformError on a platform the file-system facility has no backend for.
    """
    fs = native()
    refuse_options(options)
    return FileRenderStore(context.renders_dir, stem_suffix, fs)
