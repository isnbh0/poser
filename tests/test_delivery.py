"""Delivery counterexamples: no plugins, network, or playback."""

import errno
import json
import os
import shutil
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import override

import numpy as np
import pytest
import yaml
from fakes import (
    FakeInstrument,
    FakeMeasurer,
    FakeMixer,
    FakeRecordWriter,
    FakeRenderStore,
    FakeSound,
    FakeVisualizer,
    NpyAudioFiles,
    TempScratch,
)
from links import LINK_KINDS, make_dangling_link, make_link
from pedalboard.io import WriteableAudioFile
from workspaces import CommandWorkspace, make_workspace, write_script_song, write_song

from poser.adapters import delivery as delivery_adapter
from poser.adapters.delivery import FileDeliveryWriter
from poser.adapters.filestore import FileRenderStore, FileSongStore
from poser.adapters.filesystem import native
from poser.adapters.song_formats import ScriptSongFormat, YamlSongFormat
from poser.adapters.wav import WavDecoder
from poser.cli import export
from poser.compose import Composition, WorkspaceConfig
from poser.core.analysis import AnalysisTools
from poser.core.audio import SAMPLE_RATE, Audio
from poser.core.delivery import (
    AnalysisFailed,
    DeliveryIOFailed,
    DeliveryResult,
    DestinationError,
    DestinationRefused,
    ExecutionFailed,
    InputsChanged,
    InputSnapshot,
    InvalidInput,
    PublishedDelivery,
    RenderFailed,
    SongBusy,
    capture_inputs,
    export_song,
    result_to_data,
    sha256,
)
from poser.core.names import Identifier, SongId, Suffix
from poser.core.ports import (
    AdapterContext,
    AudioDecoder,
    AudioFileError,
    DeliveryWriter,
    RecordDraft,
    RenderFailure,
    SongBusyError,
    StagedDelivery,
    UnsupportedPlatformError,
)
from poser.core.report import Defect
from poser.core.statuses import RenderFailureStatus


class SvgVisualizer(FakeVisualizer):
    @property
    @override
    def suffix(self) -> Suffix:
        return Suffix(".svg")


class Harness:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.config = root / "poser.toml"
        self.config.write_text("captured configuration\n", encoding="utf-8", newline="\n")
        self.song = write_song(root / "songs" / "piece.yaml", ("lead", "fake"))
        self.identifier = SongId("songs/piece.yaml")
        self.destination = root / "deliveries" / "first-song"
        self.store = FileRenderStore(root / "renders", Suffix(".npy"), native())
        self.instrument = FakeInstrument("fake", {None: FakeSound(amplitude=0.2)})
        self.tools = AnalysisTools(FakeMixer(), FakeMeasurer(), SvgVisualizer())
        self.guide_path = root / "POSER.md"
        self.guide_text = "workspace reference\n"
        self.guide_path.write_text(self.guide_text, encoding="utf-8", newline="\n")
        self.includes: tuple[Path, ...] = ()
        self.writer: DeliveryWriter = FileDeliveryWriter(native())
        self.audio_files = NpyAudioFiles()
        self.decoders: tuple[AudioDecoder, ...] = ()

    def use_clip(self, name: str = "a.wav") -> Path:
        """Replace the song with one that has an audio track playing `name`, a WAV beside it, and
        return that file."""
        self.song = self.root / "songs" / "clipped.yaml"
        self.identifier = SongId("songs/clipped.yaml")
        data = {
            "bpm": 120,
            "tracks": [{"name": "loops", "clips": [{"file": name, "at": 0, "length": "100ms"}]}],
        }
        self.song.write_text(yaml.safe_dump(data), encoding="utf-8", newline="\n")
        self.decoders = (WavDecoder(),)
        return self.write_clip(self.root / "songs" / name)

    def write_clip(self, path: Path, level: float = 0.25) -> Path:
        with WriteableAudioFile(  # ty: ignore[no-matching-overload]
            str(path), samplerate=SAMPLE_RATE, num_channels=2, bit_depth=32
        ) as output:
            output.write(np.full((2, SAMPLE_RATE), level, dtype=np.float32))
        return path

    def run(self, mutation: Callable[[], None] | None = None) -> DeliveryResult:
        inputs = capture_inputs(
            self.root,
            InputSnapshot.capture(self.config),
            self.song,
            self.includes,
            self.destination,
            self.store,
        )
        if mutation is not None:
            mutation()
        return export_song(
            inputs,
            self.identifier,
            (YamlSongFormat(), ScriptSongFormat()),
            self.store,
            {Identifier("fake"): self.instrument},
            {},
            self.audio_files,
            FakeRecordWriter(),
            self.tools,
            self.writer,
            poser_version="test",
            scratch=TempScratch(),
            force=True,
            decoders=self.decoders,
        )


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


def manifest(destination: Path) -> bytes:
    return (destination / "manifest.json").read_bytes()


def test_bundle_hashes_portability_and_later_runs(harness: Harness) -> None:
    dependency = harness.root / "parts" / "theme.py"
    dependency.parent.mkdir()
    dependency.write_text("NOTES = [60]\n", encoding="utf-8", newline="\n")
    harness.includes = (Path("parts/theme.py"),)
    result = harness.run()
    assert isinstance(result, PublishedDelivery)
    original = {
        p.relative_to(harness.destination): p.read_bytes()
        for p in harness.destination.rglob("*")
        if p.is_file()
    }
    (record,) = (harness.root / "renders").rglob(result.report.record_key)
    copied = [
        path.relative_to(record)
        for folder in ("audio", "images")
        for path in (record / folder).rglob("*")
        if path.is_file()
    ]
    assert {Path("audio/mix.npy"), Path("images/mix.svg")} <= set(copied)
    for name in [Path("report.json"), *copied]:
        assert original[name] == (record / name).read_bytes(), name
    data = json.loads(manifest(harness.destination))
    assert data["listening"] == "not_auditioned"
    assert "section_payload_portability" not in data
    assert data["includes"] == ["parts/theme.py"]
    assert data["configuration_sha256"] == sha256(harness.config.read_bytes())
    assert data["lockfiles"] == [
        {"roles": ["source-root", "configuration-root"], "state": "absent", "sha256": None}
    ]
    assert data["schema_version"] == 3
    assert data["record_key"] == result.report.record_key
    assert "run" not in data
    assert "guidance" not in data
    report = json.loads(original[Path("report.json")])
    assert report["mix"]["path"] == "audio/mix.npy"
    assert report["mix"]["spectrogram"] == "images/mix.svg"
    assert all("sections" not in row for row in [*report["nodes"], report["mix"]])
    assert report["song_sha256"] == result.report.song_sha256
    assert report["song_sha256"] != sha256(harness.song.read_bytes())
    moved = harness.root / "moved"
    shutil.move(harness.destination, moved)
    for name, digest in data["artifacts"].items():
        assert not Path(name).is_absolute()
        assert sha256((moved / name).read_bytes()) == digest
    for row in [*report["nodes"], report["mix"]]:
        assert (moved / row["spectrogram"]).is_file()
    assert (moved / report["mix"]["path"]).is_file()
    harness.destination = harness.root / "second"
    assert isinstance(harness.run(), PublishedDelivery)
    harness.instrument = FakeInstrument("fake", {None: FakeSound("a silent sound", "silent", 0.0)})
    harness.destination = harness.root / "failed"
    assert isinstance(harness.run(), RenderFailed)
    assert {
        p.relative_to(moved): p.read_bytes() for p in moved.rglob("*") if p.is_file()
    } == original


def test_delivering_a_reused_record_passes_the_bundled_report_check(harness: Harness) -> None:
    first = harness.run()
    assert isinstance(first, PublishedDelivery)
    harness.destination = harness.root / "again"

    again = harness.run()

    assert isinstance(again, PublishedDelivery)
    assert again.report.reused
    assert again.report.record_key == first.report.record_key
    bundled = json.loads((harness.destination / "report.json").read_text(encoding="utf-8"))
    assert "changes" not in bundled["mix"]


def test_a_clip_file_is_bundled_and_listed(harness: Harness) -> None:
    clip = harness.use_clip()
    result = harness.run()
    assert isinstance(result, PublishedDelivery)
    data = json.loads(manifest(harness.destination))
    assert data["clips"] == ["songs/a.wav"]
    assert data["includes"] == []
    bundled = harness.destination / "source" / "songs" / "a.wav"
    assert bundled.read_bytes() == clip.read_bytes()
    assert data["sources"]["source/songs/a.wav"] == sha256(clip.read_bytes())


def test_a_clip_file_rewritten_before_publishing_fails_the_export(harness: Harness) -> None:
    clip = harness.use_clip()
    harness.writer = HookWriter(lambda: harness.write_clip(clip, level=0.5))
    result = harness.run()
    assert isinstance(result, InputsChanged)
    assert result.outcome == "changed_inputs"
    assert not harness.destination.exists()


def test_a_clip_file_outside_the_source_root_is_invalid_input(
    harness: Harness, tmp_path: Path
) -> None:
    harness.use_clip("a.wav")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    harness.write_clip(outside / "b.wav")
    (harness.root / "songs" / "takes").symlink_to(outside, target_is_directory=True)
    harness.song.write_text(
        yaml.safe_dump(
            {
                "bpm": 120,
                "tracks": [
                    {
                        "name": "loops",
                        "clips": [{"file": "takes/b.wav", "at": 0, "length": "100ms"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    result = harness.run()
    assert isinstance(result, InvalidInput)
    assert result.outcome == "invalid_input"
    assert "escapes source root" in result.detail


def clip_song(harness: Harness, file: str) -> None:
    harness.song.write_text(
        yaml.safe_dump(
            {
                "bpm": 120,
                "tracks": [
                    {"name": "loops", "clips": [{"file": file, "at": 0, "length": "100ms"}]}
                ],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )


def test_a_clip_that_links_into_another_folder_of_the_root_keeps_its_declared_name(
    harness: Harness,
) -> None:
    harness.use_clip("a.wav")
    audio = harness.root / "audio"
    audio.mkdir()
    target = harness.write_clip(audio / "b.wav")
    (harness.root / "songs" / "takes").symlink_to(audio, target_is_directory=True)
    clip_song(harness, "takes/b.wav")

    result = harness.run()

    assert isinstance(result, PublishedDelivery)
    data = json.loads(manifest(harness.destination))
    assert data["clips"] == ["songs/takes/b.wav"]
    bundled = harness.destination / "source" / "songs" / "takes" / "b.wav"
    assert bundled.read_bytes() == target.read_bytes()
    assert not (harness.destination / "source" / "audio").exists()


def test_a_directory_at_a_clip_path_is_invalid_input(harness: Harness) -> None:
    harness.use_clip("a.wav")
    (harness.root / "songs" / "folder.wav").mkdir()
    clip_song(harness, "folder.wav")

    result = harness.run()

    assert isinstance(result, InvalidInput)
    assert "folder.wav" in result.detail


def test_the_writer_refuses_a_platform_without_a_file_system_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(delivery_adapter.create(), FileDeliveryWriter)
    monkeypatch.setattr(sys, "platform", "freebsd14")
    with pytest.raises(UnsupportedPlatformError, match="freebsd14"):
        delivery_adapter.create()


class HookWriter(FileDeliveryWriter):
    def __init__(self, hook: Callable[[], object]) -> None:
        super().__init__(native())
        self.hook = hook

    @contextmanager
    @override
    def stage(self, destination: Path, files: Mapping[Path, bytes]) -> Generator[StagedDelivery]:
        with super().stage(destination, files) as stage:
            self.hook()
            yield stage


def test_builder_once_lock_held_through_copy_and_published(harness: Harness) -> None:
    count = harness.root / "count"
    harness.song = write_script_song(harness.root / "songs" / "piece.py", "fake")
    harness.identifier = SongId("songs/piece.py")
    harness.song.write_text(
        harness.song.read_text(encoding="utf-8").replace(
            "def build() -> Song:\n",
            "def build() -> Song:\n"
            f"    p = Path({str(count)!r})\n"
            "    p.write_text(str(int(p.read_text()) + 1) if p.exists() else '1')\n",
        ),
        encoding="utf-8",
        newline="\n",
    )
    original = harness.song.read_bytes()
    checks: list[str] = []

    def check_lock() -> None:
        with pytest.raises(SongBusyError), harness.store.song(harness.identifier).lock():
            pytest.fail("contender acquired export lock")
        checks.append("locked")

    harness.writer = HookWriter(check_lock)
    assert isinstance(harness.run(), PublishedDelivery)
    assert count.read_text(encoding="utf-8") == "1"
    assert checks == ["locked"]
    assert (harness.destination / "source/songs/piece.py").read_bytes() == original
    with harness.store.song(harness.identifier).lock():
        pass


def test_busy_never_runs_builder(harness: Harness) -> None:
    marker = harness.root / "ran"
    harness.song = write_script_song(harness.root / "piece.py", "fake", marker)
    harness.identifier = SongId("piece.py")
    with harness.store.song(harness.identifier).lock():
        result = harness.run()
    assert isinstance(result, SongBusy)
    assert result.exit_code == 3
    assert not marker.exists()
    assert "bundle" not in result_to_data(result)


@pytest.mark.parametrize("which", ["song", "include", "configuration", "lockfile"])
@pytest.mark.parametrize("change", ["modify", "delete"])
def test_changed_inputs_during_staging_never_publish(
    harness: Harness,
    which: str,
    change: str,
) -> None:
    include = harness.root / "dep.py"
    include.write_text("original", encoding="utf-8", newline="\n")
    harness.includes = (Path("dep.py"),)
    lock = harness.root / "uv.lock"
    lock.write_text("original lock", encoding="utf-8", newline="\n")
    target = {
        "song": harness.song,
        "include": include,
        "configuration": harness.config,
        "lockfile": lock,
    }[which]

    def mutate() -> None:
        if change == "modify":
            target.write_bytes(target.read_bytes() + b"changed")
        else:
            target.unlink()

    harness.writer = HookWriter(mutate)
    result = harness.run()
    assert isinstance(result, InputsChanged)
    assert result.exit_code == 1
    assert not harness.destination.exists()
    assert not list(harness.root.rglob(".poser-export-*"))


def test_initially_absent_lock_created_during_export(harness: Harness) -> None:
    harness.writer = HookWriter(
        lambda: (harness.root / "uv.lock").write_text("new", encoding="utf-8", newline="\n")
    )
    assert isinstance(harness.run(), InputsChanged)
    assert not harness.destination.exists()


def test_source_changed_by_builder_is_not_published(harness: Harness) -> None:
    harness.song = write_script_song(harness.root / "piece.py", "fake")
    harness.identifier = SongId("piece.py")
    harness.song.write_text(
        harness.song.read_text(encoding="utf-8").replace(
            "def build() -> Song:\n",
            f"def build() -> Song:\n    Path({str(harness.song)!r}).write_text('# changed')\n",
        ),
        encoding="utf-8",
        newline="\n",
    )
    assert isinstance(harness.run(), InputsChanged)
    assert not harness.destination.exists()


class UnreadableAudioFiles(NpyAudioFiles):
    """Audio files that write stems but cannot read them back."""

    @override
    def read(self, path: Path, frames: int) -> Audio:
        raise AudioFileError(f"{path.name} is unreadable")


@pytest.mark.parametrize(
    "failure", ["render", "silent", "defect", "incomplete", "missing_mix", "writer"]
)
def test_failure_outcomes_preserve_history_and_never_publish(
    harness: Harness,
    failure: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected: type = AnalysisFailed
    if failure == "render":
        harness.instrument = FakeInstrument(
            "fake",
            {
                None: FakeSound(
                    render_failure=RenderFailure(RenderFailureStatus.CRASHED, "injected")
                )
            },
        )
        expected = RenderFailed
    elif failure == "silent":
        harness.instrument = FakeInstrument(
            "fake", {None: FakeSound("a silent sound", "silent", 0.0)}
        )
        expected = RenderFailed
    elif failure == "incomplete":
        harness.audio_files = UnreadableAudioFiles()
        harness.writer = HookWriter(lambda: pytest.fail("an incomplete analysis was staged"))
    elif failure == "defect":
        harness.instrument = FakeInstrument("fake", {None: FakeSound("a loud sound", "loud", 0.95)})
    elif failure == "missing_mix":
        original = FileSongStore.write_record

        @contextmanager
        def missing(
            store: FileSongStore,
            song_text: str,
            suffix: Suffix,
            *,
            record_key: str,
            latest: bool,
        ) -> Generator[RecordDraft]:
            with original(store, song_text, suffix, record_key=record_key, latest=latest) as record:
                yield record
            for mix in (store.record_path(record_key) / "audio").glob("mix.*"):
                mix.unlink()

        monkeypatch.setattr(FileSongStore, "write_record", missing)
    else:

        def fail() -> None:
            raise OSError("writer failed")

        harness.writer = HookWriter(fail)
        expected = DeliveryIOFailed
    result = harness.run()
    assert isinstance(result, expected)
    assert result.exit_code == 1
    assert not harness.destination.exists()
    assert "bundle" not in result_to_data(result)
    assert not list(harness.root.rglob(".poser-export-*"))
    if failure in ("render", "silent"):
        assert result.detail.startswith(f"lead: {failure if failure == 'silent' else 'crashed'}: ")
    else:
        assert list((harness.root / "renders").rglob("records/*/report.json"))


def test_an_unknown_effect_recipe_fails_naming_its_track(harness: Harness) -> None:
    data = yaml.safe_load(harness.song.read_text(encoding="utf-8"))
    data["tracks"][0]["effects"] = ["drive"]
    harness.song.write_text(yaml.safe_dump(data), encoding="utf-8", newline="\n")

    result = harness.run()

    assert isinstance(result, ExecutionFailed)
    assert "tracks[0]: no effect recipe 'drive' in poser.toml" in result.detail
    assert not harness.destination.exists()


def test_destination_race_does_not_replace_empty_owner_directory(harness: Harness) -> None:
    harness.writer = HookWriter(harness.destination.mkdir)
    result = harness.run()
    assert isinstance(result, DestinationRefused)
    assert result.exit_code == 2
    assert harness.destination.is_dir()
    assert list(harness.destination.iterdir()) == []
    assert not list(harness.root.rglob(".poser-export-*"))


UNSAFE_INCLUDES = ["../outside.py", "/etc/passwd", ".", "songs"]
if sys.platform == "win32":
    UNSAFE_INCLUDES += ["C:outside.py", "\\outside.py"]


@pytest.mark.parametrize("include", UNSAFE_INCLUDES)
def test_unsafe_includes_refused(harness: Harness, include: str) -> None:
    harness.includes = (Path(include),)
    with pytest.raises(ValueError, match=r"include|regular"):
        harness.run()
    assert not harness.instrument.renders


@pytest.mark.parametrize("include", ["parts/nul.py", "Aux.txt", "parts/theme.py.", "parts/a|b.py"])
def test_includes_another_platform_cannot_hold_are_refused(harness: Harness, include: str) -> None:
    """A bundle unpacks on every platform, so an include Windows cannot hold under its name is
    refused even where the file exists."""
    (harness.root / include).parent.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        (harness.root / include).write_text("x = 1\n", encoding="utf-8", newline="\n")
    harness.includes = (Path(include),)
    with pytest.raises(ValueError, match=r"include .* on every platform: .*Windows"):
        harness.run()
    assert not harness.instrument.renders


def test_include_symlink_escape_refused(harness: Harness, tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.write_text("private", encoding="utf-8", newline="\n")
    (harness.root / "escape").symlink_to(outside)
    harness.includes = (Path("escape"),)
    with pytest.raises(ValueError, match="escapes"):
        harness.run()


@pytest.mark.parametrize("where", ["inside", "ancestor", "collision"])
def test_destination_preflight(harness: Harness, where: str) -> None:
    harness.destination = {
        "inside": harness.root / "renders" / "bundle",
        "ancestor": harness.root,
        "collision": harness.song,
    }[where]
    with pytest.raises(ValueError, match="destination"):
        harness.run()
    assert not harness.instrument.renders


@pytest.mark.parametrize("change", ["modify", "delete"])
def test_guide_changes_do_not_restage(harness: Harness, change: str) -> None:
    stages: list[str] = []

    def mutate() -> None:
        stages.append(change)
        if change == "delete":
            harness.guide_path.unlink()
        else:
            harness.guide_path.write_text("changed", encoding="utf-8", newline="\n")

    harness.writer = HookWriter(mutate)
    assert isinstance(harness.run(), PublishedDelivery)
    assert stages == [change]
    assert "guidance" not in json.loads(manifest(harness.destination))


def test_success_constructor_refuses_missing_publication(harness: Harness) -> None:
    result = harness.run()
    assert isinstance(result, PublishedDelivery)
    with pytest.raises(ValueError, match="manifest"):
        PublishedDelivery(harness.root / "absent", result.manifest_sha256, result.report)
    with pytest.raises(ValueError, match="successful analysis"):
        PublishedDelivery(
            harness.destination,
            result.manifest_sha256,
            replace(result.report, mix=replace(result.report.mix, defects=(Defect.HEADROOM,))),
        )
    (harness.destination / "audio/mix.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="does not match"):
        PublishedDelivery(harness.destination, result.manifest_sha256, result.report)


@pytest.fixture
def cli_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CommandWorkspace:
    workspace = make_workspace(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        Composition,
        "analysis_tools",
        lambda self: AnalysisTools(FakeMixer(), FakeMeasurer(), SvgVisualizer()),
    )
    return workspace


def test_cli_prints_a_line_for_each_retry_of_a_late_start(
    cli_workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_workspace.write_config(
        '[instruments.synth]\nadapter = "{module}:instrument"\nlate_attempts = 1\n'
    )
    song = write_song(cli_workspace.root / "song.yaml", ("lead", "synth"))

    assert export.main([str(song), "--destination", "bundle", "--json"]) == 0

    captured = capsys.readouterr()
    assert json.loads(captured.out)["outcome"] == "published"
    assert captured.err == (
        "export-song: lead: sound began 0.50 s after its first note; rendering again "
        "(attempt 2 of 3)\n"
    )


def test_cli_reads_a_configuration_with_a_byte_order_mark(
    cli_workspace: CommandWorkspace, capsys: pytest.CaptureFixture[str]
) -> None:
    song = write_song(cli_workspace.root / "song.yaml", ("lead", "synth"))
    cli_workspace.config.write_bytes(b"\xef\xbb\xbf" + cli_workspace.config.read_bytes())
    assert export.main([str(song), "--destination", "bundle", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["outcome"] == "published"


def test_cli_snapshot_configuration_not_a_later_read(
    cli_workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    song = write_song(cli_workspace.root / "song.yaml", ("lead", "synth"))
    original = Composition.__init__

    def construct(self: Composition, config: WorkspaceConfig, context: AdapterContext) -> None:
        original(self, config, context)
        cli_workspace.config.write_text(
            "invalid changed configuration", encoding="utf-8", newline="\n"
        )

    monkeypatch.setattr(Composition, "__init__", construct)
    assert export.main([str(song), "--destination", "bundle", "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["outcome"] == "changed_inputs"
    assert "bundle" not in data
    assert not (cli_workspace.root / "bundle").exists()


def test_cli_distinct_roots_and_subdirectory_include_resolution(
    cli_workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = cli_workspace.root / "source-root"
    source.mkdir()
    song = write_song(source / "nested" / "song.yaml", ("lead", "synth"))
    (source / "dep.py").write_text("source dependency", encoding="utf-8", newline="\n")
    (source / "uv.lock").write_text("source lock", encoding="utf-8", newline="\n")
    (cli_workspace.root / "uv.lock").write_text("config lock", encoding="utf-8", newline="\n")
    monkeypatch.chdir(source)
    assert (
        export.main(
            [
                "nested/song.yaml",
                "--config",
                str(cli_workspace.config),
                "--sounds-dir",
                "sounds",
                "--output-dir",
                "results",
                "--include",
                "dep.py",
                "--destination",
                "deliveries/bundle",
            ]
        )
        == 0
    )
    destination = source / "deliveries/bundle"
    data = json.loads(manifest(destination))
    assert data["song_id"] == "nested/song.yaml"
    assert (destination / "source/nested/song.yaml").read_bytes() == song.read_bytes()
    assert data["lockfiles"] == [
        {"roles": ["source-root"], "state": "present", "sha256": sha256(b"source lock")},
        {"roles": ["configuration-root"], "state": "present", "sha256": sha256(b"config lock")},
    ]
    monkeypatch.chdir(source / "nested")
    # With missing path options, selected configuration determines source-root, not cwd.
    assert (
        export.main(
            [
                "song.yaml",
                "--config",
                str(cli_workspace.config),
                "--include",
                "source-root/dep.py",
                "--destination",
                "another",
            ]
        )
        == 0
    )
    assert (
        json.loads(manifest(source / "nested/another"))["song_id"] == "source-root/nested/song.yaml"
    )


def test_destination_in_a_store_s_protected_root_is_refused_before_python(
    cli_workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = cli_workspace.root / "ran"
    song = write_script_song(cli_workspace.root / "song.py", "synth", marker)
    hidden = cli_workspace.root / "hidden"
    monkeypatch.setattr(Composition, "render_store", lambda self: FakeRenderStore(hidden, ".wav"))
    assert export.main([str(song), "--destination", str(hidden / "bundle")]) == 2
    assert not marker.exists()
    actual = cli_workspace.root / "actual"
    monkeypatch.setattr(
        Composition, "render_store", lambda self: FileRenderStore(actual, Suffix(".wav"), native())
    )
    assert export.main([str(song), "--destination", str(actual / "bundle")]) == 2
    assert not marker.exists()
    assert export.main([str(song), "--destination", "bundle"]) == 0
    assert marker.exists()
    assert (actual / "song.py/latest/audio/mix.wav").exists()


@pytest.mark.parametrize("destination", ["POSER.md", "POSER.md/bundle"])
@pytest.mark.parametrize("separate_roots", [False, True])
def test_absent_guide_destination_refused_before_builder(
    cli_workspace: CommandWorkspace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    destination: str,
    separate_roots: bool,
) -> None:
    marker = cli_workspace.root / "ran"
    source = cli_workspace.root / "source" if separate_roots else cli_workspace.root
    source.mkdir(exist_ok=True)
    song = write_script_song(source / "song.py", "synth", marker)
    guide = cli_workspace.root / "POSER.md"
    monkeypatch.chdir(source)
    assert not guide.exists()
    assert (
        export.main(
            [
                str(song),
                "--destination",
                str(cli_workspace.root / destination),
                "--json",
                "--config",
                str(cli_workspace.config),
                "--sounds-dir",
                str(source / "sounds"),
                "--output-dir",
                str(cli_workspace.renders),
            ]
        )
        == 2
    )
    data = json.loads(capsys.readouterr().out)
    assert data["outcome"] == "refused_destination"
    assert "POSER.md" in data["diagnostic"]
    assert "bundle" not in data
    assert not marker.exists()
    assert not guide.exists()


@pytest.mark.parametrize("guide_state", ["missing", "broken", "present"])
def test_cli_never_reads_or_composes_guide_and_collision_json(
    cli_workspace: CommandWorkspace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    guide_state: str,
) -> None:
    song = write_song(cli_workspace.root / "song.yaml", ("lead", "synth"))
    guide = cli_workspace.root / "POSER.md"
    if guide_state == "broken":
        guide.write_bytes(b"\xff\xfe")
    elif guide_state == "present":
        guide.write_text("workspace reference", encoding="utf-8", newline="\n")
    original_read = Path.read_bytes
    reads: list[Path] = []
    compositions: list[str] = []

    def read(path: Path) -> bytes:
        if path == guide:
            reads.append(path)
            raise PermissionError("guide must not be read")
        return original_read(path)

    def compose(self: Composition) -> str:
        compositions.append("called")
        raise RuntimeError("guide composition is broken")

    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr(Composition, "guide_blocks", compose)
    args = [str(song), "--destination", "bundle", "--json"]
    assert export.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["outcome"] == "published"
    assert "guidance" not in json.loads(manifest(cli_workspace.root / "bundle"))
    assert reads == []
    assert compositions == []
    assert export.main(args) == 2
    second = json.loads(capsys.readouterr().out)
    assert second["outcome"] == "refused_destination"
    assert "bundle" not in second


@pytest.mark.parametrize(
    "corruption", ["empty", "schema", "run", "digest", "missing_mix", "report"]
)
def test_success_constructor_rejects_forbidden_bundle_states(
    harness: Harness,
    corruption: str,
) -> None:
    result = harness.run()
    assert isinstance(result, PublishedDelivery)
    data = json.loads(manifest(harness.destination))
    if corruption == "empty":
        data = {"artifacts": {}}
    elif corruption == "schema":
        data["schema_version"] = 1
    elif corruption == "record_key":
        data["record_key"] = "0" * 64
    elif corruption == "digest":
        data["song_sha256"] = "0" * 64
    elif corruption == "missing_mix":
        del data["artifacts"]["audio/mix.npy"]
    else:
        report_path = harness.destination / "report.json"
        report_path.write_text("{}", encoding="utf-8", newline="\n")
        data["artifacts"]["report.json"] = sha256(report_path.read_bytes())
    raw = json.dumps(data).encode()
    (harness.destination / "manifest.json").write_bytes(raw)
    with pytest.raises(ValueError, match="published delivery"):
        PublishedDelivery(harness.destination, sha256(raw), result.report)


def test_python_execution_failure_is_exit_one_and_invalid_suffix_two(
    cli_workspace: CommandWorkspace,
    capsys: pytest.CaptureFixture[str],
) -> None:
    song = cli_workspace.root / "song.py"
    song.write_text(
        "def build():\n    raise RuntimeError('execution failed')\n", encoding="utf-8", newline="\n"
    )
    assert export.main([str(song), "--destination", "bundle", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["outcome"] == "execution_failed"
    bad = cli_workspace.root / "song.unknown"
    bad.write_text("not a supported format", encoding="utf-8", newline="\n")
    assert export.main([str(bad), "--destination", "bundle", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["outcome"] == "invalid_input"


def test_confinement_method_failure_is_exit_two_before_code(
    cli_workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = cli_workspace.root / "ran"
    song = write_script_song(cli_workspace.root / "song.py", "synth", marker)

    def broken(self: FileRenderStore) -> tuple[Path, ...]:
        raise RuntimeError("cannot establish confinement")

    monkeypatch.setattr(FileRenderStore, "protected_roots", broken)
    assert export.main([str(song), "--destination", "bundle"]) == 2
    assert not marker.exists()


@pytest.mark.parametrize("kind", LINK_KINDS)
def test_a_render_store_link_protects_where_it_leads(harness: Harness, kind: str) -> None:
    outside = harness.root / "outside"
    outside.mkdir()
    renders = harness.root / "renders"
    renders.mkdir()
    make_link(kind, renders / "escaped", outside)
    harness.destination = outside / "bundle"
    with pytest.raises(DestinationError, match="overlaps protected render root"):
        harness.run()
    assert not harness.instrument.renders
    harness.destination = harness.root / "deliveries" / "first-song"
    assert isinstance(harness.run(), PublishedDelivery)


@pytest.mark.parametrize("kind", LINK_KINDS)
def test_a_dangling_link_at_the_destination_is_refused(harness: Harness, kind: str) -> None:
    harness.destination.parent.mkdir(parents=True)
    make_dangling_link(kind, harness.destination)
    with pytest.raises(DestinationError, match="destination already exists"):
        harness.run()
    assert not harness.instrument.renders


@pytest.mark.parametrize("role", ["source", "configuration"])
@pytest.mark.parametrize("change", ["create", "delete", "modify"])
def test_dual_root_lock_changes_fail(
    cli_workspace: CommandWorkspace,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    change: str,
) -> None:
    source = cli_workspace.root / "source"
    source.mkdir()
    song = write_song(source / "song.yaml", ("lead", "synth"))
    lock = (source if role == "source" else cli_workspace.root) / "uv.lock"
    if change != "create":
        lock.write_text("original", encoding="utf-8", newline="\n")

    def mutate() -> None:
        if change == "delete":
            lock.unlink()
        else:
            lock.write_text("changed", encoding="utf-8", newline="\n")

    monkeypatch.setattr(export, "delivery_writer", lambda: HookWriter(mutate))
    monkeypatch.chdir(source)
    assert (
        export.main(
            [
                str(song),
                "--config",
                str(cli_workspace.config),
                "--sounds-dir",
                "sounds",
                "--output-dir",
                "renders",
                "--destination",
                "bundle",
            ]
        )
        == 1
    )
    assert not (source / "bundle").exists()


def test_writer_cleanup_does_not_remove_owner_content(harness: Harness) -> None:
    def fail() -> None:
        (harness.destination.parent / "owner").write_text("keep", encoding="utf-8", newline="\n")
        raise OSError("injected")

    harness.writer = HookWriter(fail)
    assert isinstance(harness.run(), DeliveryIOFailed)
    assert (harness.destination.parent / "owner").read_text(encoding="utf-8") == "keep"
    assert not harness.destination.exists()


def test_writer_accepts_a_root_that_refuses_creation_as_access_denied(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows refuses to create a drive root as access denied, where POSIX reports it as
    existing."""
    real_mkdir = os.mkdir

    def mkdir(path: str | os.PathLike[str], mode: int = 0o777) -> None:
        target = Path(path)
        if target.anchor and target == Path(target.anchor):
            raise PermissionError(errno.EACCES, "Access is denied", str(target))
        real_mkdir(path, mode)

    monkeypatch.setattr(os, "mkdir", mkdir)
    assert isinstance(harness.run(), PublishedDelivery)


def test_safe_include_symlink_preserves_declared_editable_filename(harness: Harness) -> None:
    target = harness.root / "implementation.py"
    target.write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    alias = harness.root / "helper.py"
    alias.symlink_to(target)
    harness.includes = (Path("helper.py"),)
    assert isinstance(harness.run(), PublishedDelivery)
    bundled = harness.destination / "source/helper.py"
    assert bundled.read_bytes() == target.read_bytes()
    assert not bundled.is_symlink()
    assert json.loads(manifest(harness.destination))["includes"] == ["helper.py"]


def test_parent_symlink_inserted_after_preflight_cannot_publish_in_store(harness: Harness) -> None:
    result = harness.run(
        lambda: harness.destination.parent.symlink_to(
            harness.root / "renders", target_is_directory=True
        )
    )
    assert isinstance(result, DestinationRefused)
    assert not (harness.root / "renders/first-song").exists()
    assert harness.destination.parent.is_symlink()
