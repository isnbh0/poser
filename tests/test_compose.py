"""Tests for `poser.compose`: reading `poser.toml` and building the adapters it selects."""

import argparse
import importlib
import os
import re
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, NoReturn
from unittest.mock import Mock

import pytest
from fakes import adapter_context
from helpers import SURGE_DIR

from poser.adapters.chords import GUIDE as CHORDS_GUIDE
from poser.adapters.chords import ChordsVocabulary
from poser.adapters.filestore import FileRenderStore
from poser.adapters.measuring import StandardMeasurer
from poser.adapters.mixing import GainMixer
from poser.adapters.pedalboard import config as config_module
from poser.adapters.pedalboard import instrument as instrument_module
from poser.adapters.pedalboard import worker as worker_module
from poser.adapters.pedalboard.instrument import PedalboardInstrument
from poser.adapters.song_formats import ScriptSongFormat, YamlSongFormat
from poser.adapters.spectrogram import SpectrogramVisualizer
from poser.adapters.tonal import GUIDE as TONAL_GUIDE
from poser.adapters.tonal import KEY_GUIDE, KeyVocabulary, TonalFramework
from poser.adapters.wav import WavAudioFiles, WavDecoder
from poser.cli.common import load_composition
from poser.compose import (
    PRESETS,
    UPGRADING_URL,
    AdapterSpec,
    Composition,
    load,
    parse_config,
    read_config,
)
from poser.compose import adapter_context as compose_adapter_context
from poser.core.names import Identifier
from poser.core.ports import AdapterContext, ConfigError, UnsupportedPlatformError

if TYPE_CHECKING:
    from poser.core.jsonvalue import JsonValue

# Test adapters, selected by import path from a module written into `tmp_path`.
ADAPTERS = """
from fakes import FakeInstrument, FakeSongFormat, FakeSound

from poser.core.names import Identifier, Suffix

SEEN = []  # (factory, args) for every call.
NOT_A_FACTORY = 3


class MetaInstrument(FakeInstrument):
    def __init__(self, name, adapter_id, adapter_version):
        super().__init__(name, {None: FakeSound()})
        self._meta = (adapter_id, adapter_version)

    @property
    def adapter_id(self):
        return self._meta[0]

    @property
    def adapter_version(self):
        return self._meta[1]


def instrument(name, options, context):
    SEEN.append(("instrument", (name, options, context)))
    adapter_id = options.get("adapter_id")
    return MetaInstrument(
        name,
        Identifier("fake") if adapter_id is None else adapter_id,
        options.get("adapter_version", "1"),
    )


class PitchlessInstrument:
    # An instrument that does not declare `pitches`.

    @property
    def adapter_id(self):
        return Identifier("fake")

    @property
    def adapter_version(self):
        return "1"

    def sounds(self):
        raise AssertionError("never listed")

    def resolve(self, ref):
        raise AssertionError("never resolved")

    def render(self, request):
        raise AssertionError("never rendered")


def pitchless_instrument(name, options, context):
    return PitchlessInstrument()


class MetaEffect:
    def __init__(self, name, adapter_id, adapter_version):
        self._id = adapter_id
        self._version = adapter_version

    @property
    def adapter_id(self):
        return self._id

    @property
    def adapter_version(self):
        return self._version

    def resolve(self, recipe):
        from poser.core.jsonvalue import Json
        from poser.core.ports import ResolvedEffect

        return ResolvedEffect(recipe, "fake effect", Json.of({}))

    def render(self, request):
        return None


def effect(name, options, context):
    SEEN.append(("effect", (name, options, context)))
    return MetaEffect(name, options.get("adapter_id"), options.get("adapter_version"))


def usable_effect(name, options, context):
    SEEN.append(("effect", (name, options, context)))
    return MetaEffect(name, Identifier("fake"), "1")


class Framework:
    @property
    def name(self):
        return Identifier("probe")

    @property
    def guide(self):
        return "## probe\\n\\nA fake framework.\\n"

    def read(self, request):
        raise AssertionError("never read")


def framework(options, context):
    SEEN.append(("framework", (options, context)))
    return Framework()


class YamlFormat(FakeSongFormat):
    @property
    def suffixes(self):
        return (Suffix(".yaml"),)


class PlainSuffixFormat(FakeSongFormat):
    @property
    def suffixes(self):
        return (".json",)


def song_format(options, context):
    return FakeSongFormat()


def yaml_format(options, context):
    return YamlFormat()


def plain_suffix_format(options, context):
    return PlainSuffixFormat()


class OtherWavDecoder:
    suffixes = (Suffix(".wav"),)
    definition = {"decoder": "other"}

    def probe(self, path):
        raise AssertionError("never probed")

    def decode(self, path):
        raise AssertionError("never decoded")


def other_wav_decoder(options, context):
    return OtherWavDecoder()


def not_a_port(options, context):
    return object()


def not_an_effect(name, options, context):
    return object()


def raises(options, context):
    raise RuntimeError("the adapter has a bug")


class Vocabulary:
    def __init__(self, name):
        self._name = name

    @property
    def name(self):
        return self._name

    @property
    def guide(self):
        return f"## {self._name} labels\\n"

    def parse(self, text):
        from poser.core.reading import Rejected

        return Rejected("reads nothing")


def vocabulary(options, context):
    SEEN.append(("vocabulary", (options, context)))
    name = options.get("name", "chords")
    return Vocabulary(name if options.get("plain") else Identifier(name))
"""

SERUM = """
[instruments.serum]
adapter = "pedalboard"
path = "Missing.vst3"
"""


def write_config(tmp_path: Path, text: str, module: str = "") -> Path:
    path = tmp_path / "poser.toml"
    path.write_text(textwrap.dedent(text).format(module=module), encoding="utf-8", newline="\n")
    return path


def adapters_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    name = f"compose_adapters_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(ADAPTERS, encoding="utf-8", newline="\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    return importlib.import_module(name)


def compose(tmp_path: Path, text: str, module: str = "") -> Composition:
    path = write_config(tmp_path, text, module)
    return load(path, tmp_path / "sounds", tmp_path / "renders")


def required_guide(composition: Composition) -> tuple[str, ...]:
    """The text of the guide's required blocks: every block but advice."""
    return tuple(block.text for block in composition.guide_blocks() if not block.advice)


def files_under(root: Path) -> set[Path]:
    return {path for path in root.rglob("*") if "__pycache__" not in path.parts}


# Reading


def test_the_reference_config_loads_one_pedalboard_instrument() -> None:
    config = read_config(SURGE_DIR / "poser.toml")

    assert [(item.name, item.spec.use) for item in config.instruments] == [("surge", "pedalboard")]
    assert config.instruments[0].guide is not None
    assert "guide" not in config.instruments[0].spec.options


def test_text_parser_matches_path_reader(tmp_path: Path) -> None:
    path = tmp_path / "poser.toml"
    path.write_text(SERUM, encoding="utf-8", newline="\n")
    assert parse_config(SERUM, path) == read_config(path)


def test_a_config_with_a_byte_order_mark_reads(tmp_path: Path) -> None:
    """Windows PowerShell 5.1's `Set-Content -Encoding utf8` writes the mark first."""
    path = tmp_path / "poser.toml"
    path.write_bytes(b"\xef\xbb\xbf" + SERUM.encode("utf-8"))
    assert read_config(path) == parse_config(SERUM, path)


@pytest.mark.parametrize("text", ["[instruments]\n", "instruments = ["])
def test_text_parser_matches_path_reader_errors(tmp_path: Path, text: str) -> None:
    path = tmp_path / "poser.toml"
    path.write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(ConfigError) as parse_error:
        parse_config(text, path)
    with pytest.raises(ConfigError) as read_error:
        read_config(path)
    assert str(read_error.value) == str(parse_error.value)


def test_text_config_anchors_relative_paths_to_future_workspace(tmp_path: Path) -> None:
    root = tmp_path / "future"
    path = root / "poser.toml"
    config = parse_config(SERUM, path)
    context = adapter_context(root, root / "sounds", root / "renders")
    instrument = Composition(config, context).instruments()[Identifier("serum")]
    assert isinstance(instrument, PedalboardInstrument)
    assert instrument._config.path == root / "Missing.vst3"
    with pytest.raises(ConfigError, match=re.escape(str(path))):
        parse_config("[instruments]", path)
    assert not root.exists()


def test_the_ffmpeg_decoder_builds_from_absolute_paths_and_starts_nothing(tmp_path: Path) -> None:
    ffmpeg = tmp_path / "bin" / "ffmpeg"
    ffprobe = tmp_path / "bin" / "ffprobe"
    adapters = (
        f"[adapters]\ndecoders = ['wav', {{{{use = 'ffmpeg', ffmpeg = '{ffmpeg}', "
        f"ffprobe = '{ffprobe}'}}}}]\n"
    )

    composition = compose(tmp_path, SERUM + adapters)

    assert [type(decoder).__name__ for decoder in composition.decoders()] == [
        "WavDecoder",
        "FfmpegDecoder",
    ]
    relative = SERUM + adapters.replace(f"'{ffmpeg}'", "'ffmpeg'")
    with pytest.raises(ConfigError, match="ffmpeg must be an absolute path"):
        compose(tmp_path, relative).decoders()
    assert not ffmpeg.parent.exists()


def test_a_config_without_adapters_builds_the_built_in_adapters(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM)

    assert [type(fmt) for fmt in composition.song_formats()] == [YamlSongFormat, ScriptSongFormat]
    assert [type(decoder) for decoder in composition.decoders()] == [WavDecoder]
    assert isinstance(composition.record_writer(), YamlSongFormat)
    assert isinstance(composition.audio_files(), WavAudioFiles)
    assert isinstance(composition.render_store(), FileRenderStore)
    assert isinstance(composition.mixer(), GainMixer)
    assert isinstance(composition.measurer(), StandardMeasurer)
    assert isinstance(composition.visualizer(), SpectrogramVisualizer)
    assert not hasattr(composition, "sections")
    assert not hasattr(composition, "guide_parts")
    assert [type(framework) for framework in composition.frameworks()] == [TonalFramework]
    assert isinstance(composition.instruments()[Identifier("serum")], PedalboardInstrument)


CONFIG_ERRORS = {
    "not-toml": ("instruments = [", "", "cannot read: "),
    "unknown-top-level-key": ("plugins = 1\n" + SERUM, "plugins", "unknown key"),
    "no-instruments": ("[adapters]\n", "instruments", "missing"),
    "instruments-not-a-table": ("instruments = 3\n", "instruments", "must be a table"),
    "no-instrument": ("[instruments]\n", "instruments", "must name at least one"),
    "bad-name": (
        '[instruments."bad name"]\nadapter = "pedalboard"\n',
        "instruments.bad name",
        "the name must start with a letter or digit",
    ),
    "reserved-name": (
        '[instruments.aux]\nadapter = "pedalboard"\n',
        "instruments.aux",
        "the name must not be 'aux': Windows reserves it as a device name",
    ),
    "name-differs-in-case": (
        SERUM + '[instruments.Serum]\nadapter = "pedalboard"\n',
        "instruments.Serum",
        "differs only in case from 'serum'",
    ),
    "instrument-not-a-table": ("[instruments]\nserum = 3\n", "instruments.serum", "a table"),
    "no-adapter": ("[instruments.serum]\npath = 'x'\n", "instruments.serum.adapter", "string"),
    "adapter-not-a-string": (
        "[instruments.serum]\nadapter = 3\n",
        "instruments.serum.adapter",
        "must be a string",
    ),
    "unknown-adapter": (
        "[instruments.serum]\nadapter = 'vst'\n",
        "instruments.serum.adapter",
        "'vst' is not a built-in ('pedalboard') or an import path module:attribute",
    ),
    "blank-guide": (SERUM + "guide = ' '\n", "instruments.serum.guide", "non-blank text"),
    "guide-not-a-string": (SERUM + "guide = 3\n", "instruments.serum.guide", "non-blank text"),
    "option-not-json": (SERUM + "when = 1979-05-27\n", "instruments.serum.when", "not a JSON"),
    "adapters-not-a-table": (SERUM.replace("[", "adapters = 1\n[", 1), "adapters", "a table"),
    "unknown-adapters-key": (SERUM + "[adapters]\nstore = 'files'\n", "adapters.store", "unknown"),
    "table-without-use": (
        SERUM + "[adapters]\nsong_formats = [{{ strict = 1 }}]\n",
        "adapters.song_formats[0]",
        "a table with a string `use`",
    ),
    "list-key-not-a-list": (
        SERUM + "[adapters]\nsong_formats = 'yaml'\n",
        "adapters.song_formats",
        "must be a list",
    ),
    "no-song-format": (
        SERUM + "[adapters]\nsong_formats = []\n",
        "adapters.song_formats",
        "must name at least one adapter",
    ),
    "unknown-built-in": (
        SERUM + "[adapters]\nsong_formats = ['json']\n",
        "adapters.song_formats[0]",
        "'json' is not a built-in ('yaml', 'script') or an import path",
    ),
    "no-decoder": (
        SERUM + "[adapters]\ndecoders = []\n",
        "adapters.decoders",
        "must name at least one adapter",
    ),
    "unknown-decoder": (
        SERUM + "[adapters]\ndecoders = ['flac']\n",
        "adapters.decoders[0]",
        "'flac' is not a built-in ('wav', 'ffmpeg') or an import path",
    ),
    "effects-not-a-table": ("effects = 3\n" + SERUM, "effects", "must be a table of effects"),
    "effect-bad-name": (
        SERUM + '[effects."bad name"]\nadapter = "pedalboard"\nbuiltin = "Gain"\n',
        "effects.bad name",
        "the name must start with a letter or digit",
    ),
    "effect-reserved-name": (
        SERUM + '[effects.NUL]\nadapter = "pedalboard"\nbuiltin = "Gain"\n',
        "effects.NUL",
        "the name must not be 'NUL': Windows reserves it as a device name",
    ),
    "effect-name-differs-in-case": (
        SERUM
        + '[effects.Drive]\nadapter = "pedalboard"\nbuiltin = "Gain"\n'
        + '[effects.drive]\nadapter = "pedalboard"\nbuiltin = "Gain"\n',
        "effects.drive",
        "differs only in case from 'Drive'",
    ),
    "effect-not-a-table": (SERUM + "[effects]\ndrive = 3\n", "effects.drive", "a table"),
    "no-effect-adapter": (
        SERUM + "[effects.drive]\nbuiltin = 'Gain'\n",
        "effects.drive.adapter",
        "string",
    ),
    "unknown-effect-adapter": (
        SERUM + '[effects.drive]\nadapter = "loudness"\n',
        "effects.drive.adapter",
        "'loudness' is not a built-in ('pedalboard') or an import path",
    ),
    "render-not-a-table": ("render = 3\n" + SERUM, "render", "must be a table"),
    "render-unknown-key": (SERUM + "[render]\ntimeout = 3\n", "render.timeout", "unknown key"),
    "patience-a-string": (SERUM + '[render]\npatience = "3"\n', "render.patience", "finite number"),
    "patience-a-boolean": (SERUM + "[render]\npatience = true\n", "render.patience", "got True"),
    "patience-zero": (SERUM + "[render]\npatience = 0\n", "render.patience", "above zero"),
    "patience-negative": (SERUM + "[render]\npatience = -2.5\n", "render.patience", "above zero"),
    "patience-nan": (SERUM + "[render]\npatience = nan\n", "render.patience", "finite number"),
    "patience-inf": (SERUM + "[render]\npatience = inf\n", "render.patience", "finite number"),
    "store-not-a-table": ("store = 3\n" + SERUM, "store", "must be a table"),
    "store-unknown-key": (SERUM + "[store]\nkeep = 3\n", "store.keep", "unknown key"),
    "keep-records-a-string": (
        SERUM + '[store]\nkeep_records = "3"\n',
        "store.keep_records",
        "whole number",
    ),
    "keep-records-a-boolean": (
        SERUM + "[store]\nkeep_records = true\n",
        "store.keep_records",
        "got True",
    ),
    "keep-records-a-float": (
        SERUM + "[store]\nkeep_records = 2.5\n",
        "store.keep_records",
        "whole number",
    ),
    "keep-records-zero": (
        SERUM + "[store]\nkeep_records = 0\n",
        "store.keep_records",
        "at least one",
    ),
    "keep-records-negative": (
        SERUM + "[store]\nkeep_records = -2\n",
        "store.keep_records",
        "at least one",
    ),
    "effect-option-not-json": (
        SERUM + '[effects.drive]\nadapter = "pedalboard"\nbuiltin = "Gain"\nwhen = 1979-05-27\n',
        "effects.drive.when",
        "not a JSON",
    ),
}


@pytest.mark.parametrize(("text", "where", "problem"), CONFIG_ERRORS.values(), ids=CONFIG_ERRORS)
def test_load_refuses_a_config_naming_the_file_and_key(
    tmp_path: Path, text: str, where: str, problem: str
) -> None:
    path = write_config(tmp_path, text)

    with pytest.raises(ConfigError) as error:
        load(path, tmp_path / "sounds", tmp_path / "renders")

    assert str(error.value).startswith(f"{path}: {where}")
    assert problem in str(error.value)


def test_removed_adapter_key_is_unknown(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"adapters\.mixer: unknown key"):
        compose(tmp_path, SERUM + '[adapters]\nmixer = "x"\n')


@pytest.mark.parametrize(
    "key", ["record_writer", "audio_files", "render_store", "measurer", "visualizer", "sections"]
)
def test_every_fixed_part_and_sections_is_an_unknown_adapters_key(tmp_path: Path, key: str) -> None:
    with pytest.raises(ConfigError, match=rf"adapters\.{key}: unknown key"):
        compose(tmp_path, SERUM + f'[adapters]\n{key} = "x"\n')


def test_load_refuses_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"poser\.toml: cannot read: "):
        load(tmp_path / "poser.toml", tmp_path / "sounds", tmp_path / "renders")


# Building


def refuse(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError(f"building an adapter started a process: {args} {kwargs}")


def test_building_every_built_in_adapter_starts_no_process_and_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = SERUM + "[instruments.serum.sources]\npresets = 'presets'\n"
    composition = compose(tmp_path, text)
    before = files_under(tmp_path)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(subprocess, "run", refuse)

    composition.instruments()
    composition.effects()
    composition.song_formats()
    composition.record_writer()
    composition.render_store()
    composition.analysis_tools()
    assert required_guide(composition)

    assert files_under(tmp_path) == before


@pytest.mark.parametrize("suffix", [".component", ".COMPONENT", ".CoMpOnEnT"])
@pytest.mark.parametrize(
    ("method", "namespace"),
    [("instruments", "instruments.synth"), ("effects", "effects.drive")],
)
def test_composition_refuses_audio_units_before_worker_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    suffix: str,
    method: str,
    namespace: str,
) -> None:
    plugin_path = tmp_path / f"Missing{suffix}"
    text = f'[{namespace}]\nadapter = "pedalboard"\npath = "{plugin_path.name}"\n'
    path = write_config(tmp_path, (SERUM if method == "effects" else "") + text)

    # Only the configuration predicate uses a stand-in on macOS. Backend preflights and
    # filesystem operations keep the real host; Windows exercises its actual platform.
    platform = sys.platform
    if platform == "darwin":
        platform = "win32"
        monkeypatch.setattr(config_module, "sys", SimpleNamespace(platform=platform), raising=False)

    no_plugin_work = Mock(side_effect=refuse)
    for module, name in [
        (instrument_module, "run_isolated"),
        (worker_module, "load_external"),
        (subprocess, "Popen"),
        (subprocess, "run"),
    ]:
        monkeypatch.setattr(module, name, no_plugin_work)

    plugin_stat = Mock(side_effect=AssertionError("configuration inspected the plugin path"))
    real_stat = Path.stat

    def stat(target: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if target == plugin_path:
            plugin_stat()
        return real_stat(target, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat)
    try:
        # Reading the actual TOML remains allowed and lazy; only building rejects the recipe.
        composition = load(path, tmp_path / "sounds", tmp_path / "renders")
        with pytest.raises(ConfigError) as error:
            getattr(composition, method)()

        message = str(error.value)
        assert message.startswith(f"{path}: {namespace}: ")
        assert message.count(str(path)) == 1
        assert message.count(namespace) == 1
        assert "instrument 'synth'" not in message
        assert "effect 'drive'" not in message
        assert "audio unit" in message.lower()
        assert platform in message
        assert "macOS" in message
    finally:
        no_plugin_work.assert_not_called()
        plugin_stat.assert_not_called()


def context_seen(module: ModuleType) -> AdapterContext:
    ((_, (_, _, context)),) = [call for call in module.SEEN if call[0] == "instrument"]
    return context


PATIENCE_CONFIG = '[instruments.x]\nadapter = "{module}:instrument"\n'


@pytest.mark.parametrize(
    ("table", "patience"),
    [
        ("", 1.0),
        ("[render]\n", 1.0),
        ("[render]\npatience = 3\n", 3.0),
        ("[render]\npatience = 0.5\n", 0.5),
        ("[render]\npatience = 2.25\n", 2.25),
    ],
)
def test_render_patience_reaches_the_context_a_factory_receives_through_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str, patience: float
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(tmp_path, PATIENCE_CONFIG + table, module.__name__)

    assert composition.config.patience == patience
    assert type(composition.config.patience) is float
    assert composition.context.patience == patience
    composition.instruments()
    seen = context_seen(module)
    assert seen.patience == patience
    assert type(seen.patience) is float
    assert seen == adapter_context(
        tmp_path, tmp_path / "sounds", tmp_path / "renders", patience=patience
    )


def test_store_keep_records_reads_with_its_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)

    assert compose(tmp_path, PATIENCE_CONFIG, module.__name__).config.keep_records == 3
    text = PATIENCE_CONFIG + "[store]\nkeep_records = 7\n"
    assert compose(tmp_path, text, module.__name__).config.keep_records == 7


def test_render_patience_reaches_every_kind_of_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = (
        PATIENCE_CONFIG
        + '[effects.drive]\nadapter = "{module}:usable_effect"\n'
        + '[adapters]\nframeworks = ["{module}:framework"]\n'
        + 'vocabularies = ["{module}:vocabulary"]\n'
        + "[render]\npatience = 4\n"
    )
    composition = compose(tmp_path, text, module.__name__)

    composition.instruments()
    composition.effects()
    composition.frameworks()
    composition.vocabularies()

    kinds = {factory for factory, _ in module.SEEN}
    assert kinds == {"instrument", "effect", "framework", "vocabulary"}
    assert [args[-1].patience for _, args in module.SEEN] == [4.0] * len(module.SEEN)


def test_a_composition_built_from_a_command_s_own_context_carries_the_config_s_patience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # `export-song` and `init-workspace` parse the config and build the context themselves.
    module = adapters_module(tmp_path, monkeypatch)
    text = (PATIENCE_CONFIG + "[render]\npatience = 3\n").format(module=module.__name__)
    config = parse_config(text, tmp_path / "poser.toml")
    context = compose_adapter_context(tmp_path, tmp_path / "sounds", tmp_path / "renders")
    assert context.patience == 1.0

    composition = Composition(config, context)
    composition.instruments()

    assert composition.context.patience == 3.0
    assert composition.context.scratch is context.scratch
    assert context_seen(module).patience == 3.0
    assert type(context_seen(module).patience) is float


def test_the_context_carries_the_command_s_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = '[instruments.x]\nadapter = "{module}:instrument"\n'
    path = write_config(tmp_path, text, module.__name__)
    path = path.relative_to(tmp_path)
    monkeypatch.chdir(tmp_path)
    args = argparse.Namespace(config=path, sounds_dir=Path("s"), output_dir=Path("/r"))

    load_composition(args).instruments()

    assert context_seen(module) == adapter_context(tmp_path, Path("s"), Path("/r"))


def test_the_context_defaults_to_the_root_s_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = '[instruments.x]\nadapter = "{module}:instrument"\n'
    path = write_config(tmp_path, text, module.__name__)

    load_composition(argparse.Namespace(config=path)).instruments()

    assert context_seen(module) == adapter_context(
        tmp_path, tmp_path / "sounds", tmp_path / "renders"
    )


def test_import_paths_build_test_adapters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(
        tmp_path,
        """
        [instruments.synth]
        adapter = "{module}:instrument"

        [adapters]
        song_formats = ["yaml", "{module}:song_format"]
        frameworks = ["{module}:framework"]
        """,
        module.__name__,
    )

    assert type(composition.instruments()[Identifier("synth")]) is module.MetaInstrument
    assert [type(fmt).__name__ for fmt in composition.song_formats()] == [
        "YamlSongFormat",
        "FakeSongFormat",
    ]
    assert [type(framework) for framework in composition.frameworks()] == [module.Framework]


def one_framework(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use: str) -> Composition:
    module = adapters_module(tmp_path, monkeypatch)
    text = SERUM + f'[adapters]\nframeworks = ["{use}"]\n'
    return compose(tmp_path, text, module.__name__)


@pytest.mark.parametrize(
    ("use", "problem"),
    [
        (
            "{module}:not_a_port",
            "'{module}:not_a_port' made a object, which is not a Framework",
        ),
        ("{module}:NOT_A_FACTORY", "'{module}:NOT_A_FACTORY' is not a factory"),
        ("{module}:missing", "cannot import '{module}:missing'"),
        (
            "no_such_module_for_poser:framework",
            "cannot import 'no_such_module_for_poser:framework'",
        ),
    ],
)
def test_a_factory_that_cannot_build_the_port_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use: str, problem: str
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = SERUM + f'[adapters]\nframeworks = ["{use}"]\n'
    composition = compose(tmp_path, text, module.__name__)

    with pytest.raises(ConfigError) as error:
        composition.frameworks()

    expected = problem.format(module=module.__name__)
    assert str(error.value).startswith(
        f"{tmp_path / 'poser.toml'}: adapters.frameworks[0]: {expected}"
    )


def test_a_factory_raising_another_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    composition = one_framework(tmp_path, monkeypatch, "{module}:raises")

    with pytest.raises(RuntimeError, match="the adapter has a bug"):
        composition.frameworks()


INSTRUMENT_METADATA = {
    "plain-str-adapter-id": ('adapter_id = "fake"', "adapter_id 'fake' is not an Identifier"),
    "empty-adapter-version": ('adapter_version = ""', "adapter_version '' is not a non-empty str"),
}


@pytest.mark.parametrize(
    ("option", "problem"), INSTRUMENT_METADATA.values(), ids=INSTRUMENT_METADATA
)
def test_instrument_metadata_is_checked_when_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: str, problem: str
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = f'[instruments.synth]\nadapter = "{{module}}:instrument"\n{option}\n'
    composition = compose(tmp_path, text, module.__name__)

    with pytest.raises(ConfigError) as error:
        composition.instruments()

    assert str(error.value) == f"{tmp_path / 'poser.toml'}: instruments.synth: {problem}"


ADAPTER_METADATA = {
    "song-format-suffix": (
        'song_formats = ["{module}:plain_suffix_format"]',
        "song_formats",
        "adapters.song_formats[0]: suffixes entry '.json' is not a Suffix",
    ),
    "two-wav-decoders": (
        'decoders = ["wav", "{module}:other_wav_decoder"]',
        "decoders",
        "adapters.decoders: '.wav' is read by both 'wav' and '{module}:other_wav_decoder'",
    ),
    "two-yaml-formats": (
        'song_formats = ["yaml", "{module}:yaml_format"]',
        "song_formats",
        "adapters.song_formats: '.yaml' is read by both 'yaml' and '{module}:yaml_format'",
    ),
}


@pytest.mark.parametrize(
    ("line", "method", "problem"), ADAPTER_METADATA.values(), ids=ADAPTER_METADATA
)
def test_adapter_metadata_is_checked_when_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str, method: str, problem: str
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(tmp_path, SERUM + f"[adapters]\n{line}\n", module.__name__)

    with pytest.raises(ConfigError) as error:
        getattr(composition, method)()

    expected = problem.format(module=module.__name__)
    assert str(error.value) == f"{tmp_path / 'poser.toml'}: {expected}"


def test_options_reach_the_factory_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = """
    [instruments.synth]
    adapter = "{module}:instrument"
    guide = "A note for the guide."
    level = 3
    layers = {{ names = ["a", "b"] }}
    """
    composition = compose(tmp_path, text, module.__name__)

    composition.instruments()

    ((_, (name, options, _)),) = module.SEEN
    assert name == "synth"
    assert dict(options) == {"level": 3, "layers": {"names": ["a", "b"]}}
    with pytest.raises(TypeError):
        options["level"] = 4
    options["layers"]["names"].append("c")
    assert composition.config.instruments[0].spec.options["layers"] == {"names": ["a", "b"]}


def test_a_built_in_adapter_refuses_an_unknown_option(tmp_path: Path) -> None:
    text = SERUM + '[adapters]\nsong_formats = [{{ use = "yaml", loud = true }}]\n'
    composition = compose(tmp_path, text)

    with pytest.raises(ConfigError) as error:
        composition.song_formats()

    assert str(error.value) == (
        f"{tmp_path / 'poser.toml'}: adapters.song_formats[0]: "
        "unknown option 'loud'; this adapter takes no options"
    )


def test_a_pedalboard_option_error_names_the_key(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + "loud = true\n")

    with pytest.raises(ConfigError) as error:
        composition.instruments()

    assert str(error.value) == (
        f"{tmp_path / 'poser.toml'}: instruments.serum: unknown option 'loud'"
    )


def test_an_empty_effects_table_is_valid_and_builds_nothing(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + "[effects]\n")

    assert composition.config.effects == ()
    assert composition.effects() == {}


def test_an_effect_factory_error_names_the_file_and_the_effect(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + '[effects.drive]\nadapter = "pedalboard"\n')

    with pytest.raises(ConfigError) as error:
        composition.effects()

    assert str(error.value) == (
        f"{tmp_path / 'poser.toml'}: effects.drive: path must be non-empty text"
    )


def test_an_effect_factory_that_cannot_build_the_port_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(
        tmp_path,
        SERUM + '[effects.drive]\nadapter = "{module}:not_an_effect"\n',
        module.__name__,
    )

    with pytest.raises(ConfigError) as error:
        composition.effects()

    assert str(error.value) == (
        f"{tmp_path / 'poser.toml'}: effects.drive: "
        f"'{module.__name__}:not_an_effect' made a object, which is not an Effect: it lacks "
        f"adapter_id, adapter_version, render, resolve; if it was written for an earlier poser, "
        f"see {UPGRADING_URL}"
    )


def test_an_instrument_without_pitches_is_a_config_error_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(
        tmp_path,
        '[instruments.old]\nadapter = "{module}:pitchless_instrument"\n',
        module.__name__,
    )

    with pytest.raises(ConfigError) as error:
        composition.instruments()

    assert str(error.value) == (
        f"{tmp_path / 'poser.toml'}: instruments.old: "
        f"'{module.__name__}:pitchless_instrument' made a PitchlessInstrument, which is not an "
        f"Instrument: it lacks pitches; if it was written for an earlier poser, see {UPGRADING_URL}"
    )


def test_effects_build_with_their_options_and_metadata_is_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(
        tmp_path,
        SERUM + '[effects.drive]\nadapter = "{module}:effect"\nadapter_id = "fake"\n',
        module.__name__,
    )

    with pytest.raises(ConfigError) as error:
        composition.effects()

    assert str(error.value) == (
        f"{tmp_path / 'poser.toml'}: effects.drive: adapter_id 'fake' is not an Identifier"
    )


def test_load_imports_no_adapter_module(tmp_path: Path) -> None:
    path = write_config(tmp_path, SERUM)
    script = (
        "import sys\nfrom pathlib import Path\nfrom poser.compose import load\n"
        f"load(Path({str(path)!r}), Path('s'), Path('r'))\n"
        "print(sorted(m for m in sys.modules if m.startswith('poser.adapters')))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, encoding="utf-8"
    )

    assert result.stdout.strip() == "['poser.adapters', 'poser.adapters.loading']"


def test_the_context_s_scratch_imports_the_facility_only_when_first_used(tmp_path: Path) -> None:
    script = (
        "import sys\nfrom pathlib import Path\n"
        "from poser.compose import adapter_context\n"
        "from poser.core.ports import Scratch\n"
        f"root = Path({str(tmp_path)!r})\n"
        "context = adapter_context(root, root / 's', root / 'r')\n"
        "print(isinstance(context.scratch, Scratch), sorted(root.iterdir()) == [],"
        " 'poser.adapters.filesystem' in sys.modules)\n"
        "with context.scratch.directory(parent=root) as directory:\n"
        "    print(directory.parent == root, 'poser.adapters.filesystem' in sys.modules)\n"
        "print(directory.exists())\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, encoding="utf-8"
    )

    assert result.stdout.split("\n")[:3] == ["True True False", "True True", "False"]


def test_each_method_builds_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = """
    [instruments.synth]
    adapter = "{module}:instrument"

    [adapters]
    frameworks = ["{module}:framework"]
    """
    composition = compose(tmp_path, text, module.__name__)

    assert composition.instruments() is composition.instruments()
    assert composition.effects() is composition.effects()
    assert composition.frameworks() is composition.frameworks()
    assert composition.mixer() is composition.mixer()
    composition.analysis_tools()
    composition.guide_blocks()

    assert [factory for factory, _ in module.SEEN] == ["instrument", "framework"]


def test_guide_blocks_hold_each_guide_once_in_order(tmp_path: Path) -> None:
    text = """
    [instruments.serum]
    adapter = "pedalboard"
    path = "Missing.vst3"
    guide = "Serum's note."

    [instruments.keys]
    adapter = "pedalboard"
    path = "Missing Too.vst3"
    """
    composition = compose(tmp_path, text)

    parts = required_guide(composition)

    instruments = composition.instruments()
    assert parts == (
        instruments[Identifier("serum")].guide,  # ty: ignore[unresolved-attribute]
        composition.render_store().guide,  # ty: ignore[unresolved-attribute]
        composition.visualizer().guide,  # ty: ignore[unresolved-attribute]
        TONAL_GUIDE,
        CHORDS_GUIDE,
        KEY_GUIDE,
    )
    for item in composition.config.instruments:
        assert "guide" not in item.spec.options


def test_adapter_spec_options_are_a_read_only_copy() -> None:
    names: list[JsonValue] = ["a"]
    spec = AdapterSpec("gain", {"names": names})
    names.append("b")

    assert spec.options == {"names": ["a"]}
    with pytest.raises(TypeError):
        spec.options["more"] = 1  # ty: ignore[invalid-assignment]


# Frameworks


def test_no_frameworks_key_selects_the_western_preset(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM)

    (framework,) = composition.frameworks()
    assert isinstance(framework, TonalFramework)
    assert framework.name == "tonal"
    assert framework.window_beats == 16
    assert composition.config.preset == "western"
    assert PRESETS["western"]["frameworks"] == ("tonal",)


def test_the_neutral_preset_selects_no_framework(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + '[adapters]\nframeworks = "neutral"\n')

    assert composition.frameworks() == ()
    assert composition.config.preset == "neutral"
    assert TONAL_GUIDE not in required_guide(composition)


def test_a_list_pins_frameworks_and_records_no_preset(tmp_path: Path) -> None:
    text = SERUM + '[adapters]\nframeworks = [{{ use = "tonal", window_beats = 8 }}]\n'
    composition = compose(tmp_path, text)

    (framework,) = composition.frameworks()
    assert isinstance(framework, TonalFramework)
    assert framework.window_beats == 8
    assert composition.config.preset is None
    assert compose(tmp_path, SERUM + '[adapters]\nframeworks = ["tonal"]\n').config.preset is None


def test_a_framework_name_in_place_of_a_preset_suggests_the_list(tmp_path: Path) -> None:
    path = write_config(tmp_path, SERUM + '[adapters]\nframeworks = "tonal"\n')

    with pytest.raises(ConfigError) as error:
        read_config(path)

    assert str(error.value) == (
        f"{path}: adapters.frameworks: unknown preset 'tonal'; presets are neutral, western; "
        'to select the tonal framework alone, write ["tonal"]'
    )


@pytest.mark.parametrize(
    ("value", "where", "problem"),
    [
        (
            '"modern"',
            "adapters.frameworks",
            "unknown preset 'modern'; presets are neutral, western",
        ),
        ("3", "adapters.frameworks", "must be a preset name or a list"),
        ('["modal"]', "adapters.frameworks[0]", "'modal' is not a built-in ('tonal')"),
    ],
)
def test_an_unusable_frameworks_value_is_refused(
    tmp_path: Path, value: str, where: str, problem: str
) -> None:
    path = write_config(tmp_path, SERUM + f"[adapters]\nframeworks = {value}\n")

    with pytest.raises(ConfigError, match=re.escape(f"{path}: {where}: {problem}")):
        read_config(path)


@pytest.mark.parametrize(
    ("value", "where", "problem"),
    [
        ('["tonal", "tonal"]', "adapters.frameworks", "two frameworks are named 'tonal'"),
        (
            '[{{ use = "tonal", window_beats = 0.5 }}]',
            "adapters.frameworks[0]",
            "window_beats: must be a finite number of at least 1, got 0.5",
        ),
        (
            '[{{ use = "tonal", window = 8 }}]',
            "adapters.frameworks[0]",
            "unknown option 'window'",
        ),
    ],
    ids=["duplicate-name", "short-window", "unknown-option"],
)
def test_frameworks_are_checked_when_built(
    tmp_path: Path, value: str, where: str, problem: str
) -> None:
    composition = compose(tmp_path, SERUM + f"[adapters]\nframeworks = {value}\n")

    with pytest.raises(
        ConfigError, match=re.escape(f"{tmp_path / 'poser.toml'}: {where}: {problem}")
    ):
        composition.frameworks()


# Vocabularies


def test_no_vocabularies_key_selects_the_western_preset(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM)

    chords, key = composition.vocabularies()
    assert isinstance(chords, ChordsVocabulary)
    assert isinstance(key, KeyVocabulary)
    assert (chords.name, key.name) == ("chords", "key")
    assert composition.config.vocabulary_preset == "western"
    assert PRESETS["western"]["vocabularies"] == ("chords", "key")
    assert CHORDS_GUIDE in required_guide(composition)
    assert KEY_GUIDE in required_guide(composition)


def test_the_neutral_preset_selects_no_vocabulary(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + '[adapters]\nvocabularies = "neutral"\n')

    assert composition.vocabularies() == ()
    assert composition.config.vocabulary_preset == "neutral"
    assert composition.config.preset == "western"
    assert len(composition.frameworks()) == 1
    assert CHORDS_GUIDE not in required_guide(composition)
    assert KEY_GUIDE not in required_guide(composition)


def test_a_list_pins_vocabularies_and_records_no_preset(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + '[adapters]\nvocabularies = ["chords"]\n')

    (vocabulary,) = composition.vocabularies()
    assert isinstance(vocabulary, ChordsVocabulary)
    assert composition.config.vocabulary_preset is None
    assert composition.config.preset == "western"


def test_a_list_of_key_selects_only_the_key_vocabulary(tmp_path: Path) -> None:
    composition = compose(tmp_path, SERUM + '[adapters]\nvocabularies = ["key"]\n')

    (vocabulary,) = composition.vocabularies()
    assert isinstance(vocabulary, KeyVocabulary)
    assert KEY_GUIDE in required_guide(composition)
    assert CHORDS_GUIDE not in required_guide(composition)


def test_a_vocabulary_name_in_place_of_a_preset_suggests_the_list(tmp_path: Path) -> None:
    path = write_config(tmp_path, SERUM + '[adapters]\nvocabularies = "chords"\n')

    with pytest.raises(ConfigError) as error:
        read_config(path)

    assert str(error.value) == (
        f"{path}: adapters.vocabularies: unknown preset 'chords'; presets are neutral, western; "
        'to select the chords vocabulary alone, write ["chords"]'
    )


@pytest.mark.parametrize(
    ("value", "where", "problem"),
    [
        (
            '"modern"',
            "adapters.vocabularies",
            "unknown preset 'modern'; presets are neutral, western",
        ),
        ("3", "adapters.vocabularies", "must be a preset name or a list"),
        ('["roman"]', "adapters.vocabularies[0]", "'roman' is not a built-in ('chords', 'key')"),
    ],
)
def test_an_unusable_vocabularies_value_is_refused(
    tmp_path: Path, value: str, where: str, problem: str
) -> None:
    path = write_config(tmp_path, SERUM + f"[adapters]\nvocabularies = {value}\n")

    with pytest.raises(ConfigError, match=re.escape(f"{path}: {where}: {problem}")):
        read_config(path)


def test_an_import_path_supplies_a_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    text = SERUM + '[adapters]\nvocabularies = [{{ use = "{module}:vocabulary" }}]\n'
    composition = compose(tmp_path, text, module.__name__)

    (vocabulary,) = composition.vocabularies()
    assert type(vocabulary) is module.Vocabulary
    assert vocabulary.name == "chords"
    assert "## chords labels\n" in required_guide(composition)


@pytest.mark.parametrize(
    ("value", "where", "problem"),
    [
        (
            '["chords", {{ use = "{module}:vocabulary" }}]',
            "adapters.vocabularies",
            "two vocabularies are named 'chords'",
        ),
        (
            '[{{ use = "{module}:vocabulary", name = "Chords" }}]',
            "adapters.vocabularies[0]",
            "name 'Chords' is not a layer name",
        ),
        (
            '[{{ use = "chords", strict = true }}]',
            "adapters.vocabularies[0]",
            "unknown option 'strict'",
        ),
        (
            '[{{ use = "{module}:vocabulary", plain = true }}]',
            "adapters.vocabularies[0]",
            "name 'chords' is not an Identifier",
        ),
    ],
    ids=["duplicate-name", "uppercase-name", "unknown-option", "plain-str-name"],
)
def test_vocabularies_are_checked_when_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str, where: str, problem: str
) -> None:
    module = adapters_module(tmp_path, monkeypatch)
    composition = compose(
        tmp_path, SERUM + f"[adapters]\nvocabularies = {value}\n", module.__name__
    )

    with pytest.raises(
        ConfigError, match=re.escape(f"{tmp_path / 'poser.toml'}: {where}: {problem}")
    ):
        composition.vocabularies()


def test_a_module_that_refuses_the_platform_on_import_names_only_the_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = f"compose_refusing_{uuid.uuid4().hex}"
    (tmp_path / f"{name}.py").write_text(
        "from poser.core.ports import UnsupportedPlatformError\n"
        "raise UnsupportedPlatformError('this platform lacks a runtime')\n",
        encoding="utf-8",
        newline="\n",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    composition = compose(tmp_path, '[instruments.x]\nadapter = "{module}:instrument"\n', name)

    with pytest.raises(UnsupportedPlatformError) as raised:
        composition.instruments()

    assert str(raised.value) == "this platform lacks a runtime"
