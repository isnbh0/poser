# Upgrade a studio

A studio that depends on poser from Git runs the commit its `uv.lock` pins; one with an editable
path source runs whatever that checkout holds, and the lock step changes nothing. To move a studio
to the latest poser, run these from the studio:

```bash
uv lock --upgrade-package poser &&
uv run update-guide &&
uv run update-guide --check &&
uv run check-instruments
```

In PowerShell, run these lines in order and stop at the first that fails:

```powershell
uv lock --upgrade-package poser
uv run update-guide
uv run update-guide --check
uv run check-instruments
```

Then load every song, which needs no plugins; each song that fails prints its error:

```bash
find songs \( -name '*.yaml' -o -name '*.yml' -o -name '*.py' \) -exec uv run read-song {} \; \
  > /dev/null
```

In PowerShell:

```powershell
Get-ChildItem songs -Recurse -File | Where-Object { $_.Extension -in '.yaml', '.yml', '.py' } | ForEach-Object { uv run read-song $_.FullName > $null }
```

A studio that also uses the `poser_scsynth` adapter upgrades it with poser in one lock step, as
[its README](../packages/poser-scsynth/README.md#add-the-adapter-to-a-studio) shows, in place of
`uv lock --upgrade-package poser`.

`update-guide` rewrites `POSER.md` for the new poser; until then, `update-guide --check` reports
`POSER.md is out of date`. `AGENTS.md`, `poser.toml`, and songs are yours and are never rewritten.
If a command fails after the upgrade, find its message below, newest change first, and apply the
fix. A change listed here applies to every studio that last ran a poser from before it.

The search pairs below recurse through files and report matching lines. The device-name pair
ignores case and searches both `songs` and `poser.toml`; the `bar_dbfs` and mode pairs are
case-sensitive and search `.` and `songs`, respectively. PowerShell's `-Force` includes hidden
files and folders in these searches. When there are no matches, `grep` exits with status 1, not a
search error; the PowerShell pipeline instead succeeds with no output.

## Pooled and concurrent rendering

- **New:** units whose upstream stems are ready now render concurrently, up to `[render]
  concurrency` in `poser.toml` (`min(CPU count, 4)` by default; `concurrency = 1` renders
  serially). A unit still waits for its upstream stems, and identical render inputs render once.
  `[render] pool` (default `true`) serves renders through persistent worker processes grown lazily
  up to `concurrency` per plugin-set key; setting `pool = false` restores fresh one-shot processes
  per render to save idle worker memory.

- **New:** a Pedalboard instrument in `poser.toml` accepts `keep = true` (`false` by default),
  allowing a pooled worker to keep that plugin loaded between renders after a state-restoration
  check runs once per worker before reusing a kept plugin. `keep` is part of the sound's identity,
  so changing it re-renders that instrument's stems once.

- **New:** `render-song` now prints a timing summary line on standard output
  (`rendered N units (X.Xs audio) in Y.Ys (Z.Zx realtime)`, omitted under `--json`), and each
  newly rendered unit stores its `"timing"` (`seconds`, `audio_seconds`) in `meta.json` under
  `objects/`.

- **New:** `RenderRequest`, `EffectRenderRequest`, and `GroupRenderRequest` carry an optional
  `workers: WorkerPool | None = None` field, and `render_song` / `export_song` accept
  `workers_factory` (and `workers` on `render_song`).

- **Symptom:** every Pedalboard stem renders again once on the first `render-song` after upgrading,
  and songs using those stems re-analyze once.
  **Cause:** Pedalboard now batches consecutive event-free or eventful chunk runs into single plugin
  calls capped at 32 chunks (about 31.7 s), raising `PedalboardInstrument.adapter_version` from `5`
  to `6`, which re-renders Pedalboard stems once and re-analyzes songs once. The spectrogram
  visualizer also narrowed its overlap from `1536` to `512` (keeping a `2048`-sample window).
  **Fix:** nothing; stems and keyed records from after the first run are cached as before.

## Content-addressed analysis records

- **Symptom:** a script reading `report.json` finds no `run` key or no new numbered directories
  under `history/`.
  **Cause:** complete analysis records are now content-addressed under `records/<record_key>/`
  rather than numbered in `history/`. Legacy `history/` folders are left untouched and never
  written or pruned again. In `report.json` (`CompleteReport` and `IncompleteReport`), `run` is
  removed and replaced by `record_key` (and `mix_key` on `CompleteReport`). Incomplete analyses no
  longer publish records; they write only a `.tmp-records-<key>` draft swept by the next analysis.
  A failed render or analysis that publishes nothing now restores `latest` to the record that was
  current when the run began (when still present).
  **Fix:** read `record_key` (and `mix_key` on complete reports) instead of `run`, and read the
  current record through `latest/` or `records/<record_key>/`.

- **Symptom:** an exported `manifest.json` fails validation expecting `schema_version` 2 or `run`.
  **Cause:** the delivery manifest bumped from `schema_version` 2 to 3 in `poser.core.delivery`
  and replaced `run` with `record_key`.
  **Fix:** update consumers of `manifest.json` to expect `schema_version` 3 and read `record_key`.

- **Symptom:** on Windows without long paths enabled, a song whose studio and song path exceed
  152 characters is refused even though 165 worked before.
  **Cause:** an incomplete analysis's `.tmp-records-<64-hex>` draft under `records/` is deeper than
  `objects/<64-hex>/`, narrowing the non-long-path studio-plus-song budget from 165 to 152 characters.
  **Fix:** shorten the studio or song path to at most 152 characters together, or enable Windows
  long paths as [Prerequisites](setup.md#prerequisites) shows.

- **New:** `uv run prune-records <song>` keeps the newest `[store] keep_records` keyed records
  (`3` by default; `--keep N` overrides) and deletes older ones oldest first, never deleting
  `latest`, drafts, or `history/`. Stems pinned by deleted records are collected by the next
  store-changing run's sweep.

- **Symptom:** Python callers or protocol implementations of `poser.core.ports` fail with
  `TypeError` or missing-attribute errors on `SongStore`, `UnitDraft`, `RecordDraft`, `Mixer`,
  `Measurer`, or `Visualizer`.
  **Cause:** `SongStore` dropped `keep_units` in favor of `sweep` with `plan_keys`, `remove_unit`
  now refuses record-pinned keys, `UnitDraft` gained `time`, `write_unit` dropped `replace`,
  `write_record` and `record_path` take `record_key` instead of `run`, `RecordDraft` dropped `run`,
  and `SongStore` gained `record_keys`, `latest_key`, `point_latest`, and `prune_records`. `Mixer`,
  `Measurer`, and `Visualizer` now require a `definition` property included in `record_key`.
  **Fix:** update callers and protocol implementations to the current protocols in `poser.core.ports`.

## Progress-based render watching

- **Symptom:** code outside poser calling `Instrument.render`, `Effect.render`,
  `GroupEffect.render_group`, `render_song`, `export_song`, or `check_instrument` fails with
  `TypeError` for an unexpected `timeout_s` argument, or fails importing
  `poser.cli.common.RENDER_TIMEOUT_S`.
  **Cause:** the fixed 120 s timeout (`RENDER_TIMEOUT_S`) and every `timeout_s` parameter were
  removed in favor of progress-based watching in `poser.core.watching` (`Watch`, `Watcher`,
  `Stopwatch`). Each adapter enforces its own quiet stall limits and overall cap, scaled by
  `AdapterContext.patience`.
  **Fix:** drop `timeout_s` from those signatures and calls, stop importing `RENDER_TIMEOUT_S`,
  and use `poser.core.watching` scaled by `context.patience` in custom adapters.

- **New:** slow machines can multiply every adapter's render limits in `poser.toml` instead of
  hitting timeouts (the default is `1.0`):

  ```toml
  [render]
  patience = 3
  ```

- **Symptom:** every Pedalboard stem renders again once on the first `render-song` after upgrading.
  **Cause:** Pedalboard now renders in block-aligned chunks of about one second
  and reports progress per chunk, raising `PedalboardInstrument.adapter_version` from `4` to `5`.
  **Fix:** nothing; renders after the first are cached as before.

## Python pin

- **Symptom:** the studio has no `.python-version`, and `uv run python -V` prints a Python newer
  than 3.13.
  **Cause:** new studios pin Python 3.13, the primary version poser's CI tests, in
  `.python-version` (CI tests 3.13 and 3.14). A studio created before that records only
  `requires-python = ">=3.13"`, so uv may choose an untested newer interpreter such as 3.15+.
  **Fix:** run `uv python pin 3.13` once from the studio, then `uv sync`.

## Names Windows cannot hold

- **Symptom:** a song or `poser.toml` that loaded before now fails on every platform with a
  message such as `TrackName must not be 'aux': Windows reserves it as a device name`,
  `Windows drops a trailing dot or space`, or `Windows forbids ':' in a name`.
  **Cause:** poser uses these names as file and folder names: tracks, instruments, preset
  sources, saved sounds, effect recipes, and each part of a song's or an include's path. Each must
  name the same file on every platform, so poser refuses a name Windows cannot hold: a device
  name, which is `con`, `prn`, `aux`, `nul`, `conin$`, `conout$`, `com1` to `com9`, `lpt1` to
  `lpt9`, or `com` or `lpt` with `¹`, `²`, or `³`, in any case, alone or before a dot, as in
  `aux.txt`; a name that ends in a dot or a space; or one holding `<`, `>`, `:`, `"`, `/`, `\`,
  `|`, `?`, `*`, or a control character.
  **Fix:** rename it, such as the track `aux` to `aux-bus`, and rename what refers to it.
  Search for candidate device names, including those with ASCII digits:

  ```bash
  grep -rniwE 'con|prn|aux|nul|conin\$|conout\$|com[1-9]|lpt[1-9]' songs poser.toml
  ```

  In PowerShell:

  ```powershell
  @(Get-ChildItem songs -Recurse -File -Force; Get-Item poser.toml) | Select-String -Pattern '(?<!\w)(?:con|prn|aux|nul|conin\$|conout\$|com[1-9]|lpt[1-9])(?!\w)'
  ```

  The PowerShell pattern uses lookarounds to keep the whole-word behavior even after the literal
  `$` in `conin$` and `conout$`. These are candidate searches, not exhaustive Windows-name
  validation: they can match names such as `aux-bus` that poser permits and miss other forbidden
  names, including device names with superscript digits.

## Song meter

- **New:** a song may carry an optional `meter` key: spans that each give the length of a bar in
  beats, such as `{beat: 0, bar: 4}`, in Python `meter=Meter([MeterSpan(0, 4)])`. `read-song`
  prints the meter and names the bars each range of beats covers, as in
  `beats 0-16 (bars 1-4)`, and `--json` carries the metered stretches as `meter`.
  `Meter.beat_of` gives the beat a bar starts on. A remainder shorter than 0.25 beats after the
  last bar line joins the bar before it, so a song whose last notes ring just past that line
  declares a plain `{beat: 0, bar: 4}` and gains no extra bar. Meter never changes audio, and a
  song without one loads, renders, and prints as before.

- **Symptom:** a script reading `report.json` finds no `bar_dbfs` under `measurements`.
  **Cause:** levels are `span_dbfs`, one per entry of the report's `spans`, which gives each
  level's beats and, where the song declares a meter, its bar number.
  **Fix:** read `span_dbfs`. For a song without a meter the spans are the old 4-beat bars, except
  that the last one stops at the song's last beat and no longer includes the tail, and a last
  span that would be shorter than 0.25 beats joins the one before it. Each span's bounds are
  computed from its own beats, so a bound can move by one sample and a value can differ slightly
  from the old `bar_dbfs` value. No command reads the studio's own prose, so also search it for
  the old name:

  ```bash
  grep -rn bar_dbfs .
  ```

  In PowerShell:

  ```powershell
  Get-ChildItem . -Recurse -File -Force | Select-String -Pattern 'bar_dbfs' -CaseSensitive
  ```

  Also search for text that calls the levels bars: song docstrings, notes, and instrument notes
  in `poser.toml`.

- **New:** `tonal` reads windows of whole declared bars: where a song declares a meter, a window
  is `window_bars` bars, four unless set beside `window_beats` under `[adapters] frameworks`,
  and a change of meter starts a new window. Where a song declares none, a window is still
  `window_beats` beats. A last window shorter than half a window is read together with the one
  before it, so a song without a meter reads as before unless its length leaves such a
  remainder.

## Mark checks and key modes

- **New:** `read-song` compares each `key` and `chords` mark with the notes inside its span, and
  prints `warning: <detail>` under a mark the notes contradict and `unchecked: <reason>` under
  one it could not judge. `--json` carries the result as `check` on each mark. Neither line
  changes the exit code, and `POSER.md` states each rule. A mark may set `deliberate: true`, in
  Python `Mark(0, 4, "C", deliberate=True)`, to say its label is intended; its warning then
  prints as `deliberate: <detail>`. A script that passes a graph to
  `poser.core.interpreting.interpret_marks` passes a `ScoreRequest` instead, such as
  `ScoreRequest.default(graph)`.

- **New:** a key names any of the seven modes, as in `D dorian`, so search the songs for marks
  and comments where `minor` or `major` stood in for a mode:

  ```bash
  grep -rnE "minor|major" songs
  ```

  In PowerShell:

  ```powershell
  Get-ChildItem songs -Recurse -File -Force | Select-String -Pattern 'minor|major' -CaseSensitive
  ```

## No initialization journal

- **Symptom:** a studio has a `.poser-init/` directory and a `.poser-init/` line in `.gitignore`.
  **Cause:** `init-workspace` used to keep a recovery journal there; it now creates files without
  overwriting and removes what it wrote on failure, so it keeps no journal.
  **Fix:** delete the `.poser-init/` directory and its `.gitignore` line, or leave them; nothing
  reads them.

## Report statuses and shape

- **Symptom:** a script reading `report.json` finds no `peak_dbfs` on a node or the mix, no
  `mix` key, or no `stale_stem` or `missing_stem` status.
  **Cause:** a report's `status` is `complete` or `incomplete`, and only a complete report has a
  `mix`. Each node carries only the fields its `status` gives it, with metrics nested under
  `measurements`. Analysis reports a node the render plan cannot key with the status
  `render-song` gives it.
  **Fix:** read metrics under `measurements`, and branch on the report's `status` and each node's
  `status`. Treat `not_rendered` as the old `missing_stem` and `stale_stem`; `unreadable_stem` is
  fixed by `render-song --force`; `unknown_sound`, `load_failed`, `unsupported_pitch`, and
  `upstream_failed` mean what `render-song` reports for them. A readable node of an incomplete
  analysis is `measured`, with no `spectrogram`.

## Render store layout

- **Symptom:** `latest/mix.wav` is missing, or a report's `path` and `spectrogram` values are not
  absolute.
  **Cause:** each analysis is now a numbered record in `history/`, laid out like an export
  bundle, and `latest` is a link to the newest complete record.
  **Fix:** the mix is `latest/audio/mix.wav`, and report paths are relative to the record. Old
  `stems/` and `stamps/` directories in a song's render directory may be deleted; poser no
  longer reads them, and every track renders again once. The first analysis replaces an old
  `latest/` directory with the link.

- **Symptom:** a script finds no stems under `stems/`, or no spectrograms under node names.
  **Cause:** a rendered unit is stored once under `objects/<node_key>/`, as `meta.json` and
  numbered stems, and a record numbers its spectrograms in `images/`, as in `node-0.png`.
  **Fix:** read stems through a record's `audio/` directory and `report.json`, whose paths are
  relative to the record. Records in `history/` written before the upgrade keep their old
  layout.

## Fixed adapters and no report sections

- **Symptom:** a command fails with `adapters.<key>: unknown key` for `record_writer`,
  `audio_files`, `render_store`, `mixer`, `measurer`, `visualizer`, or `sections`.
  **Cause:** these parts each have one implementation and are no longer configurable. Custom
  implementations of the record writer, audio files, render store, mixer, measurer, visualizer,
  and report-section ports are no longer supported.
  **Fix:** delete the key; poser uses its built-in adapter.

- **Symptom:** `report.json` no longer has `sections` keys on nodes or the mix.
  **Cause:** report sections are removed, and section defects no longer exist.
  **Fix:** read the remaining fields.

## Render keys digest render inputs

- **Symptom:** every track renders again on the first `render-song` after upgrading.
  **Cause:** a node's `node_key` is now the digest of exactly what its render receives, so every
  stored key stops matching once. Nodes in one cycle group share one key, and a report's
  `sound_key` is null for a delay.
  **Fix:** nothing; the renders after the first are cached as before.

## Typed graph nodes

- **Symptom:** a script song fails with `cannot import name 'Node' from 'poser'`.
  **Cause:** each kind of graph node is now its own type, so a node cannot carry another kind's
  payload.
  **Fix:** replace `Node("x", "track", ...)` with `TrackNode("x", ...)`, and likewise
  `Node("x", "effect", ...)` with `EffectNode` and `Node("x", "delay", ...)` with `DelayNode`,
  dropping the kind argument. For annotations, use `GraphNode`.

- **Symptom:** a custom effect adapter's `render_group` fails with `AttributeError` on
  `member.recipe` or `member.delay_samples`.
  **Cause:** a cycle group's members are now `EffectMember` (with `recipe`) or `DelayMember` (with
  `delay_samples`); `GroupMember` is gone.
  **Fix:** match on the member's type and read only that type's field.

## Frameworks read graphs

- **Symptom:** a custom framework fails with `AttributeError: 'Graph' object has no attribute
  'tracks'`, or its `Song` branch never runs.
  **Cause:** a framework's `ScoreRequest.song` is now always a `Graph`, whether the song is a
  YAML file or a script. A YAML song's tracks are its graph's track nodes.
  **Fix:** read track nodes from `song.track_nodes`, and stop branching on `Song`.

## Song marks

- **Symptom:** a YAML song fails to load with `cannot read <song>: duplicate key '<key>' at line
  <n>`.
  **Cause:** the YAML loader used to keep the last of two equal keys in a mapping and drop the
  other silently; it now refuses any repeated key.
  **Fix:** remove or rename the duplicate key at that line.

- **New:** a song may carry an optional `marks` key: layers of the author's labels over spans of
  beats, such as `chords` or `parts`. Marks never change audio or readings.

- **New:** a song may carry a `chords` layer, such as `{beat: 0, end: 4, text: Am7}`, and
  `read-song` shows the parsed chords above the framework readings; other layers show as text.
  `[adapters] vocabularies` selects what reads layers, by preset or list, as `[adapters]
  frameworks` does; the default `western` preset reads `chords`. A studio that sets
  `frameworks = "neutral"` may also want `vocabularies = "neutral"`.

- **New:** a `key` layer, such as `{beat: 0, end: 64, text: A minor}`, states the song's key, and
  `read-song` shows it above `tonal`'s inferred key. Studios on the `western` preset read it
  automatically; a studio with a pinned `vocabularies` list adds `"key"` to it.

## Framework-neutral pitch and readings

- **Symptom:** `update-guide`, `check-instruments`, and other commands that build instruments
  fail with `… made a <Class>, which is not an Instrument: it lacks pitches; …`.
  **Cause:** an instrument adapter outside poser predates the `pitches` property of the
  `Instrument` port. poser's own adapters already declare it.
  **Fix:** add the property to the adapter class:

  ```python
  from poser.core.performance import PitchSupport


  class MyInstrument:
      @property
      def pitches(self) -> PitchSupport:
          return PitchSupport.SEMITONES  # CONTINUOUS if it plays any pitch, such as 60.5
  ```

  An adapter that wraps another instrument can return the wrapped instrument's `pitches`.
  Declaring the property changes no audio, so `adapter_version` stays the same.

- **Symptom:** code outside poser that reads `Note.pitch` fails on a value such as `60.5`.
  **Cause:** a pitch is any number from 0 to 127; a whole pitch is still an `int`.
  **Fix:** accept floats in that code. Songs whose pitches are all whole are unaffected.

- **New:** `uv run read-song <song>` reads a song's notes through frameworks, by default the
  `western` preset's tonal key reading. To read nothing, set `frameworks = "neutral"` in an
  `[adapters]` table in `poser.toml`, then run `uv run update-guide`. A track can set
  `pitched: false` to stay out of readings; its pitches must then be whole.

Songs whose pitches are all whole render the same audio.

## Adapter context scratch

- **Symptom:** a custom adapter's tests fail with `TypeError` constructing `AdapterContext`, which
  lacks a `scratch` argument.
  **Cause:** `AdapterContext` now carries `scratch`, the port adapters use for temporary
  directories. Its cleanup retries files Windows reports as held and never fails the work.
  **Fix:** build contexts with `poser.compose.adapter_context(root, sounds_dir, renders_dir)`, or
  pass any object whose `directory()` satisfies `poser.core.ports.Scratch`. In the adapter,
  replace `tempfile.TemporaryDirectory()` with `context.scratch.directory()`.

- **Symptom:** code outside poser that calls `render_song`, `export_song`, `check_instrument`, or
  `save_sound` fails with `TypeError` naming `scratch`.
  **Cause:** these use cases take a required `scratch` keyword argument.
  **Fix:** pass `scratch=composition.context.scratch` from the composition that built the
  instruments.
