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

## Note voices and truncations

- **Symptom:** an adapter that builds or reads performances fails with `TypeError:
  NoteOn.__init__() missing 1 required positional argument: 'velocity'` or `AttributeError:
  'NoteOff' object has no attribute 'pitch'`; a `Performance` raises `ValueError: ... ends voice
  60, which has no note-on before it` or `... ends voice 0, which already has a note-off`; a
  script reading `render-song --json` or `report.json` meets a new `truncations` list; a script
  reading `measurements` with a fixed key set meets the new `true_peak_dbtp` key; a mix newly
  fails `headroom` on the same audio, since true peak sits at or above sample peak; a scsynth
  sound fails to load with a message about its `expressions` table; or the first
  `analyze-song` after upgrading measures a song again.
  **Cause:** events changed shape, and the scsynth sidecar's `expressions` key is now validated:
  it maps only `pressure` or `timbre` to parameter names other than `freq` and `gate`, with no
  parameter shared between the two or with `cc`.
  - `NoteOn(sample, pitch, velocity)` is now `NoteOn(sample, voice, pitch, velocity)`. Each
    note-on starts a voice, numbered from 0 in note-on order.
  - `NoteOff(sample, pitch)` is now `NoteOff(sample, voice)`, and names the voice it ends. A voice
    has at most one note-off, and may have none.
  - `Expression(sample, voice, kind, value)` is new. `bend` is semitones relative to the
    note-on's pitch, and `pressure` and `timbre` run from 0 to 1. Each kind of a note with that
    expression gets an event at the note's start sample with its first value. A sound receives
    an event only if its `ResolvedSound.expressions` declares the kind; a track with a note
    using an undeclared kind is skipped as `unsupported_expression`, so an adapter that declares
    nothing never receives one.
  - `ResolvedSound.voices` defaults to `Voices.PER_PITCH` (import `Voices` from
    `poser.core.ports`). An adapter that declares nothing gets same-pitch overlaps truncated
    before rendering: the earlier note ends where the later one starts, or is dropped when both
    start together. Declare `Voices.PER_NOTE` to receive overlaps unchanged.
  - Each truncation is reported in `render-song --json`, where every node has a `truncations`
    list, and in the report's `truncations`, a key that every report from this version holds.
  - Every `measurements` object, a node's and the mix's, holds a new `true_peak_dbtp`, measured
    per ITU-R BS.1770-5 Annex 2, and `headroom` fires when the mix's `true_peak_dbtp` is above -1
    dBTP, not its `peak_dbfs`.
  - `integrated_lufs` values shift: loudness is measured at the file's own sample rate, trimmed to
    whole 100 ms blocks, with mono counted as one channel.
  - The mix entry holds `region_levels`, `marker_levels`, and `dropout_candidates`, which every
    report from this version carries; the guide's "Reading the analysis" table defines them.
  - The report's `spans` run to the window's end instead of the song's last beat. A final span
    that ends at the window's end now appears in `spans`, and it may be partial. A span that
    starts before the window starts at it.

  - `render-song`'s table shows `CHANGES` where it showed `CACHED`, and its `--json` entries gain
    `changes` and keep `cached`. A removed node's entry has `status` null, which the guide's
    "Rendering" section describes. The guide's "Reading `changes`" lists the values and what each
    means.
  - Every keyed node of a report, and its `mix`, holds a new `inputs` key, its digests per cause.
    A report without `inputs` does not parse, so a record of an older schema is no baseline, and
    the first run after upgrading reads `?`.

  Records carry schema version 6, which is part of every record key.

  **Fix:** keep a voice map for the whole performance, not per call, and end the note its voice
  started:

  ```python
  voices: dict[int, float] = {}  # Voice to pitch, for the whole performance.
  for event in performance.events:
      match event:
          case NoteOn():
              voices[event.voice] = event.pitch
              start(event.sample, event.pitch, event.velocity)
          case NoteOff():
              end(event.sample, voices[event.voice])
  ```

  Raise the adapter's version so cached stems render again. The re-measure happens once per song.
  If a scsynth sound's JSON already holds an unrelated `expressions` key, rename or remove it.

## Gain lanes in reports and records

- **Symptom:** a script reading `report.json` fails on a node's `gain`, or the first
  `analyze-song` after upgrading measures a song again.
  **Cause:** a node's `gain` is a number of decibels, or an object `{"lane": [...]}` holding a gain
  lane's points. Records carry schema version 3, which is part of every record key, so a record
  written under an earlier version is never reused.
  **Fix:** handle both a number and an object when reading `gain`. The re-measure happens once per
  song, and older records stay in `history/` unread.

## Song format: positions, markers, regions, automation

- **Symptom:** a song fails to load with `This song uses the format before markers and
  automation`, or a Python song fails with `unexpected keyword argument 'beat'`, `'cc'`,
  `'marks'`, or `'gain_db'`, or with `cannot import name` for `TrackNode`, `Mark`, `Marks`, or
  `ControlChange`.
  **Cause:** a song places notes and automation by position, so a note has `at` in place of
  `beat`, and a position may be beats, seconds, or a named marker. Controller changes are
  automation lanes, labels are regions, and graph gains are `gain`.
  **Fix:** upgrade each YAML song with `upgrade-song`, which rewrites it in place, keeps its
  comments and key order, and leaves a song already in the new format untouched. It plays the
  same notes at the same samples:

  ```bash
  uv run upgrade-song <song-path>
  ```

  In PowerShell:

  ```powershell
  uv run upgrade-song <song-path>
  ```

  To upgrade every YAML song in a studio:

  ```bash
  find songs \( -name '*.yaml' -o -name '*.yml' \) -exec uv run upgrade-song {} \;
  ```

  In PowerShell:

  ```powershell
  Get-ChildItem songs -Recurse -File | Where-Object { $_.Extension -in '.yaml', '.yml' } | ForEach-Object { uv run upgrade-song $_.FullName }
  ```

  `upgrade-song` prints `<path>: upgraded`, `needs upgrading`, or `already current`. `--check`
  writes nothing and exits 1 if any song needs upgrading. A file it cannot convert is left
  unchanged, with the reason printed, and the other files still run; the exit status is 2 if any
  file failed. One case needs a hand edit: a `linear` controller change that ramps into several
  changes at one beat with different values, where the message names the track and the `cc`
  index. Rewrite that ramp by hand, then run `upgrade-song` again. Several changes at one beat
  otherwise collapse to the last, which is what played before. When a controller's first beat
  holds several changes with different values and lies above beat 0, `upgrade-song` also inserts
  a step point at beat 0 that holds the first of those values, which the old playback held from
  the start.

  Python songs are upgraded by hand, with this table:

  | Before | Now |
  |---|---|
  | `Note(beat=...)` | `Note(at=...)` |
  | `ControlChange(...)` in `cc=[...]` | `Point(...)` in `automation={"cc:74": [...]}`, one list per controller |
  | `Mark(beat, end, text)`, `Marks(...)`, `marks=` | `Region(start, end, text)`, `Regions(...)`, `regions=` |
  | `TrackNode`, `Graph.track_nodes` | `InstrumentNode`, `Graph.instrument_nodes` |
  | `gain_db=` on `Wire` and nodes | `gain=` |
  | `poser.core.marks` | `poser.core.regions` |
  | `interpret_marks`, `ParsedMark`, `AuthoredMarks`, `marks_to_data` | `interpret_regions`, `ParsedRegion`, `AuthoredRegions`, `regions_to_data` |

  A position is a number of beats, a duration such as `"250ms"` or `"1.5s"`, or a marker such as
  `"slam + 2"`. A song may add `markers`, a `window`, and a `preroll`; none is required, and the
  guide's Songs section describes them. `notes()` takes `at` where it took `beat`. `swing`
  accepts only positions in beats, and `humanize` may move a note before beat 0.

  Scripts that read poser's output change too. `read-song --json` has `"regions"` where it had
  `"marks"`, and its text headings read `<layer> regions`. `render-song --json` names each node's
  result `"node"` where it had `"track"`, and its table header reads `NODE`. The report's node
  `gain_db` is `gain`, and the node kind `"track"` is `"instrument_track"`. Stems cover the render
  span, which holds the window and any preroll, while the mix and every delivered file hold
  exactly the window. Unit keys change once, so every track renders again.

  Check that every song loads with the song loop at the top of this guide, which runs `read-song`
  on each.

## Python pin

- **Symptom:** the studio has no `.python-version`, and `uv run python -V` prints a Python newer
  than 3.13.
  **Cause:** new studios pin Python 3.13, the version poser's CI tests, in `.python-version`. A
  studio created before that records only `requires-python = ">=3.13"`, so uv may choose a newer
  interpreter, which poser does not test.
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
