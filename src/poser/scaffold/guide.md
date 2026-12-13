# Composing with poser

## Operational contract

poser renders songs through configured instruments and measures the result.

- Creator intent and owner requirements in `AGENTS.md` override this guide and any advice.
- Preserve owner work.
- If composition was requested, continue after successful setup without asking again; ask only
  for missing consequential intent or permissions.
- Playback requires permission. Report a song as "not auditioned" unless someone listened;
  starting a player is not listening.
- A passing analysis means no defects were found.
- Never deliver an earlier mix as current after a failed attempt.

## Songs

Defaults are Python (`.py`, with `build()` returning a `Song`) and YAML (`.yaml` or `.yml`).
`adapters.song_formats` can enable either, both, or other formats; consult `poser.toml` and the
adapters. If present and YAML is enabled, `songs/demo.yaml` shows that form. Every song format
uses the same keys and checks. A position is a number of beats, a duration such as `"250ms"` or
`"1.5s"`, a marker name, or a marker with an offset such as `"slam + 2"` or `"slam - 69ms"`, and
a duration in a note is a number of beats or `"250ms"`; pitches are numbers on the MIDI scale:
middle C is 60, A4 is 69 = 440 Hz, and each whole step of 1 is a twelve-tone equal-tempered
semitone. Any number from 0 to 127 is allowed, so 60.5 is a quarter tone above middle C. An
instrument plays either any pitch or only whole pitches, and a fractional pitch on a whole-pitch
instrument fails as `unsupported_pitch`; poser's own adapters say which in their sections of this
guide. Mark a track `pitched: false` when its pitches pick drums or other mapped sounds rather than
notes; its pitches must then be whole, and it is left out of readings but sounds the same.
The song renders from its render start to the end of its window, which must take at most 3600
seconds. Without `window`, the window runs from 0 seconds to two seconds after the last note end or
`cc:` automation point. Without `preroll`, the render starts at the earlier of the window's start
and the earliest event, a `cc:` automation point included. With `preroll`, the render starts that long before
the window. A note must start at or after the render start and before the window's end. Every
delivered file holds the window only. Without `preroll`, moving the earliest event before the
window moves the render start and changes every track's render inputs, so declare a `preroll` (and
a `window`) to pin the keys against that edit.

Every note plays on its own voice, ended by its own note-off. An instrument that sounds one voice
per pitch cannot play two notes of one pitch at once, so, as DAWs' overlap removal does, when a
later note of a pitch starts before an earlier one ends, the earlier note ends where the later one
starts, and a note that starts with a later note of its pitch does not sound. A truncation never
fails a render or an analysis: both `render-song` and `analyze-song` print a line for each one,
including when the stem comes from the cache, `render-song --json` lists them under each node's
`truncations`, and the report's `truncations` holds them. An instrument that sounds a voice per
note plays overlapping notes in full.

When the script format is enabled, write song scripts that import `poser` directly and run in
this project's environment; omit any PEP 723 header. Loading a Python song runs its `build()`
code, so load only trusted scripts. This short song shows the form:

```python
from poser import Meter, MeterSpan, Song, Track, notes


def build() -> Song:
    track = Track(name="example", sound="{first_instrument}", notes=notes([60], 0, 1, 100))
    return Song(bpm=100, tracks=(track,), meter=Meter([MeterSpan(0, 4)]))
```

| Key | Where | Type | Range |
|---|---|---|---|
| `bpm` | song | number | above 0 |
| `tracks` | song | list of tracks | names unique |
| `name` | track | text | letters, digits, `_`, `-`; not a name Windows reserves, such as `con` or `aux` |
| `sound` | instrument track | text | a name from `uv run list-sounds` |
| `effects` | track, optional | list of recipe names | names from `poser.toml` `[effects]` |
| `notes` | instrument track | list of notes | |
| `clips` | audio track | list of clips | at least one; a track has `clips`, or `sound` and `notes`, never both |
| `gain` | track; clip, optional | decibels; a track's may be a list of points | -60 to 12 |
| `automation` | track, optional | target names to lists of points | a target is `cc:<n>`, n from 0 to 119, on an instrument track |
| `pitched` | track, optional | true or false | false for drums and other key-mapped sounds |
| `markers` | song, optional | marker names to positions | names are lowercase letters, digits, `_`, `-`, starting with a letter; a value is an absolute position, not another marker |
| `window` | song, optional | mapping with `start` and `end` | `end` after `start` |
| `preroll` | song, optional | beats or duration | 0 or more |
| `file` | clip | text | a path relative to the song file, inside the song's directory |
| `offset` | clip, optional | beats or duration | 0 or more |
| `fade_in` | clip, optional | beats or duration | 0 or more; with `fade_out`, at most the clip's `length` |
| `fade_out` | clip, optional | beats or duration | 0 or more; with `fade_in`, at most the clip's `length` |
| `at` | note; point; clip | position | |
| `beat` | meter span | number | 0 or later |
| `start` | region; window | position | |
| `pitch` | note | number | 0 to 127 |
| `length` | note; clip | beats or duration | above 0 |
| `velocity` | note | integer | 1 to 127 |
| `value` | point | integer; decibels or `off` in a `gain` lane | 0 to 127 for a `cc:<n>` target; -60 to 12 or `off` for a `gain` lane |
| `shape` | point, optional | `step` or `linear` | |
| `expressions` | note, optional | `bend`, `pressure`, `timbre` to lists of points | `bend` -48 to 48 semitones, `pressure` and `timbre` 0 to 1 |
| `regions` | song, optional | layer names to lists of regions | lowercase letters, digits, `_`, `-`, starting with a letter or digit |
| `end` | region; window; meter span, optional | position; number for a meter span | after `start` or `beat` |
| `text` | region | text | one line, no leading or trailing spaces |
| `deliberate` | region, optional | `true` or `false` | true when the label is intended despite the notes |
| `meter` | song, optional | list of meter spans | in order without overlap |
| `bar` | meter span | beats | at least 1 |

Each `automation` lane lists points with strictly increasing `at`. A `step` point holds its value
until the lane's next point; a `linear` point ramps to the next point and needs one. A lane holds
its first value from the render start. In Python, write
`automation={"cc:74": [Point(0, 20, "linear"), Point(8, 100)]}`.

A track's `gain` may be a lane too, with the same points, written in the `gain` field and never as
an `automation` target. Its values are decibels from -60 to 12, or `off` for silence; `off` is not
a `cc:<n>` value. A lane holds its first value before its first point and its last after its last;
a `linear` ramp between decibel values runs in decibels, and a ramp that touches `off` runs in
amplitude, with `off` as 0. Unlike `cc:` points, gain points never move the render span; a lane
holds its first and last values beyond its points. In Python, a `Track`'s or `Wire`'s `gain` takes
`Lane((Point(...), ...))`, while `automation=` takes a mapping of plain point lists (a `Lane` is
accepted there too).

A marker, a `window`, a `preroll`, an automation lane, and a gain lane in YAML:

```yaml
bpm: 120
markers: {drop: 16}
window: {start: "drop - 4", end: "drop + 16"}
preroll: 250ms
tracks:
  - name: lead
    sound: "{first_instrument}"
    gain:
      - {at: "drop - 69ms", value: 0, shape: linear}
      - {at: drop, value: -9}
      - {at: "drop + 400ms", value: -9, shape: linear}
      - {at: "drop + 1.2s", value: 0}
    notes:
      - {at: drop, pitch: 60, length: 1, velocity: 100}
    automation:
      "cc:74":
        - {at: "drop - 2", value: 20, shape: linear}
        - {at: "drop + 4", value: 100}
```

A note's `expressions` shape that one note while it sounds: `bend` moves its pitch by a number of
semitones, and `pressure` and `timbre` are values from 0 to 1 that an instrument may map to its
own parameters. Each kind has its own list of points. A point's `at` is an offset from the note's
start, read like the note's `length`: beats as a number, or text such as `"250ms"`. Offsets
strictly increase and fall before the note's end, and the last point cannot be `linear`; a
breach is a load error naming the note. A `step` point holds its value until the next point and a
`linear` point ramps to it. A kind holds its first point's value from the note's start, and its
last point's value to the note's end. A sound declares the kinds it honors, and a track with a
note using another kind fails as `unsupported_expression`; poser's own adapters say which they
honor in their sections of this guide. Here a note bends up two semitones over its first beat and
presses harder in its second:

```yaml
bpm: 120
tracks:
  - name: lead
    sound: "{first_instrument}"
    notes:
      - at: 0
        pitch: 60
        length: 2
        velocity: 100
        expressions:
          bend:
            - {at: 0, value: 0, shape: linear}
            - {at: 1, value: 2}
          pressure:
            - {at: 1, value: 0.8}
```

In Python, after `from poser import ExpressionPoint, Note`, write
`Note(0, 60, 2, 100, expressions={"bend": [ExpressionPoint(0, 0, "linear"),
ExpressionPoint(1, 2)]})`.

In a position with an offset, `+` or `-` has a space on each side (`"slam - 69ms"`). A position may
be negative, such as `-1` or `"-170ms"`, and a marker's value cannot refer to another marker.

Regions are the author's labels over spans of the timeline, in layers named for what they describe, such as
`chords`, `key`, or `parts`. Regions in a layer are in order and do not overlap, and a gap means
nothing was said there. Regions may extend past the last note; anything reading them stops at the
song's end. Regions never change audio or readings. In Python, write
`regions=Regions({"chords": [Region(0, 4, "Am"), Region(4, 8, "F")]})`. A configured vocabulary reads the
layer with its name; see Framework readings.

A song may declare its meter as spans, each giving the length of a bar in beats from its `beat`,
such as `{beat: 0, bar: 4}`; a `bar` may be fractional, such as 3.5. A span without `end` lasts
until the next span or the song's end. Beats no span covers have no meter. A span that is not a
whole number of bars ends with a short bar, except that a remainder shorter than 0.25 beats joins
the bar before it in that span, when there is one, so notes that ring just past the last bar line
add no bar. The join happens within a span, so a span whose `end` sits on the last bar line
leaves a tail past it unmetered; leave the last span open to let a ringing tail join the last
bar. Meter never changes audio. In Python, write
`meter=Meter([MeterSpan(0, 7)])`. Bars are numbered from 1 across the song's spans, and
`Meter.beat_of` gives the beat a bar starts on, for placing notes and regions by bar:
`Region(meter.beat_of(5), meter.beat_of(9), "Am")` covers bars 5 to 8. `read-song` prints these bar
numbers.

Track `effects` form a recipe chain: the first hears the track, each next hears its predecessor.
Nodes are named `<track>.<effect>`, with repeats numbered (`bass.drive.2`). Track `gain` fades
the chain's end.

Music helpers, from `poser`; their docstrings give the parameters:
- `pitch` — the MIDI pitch of a note name such as `C4`, `F#3`, or `Bb2`.
- `scale` — one octave of a mode (such as major, minor, dorian) from a root.
- `degree` — a scale's nth note from 0, continuing into other octaves.
- `chord` — a chord's pitches (such as maj, min7, sus4), optionally inverted.
- `notes` — notes from pitches at a position, together as a chord or `step` apart as a line.
- `swing` — notes placed in beats with every off-beat moved later, for a swung feel.
- `humanize` — notes with seeded, repeatable velocity and timing variation.
- `transpose` — notes moved by an interval in semitones, any number; works on any pitch.
- `transpose_degrees` — notes moved along a scale; refuses off-scale notes unless
  `off_scale="below"`.

## Sounds

A `sound` is `<instrument>` (its default) or `<instrument>:<name>`, as `uv run list-sounds` prints.
See "Instruments here" for this workspace. `uv run list-sounds --json` returns machine-readable
listings. Repeat `--instrument <name>` for exact configured instrument names; `--match
<substring>` filters IDs and descriptions case-insensitively.

## Audio tracks

A track with `clips` instead of `sound` and `notes` plays audio files. It feeds `effects`, sends,
and the mix as an instrument track does. A clip plays `length` of its `file` from `offset`,
starting at `at`, in YAML:

```yaml
bpm: 120
window: {start: 0, end: 8}
preroll: 0
tracks:
  - name: room
    clips:
      - {file: takes/room.wav, at: 0, length: 2s, offset: 250ms, fade_in: 10ms, gain: -3}
```

In Python, write `AudioTrack("room", [Clip("takes/room.wav", at=0, length="2s")])`, or an
`AudioNode` in a `Graph`. A `file` is relative to the song file and stays inside its directory; no
absolute path or `..`. `length` is required, because a song loads before its files are read.
Clips on one track may overlap, and overlapping clips sum. Fades are linear in amplitude and `gain`
applies to the whole clip, fades included.

Files are read at 48000 Hz, mono or stereo; mono plays on both channels unchanged. A clip that
starts before the render start is trimmed there, and one past the window's end is cut; a clip that
ends at or before the render start, or starts at or after the window's end, is rejected. Clips
count as events for the default window and render start. A clip's file is hashed when the song is
planned, so changing one byte re-renders its track and moving the song directory does not. A file
that is missing, is not WAV, is not 48 kHz mono or stereo, or is shorter than the clip needs skips
the node as `unusable_clip`; one that changes between planning and rendering fails it as
`clip_changed`. `adapters.decoders` in `poser.toml` lists the formats clips can use; the default is
`wav`.

`uv run bounce-node <song> <node> --output <file.wav>` renders the song, reusing stored units, and
writes one node's audio as a 32-bit float WAV with the sidecar `<file>.json`. The sidecar holds
`node`, the node's `unit_key`, `song_file_sha256` (the song file's bytes, not the report's
`song_sha256`), `span`, the span's first sample `start_sample` and time `start_s` on the timeline,
its duration `length_s`, `sample_rate`, `frames`, and the WAV's `wav_sha256`. The span is the
window; `--span render` bounces the whole render span.

A clip's `file` is relative to the song file with no `..`, so write the take inside the directory of
the song that places it, then place it with the sidecar's times. For example,
`uv run bounce-node songs/gust.yaml room --output songs/takes/room.wav` gives a take that
`songs/gust.yaml` places with `file: takes/room.wav`, `at: "<start_s>s"`, and
`length: "<length_s>s"`. A clip with the same window plays the bounced audio back sample for
sample. `bounce-node` refuses an existing output or sidecar, one inside the render store, or one
that is the song or a clip file; remove an old take first. Exit codes: 0 written; 1 the node did
not render, the message says why; 2 a refused output, unknown node, or bad song or `poser.toml`; 3
another run holds the song's lock. `export-song` bundles clip files with the song's inputs, lists
them under `clips` in the manifest, and fails as changed inputs when one changes before
publishing.

## Rendering

Core audio is stereo (2 channels) at 48000 Hz. Without a `window`, rendering adds a fixed 2
seconds after the last note end or automation point, so longer releases may be cut off; a
declared `window` ends exactly where it says.

`uv run render-song <song>` writes and prints a stem path per node, caching by inputs, so only
changed nodes render. Inputs include tempo and the render span, so with no `window` lengthening
the song re-renders every node, while a declared `window` (with a `preroll`) keeps unchanged
tracks cached when another track's last note moves; changing a track re-renders its chain;
node fader edits, number or lane, render nothing. A run that
renders nothing also cleans nothing: it leaves the store as it finds it, so `latest` keeps
naming the newest record. `--force` re-renders all nodes, and `--json` prints a
machine-readable report.

The table's columns are `NODE`, `STATUS`, `CHANGES`, `PEAK DBFS`, and `STEM`. `CHANGES` compares
each node's inputs with the baseline record (see "Reading `changes`"): `-` for unchanged, `new`,
`?` where there is nothing to compare with, or the causes joined by `+`, such as `performance` or
`upstream`; a node of the baseline the song no longer has gets a row reading `removed`. `--json`
gives each entry `changes` (the `changes` row below lists its values) and still gives `cached`,
whether the stem was already in the store. A removed node's entry has `status` null, so a script
that reads `status` as a string must allow it. `render-song` shows every node's changes in its
table and `--json`; `analyze-song` prints the mix's changes under its table, and each node's are
in `analyze-song --json`.

Every render prints one summary line, `rendered N units (X.Xs audio) in Y.Ys (Z.Zx realtime)`: the
N units it rendered this run (a unit whose stem the store already held is not counted), how long
their audio lasts together, the render's wall time, and audio seconds per wall second. `--json`
prints no summary line, so its stdout stays machine-readable. Each rendered unit also keeps its
timing in its `meta.json` under `objects/`, as an optional `"timing"` object holding the unit's
render `seconds` and its `audio_seconds`; `meta.json` written before this timing existed has no
`timing` key.

Units whose upstream stems are ready render concurrently, up to `[render] concurrency` in
`poser.toml` at a time (the machine's CPU count, at most 4, by default; `concurrency = 1` renders
serially). A unit starts only once the stems it reads are published, so a chain still renders in
order, and nodes with identical render inputs render once and share their stems, so two tracks
with the same sound and notes never race one store directory. A run leaves the store exactly as a
serial run leaves it — the one exception is each rendered unit's own `timing` in its `meta.json`,
that run's wall time by design — and the summary line counts the same units either way.

Exit codes, for both `render-song` and `analyze-song`:
- 0: everything passed.
- 1: from `render-song`, a node did not end `rendered`; from `analyze-song`, a node or the mix
  failed. The report says which.
- 2: the song or `poser.toml` could not be read; the message names the problem.
- 3: another run holds this song's lock; wait and rerun.

## Reading the analysis

`analyze-song`'s `GAIN DB` column shows a lane as `lane <min>..<max>` over its decibel points,
with `off` spelled `off` when a point is silent.

`uv run analyze-song <song> --json` mixes leaf stems with each leaf node's `gain` and prints
the report, which names the files it wrote: the mix, and a spectrogram per node and for the mix.
A complete analysis keeps one record under `records/`, addressed by a digest of what it holds —
the analysis definition, the mix key, and the song snapshot — so a comment-only edit or a renamed
song file is a new record, and re-analyzing unchanged inputs relinks `latest` to the record it
names and prints the stored report without measuring or drawing, as `analysis unchanged (record
<key8>)`. The analysis definition carries the analysis adapters' names and the versions of the
libraries they measure and draw with, so upgrading one stops every old key matching and the
song's next analysis measures and draws once more — an upgrade never replays old numbers. A
stored record whose report cannot be read, or that does not name its own key in its bytes, is
damaged, not a different analysis: the next analysis re-measures and replaces it. Only a
readable record that disagrees with what the same inputs now publish is refused, which a changed
analysis cannot disguise — it addresses a new record — so a refusal names real nondeterminism or
tampering. An analysis that cannot complete keeps no record: its report is a `.tmp-records-<key>`
draft, swept by the next analysis. `latest` in the song's render directory links to the current
record, present only when the newest complete analysis is the song's. Numbered `history/` records
of older poser versions are kept as they are.

The store cleans only what a run changed. A render or an analysis that publishes nothing skips
its cleanup walks; an analysis sweeps drafts only, never stems. When a record publishes, every
object no keyed record names and no current plan names is collected: a stem keeps as long as any
record analyzed it, and a record keeps until `prune-records` deletes it, while a stem only an
abandoned edit used is reclaimed. The fresh stems of a just-rendered edit survive their own
run's walk, and keep only while the newest store-changing plan still names them: an analysis
pins them for good once its record publishes, but an edit that renders again before analyzing
stops naming them, and they are collected. A record whose report cannot be read pins every
object until the record is repaired — a damaged one heals when the next analysis publishes its
key again. A stem only a `history/` record used may be collected — its mix audio is embedded in
the record, so nothing user-visible is lost.

Records have a lifecycle: `uv run prune-records <song>` keeps the newest `[store] keep_records`
keyed records of the song (3 by default; `--keep N` overrides, and a count below one is
refused), deleting the rest oldest first. Records are ordered by their directory's write time,
ties by key — a keyed record's directory is written once, so the order is the publish order;
healing a damaged record rewrites its directory, so a healed record counts as newly written,
and a backup restore can scramble the order, after which pruning keeps a newest-N set by
whatever order it reads. Pruning never deletes the record `latest` links to, a
`.tmp-records-<key>` draft, or the frozen `history/` records. A pruned record is gone, but it
is content-addressed and re-publishable: the next analysis of the inputs that address it
measures and writes it again, and the stems it pinned are collected by the next store-changing
run's cleanup. Removing a record by hand (`rm -r renders/<song>/records/<key>`) is equally safe
for the same reason — never remove the record `latest` links to — but `prune-records` is the
tool the studio documents.

A failed run leaves the store as it began: a render or an analysis that raises, or reports
failed nodes, and publishes no record, relinks `latest` to the record that was current when
the run began; when that record is gone, `latest` stays absent and the run says so on its
progress stream. A completing analysis relinks `latest` as before.

The report's `status` is `complete` when every node analyzed, and only then does it have a `mix`
and images; otherwise it is `incomplete`, with no `mix` key. Every node has `name`, `kind`,
`upstream`, `gain`, and `status`, and only the fields its status gives it:

- `analyzed`: `node_key`, `sound_key`, `inputs`, `measurements`, `defects`, and `spectrogram`.
- `measured`, a readable node in an incomplete analysis, which draws no images: `node_key`,
  `sound_key`, `inputs`, `measurements`, and `defects`.
- `not_rendered`, a node with no stem for its current inputs; render again. `unreadable_stem`, a
  stem whose audio cannot be read; run `render-song --force`. Both have `node_key`, `sound_key`,
  `inputs`, and `detail`.
- A plan failure, with the meaning `render-song` gives it: `unknown_sound`, `load_failed`,
  `unsupported_pitch`, `unsupported_expression`, or `upstream_failed`. It has `sound_key` and
  `detail`, and no `node_key`.

`measurements` holds `peak_dbfs`, `true_peak_dbtp`, `integrated_lufs`, `clipped_samples`,
`bands_db`, and `span_dbfs`, for a node and for the mix. Fields whose meaning is not obvious
from their names:

| Field | Meaning |
|---|---|
| `record_key` | Digest addressing the record: the record schema version, the analysis definition, the mix key, and the song snapshot the record holds — its text digest and the song file's name — so a comment-only edit or a rename is a new record, and unchanged inputs reuse it |
| `mix_key` | Digest of the mix's bytes: the leaf stems' unit keys in mix order, each leaf's `gain`, and the window's offset and length; a complete report's only, since an incomplete analysis keeps no mix |
| `song_sha256` | Digest of the loaded song as the record writer serializes it; it differs from a hash of the source file |
| `node_key` | Digest of the node's render input: for an instrument track, its sound and the samples and events it plays; for an audio track, each clip's decoder, file hash, and placement resolved to samples; for an effect or delay, its recipe or delay and the stems and gains fed into it; for a cycle group member, the whole group, including its members' names. Renaming a node outside a cycle group or changing its `gain` leaves it unchanged, nodes in one cycle group share it, and nodes with identical render inputs share it and render once |
| `sound_key` | Digest of the sound or recipe itself; it changes when a preset, saved sound file, or effect parameters change. Null for a delay or a sound that does not resolve |
| `kind` | `instrument_track`, `audio_track`, `effect`, or `delay` |
| `gain` | The node's terminal mix fader: a number of decibels, or an object `{"lane": [{"at", "value", "shape"}, ...]}` holding a lane's points as authored |
| `peak_dbfs` | Highest sample level, in dB relative to full scale |
| `true_peak_dbtp` | Highest level of the reconstructed waveform, in dBTP: a 4x-oversampled estimate per ITU-R BS.1770-5 Annex 2, never below `peak_dbfs`. -120 for digital silence. `headroom` judges the mix's value only; a node's is information |
| `integrated_lufs` | Loudness over the whole song, from whole 100 ms blocks, so a trailing partial block is ignored, with mono counted as one channel; null when the audio is shorter than 400 ms or silent |
| `bands_db` | Level in each frequency band, relative and uncalibrated |
| `spans` | The beat spans the levels cover, from the window's start to its end, each with `beat` and `end`: the declared bars, each with its bar `number`, where the song declares a meter, and 4-beat spans where it declares none. The last span is cut at the window's end, and a span that starts before the window starts at it. A last span that would be shorter than 0.25 beats joins the one before it |
| `span_dbfs` | RMS level of each entry of `spans` |
| `region_levels` | The mix's levels over each region of each layer, in authored order: `layer`; `start` and `end`, the region's positions as authored, a number of beats or text such as `"2.5s"`; `text`; and `rms_dbfs` in dBFS, `true_peak_dbtp` in dBTP, and `integrated_lufs` in LUFS, rounded to 0.01 and measured over the part of the region inside the window. Digital silence reads -120 for `rms_dbfs` and `true_peak_dbtp`, not null. All three levels are null for a region wholly outside the window, and `integrated_lufs` is also null where the part inside is shorter than 400 ms or silent |
| `marker_levels` | The mix's RMS level over 0.25 s either side of each marker, clipped to the window: `name` and `rms_dbfs` in dBFS, rounded to 0.01. Digital silence reads -120, not null; null means the marker's span lies wholly outside the window |
| `dropout_candidates` | Stretches of the mix, per channel, that are silent where no `deliberate` region says they should be: `channel`, a 0-based index; `start_s` and `end_s`, seconds on the song's timeline; and `start_beat` and `end_beat`, numbers of beats. A candidate is a run of 10 ms RMS windows, at a 1 ms hop, all below -60 dBFS, that lasts at least 50 ms and does not include the window's first or last 10 ms window, since that is leading or trailing quiet. A `deliberate` region in any layer silences findings inside it, and a leftover piece of a run shorter than 50 ms is dropped. A candidate is a finding for a listener to audition, never a defect, and never fails the analysis. The thresholds are the `dropouts` and `markers` keys of the analysis definition, and changing one re-keys analysis |
| `truncations` | The report's top-level list of notes the plan ended early because a later note of the same pitch starts first, on an instrument that sounds one voice per pitch. Each finding has `node`, `pitch`, `at` (where the earlier note starts: a number of beats, or a position text such as `"2.5s"`), `cut_at` (where the later note starts, in the same form; equal to `at` when the earlier note is dropped because both start together), `samples_removed` (the length of sound cut from the earlier note), and `expressions_removed` (the earlier note's expression events, its bend, pressure, and timbre changes, that fall after the cut and are dropped). A finding never fails the analysis |
| `inputs` | A keyed node's or the mix's digests, one per cause, over the parts of its inputs that cause owns; a plan failure has none |
| `changes` | What changed since the baseline, in a run's output only: `"unchanged"`, `"new"` (the baseline holds no node of this name), `"no_baseline"` (no readable baseline, or the node had no key then), a sorted list of causes, `"removed"` (`render-song --json` only: a node of the baseline the song lacks), or null for a node with no key. `report.json` holds `inputs` and no `changes`, because a record is reused whatever came before it |
| `detail` | Why a node has no measurements |
| `spectrogram` | The node's or the mix's spectrogram, as a path relative to the record directory |
| `path` | The mix's audio file, as a path relative to the record directory |

Node measurements are of that node's own output: the sound as played, or the effect's output
before its `gain`; mix measurements include leaf faders.

Reading `changes`: each cause names a part of the inputs that differs from the baseline. The
baseline is the record `latest` names when the run opens or, when `latest` is absent because a
render cleared it, the most recently written record; a render therefore does not hide what an
earlier analysis recorded. The answer is `?` for the first run with no records, a baseline report
of an older schema, or a node the baseline never planned. `performance` is the notes,
controllers, and expressions a track plays, and `sound` the sound or recipe. `clips` is an audio
track's clips, `delay` a delay's length, and `routing` a cycle group's member names, kinds, and
wires. `upstream` means a stem feeding the node changed (its key or index), so a node downstream
of an edit reads `upstream` while the edited node names its own cause, and `wire_gain` is the gain
on a wire, number or lane. `span` is the stem length, the render window, or, for the mix, the
window's cut. Without a `window`, the song's end sets every node's length, so moving its last
note changes `span` on every node. `format` is the render format. `stems` and `fader` are the
mix's: its leaf stems and the leaf faders. A node whose key is unchanged reads `unchanged` and
need not be listened to again; a fader edit changes no node, only the mix's `fader`.

The bands are `sub` 20–60 Hz, `bass` 60–250 Hz, `low_mid` 250–500 Hz, `mid` 500–2000 Hz,
`high_mid` 2000–6000 Hz, and `high` 6000–20000 Hz.

Track statuses from `render-song`: `rendered`, `silent`, `unknown_sound`, `load_failed`, `crashed`,
`timed_out`, `late_start`, `unsupported_pitch`, which means the track has a fractional pitch and its
instrument plays only whole pitches, `unsupported_expression`, which means a note has an expression
its sound does not honor, `unusable_clip`, which means a clip's file is missing, is not
48 kHz mono or stereo, or is shorter than the clip needs, `clip_changed`, which means a clip's file
changed after the plan read it, and `upstream_failed`, which means the node was
skipped because an upstream node did not render. A track whose sound begins more than 0.1 s after
its first note is rendered again, up to three times in all, and `render-song` and `export-song`
print a line for each retry. A track that starts at the same moment in all three renders is kept, as
starting late by design; `late_start` means every attempt started late, not all by the same amount,
so the track left no stem. `timed_out` means the render made no progress within its limits, or ran
past its overall limit; the detail says where the render stopped. A hung plugin times
out on any machine. On a slow machine, `[render] patience` in `poser.toml` multiplies every limit:
`patience = 3` allows three times as long.

Defects fail the analysis: `silent`, for a node or the mix; `clipping`, for mix samples beyond
full scale; and `headroom`, for a mix `true_peak_dbtp` above -1 dBTP.

Renders are served by persistent workers, up to `[render] concurrency` per plugin-set key: a
key's first job starts one worker, and more start only when jobs would wait for one, so
poser's interpreter and imports load once per run instead of once per stem. A worker that
dies, stops making progress within its limits, or failed a job is replaced. A cycle group's
jobs are keyed by its members' plugin identities, so groups of different members do not share
one. A plugin loads per render unless the instrument declares `keep = true` and passes the
worker's restoration check. Idle workers hold a full interpreter's memory each, so on a
memory-limited machine `[render] pool = false` in `poser.toml` turns pooling off and trades
that memory back for slower renders: every render starts a fresh process as before. A
render's limits, patience, and failure statuses are the same either way.

## Verified delivery

To deliver a song, run `uv run export-song <song> --destination <new-directory>`. Export
renders, analyzes, and publishes matching source, audio, report, images, and a hash manifest only
on success. Choose a destination that does not exist yet, neither lies inside nor contains the
render store (`renders/` by default), and contains neither `POSER.md` nor the song's inputs
(the song, its includes, its clip files, `poser.toml`, and `uv.lock`). Repeat
`--include <source-relative-file>` for declared local source dependencies;
`uv run export-song --help` lists the other options. Export publishes only an analysis without
defects, so a mix over the true-peak ceiling (`headroom`) fails it.
Exit code 0 means published; 3 means another run holds the song's lock, so wait and rerun;
any other code means nothing was published, and the message says why. The manifest records
`listening: "not_auditioned"`; report any actual audition separately. See the
[export contract](https://github.com/isnbh0/poser/blob/main/docs/setup.md#export-contract)
for manifest details, portability, and reproducibility limits.

## Measuring a file

`uv run measure-audio <file>` measures an audio file that did not come from a render, such as a
delivery or a bounce, with the same measurer as `analyze-song`. Each configured decoder claims
suffixes and reads those files at the file's own sample rate. The command refuses a suffix no
decoder claims, naming the suffixes that are readable, a file with no audio, and a file with more
than 2 channels, naming the count. Other formats need a decoder adapter in `poser.toml`; the
adapter reference in this file lists what is configured. The report holds
`sha256`, the SHA-256 of the file's bytes; `frames`, `sample_rate`, `channels`, and `decoder`, the
decoder's definition; `measurements`; `region_levels` and `marker_levels`; `dropout_candidates`;
`deliberate_quiet`; `targets`; `length_mismatch`; `notes`; and `listening`, always
`"not_auditioned"`. `measurements` holds the keys of the analysis, and its `span_dbfs` is empty.
`--json` prints the report as JSON, and `--output <file>` also writes it to a file that must not
exist yet.

`--song <song>` lays the song's regions and markers over the file: the file's first sample is the
start of the song's window, so `region_levels` and `marker_levels` are the song's, measured on the
file and clipped to it, with null levels for a span wholly outside it. Findings are on the song's
timeline, with beats. `length_mismatch` compares the file's length with the song window's at the
file's rate: it is `{"file_frames", "window_frames"}` when they differ and null otherwise. It never
changes the exit code, and a small difference is often priming or padding in a lossy format.
Without `--song`,
`region_levels` and `marker_levels` are empty, findings are in seconds from the file's first
sample, and their beats are null. Dropout candidates and `deliberate_quiet` follow the rules of
the `dropout_candidates` row above, in the file's samples; a `deliberate` region silences them only
with `--song`.

Targets turn the measurements into an exit code. `--target-lufs <LUFS>` passes when the integrated
loudness is within `--tolerance-lu` of it (0.5 by default), and fails outside it or when the file
has no loudness; `--tolerance-lu` without `--target-lufs`, a negative `--tolerance-lu`, and a
target that is not a finite number are refused. `--max-true-peak <dBTP>` passes when the file's
`true_peak_dbtp` is at or below it. Each entry of `targets` holds `name`, `target`, `tolerance`,
the `measured` value, and `passed`. For example,
`uv run measure-audio mix.mp3 --target-lufs -14 --tolerance-lu 1 --max-true-peak -1` passes when
the loudness is within 1 LU of -14 LUFS and the true peak is at or below -1 dBTP. Exit 0 means every
target passed, or none was given, whatever the findings; 1 means a target failed; 2 means the
arguments, the configuration, the song, or the file could not be used.

The numbers say nothing about how the file sounds: `listening` is `"not_auditioned"`. The report
does not measure encoder delay or timestamp continuity; `notes` says so, and a decoder's entry in
the adapter reference says how its format's length can differ from the source.

## Routing

With the script format enabled, `build()` may return a `Graph` of named nodes joined by `Wire`s.
Two node kinds are sources and take no incoming wires: an `InstrumentNode` plays a sound, and an
`AudioNode` plays clips (see Audio tracks). An `EffectNode` names a recipe from `poser.toml`. A
`DelayNode` delays its summed inputs by `delay_samples`, with no dry signal. A node may feed many
nodes. A wire carries `audio`, scaled by its `gain`, or `control`. A node accepts at most one
control wire, and only if its recipe documents a control input (a sidechain duck, for example).

The mix sums only leaf nodes (nodes without outgoing wires), applying each leaf's `gain`.
A node's `gain` is a terminal mix fader: it does not scale outgoing audio. A bus feeding
another node therefore needs wire `gain` to change that send's level, or an upstream gain
processing effect to change the signal itself. A wire's `gain`, a number or a `Lane` of decibels
and `off` over time, changes render inputs, so editing it renders the next node again. A node's
fader, number or lane, only re-mixes and renders no stem. A lane on a wire inside a feedback cycle,
or on a `control` wire, is refused. The mix itself is not a wire target.

Routing a track into an effect removes its dry sound from the mix unless a dry branch is
authored. This example assumes recipes named `reverb` and `sum` in `poser.toml`, with `sum` a
passthrough:

```python
from poser import (
    DelayNode,
    EffectNode,
    Graph,
    InstrumentNode,
    Lane,
    Markers,
    Meter,
    MeterSpan,
    Point,
    Wire,
    notes,
)


def build() -> Graph:
    return Graph(
        bpm=100,
        markers=Markers({"catch": 2}),
        nodes=(
            InstrumentNode("lead", sound="{first_instrument}", notes=notes([60], 0, 1, 100)),
            DelayNode("pre", delay_samples=2400),
            EffectNode("wet", effect="reverb", gain=-6),
            EffectNode("dry", effect="sum", gain=-3),
        ),
        wires=(
            Wire("lead", "pre", "audio", gain=-12),
            Wire("pre", "wet", "audio"),
            Wire(
                "lead",
                "dry",
                "audio",
                gain=Lane(
                    (
                        Point("catch - 69ms", 0.0, shape="linear"),
                        Point("catch", -9.0),
                        Point("catch + 400ms", -9.0, shape="linear"),
                        Point("catch + 1.2s", 0.0),
                    )
                ),
            ),
        ),
        meter=Meter([MeterSpan(0, 4)]),
    )
```

Only `wet` and `dry` enter the mix. The wet recipe receives the lead at -12 dB and 2400 samples
(50 ms) late; its output enters the mix at -6 dB. The dry branch receives the lead ducked by 9 dB
around the `catch` marker, so moving the marker moves the duck, and enters at -3 dB.

## Feedback

Opt into loops with `build()` returning `Graph(mode="feedback")`. Every loop must pass through a
`delay` node: removing the wires leaving `delay` nodes must make the graph acyclic. A delay inside
a loop needs `delay_samples` of at least one render block (512 samples); delays outside loops may
be any length. Rendering uses previous-block feedback; timing is the declared delay, without
latency compensation. A wire inside a loop takes a number for its `gain`, not a lane; a lane on a
wire feeding the loop from outside is fine.

## Piano roll

`uv run piano-roll <song> --output artifacts/piano-roll.png` writes a static PNG of authored
notes, without loading plugins or rendering audio. Each source track has a panel in source order,
with beats horizontally and MIDI pitch vertically. Rectangle widths show authored durations, and
opacity rises with velocity. A line marks each declared bar start. Tempo and track names are
shown. Any configured song format works, including direct graphs.
`--config path/to/poser.toml` selects a workspace explicitly; the song may be outside it.

Choose a `.png` output path; missing parents are created. Existing destinations are refused
unless `--replace` is supplied. Success prints the destination and returns 0; errors return 2.

## Framework readings

Frameworks are lenses over the score, the authored notes: each reads the song in spans of beats
covering it from 0 to its last beat, and gives every span one of three outcomes:
- known: one reading, such as one key.
- ambiguous: two or more candidates, most likely first.
- unknowable: a reason the framework cannot tell. It is a result about the music, not a pass.

Tracks marked `pitched: false` are never read. "Frameworks here" lists this workspace's
frameworks, and each framework's own section says what it reads.

`uv run read-song <song>` first prints the song's meter, when it declares one: a `meter` block
with a line for each metered stretch up to the song's end, such as `beats 0-84: 7-beat bars`.
Every range of beats it then prints, for regions and for readings, names its bars when it starts on
a bar's start, ends on a bar's end, and every beat between lies in a bar, as in
`beats 84-112 (bars 13-19)` or `beats 112-116 (bar 20)`; any other range, such as one that
crosses beats with no meter, prints beats only. A last bar that a remainder shorter than 0.25 beats
joined runs past its bar line, and is also named by a range that ends on that line.

It next prints each of the song's region layers, up to the song's end, with
each region's text as written. A layer named like a configured vocabulary shows that vocabulary's
reading of its labels, and other layers show as text; "Frameworks here" lists this workspace's
vocabularies. Frameworks never see regions, so the authored and the inferred appear side by side.

A vocabulary may compare a region's label with the notes inside the region's span. `read-song` prints
`warning: <detail>` under a region the notes contradict and `unchecked: <reason>` under one it could
not judge; a region with neither line agreed, or belongs to a layer nothing checks. JSON carries
each checked region's result as `check`: `agrees`, `contradicts`, or `unchecked`, with the detail
or reason as `detail`. Neither line changes the exit code. Each vocabulary's own section states
its rule. Set `deliberate` on a region whose label is intended despite the notes, as in
`Region(0, 4, "C", deliberate=True)`: the check still runs, and its warning becomes a
`deliberate: <detail>` line. A `deliberate` region the notes agree with, or one in a layer nothing
checks, says so on its `deliberate` line. A `deliberate` region in any layer also silences
dropout findings inside it, so `Region(8, 10, "rest", deliberate=True)` marks beats 8 to 10 as
quiet on purpose.

It then prints each framework's reading, without loading plugins or touching renders. Repeat
`--track <name>` to read only those pitched tracks (the default is every pitched track), and
`--framework <name>` to use only those configured frameworks (the default is all). Every region
is still shown, and `--track` narrows the notes a claim is checked against. `deliberate` answers
the reading of the selected notes as a whole, every pitched track by default, and belongs on a
region the author stands by against all of them. A warning that appears only under `--track` is
information about that part: fix the note if it is wrong, otherwise leave the region as it is. `--json` prints the
readings as JSON, with a `regions` object when the song has regions and, when it declares a meter, a
`meter` list of the metered stretches, such as `{"beat": 0, "end": 84, "bar": 7}`; JSON carries
no bar numbers. `--config` selects a workspace explicitly. Exit codes: 0 when every framework
returned a reading, whatever its outcomes; 1 when a framework failed, printed as
`<name>: error: <detail>`, or a vocabulary failed, printed as `<layer> regions: error: <detail>`;
2 when the song or `poser.toml` cannot be read, a `--track` or `--framework` name is unknown or
the track is unpitched, or a vocabulary rejects a label, naming the region, such as
`regions.chords[0]`.

`[adapters] frameworks` in `poser.toml` takes a preset name or a list of frameworks. The
`western` preset, Western tonal harmony, is the default; `neutral` turns readings off. A preset
is poser's current recommendation and may gain frameworks as poser evolves; a list, such as
`frameworks = ["tonal"]`, pins them. `[adapters] vocabularies` takes a preset name or a list of
vocabularies the same way: the `western` preset, the default, reads `chords` and `key` layers;
`neutral` reads none, so every layer is text; and a list, such as `vocabularies = ["chords"]`,
pins them.

## Commands

- `uv run render-song` and `uv run analyze-song`: render and analyze a song, as above.
- `uv run bounce-node`: write a node's audio as a WAV and a sidecar, as above.
- `uv run measure-audio`: measure an audio file, with an optional song and targets, as above.
- `uv run prune-records`: keep a song's newest keyed records and delete the rest, as above.
- `uv run piano-roll`: create an authored-note PNG with required `--output`, as above.
- `uv run read-song`: show a song's regions and read its score through the configured frameworks,
  as above.
- `uv run list-sounds`: every sound a song can name, with a description.
- `uv run check-instruments`: checks that each instrument loads and plays notes. An instrument
  that plays is `pass`, `silent`, or `missing_notes`; one that fails is `load_failed`, `crashed`,
  `timed_out`, or `non_finite`. `timed_out` means a render made no progress within its limits,
  which `[render] patience` in `poser.toml` multiplies on a slow machine. Its repeatability and
  clipping results are informational.
- `uv run update-guide`: rewrite `POSER.md` after `poser.toml` changes; `--check` compares it.
  To upgrade poser, follow https://github.com/isnbh0/poser/blob/main/docs/upgrading.md.
- `uv run upgrade-song <file> [<file> ...]`: rewrite a YAML song in the current format, keeping its
  comments; `--check` writes nothing and exits 1 when a file needs upgrading. A song that fails
  to load with the upgrade message follows "Song format: positions, markers, regions, automation"
  in that same upgrading guide, which also covers Python songs.
- `uv run save-sound`: do not run it. It opens an instrument's window and waits for a person to
  close it, so it is for owners only, and only on instruments that support capture.

Put studio preferences in `AGENTS.md` and instrument instructions in each instrument's `guide`
in `poser.toml`. `[guidance] advice = false` in `poser.toml` drops the packaged advice at the next
`uv run update-guide`; the default is true.
