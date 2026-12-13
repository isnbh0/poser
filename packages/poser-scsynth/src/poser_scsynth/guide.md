## scsynth instruments

A scsynth instrument plays sounds through SuperCollider's server (`scsynth`), rendered
non-realtime. A track names one of its sounds as `<instrument>:<source>/<path>`, exactly as
`uv run list-sounds` prints it, such as `sc:demo/voice`.

- A bare instrument name, such as `sc`, is the adapter's built-in sound: an additive bank of six
  sine partials with a short attack and a gate release. `sc:builtin/additive-voice` names it
  explicitly.
- A sound in a source folder is a pair of files: `<name>.scsyndef`, containing one SCgf v2
  definition, which SuperCollider writes with `SynthDef(...).writeDefFile(folder)`, and
  `<name>.json`, its sidecar, whose `cc` table maps controller numbers 0–119
  to the synthdef's parameter names (`{"cc": {"1": "brightness"}}`). Unmapped controllers do
  nothing. Mapped controls affect all sounding voices, including release tails, and their
  latest values initialize future notes; a controller change on a note's beat applies to that
  note from its start.
- Note expressions: `bend` is always honored, even when the sidecar has no `expressions` key, by
  setting the note's synth `freq` to the note's pitch plus the bend in semitones, so a synthdef
  must read `freq` as a control it can change while the note sounds. `pressure` and `timbre` are
  honored only when the sidecar's `expressions` table maps them to parameter names
  (`{"expressions": {"pressure": "amp_mod"}}`); each value from 0 to 1 sets that parameter on the
  note's own synth, and a note without that expression keeps the synthdef's default. A note
  using an unmapped kind fails as `unsupported_expression`. A sidecar fails to load if
  `expressions` maps `freq` or `gate`, maps `pressure` and `timbre` to one parameter, or maps a
  parameter that `cc` also maps.
- The instrument plays any pitch from 0 to 127 at its exact frequency, so fractional pitches
  such as 60.5 render as written.
- Every note-on starts a synth with `freq` (Hz, A4 = 440), `amp` (velocity / 127), and `gate`
  1, plus the latest mapped controller values; the note-off sets `gate` to 0 on that note's own
  synth, so overlapping notes of one pitch each release at their own end. The instrument plays
  one voice per note: same-pitch overlaps sound in full and are never truncated or reported.
  Mapped controller values arrive as value / 127, from 0 to 1. poser never frees a synth, so a
  synthdef should release on `gate` 0 and then free itself (`doneAction: 2`), as the built-in
  sound does.
- `sources` in `poser.toml` names sound folders; `saved` reads artifact pairs directly under
  `<sounds_dir>/<instrument>/`. Case matters in `<source>/<path>`; `builtin` and `saved` are
  reserved source names.
- This adapter provides no effect recipes and no `save-sound` capture.
- The `scsynth` option names the engine binary, whose path varies by install. Without it, sounds
  still list and resolve, and renders fail with `load_failed`.
- A render fails with `timed_out` when the engine takes longer than 120 seconds to open its
  output, when 60 seconds pass without a further second of audio written, or when the whole run
  passes its overall limit. On a slow machine, `[render] patience` in `poser.toml` multiplies
  every limit.
- The engine loads UGens from its own `plugins` folder, the SuperCollider `Extensions` folders,
  and the folders `SC_PLUGIN_PATH` names, so a synthdef can use extension UGens such as
  sc3-plugins'. A sound's identity covers its synthdef and sidecar, not the engine or its
  extensions; after changing either, run `uv run render-song <song> --force`.

```toml
[instruments.sc]
adapter = "poser_scsynth.instrument:create"
scsynth = "/Applications/SuperCollider.app/Contents/Resources/scsynth"
```

On Windows the table is the same with the path to the installer's versioned folder, in a TOML
literal string so its backslashes stay as they are:
`scsynth = 'C:\Program Files\SuperCollider-3.14.1\scsynth.exe'`. In PowerShell,
`Get-ChildItem "$env:ProgramFiles\SuperCollider-*\scsynth.exe"` lists the installed engines. Each
SuperCollider version installs into its own folder, so after an upgrade point `scsynth` at the new
folder's engine.

scsynth and Pedalboard tracks can share a song; each renders its own stem.
