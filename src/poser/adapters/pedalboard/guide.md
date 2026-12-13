## Pedalboard instruments

A Pedalboard instrument plays a VST3 or Audio Unit plugin. A track names one of its sounds as
`<instrument>:<source>/<path>`, exactly as `uv run list-sounds` prints it, such as
`synth:presets/Bass/Growl`.

Audio Unit plugins load only on macOS. Elsewhere, `.component` instrument and file-backed effect
paths are refused when their configuration is built, before a worker starts. On Windows, `path`
names the `.vst3` bundle or the binary inside it, `Contents\x86_64-win\<name>.vst3`.
Write a Windows path in TOML as a literal string,
in single quotes, such as `path = 'C:\Program Files\Common Files\VST3\Synth.vst3'`.

- A bare instrument name, such as `synth`, is the plugin's default patch.
- `<source>` is a preset folder named in the instrument's options, and `<path>` is a file's path
  inside it, with `/` between folders and without the file's suffix. Case matters.
- By default a source holds `.fxp` preset files. Files in other formats get no sound name, and
  `list-sounds` notes them.
- Saved sounds are under `saved/`, such as `synth:saved/warm-pad`.

A Pedalboard instrument plays whole MIDI pitches only; a fractional pitch fails as
`unsupported_pitch`. A plugin sounds one voice per MIDI note, so when a later note of a pitch
starts before an earlier one ends, the earlier note is shortened to end where the later one
starts, or dropped when both start together. `render-song` and `analyze-song` print each
shortened or dropped note, and the report's `truncations` lists them.

A Pedalboard instrument honors no note expressions; a track with a note that has `expressions`
fails as `unsupported_expression`.

After restoring a preset or saved sound, poser processes one block without MIDI before the
authored notes, including in saved-sound previews. That preparatory output is discarded; authored
event times and the rendered frame count are unchanged.

Some presets load their samples in the background, and notes played before the samples arrive stay
silent. When a track's sound begins late after its first note, poser renders it again, and this
adapter waits 1 s, then 4 s, after restoring the sound before it plays. A `save-sound` preview
renders once with no wait, so a preview of such a sound can start late while the saved sound is
whole.

A run's renders are served by persistent worker processes: a plugin's first render starts one
worker, and more start only when renders of the same plugin would wait for one, up to the
workspace's `[render] concurrency`, so interpreter startup and poser's imports are paid once
per worker instead of once per stem, and several renders of one plugin run side by side.
Effect renders share that kind of worker process, and a cycle group's workers are keyed by
its members' plugin identities, so groups of different members do not share one. A worker
that dies mid-render, or stops making progress within its limits, is replaced, and the
interrupted render is retried once through a fresh process; a worker whose render failed is
replaced too, so a plugin instance that raised is never asked to serve another render.
`save-sound` never pools: it opens the plugin's window in a process of its own. Idle workers
hold a full interpreter's memory each, so on a memory-limited machine `[render] pool = false`
in `poser.toml` turns pooling off and trades that memory back for slower renders: every
render starts a fresh process again.

By default the worker also loads the plugin fresh for each render, so a pooled render's bytes
are a fresh process's by construction. `keep = true` on the instrument declares that its
plugin may stay loaded between renders: the worker then restores each render's full preset
state onto the kept plugin, and probes the restoration once per run -- the same short render
on a fresh load and on the kept plugin -- keeping the plugin only when the bytes agree.
Declare `keep` only after your plugin has passed that vetting with your own ears or a byte
comparison: several synths carry per-instance state (an oscillator phase, a filter's past)
that no preset restore reaches, and their kept-instance renders differ from fresh ones in the
first moments of a stem. `keep` is part of a sound's identity, so turning it on re-renders
the instrument's stems once.

Song BPM schedules authored notes and controllers only; plugins get no host tempo or transport,
so a preset's tempo-synced LFOs, sequences, or delays may not follow it.

`save-sound` opens the plugin's window so the owner can shape a sound by hand and save it under
`saved/`. It waits for a person to close the window.

## Pedalboard effects

An `[effects.<name>]` table in `poser.toml` is one effect recipe, which a track's `effects` list
names. Two shapes are allowed:

- `adapter = "pedalboard"` with `path`: a VST3 or Audio Unit **effect** plugin, named as an
  instrument's plugin is (multi-plugin bundles are not supported; an instrument plugin refuses
  with `is not an effect`).
- `adapter = "pedalboard"` with `builtin`: a Pedalboard-native effect class, such as `Gain`,
  `Reverb`, or `Distortion`, and optional `parameters`, a table of the class's keyword arguments
  (`gain_db = -6`). Native effects need no vendor plugin.

Changing `parameters` re-renders that node and everything downstream of it.

poser adds two builtins of its own, which need no vendor plugin:

- `builtin = "sum"` passes its audio through unchanged, so a node wired to it groups its feeds
  into a bus. When the bus is a leaf, its node's `gain` fades the group in the mix.
- `builtin = "duck"` is a sidechain duck: the node's output is pulled down while a `control`
  wire's signal is loud. Its `parameters` are `attack_ms`, `release_ms`, and `amount_db`
  (defaults 10, 150, and 6): the follower rises to a louder control level over `attack_ms`,
  falls from a quieter one over `release_ms`, and a full-scale control level pulls the gain down
  by exactly `amount_db`. With no control wire it passes its audio through unchanged.

Only `duck` accepts a control wire; any other recipe fails at render time with `load_failed`,
naming the effect and the missing sidechain input.
