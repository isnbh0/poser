"""Write the golden corpus under `tests/fixtures/upgrade/`. A script run once, not a test.

It ran on the code of the song-format break's entry commit (`152ea41`), before any change to the
format, so each song is stored as old-format YAML text beside the performances the old code made
from it. To regenerate the corpus, check out `cce480b`, the commit that added this script, where
`Graph.instrument_nodes` below is still called `track_nodes`, and run, from the repository root:

    uv run python tests/make_upgrade_corpus.py

The corpus holds `demo.yaml` from the Surge reference setup, a copy of each hand-written song in
`tests/fixtures/upgrade/` (`old-yaml.yaml`, `cc-same-beat.yaml`), and the songs of
`generated_songs.py` at the seeds below, dumped to YAML. For each `<name>.yaml` it writes
`<name>.golden.json`: `{"tracks": [{"name": ..., "performance": performance_to_data(...)}]}`, one
entry per track in song order, where `performance_to_data` gives `{"samples": ..., "events":
[...]}`.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from generated_songs import noise_cluster, random_song, tonal_song  # noqa: E402

from poser.adapters.song_formats import YamlSongFormat  # noqa: E402
from poser.core.performance import perform, performance_to_data  # noqa: E402
from poser.core.song import Song  # noqa: E402

CORPUS = HERE / "fixtures" / "upgrade"
DEMO = HERE.parent / "src" / "poser" / "reference_setups" / "surge" / "demo.yaml"
HAND_WRITTEN = ("old-yaml", "cc-same-beat")
RANDOM_SEEDS = range(8)
NOISE_SEEDS = range(3)
TONAL_SEEDS = (0, 1, 2, 3)
TONAL_BARS = (4, 3)


def golden(song: Song) -> dict[str, object]:
    graph = song.graph()
    return {
        "tracks": [
            {"name": node.name, "performance": performance_to_data(perform(graph, node))}
            for node in graph.instrument_nodes
        ]
    }


def main() -> None:
    fmt = YamlSongFormat()
    texts: dict[str, str] = {"demo": DEMO.read_text(encoding="utf-8")}
    for name in HAND_WRITTEN:
        texts[name] = (CORPUS / f"{name}.yaml").read_text(encoding="utf-8")
    for seed in RANDOM_SEEDS:
        texts[f"random-{seed}"] = fmt.dump(random_song(seed))
    for seed in NOISE_SEEDS:
        texts[f"noise-{seed}"] = fmt.dump(noise_cluster(seed))
    for bar in TONAL_BARS:
        for seed in TONAL_SEEDS:
            song, _ = tonal_song(seed, bar)
            texts[f"tonal-{seed}-bar{bar}"] = fmt.dump(song)

    for name, text in texts.items():
        path = CORPUS / f"{name}.yaml"
        path.write_text(text, encoding="utf-8", newline="\n")
        song = fmt.load(path)
        data = json.dumps(golden(song), indent=1) + "\n"
        (CORPUS / f"{name}.golden.json").write_text(data, encoding="utf-8", newline="\n")
        print(f"{name}: {len(song.tracks)} tracks")


if __name__ == "__main__":
    main()
