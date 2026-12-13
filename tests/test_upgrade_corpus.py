"""Old-format songs, rewritten to the position format, perform as they did before the break."""

import json
from pathlib import Path

import pytest
import yaml

from poser.adapters.song_formats import YamlSongFormat
from poser.core.performance import perform, performance_to_data

CORPUS = Path(__file__).resolve().parent / "fixtures" / "upgrade"
NAMES = sorted(path.name.removesuffix(".yaml") for path in CORPUS.glob("*.yaml"))


def rewritten(text: str) -> str:
    """Return the old-format song text in the position format: notes use `at`, and `marks` are
    `regions` whose entries use `start`."""
    data = yaml.safe_load(text)
    for track in data.get("tracks", []):
        track["notes"] = [
            {("at" if key == "beat" else key): value for key, value in note.items()}
            for note in track.get("notes", [])
        ]
    if "marks" in data:
        data["regions"] = {
            layer: [
                {("start" if key == "beat" else key): value for key, value in region.items()}
                for region in regions
            ]
            for layer, regions in data.pop("marks").items()
        }
    return yaml.safe_dump(data, sort_keys=False)


def test_the_corpus_is_not_empty() -> None:
    assert len(NAMES) >= 10


@pytest.mark.parametrize("name", NAMES)
def test_a_rewritten_song_performs_as_its_golden(name: str, tmp_path: Path) -> None:
    path = tmp_path / f"{name}.yaml"
    text = (CORPUS / f"{name}.yaml").read_text(encoding="utf-8")
    path.write_text(rewritten(text), encoding="utf-8", newline="\n")
    golden = json.loads((CORPUS / f"{name}.golden.json").read_text(encoding="utf-8"))

    graph = YamlSongFormat().load(path).graph()
    tracks = [(node.name, perform(graph, node)) for node in graph.instrument_nodes]

    assert [name for name, _ in tracks] == [track["name"] for track in golden["tracks"]]
    for (_, performance), track in zip(tracks, golden["tracks"], strict=True):
        data = performance_to_data(performance)
        assert isinstance(data, dict)
        assert data["events"] == track["performance"]["events"]
        assert data["samples"] - track["performance"]["samples"] in (0, 1)
