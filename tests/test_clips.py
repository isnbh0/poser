"""Audio tracks and their clips in the song model and the graph. No plugins, files, or rendering."""

import pytest

from poser.core.graph import AudioNode, Clip, EffectNode, Graph, GraphError, Wire
from poser.core.song import AudioTrack, Song, SongError, parse_song, song_to_data
from poser.core.timeline import Seconds, Window


def clip_data(**fields: object) -> dict[str, object]:
    return {"file": "loops/a.wav", "at": 0, "length": "1s", **fields}


def audio_track(name: str = "loops", **fields: object) -> dict[str, object]:
    return {"name": name, "clips": [clip_data()], **fields}


def song_data(*tracks: dict[str, object], **fields: object) -> dict[str, object]:
    return {"bpm": 120, "tracks": list(tracks), **fields}


def problems_of(data: dict[str, object]) -> list[str]:
    with pytest.raises(SongError) as error:
        parse_song(data)
    return (
        list(error.value.args[0]) if isinstance(error.value.args[0], list) else [str(error.value)]
    )


def test_a_clips_track_compiles_to_an_audio_node() -> None:
    song = parse_song(song_data(audio_track(gain=-3.0)))

    (node,) = song.graph().nodes

    assert isinstance(node, AudioNode)
    assert node.kind == "audio_track"
    assert node.name == "loops"
    assert node.gain == -3.0
    assert node.clips == (Clip("loops/a.wav", 0, "1s"),)


def test_an_audio_track_round_trips_through_song_data() -> None:
    song = parse_song(
        song_data(
            audio_track(
                clips=[clip_data(offset="100ms", gain=-6.0, fade_in="10ms", fade_out="20ms")]
            ),
            {
                "name": "lead",
                "sound": "serum",
                "notes": [{"at": 0, "pitch": 60, "length": 1, "velocity": 100}],
            },
        )
    )

    assert parse_song(song_to_data(song)) == song


def test_clips_with_effects_put_the_gain_on_the_chain_leaf() -> None:
    song = Song(
        bpm=120,
        tracks=(AudioTrack("loops", [Clip("a.wav", 0, 1)], gain=-4.0, effects=("verb",)),),
    )

    graph = song.graph()

    assert [type(node) for node in graph.nodes] == [AudioNode, EffectNode]
    assert graph.nodes[0].gain == 0.0
    assert graph.nodes[1].gain == -4.0


def test_clips_and_notes_together_name_both_keys() -> None:
    track = {**audio_track(), "sound": "serum", "notes": []}
    (problem, *_) = problems_of(song_data(track))
    assert "'clips'" in problem
    assert "'sound'" in problem
    assert "'notes'" in problem


def test_a_track_with_neither_clips_nor_a_sound_is_rejected() -> None:
    (problem, *_) = problems_of(song_data({"name": "empty"}))
    assert "tracks[0]" in problem


def test_automation_on_an_audio_track_is_rejected_naming_the_key() -> None:
    track = audio_track(automation={"cc:1": [{"at": 0, "value": 1}]})
    problems = problems_of(song_data(track))
    assert any("tracks[0].automation" in problem for problem in problems)


@pytest.mark.parametrize(
    "file", ["../x.wav", "/abs/x.wav", "C:/x.wav", "a\\b.wav", "", "a/../../x"]
)
def test_a_clip_file_must_stay_inside_the_song_directory(file: str) -> None:
    problems = problems_of(song_data(audio_track(clips=[clip_data(file=file)])))
    assert any("tracks[0].clips[0].file" in problem for problem in problems)


def test_a_clip_without_a_length_is_rejected_naming_length() -> None:
    clip = clip_data()
    del clip["length"]
    problems = problems_of(song_data(audio_track(clips=[clip])))
    assert any("clips[0]" in problem and "length" in problem for problem in problems)


def test_a_clip_with_an_unknown_key_is_rejected() -> None:
    problems = problems_of(song_data(audio_track(clips=[clip_data(pan=0)])))
    assert any("clips[0]" in problem and "pan" in problem for problem in problems)


def test_fades_longer_than_the_clip_are_rejected() -> None:
    clips = [clip_data(length="100ms", fade_in="60ms", fade_out="60ms")]
    problems = problems_of(song_data(audio_track(clips=clips)))
    assert any("clips[0]" in problem and "fade" in problem for problem in problems)


def test_a_clip_that_ends_before_the_render_start_is_rejected() -> None:
    clips = [clip_data(at=0, length="100ms")]
    data = song_data(audio_track(clips=clips), window={"start": 4, "end": 8}, preroll=0)
    problems = problems_of(data)
    assert any("clips[0]" in problem for problem in problems)


def test_a_clip_that_starts_before_the_render_start_is_trimmed_not_rejected() -> None:
    clip = Clip("a.wav", "-10ms", "20ms")
    song = Song(bpm=120, tracks=(AudioTrack("loops", [clip]),), window=Window(0, 2))
    assert song.graph().timeline.window_offset == 480


def test_a_wire_into_an_audio_node_is_rejected() -> None:
    graph_nodes = (
        EffectNode("verb", effect="verb"),
        AudioNode("loops", [Clip("a.wav", 0, 1)]),
    )
    with pytest.raises(GraphError):
        Graph(120, graph_nodes, (Wire("verb", "loops", "audio"),))
    with pytest.raises(GraphError):
        Graph(120, graph_nodes, (Wire("verb", "loops", "control"),))


def test_an_audio_node_wires_into_an_effect() -> None:
    graph = Graph(
        120,
        (AudioNode("loops", [Clip("a.wav", 0, 1)]), EffectNode("verb", effect="verb")),
        (Wire("loops", "verb", "audio"),),
    )
    assert graph.wires == (Wire("loops", "verb", "audio"),)


def test_clip_fields_defaults_and_validation() -> None:
    clip = Clip("a.wav", 0, 1)
    assert clip.gain == 0.0
    assert clip.offset.value == 0
    assert clip.fade_in.value == 0
    with pytest.raises(SongError):
        Clip("a.wav", 0, 0)
    with pytest.raises(SongError):
        Clip("a.wav", 0, 1, gain=float("nan"))
    with pytest.raises(GraphError):
        AudioNode("loops", [])
    assert Clip("a.wav", Seconds(0.5), "1s").at == Seconds(0.5)
