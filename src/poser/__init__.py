"""poser's composer API: what song scripts import to build a Song or a wired Graph."""

from poser.core.automation import Lane, Point
from poser.core.graph import (
    AudioNode,
    Clip,
    DelayNode,
    EffectNode,
    Graph,
    GraphNode,
    InstrumentNode,
    Wire,
)
from poser.core.meter import Meter, MeterSpan
from poser.core.music import (
    chord,
    degree,
    humanize,
    notes,
    pitch,
    scale,
    swing,
    transpose,
    transpose_degrees,
)
from poser.core.regions import Region, Regions
from poser.core.rules import ExpressionPoint
from poser.core.song import AudioTrack, Note, Song, SongError, Track
from poser.core.timeline import Beats, FromMarker, Markers, Seconds, Window

__all__ = [
    "AudioNode",
    "AudioTrack",
    "Beats",
    "Clip",
    "DelayNode",
    "EffectNode",
    "ExpressionPoint",
    "FromMarker",
    "Graph",
    "GraphNode",
    "InstrumentNode",
    "Lane",
    "Markers",
    "Meter",
    "MeterSpan",
    "Note",
    "Point",
    "Region",
    "Regions",
    "Seconds",
    "Song",
    "SongError",
    "Track",
    "Window",
    "Wire",
    "chord",
    "degree",
    "humanize",
    "notes",
    "pitch",
    "scale",
    "swing",
    "transpose",
    "transpose_degrees",
]
