"""The plugin-free commands load neither numpy nor matplotlib, and the figure adapters load
matplotlib only when a figure is built.

This is the check that fails when an eager import sneaks back into a module these commands load:
`numpy` rides in through `poser.core.audio`, `matplotlib` through the figure adapters.
"""

import subprocess
import sys

COMMANDS = (
    "poser.cli.init_workspace, poser.cli.read, poser.cli.sounds, "
    "poser.cli.guide, poser.cli.piano_roll, poser.cli.prune_records"
)

COMMANDS_FREE_OF_NUMPY_AND_MATPLOTLIB = (
    f"import {COMMANDS}, sys; assert 'numpy' not in sys.modules and 'matplotlib' not in sys.modules"
)

ADAPTERS_FREE_OF_MATPLOTLIB_UNTIL_A_FIGURE = (
    "import sys, poser.adapters.piano_roll, poser.adapters.spectrogram; "
    "assert 'matplotlib' not in sys.modules; "
    "import numpy as np; "
    "poser.adapters.spectrogram.spectrogram_figure(np.zeros((2, 8192), dtype=np.float32), 'x'); "
    "assert 'matplotlib' in sys.modules"
)


def run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-P", "-c", code],
        check=False,
        capture_output=True,
        encoding="utf-8",
        text=True,
    )


def test_commands_import_no_numpy_or_matplotlib() -> None:
    result = run(COMMANDS_FREE_OF_NUMPY_AND_MATPLOTLIB)
    assert result.returncode == 0, result.stderr


def test_adapters_import_no_matplotlib_until_a_figure_is_built() -> None:
    result = run(ADAPTERS_FREE_OF_MATPLOTLIB_UNTIL_A_FIGURE)
    assert result.returncode == 0, result.stderr
