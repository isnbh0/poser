"""Plugin-free packaging smoke test, not real installation or audio acceptance.

Run with a freshly installed environment's Python -I, from outside the checkout.
The empty VST3 directory is only a path fixture; no command loads a plugin.
"""

import argparse
import importlib
import importlib.util
import os
import subprocess
import sys
import sysconfig
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path

# A release script that runs outside any studio, so no scratch port exists here.
from tempfile import TemporaryDirectory  # noqa: TID251


def require(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(name: str, *args: str, cwd: Path) -> str:
    """Run the installed console script `name` as a shell would: a launcher `.exe` on Windows and
    a script with a shebang elsewhere, found in this environment's scripts folder."""
    scripts = Path(sysconfig.get_path("scripts"))
    # Built rather than searched for: on Windows `shutil.which` looks in the working directory
    # first, even when given a path.
    executable = scripts / (f"{name}.exe" if sys.platform == "win32" else name)
    require(executable.is_file(), f"No console script {name} in {scripts}")
    # The script's interpreter runs without -I, so drop the variables that would redirect its
    # imports or set its encoding: each command writes the pipe as UTF-8 itself.
    environment = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    result = subprocess.run(
        [str(executable), *args],
        cwd=cwd,
        env=environment,
        check=False,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(f"$ {name} {' '.join(args)}\n{result.stdout}", flush=True)
    result.check_returncode()
    return result.stdout


def verify_installed(package: str, checkout: Path) -> Path:
    """Verify `package` imports from the virtual environment and not from `checkout`."""
    module = importlib.import_module(package)
    origin = module.__file__
    if origin is None:
        raise RuntimeError(f"Missing {package} module file")
    installed = Path(origin).resolve()
    require(installed.is_relative_to(Path(sys.prefix).resolve()), f"{package} is outside the venv")
    require(not installed.is_relative_to(checkout), f"{package} imported from the checkout")
    return installed


def check_standalone(checkout: Path) -> None:
    """Verify the standalone `poser` distribution without `poser-scsynth`."""
    installed = verify_installed("poser", checkout)
    print(f"Plugin-free packaging smoke (not audio acceptance): {installed}", flush=True)
    require(
        importlib.util.find_spec("poser_scsynth") is None,
        "poser_scsynth should not be installed in standalone mode",
    )

    resources = files("poser")
    require(resources.joinpath("py.typed").is_file(), "Missing resource: py.typed")
    for resource in (
        "scaffold/agents.md",
        "scaffold/claude.md",
        "scaffold/gitignore",
        "scaffold/guide.md",
        "scaffold/advice.md",
        "reference_setups/surge/README.md",
        "reference_setups/surge/poser.toml",
        "reference_setups/surge/demo.yaml",
        "adapters/pedalboard/guide.md",
    ):
        require(bool(resources.joinpath(resource).read_bytes()), f"Missing resource: {resource}")

    with TemporaryDirectory(prefix="poser-distribution-") as directory:
        scratch = Path(directory)
        entries = [
            entry
            for entry in distribution("poser").entry_points
            if entry.group == "console_scripts"
        ]
        require(bool(entries), "No console entrypoints installed")
        for entry in entries:
            require(callable(entry.load()), f"Entrypoint is not callable: {entry.name}")
            run(entry.name, "--help", cwd=scratch)

        # Deliberately invalid as an instrument: these directories only test path handling.
        plugin = scratch / "fixture-only.vst3"
        presets = scratch / "empty-presets"
        plugin.mkdir()
        presets.mkdir()
        guides: dict[str, str] = {}
        for advice in ("off", "on"):
            studio = scratch / f"studio-{advice}"
            run(
                "init-workspace",
                str(studio),
                "--setup",
                "surge",
                "--plugin-path",
                str(plugin),
                "--presets-path",
                str(presets),
                "--advice",
                advice,
                cwd=scratch,
            )
            run("update-guide", "--check", cwd=studio)
            listing = run("list-sounds", cwd=studio)
            require("surge" in listing, "Default sound missing")
            output = studio / "demo.png"
            run("piano-roll", "songs/demo.yaml", "--output", str(output), cwd=studio)
            require(output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "Missing PNG output")
            guides[advice] = (studio / "POSER.md").read_text(encoding="utf-8")
        require(guides["off"] != guides["on"], "Advice did not change the guide")
    print("Plugin-free distribution smoke passed; no plugin or audio was tested.")


def check_scsynth(checkout: Path) -> None:
    """Verify the `poser-scsynth` distribution installed alongside `poser`."""
    poser_installed = verify_installed("poser", checkout)
    installed = verify_installed("poser_scsynth", checkout)
    print(
        f"Plugin-free scsynth packaging smoke (not audio acceptance): "
        f"{installed} (poser: {poser_installed})",
        flush=True,
    )

    resources = files("poser_scsynth")
    require(resources.joinpath("py.typed").is_file(), "Missing resource: poser_scsynth/py.typed")
    guide_bytes = resources.joinpath("guide.md").read_bytes()
    require(bool(guide_bytes), "Missing resource: poser_scsynth/guide.md")
    guide_text = resources.joinpath("guide.md").read_text(encoding="utf-8").strip()

    with TemporaryDirectory(prefix="poser-scsynth-distribution-") as directory:
        studio = Path(directory)
        (studio / "poser.toml").write_text(
            '[instruments.sc]\nadapter = "poser_scsynth.instrument:create"\n',
            encoding="utf-8",
            newline="\n",
        )
        run("update-guide", cwd=studio)
        poser_md = (studio / "POSER.md").read_text(encoding="utf-8")
        require(guide_text in poser_md, "POSER.md missing poser_scsynth guide")
        run("update-guide", "--check", cwd=studio)
        listing = run("list-sounds", cwd=studio)
        require("sc:builtin/additive-voice" in listing, "scsynth built-in sound missing")
    print("Plugin-free scsynth distribution smoke passed; no engine or audio was tested.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scsynth-only",
        action="store_true",
        help="Verify poser-scsynth packaging without repeating base poser smoke checks.",
    )
    args = parser.parse_args()

    checkout = Path(__file__).resolve().parents[1]
    require(bool(sys.flags.isolated), "Run this script with Python -I")
    require(sys.prefix != sys.base_prefix, "Use a fresh virtual environment")
    require(not Path.cwd().resolve().is_relative_to(checkout), "Run outside the checkout")
    if args.scsynth_only:
        check_scsynth(checkout)
    else:
        check_standalone(checkout)


if __name__ == "__main__":
    main()
