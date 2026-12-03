"""Paths of an exact length, and whether a system lets this process create one."""

import shutil
from collections.abc import Callable
from pathlib import Path

from poser.core.paths import PathUnit


def path_of_length(base: Path, total: int, fill: str = "d") -> Path:
    """Return a path under `base`, absolute, of exactly `total` characters, adding parts that
    repeat the character `fill`. Each part holds at most 200 bytes in UTF-8, and so at most 200
    UTF-16 code units, within every file system's limit on a name; the last holds at least 100
    when there is more than one."""
    path = base.absolute()
    part = 100 // len(fill.encode("utf-8"))
    while (room := total - len(str(path)) - 1) > 2 * part:
        path /= fill * part
    assert room > 0, f"{base} is too long to reach {total} characters"
    path /= fill * room
    assert len(str(path)) == total
    return path


def make_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def make_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def creates(base: Path, create: Callable[[Path], None], length: int, fill: str = "d") -> bool:
    """Whether `create` makes `path_of_length(base, length, fill)`. Each attempt starts from an
    empty `base`, so no earlier attempt's file stands where a folder must go, or its folder where
    the file must. The system refuses with an OSError, or, on Windows past 32,767 characters,
    Python refuses with a ValueError."""
    if base.exists():
        shutil.rmtree(base)
    try:
        create(path_of_length(base, length, fill))
    except (OSError, ValueError):
        return False
    return True


def longest_within(base: Path, most: int, unit: PathUnit, fill: str = "d") -> int:
    """The length, in characters, of the longest `path_of_length(base, length, fill)` that holds
    at most `most` of `unit`, found by bisection without touching the file system."""

    def size(length: int) -> int:
        return unit.length(str(path_of_length(base, length, fill)))

    low = len(str(base.absolute())) + 2
    assert size(low) <= most, f"{base} is too long to stay within {most} {unit.value}"
    high = low + 1
    while size(high) <= most:
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if size(middle) <= most:
            low = middle
        else:
            high = middle
    return low
