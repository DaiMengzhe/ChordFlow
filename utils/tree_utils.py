"""Small recursive structure helpers used in place of the dm-tree package."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def map_structure(function: Callable[[Any], Any], structure: Any) -> Any:
    if isinstance(structure, dict):
        return type(structure)(
            (key, map_structure(function, value))
            for key, value in structure.items()
        )
    if isinstance(structure, list):
        return [map_structure(function, value) for value in structure]
    if isinstance(structure, tuple):
        return tuple(map_structure(function, value) for value in structure)
    return function(structure)
