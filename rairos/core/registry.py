"""Name -> module factory registry, used by Robot.from_config."""
from __future__ import annotations

import importlib
from typing import Callable, Dict

_BUILTINS: Dict[str, str] = {
    "sight": "rairos.senses.sight:Sight",
    "hearing": "rairos.senses.hearing:Hearing",
    "balance": "rairos.senses.balance:Balance",
    "voice": "rairos.voice.voice:Voice",
    "walker": "rairos.locomotion.walker:Walker",
}
_custom: Dict[str, Callable] = {}


def register(name: str, factory: Callable) -> None:
    _custom[name] = factory


def get(name: str) -> Callable:
    if name in _custom:
        return _custom[name]
    if name not in _BUILTINS:
        raise KeyError(f"unknown module type '{name}'. Known: {sorted(set(_BUILTINS) | set(_custom))}")
    mod_path, attr = _BUILTINS[name].split(":")
    return getattr(importlib.import_module(mod_path), attr)
