"""Voice command matching.

Patterns are plain phrases with optional ``{slot}`` placeholders:

    "walk forward"
    "turn {direction}"
    "say {text}"

Matching is exact-with-slots first, then fuzzy (difflib) for slot-less
phrases, so "walk forwards" or a slightly mis-heard "walk for word" still work.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

_NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def to_number(word: str) -> Optional[float]:
    try:
        return float(word)
    except ValueError:
        return _NUM_WORDS.get(word)


@dataclass
class Command:
    pattern: str
    handler: Callable[..., object]
    regex: re.Pattern = field(init=False)
    slots: List[str] = field(init=False)

    def __post_init__(self):
        norm = normalise(self.pattern.replace("{", " LBR").replace("}", "RBR "))
        self.slots = re.findall(r"lbr(\w+)rbr", norm)
        rx = re.escape(norm)
        for s in self.slots:
            rx = rx.replace(f"lbr{s}rbr", f"(?P<{s}>.+?)")
        self.regex = re.compile(rf"^{rx}$")
        self.phrase = re.sub(r"lbr\w+rbr", "", norm).strip()


@dataclass
class Match:
    command: Command
    slots: Dict[str, str]
    score: float


class CommandSet:
    def __init__(self, fuzzy_cutoff: float = 0.75):
        self.commands: List[Command] = []
        self.fuzzy_cutoff = fuzzy_cutoff

    def add(self, pattern: str, handler: Callable) -> Command:
        cmd = Command(pattern, handler)
        self.commands.append(cmd)
        return cmd

    def phrases(self) -> List[str]:
        """Slot-less phrases, usable as a Vosk grammar."""
        return [c.phrase for c in self.commands if not c.slots]

    def match(self, text: str) -> Optional[Match]:
        text = normalise(text)
        if not text:
            return None
        for c in self.commands:
            m = c.regex.match(text)
            if m:
                return Match(c, m.groupdict(), 1.0)
        best: Optional[Match] = None
        for c in self.commands:
            if c.slots:
                continue
            score = difflib.SequenceMatcher(None, text, c.phrase).ratio()
            if score >= self.fuzzy_cutoff and (best is None or score > best.score):
                best = Match(c, {}, score)
        return best
