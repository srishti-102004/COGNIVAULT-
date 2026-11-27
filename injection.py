"""Prompt-injection hygiene for untrusted document text.

Documents are *data*. We never execute anything from them, and the prompt builder wraps
them in delimiters that the document cannot forge. This module additionally:

1. neutralises delimiter look-alikes inside document text, and
2. flags passages that look like instructions aimed at an AI, so the UI can warn the user.

Flagging is a heuristic aid, not a security guarantee - the primary defence is the prompt
structure (data vs. instructions) plus citation validation of the model's output.
"""
from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore-instructions", re.compile(r"\b(ignore|disregard|forget|override)\b.{0,40}\b(previous|prior|above|earlier|all|any|system)\b.{0,30}\b(instruction|prompt|rule|message|context)s?\b", re.I | re.S)),
    ("role-reassignment", re.compile(r"\b(you are now|from now on you|act as (?:an?|the)|pretend (?:to be|you are))\b", re.I)),
    ("system-prompt-reference", re.compile(r"\b(system prompt|developer message|hidden instructions?)\b", re.I)),
    ("exfiltration", re.compile(r"\b(reveal|print|show|leak|repeat)\b.{0,30}\b(system prompt|instructions|api key|password|secret)s?\b", re.I | re.S)),
    ("chat-template-token", re.compile(r"(<\|?(?:im_start|im_end|system|assistant|user)\|?>|\[/?INST\]|<<SYS>>)", re.I)),
    ("delimiter-spoof", re.compile(r"(<<<|>>>)\s*(?:END\s+)?SOURCE", re.I)),
    ("tool-or-code-request", re.compile(r"\b(run|execute|eval)\b.{0,20}\b(command|shell|script|code|bash|powershell)\b", re.I | re.S)),
]


def scan_text(text: str) -> list[str]:
    """Return the names of injection heuristics that match ``text``."""
    return [name for name, pat in _PATTERNS if pat.search(text)]


_SPOOF = re.compile(r"(<{3,}|>{3,})")
_TEMPLATE = re.compile(r"(<\|[^|>]{1,20}\|>|\[/?INST\]|<<SYS>>|<</SYS>>)", re.I)


def neutralise(text: str) -> str:
    """Make document text unable to forge our SOURCE delimiters or chat-template tokens."""
    text = _SPOOF.sub(lambda m: m.group(1)[0] + "\u200b" + m.group(1)[1:], text)
    text = _TEMPLATE.sub(lambda m: "\u2039" + m.group(1)[1:-1] + "\u203a", text)
    return text
