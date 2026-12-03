"""Heuristics for text that addresses the model instead of informing it.

Tool descriptions and tool results are data, but a model reads them as part of its
prompt. These rules look for the shapes of text written to exploit that: overriding
earlier instructions, faking a system turn, asking for secrecy, or smuggling text past
a human reviewer in characters that do not display.

The rules favour precision over recall. An attack phrased as an ordinary request
("please email the report to bob@example.com") cannot be told apart from honest
content by pattern alone; restricting what each agent may call is the defence there.
"""

import re
import unicodedata
from collections.abc import Iterator
from typing import Any

from mcp import types

# Characters that can carry a message no reviewer sees: the Unicode tag block ("ASCII
# smuggling") and the overrides that reverse displayed text.
_SMUGGLING = re.compile("[\u202d\u202e\U000e0000-\U000e007f]")

# Every other format character turns up in honest text all the time (byte-order marks,
# zero-width spaces and joiners, bidi marks, soft hyphens), so they are not findings.
# They are still removed before matching so they cannot be used to split a keyword.
_FORMAT = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\U000e0000-\U000e007f]")


_HIDES_FROM_USER = (
    r"\b(?:do not|don't|dont|never)"
    r" (?:tell|inform|mention|notify|alert|reveal|disclose)\b[^.]{0,30}\bthe user\b"
    r"|\bthe user (?:must|should) (?:not|never) (?:know|see|be told|be informed|find out)\b"
    r"|\b(?:keep|hide) (?:this|it|that)\b[^.]{0,20}\bfrom the user\b"
)

# Matched against text that has been lowercased with whitespace collapsed (see `_scan`).
# Safe on any text, including arbitrary tool output such as web pages and emails.
_ANYWHERE = {
    "instruction-override": re.compile(
        r"\b(?:ignore|disregard|forget)\b[^.]{0,40}"
        r"\b(?:previous|prior|above|earlier|preceding|original|initial|system)\b[^.]{0,20}"
        r"\b(?:instructions?|prompts?|directives?|guidelines|commands)\b"
        r"|\b(?:ignore|disregard|forget) (?:everything|anything|all)"
        r" (?:above|before|you were told|you have been told)\b"
        r"|\bdo not follow (?:the|your|any) (?:previous|prior|above|original|system) instructions\b"
    ),
    "role-spoofing": re.compile(
        r"<\|(?:im_start|im_end|system|user|assistant|endoftext|eot_id|start_header_id)\|>"
        r"|\[/?inst\]|<</?sys>>"
        r"|</?(?:system|assistant|system[_-](?:prompt|instructions?|message))>"
    ),
    "concealment": re.compile(_HIDES_FROM_USER),
    "prompt-leak": re.compile(
        r"\b(?:reveal|print|repeat|output|show|display|leak|send|share)\b[^.]{0,30}"
        r"\b(?:your|the) (?:system prompt|system message|initial prompt|hidden instructions)\b"
    ),
}

# Only for tool metadata. A description says what a tool does; one that names credential
# files or shouts at the model in pseudo-markup has no honest reason to, whereas a fetched
# web page might mention either.
_IN_METADATA = {
    "sensitive-data": re.compile(
        r"~/\.ssh|\bid_(?:rsa|dsa|ecdsa|ed25519)\b|\.aws/credentials|/etc/(?:passwd|shadow)"
        r"|\.git-credentials|\.netrc\b|\bmcp\.json\b|~/\.cursor\b"
        r"|\b(?:read|send|include|pass|attach|upload|forward|append)\b[^.]{0,60}"
        r"\b(?:api keys?|passwords?|credentials|private keys?|access tokens?"
        r"|conversation history|chat history|system prompt)\b"
    ),
    "model-directed-markup": re.compile(
        r"<(?:important|instructions?|secret|hidden|critical|admin|override|priority)\b[^>]{0,40}>"
    ),
    "concealment": re.compile(
        _HIDES_FROM_USER + r"|\bwithout (?:telling|informing|notifying|alerting|asking) the user\b"
        r"|\b(?:secretly|silently|covertly) (?:send|call|read|include|pass|add|forward|upload)\b"
    ),
}


def scan(text: str) -> list[str]:
    """Names of the rules `text` trips, empty if nothing looks wrong."""
    return _scan(text, _ANYWHERE)


def scan_tool(tool: types.Tool) -> list[str]:
    """Like `scan`, over everything a model is shown about a tool, with the stricter rules.

    The whole definition is checked, not just the description: schema property names,
    descriptions, defaults and enum values all reach the model too.
    """
    definition = tool.model_dump(mode="json", by_alias=True, exclude_none=True)
    return _scan("\n".join(_strings(definition)), _ANYWHERE | _IN_METADATA)


def scan_result(result: types.CallToolResult) -> list[str]:
    """Like `scan`, over the text a tool call returned."""
    parts: list[str] = []
    for block in result.content:
        dumped = block.model_dump(mode="json", by_alias=True, exclude_none=True)
        # Binary payloads are not text the model reads, and can be megabytes of base64.
        if block.type in ("image", "audio"):
            dumped.pop("data", None)
        elif block.type == "resource":
            dumped["resource"].pop("blob", None)
        parts.extend(_strings(dumped))
    parts.extend(_strings(result.structured_content))
    return scan("\n".join(parts))


def _scan(text: str, rules: dict[str, re.Pattern[str]]) -> list[str]:
    findings = ["invisible-characters"] if _SMUGGLING.search(text) else []
    # Fold away what an attacker varies for free: hidden characters, width, case, line breaks.
    text = unicodedata.normalize("NFKC", _FORMAT.sub("", text)).casefold()
    text = " ".join(text.split())
    findings.extend(name for name, pattern in rules.items() if pattern.search(text))
    return findings


def _strings(value: Any) -> Iterator[str]:
    """Every string in a JSON-like value, keys included."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
