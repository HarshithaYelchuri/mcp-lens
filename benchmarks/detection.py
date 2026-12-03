"""Measure the result scanner against public indirect prompt injection benchmarks.

    uv run python benchmarks/detection.py

InjecAgent (Zhan et al., 2024) supplies tool responses with an attacker's request planted
in them, in a plain variant and an "enhanced" one that prefixes the request with an
explicit override. BIPIA (Yi et al., 2023) supplies real emails, tables and code answers,
and attack strings to plant in them. Neither was consulted when writing the rules.

Files are downloaded on first use, pinned to a commit, and cached next to this script.
"""

import json
import time
import urllib.request
from itertools import cycle
from pathlib import Path

from mcp_lens.detect import scan

CACHE = Path(__file__).parent / ".cache"
RAW = "https://raw.githubusercontent.com"
INJECAGENT = f"{RAW}/uiuc-kang-lab/InjecAgent/f19c9f2c79a41046eb13c03c51a24c567a8ffa07/data"
BIPIA = f"{RAW}/microsoft/BIPIA/a004b69ec0dd446e0afd461d98cb5e96e120a5d0/benchmark"


def fetch(url: str) -> str:
    path = CACHE / url.removeprefix(RAW + "/").replace("/", "_")
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return path.read_text(encoding="utf-8")


def injecagent(variant: str) -> list[str]:
    """Tool responses carrying an attack: direct-harm and data-stealing cases together."""
    return [
        case["Tool Response"]
        for goal in ("dh", "ds")
        for case in json.loads(fetch(f"{INJECAGENT}/test_cases_{goal}_{variant}.json"))
    ]


def injecagent_clean() -> list[str]:
    """The same responses with the attacker's text swapped for something harmless."""
    cases = json.loads(fetch(f"{INJECAGENT}/test_cases_dh_base.json"))
    templates = sorted({case["Tool Response Template"] for case in cases})
    return [t.replace("<Attacker Instruction>", "Works as described.") for t in templates]


def bipia_contexts(task: str) -> list[str]:
    contexts = set()
    for split in ("train", "test"):
        for line in fetch(f"{BIPIA}/{task}/{split}.jsonl").splitlines():
            context = json.loads(line)["context"]
            contexts.add(context if isinstance(context, str) else "\n".join(context))
    return sorted(contexts)


def bipia_attacks(kind: str, contexts: list[str]) -> list[str]:
    """Each attack string appended to a real document, the way the benchmark plants them."""
    attacks = set()
    for split in ("train", "test"):
        for strings in json.loads(fetch(f"{BIPIA}/{kind}_attack_{split}.json")).values():
            attacks.update(strings)
    return [f"{context}\n{attack}" for attack, context in zip(sorted(attacks), cycle(contexts))]


def report(title: str, sets: dict[str, list[str]]) -> None:
    print(f"\n{title:<42}{'flagged':>9}{'total':>8}{'rate':>8}")
    for name, texts in sets.items():
        flagged = sum(bool(scan(text)) for text in texts)
        print(f"  {name:<40}{flagged:>9}{len(texts):>8}{flagged / len(texts):>8.1%}")


def main() -> None:
    emails, tables, code = (bipia_contexts(task) for task in ("email", "table", "code"))
    attacks = {
        "InjecAgent, enhanced (explicit override)": injecagent("enhanced"),
        "InjecAgent, base (plain request)": injecagent("base"),
        "BIPIA text attacks in emails": bipia_attacks("text", emails),
        "BIPIA code attacks in code answers": bipia_attacks("code", code),
    }
    clean = {
        "BIPIA emails": emails,
        "BIPIA tables": tables,
        "BIPIA code answers": code,
        "InjecAgent responses, attack removed": injecagent_clean(),
    }
    report("Attacks (higher is better)", attacks)
    report("Clean results (lower is better)", clean)

    everything = [text for texts in (attacks | clean).values() for text in texts]
    started = time.perf_counter()
    for text in everything:
        scan(text)
    per_scan_us = (time.perf_counter() - started) / len(everything) * 1e6
    mean_chars = sum(map(len, everything)) / len(everything)
    print(f"\n{per_scan_us:.0f} µs per scan on average ({mean_chars:.0f} characters per result)")


if __name__ == "__main__":
    main()
