from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from src.latex_memory.normalization import latex_to_text, normalize_whitespace


CITE_RE = re.compile(
    r"\\(?P<cmd>cite|citep|citet|citealp|citealt|citeauthor|citeyear|nocite)"
    r"\*?(?:\[[^\]]*\]){0,2}\{(?P<keys>[^{}]+)\}"
)
BIBITEM_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{(?P<key>[^{}]+)\}")


def load_bibliography(root: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    for path in sorted(root.rglob("*.bbl")) + sorted(root.rglob("*.bib")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix == ".bbl":
            entries.update(parse_bbl(text))
        else:
            entries.update(parse_bib(text))
    return entries


def parse_bbl(text: str) -> dict[str, str]:
    matches = list(BIBITEM_RE.finditer(text))
    entries: dict[str, str] = {}
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        key = match.group("key").strip()
        body = text[start:end].strip()
        entries[key] = normalize_whitespace(latex_to_text(body))
    return entries


def parse_bib(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for match in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,", text):
        key = match.group(1).strip()
        start = match.start()
        next_match = re.search(r"\n\s*@\w+\s*\{", text[match.end() :])
        end = match.end() + next_match.start() if next_match else len(text)
        entries[key] = normalize_whitespace(latex_to_text(text[start:end]))
    return entries


def find_citation_blocks(lines: list[str]) -> list[dict[str, object]]:
    blocks: list[dict[str, object]] = []
    for line_no, line in enumerate(lines, start=1):
        for match in CITE_RE.finditer(line):
            keys = [key.strip() for key in match.group("keys").split(",") if key.strip()]
            if not keys:
                continue
            blocks.append(
                {
                    "line": line_no,
                    "command": match.group(0),
                    "keys": keys,
                }
            )
    return blocks


def citation_counts(blocks_by_file: dict[str, list[dict[str, object]]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for blocks in blocks_by_file.values():
        for block in blocks:
            for key in block["keys"]:  # type: ignore[index]
                counts[str(key)] += 1
    return counts
