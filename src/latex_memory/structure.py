from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from src.latex_memory.models import SourceRange


StructureKind = Literal["topic", "subtopic", "equation", "figure", "table", "algorithm"]


@dataclass
class StructureItem:
    kind: StructureKind
    title: str
    source: SourceRange
    level: int = 1
    parent_title: str | None = None
    label: str | None = None
    path: str | None = None
    caption: str | None = None
    children: list["StructureItem"] = field(default_factory=list)


SECTION_RE = re.compile(
    r"\\(?P<kind>part|chapter|section|subsection|subsubsection|paragraph|subparagraph)\*?"
    r"(?:\[[^\]]*\])?\{(?P<title>[^{}]+)\}"
)
BEGIN_ENV_RE = re.compile(r"\\begin\{(?P<env>equation|align|alignat|gather|multline|figure|table|algorithm)\*?\}")
END_ENV_RE = re.compile(r"\\end\{(?P<env>equation|align|alignat|gather|multline|figure|table|algorithm)\*?\}")
LABEL_RE = re.compile(r"\\label\{([^{}]+)\}")
CAPTION_RE = re.compile(r"\\caption(?:\[[^\]]*\])?\{([^{}]+)\}", re.DOTALL)
GRAPHICS_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}")
COLLEAGUE_RE = re.compile(
    r"^\s*(?P<kind>тема|topic|подтема|subtopic|формула|equation|картинка|рисунок|figure|таблица|table|algorithm|алгоритм)\s*\d*"
    r"\s*[-:]\s*(?P<title>.*?)\s+строк[аи]?\s*(?P<start>\d+)\s*(?:[-–—]|до|to)\s*(?P<end>\d+)\s*$",
    re.IGNORECASE,
)
COLLEAGUE_MD_RE = re.compile(
    r"^\s*(?P<start>\d+)\s*[-–—]\s*(?P<end>\d+)\s+(?P<label>.+?)\s*$"
)


SECTION_LEVEL = {
    "part": 0,
    "chapter": 0,
    "section": 1,
    "subsection": 2,
    "subsubsection": 3,
    "paragraph": 4,
    "subparagraph": 5,
}


def discover_tex_files(root: Path) -> list[Path]:
    ignored = {".git", "__pycache__", ".venv", "venv", "output"}
    return sorted(
        path
        for path in root.rglob("*.tex")
        if not any(part in ignored for part in path.parts)
    )


def read_lines(path: Path) -> list[str]:
    for encoding in ("utf-8", "latin-1"):
        try:
            return path.read_text(encoding=encoding, errors="replace").splitlines()
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="replace").splitlines()


def guess_main_tex(tex_files: list[Path]) -> Path | None:
    if not tex_files:
        return None
    scored: list[tuple[int, Path]] = []
    for path in tex_files:
        text = "\n".join(read_lines(path)[:3000])
        name = path.name.lower()
        score = 0
        score += 10 if "\\documentclass" in text else 0
        score += 10 if "\\begin{document}" in text else 0
        score += text.count("\\input") + text.count("\\include")
        score += 3 if any(token in name for token in ("main", "paper", "article", "ms.")) else 0
        score += min(path.stat().st_size // 5000, 5)
        scored.append((score, path))
    scored.sort(reverse=True, key=lambda item: item[0])
    return scored[0][1]


def parse_colleague_structure(path: Path, default_file: str | None = None) -> list[StructureItem]:
    """Parse a lightweight txt/json structure produced by another teammate.

    Supported txt example:
    Тема1 - Method строки 40-180
    Подтема1 - Architecture строки 60-100
    формула - loss function строки 92-96
    картинка - architecture diagram строки 105-115
    """
    if not path.exists():
        return []
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("items", raw.get("structure", []))
        return [_item_from_json(item, default_file) for item in raw]

    items: list[StructureItem] = []
    current_topic: str | None = None
    current_subtopic: str | None = None
    source_file = default_file or ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        md_match = COLLEAGUE_MD_RE.match(line)
        if md_match:
            parsed = _parse_colleague_label(md_match.group("label"))
            kind = parsed["kind"]
            if kind in {"topic", "subtopic"}:
                parent = current_topic if kind == "subtopic" else None
            else:
                parent = current_subtopic or current_topic
            item = StructureItem(
                kind=kind,  # type: ignore[arg-type]
                title=str(parsed["title"]),
                source=SourceRange(
                    file=source_file,
                    line_start=int(md_match.group("start")),
                    line_end=int(md_match.group("end")),
                ),
                level=int(parsed["level"]),
                parent_title=parent,
                path=parsed.get("path"),  # type: ignore[arg-type]
                caption=parsed.get("caption"),  # type: ignore[arg-type]
            )
            items.append(item)
            if kind == "topic":
                current_topic = item.title
                current_subtopic = None
            elif kind == "subtopic":
                current_subtopic = item.title
            continue

        match = COLLEAGUE_RE.match(line)
        if not match:
            continue
        kind_raw = match.group("kind").lower()
        kind = _normalize_kind(kind_raw)
        title = match.group("title").strip() or kind
        source = SourceRange(
            file=source_file,
            line_start=int(match.group("start")),
            line_end=int(match.group("end")),
        )
        level = 2 if kind == "subtopic" else 1
        parent = current_topic if kind != "topic" else None
        if kind in {"equation", "figure", "table", "algorithm"}:
            parent = current_subtopic or current_topic
        item = StructureItem(kind=kind, title=title, source=source, level=level, parent_title=parent)
        items.append(item)
        if kind == "topic":
            current_topic = title
            current_subtopic = None
        elif kind == "subtopic":
            current_subtopic = title
    return items


def infer_structure_from_tex(root: Path, tex_files: list[Path]) -> list[StructureItem]:
    colleague_items = infer_structure_with_colleague_outline(root, tex_files)
    if colleague_items:
        return colleague_items
    return infer_structure_with_regex(root, tex_files)


def infer_structure_with_colleague_outline(root: Path, tex_files: list[Path]) -> list[StructureItem]:
    """Use teammate's pylatexenc AST outline as the primary LaTeX structure source."""
    try:
        from src.utils.tex_to_md import build_outline
    except Exception:
        return []

    items: list[StructureItem] = []
    for path in tex_files:
        rel = str(path.relative_to(root))
        text = "\n".join(read_lines(path))
        if not text.strip():
            continue
        try:
            outline = build_outline(text, mode="actual")
        except Exception:
            continue
        if not outline:
            continue

        section_records: list[tuple[int, int, int, str, str]] = []
        object_records: list[tuple[int, int, str]] = []
        total_lines = text.count("\n") + 1
        for start, end, label in outline:
            parsed = _parse_colleague_label(label)
            if parsed["kind"] in {"topic", "subtopic"}:
                section_records.append(
                    (
                        start,
                        end,
                        int(parsed["level"]),
                        str(parsed["title"]),
                        str(parsed["label_kind"]),
                    )
                )
            else:
                object_records.append((start, end, label))

        section_stack: list[tuple[int, str]] = []
        for idx, (start, _end, level, title, _label_kind) in enumerate(section_records):
            next_same_or_higher = [
                other_start
                for other_start, _, other_level, _, _ in section_records[idx + 1 :]
                if other_level <= level
            ]
            line_end = min(next_same_or_higher) - 1 if next_same_or_higher else total_lines
            while section_stack and section_stack[-1][0] >= level:
                section_stack.pop()
            parent = section_stack[-1][1] if section_stack else None
            kind: StructureKind = "topic" if level <= 1 else "subtopic"
            items.append(
                StructureItem(
                    kind=kind,
                    title=title,
                    source=SourceRange(file=rel, line_start=start, line_end=max(start, line_end)),
                    level=level,
                    parent_title=parent,
                )
            )
            section_stack.append((level, title))

        for start, end, label in object_records:
            parsed = _parse_colleague_label(label)
            kind = parsed["kind"]
            if kind in {"topic", "subtopic"}:
                continue
            parent = _parent_section_for_line(section_records, start)
            items.append(
                StructureItem(
                    kind=kind,
                    title=str(parsed["title"]),
                    source=SourceRange(file=rel, line_start=start, line_end=max(start, end)),
                    level=int(parsed["level"]),
                    parent_title=parent,
                    path=parsed.get("path"),
                    caption=parsed.get("caption"),
                )
            )
    return items


def infer_structure_with_regex(root: Path, tex_files: list[Path]) -> list[StructureItem]:
    items: list[StructureItem] = []
    for path in tex_files:
        rel = str(path.relative_to(root))
        lines = read_lines(path)
        section_stack: list[tuple[int, str, int]] = []
        section_items: list[StructureItem] = []

        for idx, line in enumerate(lines, start=1):
            section_match = SECTION_RE.search(line)
            if section_match:
                level = SECTION_LEVEL[section_match.group("kind")]
                title = section_match.group("title").strip()
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                parent = section_stack[-1][1] if section_stack else None
                item = StructureItem(
                    kind="topic" if level <= 1 else "subtopic",
                    title=title,
                    source=SourceRange(file=rel, line_start=idx, line_end=len(lines)),
                    level=max(1, level),
                    parent_title=parent,
                )
                items.append(item)
                section_items.append(item)
                section_stack.append((level, title, idx))

            env_match = BEGIN_ENV_RE.search(line)
            if env_match:
                env = env_match.group("env")
                line_end = _find_env_end(lines, idx, env)
                block = "\n".join(lines[idx - 1 : line_end])
                parent = section_stack[-1][1] if section_stack else None
                label = _first_match(LABEL_RE, block)
                caption = _first_match(CAPTION_RE, block)
                graphics_path = _first_match(GRAPHICS_RE, block)
                kind = _env_to_kind(env)
                title = caption or label or f"{kind} at line {idx}"
                items.append(
                    StructureItem(
                        kind=kind,
                        title=title,
                        source=SourceRange(file=rel, line_start=idx, line_end=line_end),
                        level=(section_stack[-1][0] + 1 if section_stack else 1),
                        parent_title=parent,
                        label=label,
                        path=graphics_path,
                        caption=caption,
                    )
                )

        for pos, item in enumerate(section_items):
            following = [
                other.source.line_start
                for other in section_items[pos + 1 :]
                if other.source.file == item.source.file and other.level <= item.level
            ]
            item.source.line_end = (min(following) - 1) if following else len(lines)

    return items


def _parse_colleague_label(label: str) -> dict[str, str | int | StructureKind | None]:
    clean = " ".join(label.split())
    section_match = re.match(
        r"(?P<kind>Глава|Раздел|Подраздел|Подподраздел|Параграф|Подпараграф)\s+"
        r"(?P<number>[0-9.]+)?\s*:?\s*(?P<title>.*)$",
        clean,
    )
    if section_match:
        kind_label = section_match.group("kind")
        level_by_label = {
            "Глава": 1,
            "Раздел": 1,
            "Подраздел": 2,
            "Подподраздел": 3,
            "Параграф": 4,
            "Подпараграф": 5,
        }
        title = section_match.group("title").strip() or clean
        return {
            "kind": "topic" if level_by_label[kind_label] <= 1 else "subtopic",
            "level": level_by_label[kind_label],
            "title": title,
            "label_kind": kind_label,
            "path": None,
            "caption": None,
        }

    figure_match = re.match(r"Рисунок\s+\d+\s*:?\s*(?P<tail>.*)$", clean)
    if figure_match:
        tail = figure_match.group("tail").strip()
        first_path = tail.split(",")[0].strip() if tail else None
        return {
            "kind": "figure",
            "level": 2,
            "title": clean,
            "label_kind": "Рисунок",
            "path": first_path,
            "caption": tail or None,
        }

    table_match = re.match(r"Таблица\s+\d+\s*:?\s*(?P<tail>.*)$", clean)
    if table_match:
        tail = table_match.group("tail").strip()
        return {
            "kind": "table",
            "level": 2,
            "title": clean,
            "label_kind": "Таблица",
            "path": None,
            "caption": tail or None,
        }

    formula_match = re.match(r"Формула\s+\d+\s*:?\s*(?P<tail>.*)$", clean)
    if formula_match:
        tail = formula_match.group("tail").strip()
        return {
            "kind": "equation",
            "level": 2,
            "title": clean,
            "label_kind": "Формула",
            "path": None,
            "caption": tail or None,
        }

    return {
        "kind": "topic",
        "level": 1,
        "title": clean,
        "label_kind": "unknown",
        "path": None,
        "caption": None,
    }


def _parent_section_for_line(
    section_records: list[tuple[int, int, int, str, str]],
    line: int,
) -> str | None:
    candidates = [
        (start, level, title)
        for start, _end, level, title, _label_kind in section_records
        if start <= line
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2]


def _item_from_json(item: dict[str, Any], default_file: str | None) -> StructureItem:
    kind = _normalize_kind(str(item.get("kind") or item.get("type") or "topic").lower())
    file_name = item.get("file") or item.get("path_file") or default_file or ""
    line_start = int(item.get("line_start") or item.get("start") or item.get("from") or 1)
    line_end = int(item.get("line_end") or item.get("end") or item.get("to") or line_start)
    return StructureItem(
        kind=kind,
        title=str(item.get("title") or item.get("name") or kind),
        source=SourceRange(file=file_name, line_start=line_start, line_end=line_end),
        level=int(item.get("level") or (2 if kind == "subtopic" else 1)),
        parent_title=item.get("parent_title") or item.get("parent"),
        label=item.get("label"),
        path=item.get("path"),
        caption=item.get("caption"),
    )


def _normalize_kind(kind: str) -> StructureKind:
    if kind in {"тема", "topic"}:
        return "topic"
    if kind in {"подтема", "subtopic"}:
        return "subtopic"
    if kind in {"формула", "equation"}:
        return "equation"
    if kind in {"картинка", "рисунок", "figure"}:
        return "figure"
    if kind in {"таблица", "table"}:
        return "table"
    if kind in {"алгоритм", "algorithm"}:
        return "algorithm"
    return "topic"


def _env_to_kind(env: str) -> StructureKind:
    if env in {"equation", "align", "alignat", "gather", "multline"}:
        return "equation"
    if env == "figure":
        return "figure"
    if env == "table":
        return "table"
    return "algorithm"


def _find_env_end(lines: list[str], start_line: int, env: str) -> int:
    for idx in range(start_line, len(lines) + 1):
        if END_ENV_RE.search(lines[idx - 1]):
            return idx
    return min(len(lines), start_line + 80)


def _first_match(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if not match:
        return None
    return " ".join(match.group(1).split())
