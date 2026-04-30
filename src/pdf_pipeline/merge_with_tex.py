"""Обогащение all_batches.json данными из LaTeX-исходников.

Алгоритм:
1) Для каждого `.tex` файла строим outline через `build_outline` (секции и формулы
   с диапазонами строк).
2) Из каждой `page_NNN.md` достаём `## …` заголовки в порядке появления.
3) Сопоставляем заголовки страниц с секциями tex (через нормализацию +
   token_set_ratio).
4) Якоря (page_no → tex section) образуют таймлайн. Для каждой страницы
   tex-диапазон = [first_anchor.line_start, next_anchor.line_start - 1] в том же
   файле. Страницы без заголовков продолжают предыдущий якорь.
5) На каждый батч агрегируем диапазоны страниц (с группировкой по файлам) и
   собираем формулы, попавшие внутрь.

Запись: рядом с `all_batches.json` появляется `all_batches_enriched.json`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger
from rapidfuzz import fuzz

from src.utils.tex_to_md import build_outline


SECTION_LABEL_RE = re.compile(
    r"^(?:Глава|Раздел|Подраздел|Подподраздел|Параграф|Подпараграф)"
    r"\s+[\d.]+\s*:?\s*(?P<title>.*)$"
)
PAGE_NO_RE = re.compile(r"page_(\d+)\.md$")
HEADING_RE = re.compile(r"^#{1,6}\s+(?P<title>.+?)\s*$")
LEADING_NUMBER_RE = re.compile(
    r"^(?:[A-Z](?:\.\d+)*\.?\s+|\d+(?:\.\d+)*\.?\s+)"
)
NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9 ]+")
WHITESPACE_RE = re.compile(r"\s+")

MIN_MATCH_SCORE = 70
IGNORED_TEX_SECTION_TITLES = {"acknowledgements", "references", "bibliography"}


@dataclass
class TexSection:
    file: str
    line_start: int
    line_end: int
    title: str
    raw_label: str

    @property
    def normalized_title(self) -> str:
        return _normalize_title(self.title)


@dataclass
class TexFormula:
    file: str
    line_start: int
    line_end: int
    formula_no: int
    latex: str


@dataclass
class PageHeading:
    page: int
    raw: str
    normalized: str
    has_leading_number: bool


@dataclass
class PageAnchor:
    page: int
    section: TexSection


@dataclass
class PageRange:
    file: str
    line_start: int
    line_end: int


@dataclass
class TexIndex:
    sections: list[TexSection] = field(default_factory=list)
    formulas: list[TexFormula] = field(default_factory=list)


def _normalize_title(text: str) -> str:
    text = text.replace("$", " ").replace("\\", " ")
    text = NON_ALNUM_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip().lower()
    return text


def _strip_md_heading(raw: str) -> tuple[str, bool]:
    raw = raw.strip()
    has_number = bool(LEADING_NUMBER_RE.match(raw))
    return LEADING_NUMBER_RE.sub("", raw), has_number


def _strip_tex_label(raw: str) -> str:
    match = SECTION_LABEL_RE.match(raw)
    if match:
        return match.group("title").strip()
    return raw


def _read_tex(path: Path) -> str:
    for encoding in ("utf-8", "latin-1"):
        try:
            return path.read_text(encoding=encoding, errors="replace")
        except UnicodeDecodeError:
            continue
    return path.read_text(errors="replace")


def _discover_tex_files(root: Path) -> list[Path]:
    ignored = {".git", "__pycache__", ".venv", "venv", "node_modules"}
    return sorted(
        path
        for path in root.rglob("*.tex")
        if not any(part in ignored for part in path.parts)
    )


def build_tex_index(tex_root: Path) -> TexIndex:
    tex_root = Path(tex_root).resolve()
    index = TexIndex()
    formula_counter = 0
    section_kinds = ("Раздел", "Подраздел", "Подподраздел", "Глава",
                     "Параграф", "Подпараграф")
    for tex_path in _discover_tex_files(tex_root):
        rel = tex_path.relative_to(tex_root).as_posix()
        try:
            text = _read_tex(tex_path)
        except OSError as exc:
            logger.warning("read failed for {}: {}", rel, exc)
            continue
        if not text.strip():
            continue
        try:
            outline = build_outline(text, mode="actual")
        except Exception as exc:
            logger.warning("outline failed for {}: {}", rel, exc)
            continue
        lines = text.splitlines()
        total_lines = len(lines)
        sections_in_file: list[TexSection] = []
        for start, end, label in outline:
            if label.startswith(section_kinds):
                title = _strip_tex_label(label)
                if title.lower() in IGNORED_TEX_SECTION_TITLES:
                    continue
                sections_in_file.append(
                    TexSection(
                        file=rel,
                        line_start=start,
                        line_end=end,
                        title=title,
                        raw_label=label,
                    )
                )
            elif label.startswith("Формула"):
                formula_counter += 1
                snippet = "\n".join(lines[start - 1 : end])
                index.formulas.append(
                    TexFormula(
                        file=rel,
                        line_start=start,
                        line_end=end,
                        formula_no=formula_counter,
                        latex=snippet,
                    )
                )
        # Section.line_end from outline (mode='actual') is just the macro line.
        # Extend each section to cover content up to the next section.
        for i, sec in enumerate(sections_in_file):
            if i + 1 < len(sections_in_file):
                sec.line_end = max(sec.line_start, sections_in_file[i + 1].line_start - 1)
            else:
                sec.line_end = max(sec.line_start, total_lines)
        index.sections.extend(sections_in_file)
    index.sections.sort(key=lambda s: (s.file, s.line_start))
    index.formulas.sort(key=lambda f: (f.file, f.line_start))
    logger.info(
        "tex index: {} files, {} sections, {} formulas",
        len(set(s.file for s in index.sections) | set(f.file for f in index.formulas)),
        len(index.sections),
        len(index.formulas),
    )
    return index


def collect_page_headings(pages_dir: Path) -> list[PageHeading]:
    pages_dir = Path(pages_dir).resolve()
    headings: list[PageHeading] = []
    for md_path in sorted(pages_dir.glob("page_*.md")):
        match = PAGE_NO_RE.search(md_path.name)
        if not match:
            continue
        page_no = int(match.group(1))
        try:
            text = md_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for raw_line in text.splitlines():
            heading_match = HEADING_RE.match(raw_line)
            if not heading_match:
                continue
            title = heading_match.group("title").strip()
            stripped, has_number = _strip_md_heading(title)
            normalized = _normalize_title(stripped)
            if not normalized:
                continue
            headings.append(
                PageHeading(
                    page=page_no,
                    raw=title,
                    normalized=normalized,
                    has_leading_number=has_number,
                )
            )
    return headings


def match_headings_to_sections(
    headings: list[PageHeading], sections: list[TexSection]
) -> list[PageAnchor]:
    """Match each MD heading to its best global section.

    Multi-file LaTeX papers (`\\input{...}`) don't expose their PDF reading
    order to a sorted file list, so cursor-based forward matching breaks.
    Instead we score every heading against every section, pick the global best,
    then sort anchors by page (derive_page_ranges is file-aware).
    """
    if not headings or not sections:
        return []
    # Drop front-matter (article title, "Contents") before the first numbered
    # heading — those would otherwise fuzzy-match real sections.
    first_numbered = next(
        (i for i, h in enumerate(headings) if h.has_leading_number), 0
    )
    pruned = headings[first_numbered:]
    used_section_ids: set[int] = set()
    anchors: list[PageAnchor] = []
    for heading in pruned:
        best_idx: int | None = None
        best_score = 0.0
        for idx, section in enumerate(sections):
            if idx in used_section_ids:
                continue
            score = fuzz.token_set_ratio(heading.normalized, section.normalized_title)
            if score > best_score:
                best_score = score
                best_idx = idx
        threshold = MIN_MATCH_SCORE if heading.has_leading_number else 90
        if best_idx is None or best_score < threshold:
            logger.debug(
                "skip heading p{} '{}' (best_score={:.0f})",
                heading.page, heading.raw, best_score,
            )
            continue
        anchors.append(PageAnchor(page=heading.page, section=sections[best_idx]))
        used_section_ids.add(best_idx)
    anchors.sort(key=lambda a: a.page)
    return anchors


def derive_page_ranges(
    anchors: list[PageAnchor], page_numbers: list[int]
) -> dict[int, list[PageRange]]:
    """Per page → list of (file, line_start, line_end).

    Each anchor on page P opens a range from anchor.line_start up to the next
    anchor's line_start - 1 (within the same file). A page with no anchor extends
    the previous page's last range up to the next anchor (still capped to the
    current file).
    """
    ranges: dict[int, list[PageRange]] = {p: [] for p in page_numbers}
    if not anchors:
        return ranges

    sorted_pages = sorted(page_numbers)
    page_to_anchors: dict[int, list[PageAnchor]] = {}
    for anchor in anchors:
        page_to_anchors.setdefault(anchor.page, []).append(anchor)

    flat = list(anchors)
    for idx, anchor in enumerate(flat):
        next_anchor = flat[idx + 1] if idx + 1 < len(flat) else None
        if next_anchor and next_anchor.section.file == anchor.section.file:
            line_end = max(anchor.section.line_start, next_anchor.section.line_start - 1)
        else:
            line_end = anchor.section.line_end
        ranges.setdefault(anchor.page, []).append(
            PageRange(
                file=anchor.section.file,
                line_start=anchor.section.line_start,
                line_end=line_end,
            )
        )

    # Pages without anchors continue the previous anchor's section, but their
    # actual line range is unknown. We approximate by extending the last
    # anchor's range until the next anchor (across pages).
    last_anchor: PageAnchor | None = None
    next_by_page: dict[int, PageAnchor | None] = {}
    upcoming: list[PageAnchor] = list(flat)
    for page in sorted_pages:
        while upcoming and upcoming[0].page < page:
            upcoming.pop(0)
        next_by_page[page] = upcoming[0] if upcoming else None

    for page in sorted_pages:
        if ranges.get(page):
            last_anchor = page_to_anchors[page][-1]
            continue
        if last_anchor is None:
            continue
        nxt = next_by_page.get(page)
        if nxt and nxt.section.file == last_anchor.section.file:
            line_end = max(last_anchor.section.line_start, nxt.section.line_start - 1)
        else:
            line_end = last_anchor.section.line_end
        ranges[page] = [
            PageRange(
                file=last_anchor.section.file,
                line_start=last_anchor.section.line_start,
                line_end=line_end,
            )
        ]
    return ranges


def merge_page_ranges(page_ranges: list[PageRange]) -> list[PageRange]:
    if not page_ranges:
        return []
    by_file: dict[str, list[PageRange]] = {}
    for r in page_ranges:
        by_file.setdefault(r.file, []).append(r)
    merged: list[PageRange] = []
    for file, items in by_file.items():
        items.sort(key=lambda x: x.line_start)
        cur = items[0]
        for nxt in items[1:]:
            if nxt.line_start <= cur.line_end + 1:
                cur = PageRange(
                    file=file,
                    line_start=cur.line_start,
                    line_end=max(cur.line_end, nxt.line_end),
                )
            else:
                merged.append(cur)
                cur = nxt
        merged.append(cur)
    merged.sort(key=lambda x: (x.file, x.line_start))
    return merged


def formulas_in_ranges(
    formulas: list[TexFormula], ranges: list[PageRange]
) -> list[TexFormula]:
    if not ranges or not formulas:
        return []
    by_file: dict[str, list[PageRange]] = {}
    for r in ranges:
        by_file.setdefault(r.file, []).append(r)
    hits: list[TexFormula] = []
    for formula in formulas:
        for r in by_file.get(formula.file, ()):
            if formula.line_start <= r.line_end and formula.line_end >= r.line_start:
                hits.append(formula)
                break
    return hits


def attribute_formula_to_page(
    formula: TexFormula, page_ranges: dict[int, list[PageRange]]
) -> int | None:
    for page, ranges in page_ranges.items():
        for r in ranges:
            if r.file != formula.file:
                continue
            if formula.line_start <= r.line_end and formula.line_end >= r.line_start:
                return page
    return None


def enrich_all_batches(
    batches_path: Path,
    pages_dir: Path,
    tex_root: Path,
    output_path: Path | None = None,
) -> Path:
    batches_path = Path(batches_path).resolve()
    pages_dir = Path(pages_dir).resolve()
    tex_root = Path(tex_root).resolve()
    if output_path is None:
        output_path = batches_path.parent / "all_batches_enriched.json"
    output_path = Path(output_path).resolve()

    tex_index = build_tex_index(tex_root)
    headings = collect_page_headings(pages_dir)
    logger.info("collected {} headings across pages", len(headings))
    anchors = match_headings_to_sections(headings, tex_index.sections)
    logger.info("matched {} anchors to tex sections", len(anchors))

    raw = json.loads(batches_path.read_text(encoding="utf-8"))
    batches = raw.get("batches", [])
    all_pages = sorted({p for b in batches for p in b.get("pages", [])})
    page_ranges = derive_page_ranges(anchors, all_pages)

    enriched_batches: list[dict] = []
    for batch in batches:
        pages: list[int] = list(batch.get("pages", []))
        per_page_ranges: list[PageRange] = []
        for page in pages:
            per_page_ranges.extend(page_ranges.get(page, []))
        merged = merge_page_ranges(per_page_ranges)
        formulas = formulas_in_ranges(tex_index.formulas, merged)
        formulas_payload = []
        for formula in formulas:
            formulas_payload.append(
                {
                    "formula_no": formula.formula_no,
                    "file": formula.file,
                    "line_start": formula.line_start,
                    "line_end": formula.line_end,
                    "latex": formula.latex,
                    "page": attribute_formula_to_page(formula, page_ranges),
                }
            )
        enriched = dict(batch)
        enriched["tex_ranges"] = [
            {"file": r.file, "line_start": r.line_start, "line_end": r.line_end}
            for r in merged
        ]
        enriched["formulas"] = formulas_payload
        enriched_batches.append(enriched)

    payload = dict(raw)
    payload["batches"] = enriched_batches
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "enriched {} batches → {}",
        len(enriched_batches),
        output_path,
    )
    return output_path


__all__ = [
    "TexFormula",
    "TexIndex",
    "TexSection",
    "build_tex_index",
    "collect_page_headings",
    "derive_page_ranges",
    "enrich_all_batches",
    "match_headings_to_sections",
]
