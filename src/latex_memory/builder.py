from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.latex_memory.citations import citation_counts, find_citation_blocks, load_bibliography
from src.latex_memory.models import LatexChunk, LatexMemory, LatexObject, LatexTopic, SourceRange
from src.latex_memory.normalization import extract_keywords, latex_to_text, normalize_whitespace
from src.latex_memory.structure import (
    LABEL_RE,
    StructureItem,
    discover_tex_files,
    guess_main_tex,
    infer_structure_from_tex,
    parse_colleague_structure,
    read_lines,
)


DEFAULT_CHUNK_SIZE = 2600
DEFAULT_CHUNK_OVERLAP = 350


class LatexMemoryBuilder:
    """Builds structure-aware LaTeX memory for retrieval and fallback QA."""

    def __init__(
        self,
        root: Path | str,
        structure_path: Path | str | None = None,
        figures_analysis_path: Path | str | None = None,
        cache_dir: Path | str | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        self.root = Path(root)
        self.structure_path = Path(structure_path) if structure_path else None
        self.figures_analysis_path = Path(figures_analysis_path) if figures_analysis_path else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def build(self, pdf_topics_path: Path | str | None = None) -> LatexMemory:
        tex_files = discover_tex_files(self.root)
        main_tex = guess_main_tex(tex_files)
        default_file = str(main_tex.relative_to(self.root)) if main_tex else None
        structure_items = self._load_structure(default_file, tex_files)
        lines_by_file = self._read_tex_lines(tex_files)
        figure_analysis = self._load_figure_analysis()

        topic_items = [item for item in structure_items if item.kind in {"topic", "subtopic"}]
        object_items = [item for item in structure_items if item.kind not in {"topic", "subtopic"}]
        if not topic_items:
            topic_items = self._fallback_file_topics(lines_by_file)

        objects = self._build_objects(object_items, lines_by_file, figure_analysis)
        objects.extend(self._build_citation_objects(lines_by_file))
        topics = self._build_topics(topic_items, lines_by_file, objects)
        chunks = self._build_chunks(topics, lines_by_file, objects)
        self._attach_chunks(topics, chunks, objects)
        label_map = self._build_label_map(topics, chunks, objects)

        memory = LatexMemory(
            root=str(self.root),
            topics=topics,
            chunks=chunks,
            objects=objects,
            label_map=label_map,
        )
        if pdf_topics_path:
            memory.pdf_latex_alignment = self.align_pdf_topics(memory, Path(pdf_topics_path))
        if self.cache_dir:
            memory.save(self.cache_dir)
        return memory

    def align_pdf_topics(self, memory: LatexMemory, pdf_topics_path: Path) -> list[dict[str, Any]]:
        if not pdf_topics_path.exists():
            return []
        raw = json.loads(pdf_topics_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw_topics = raw.get("topics", raw.get("items", []))
        else:
            raw_topics = raw
        alignments: list[dict[str, Any]] = []
        latex_texts = {topic.topic_id: topic.search_text for topic in memory.topics}
        for idx, pdf_topic in enumerate(raw_topics):
            pdf_id = str(pdf_topic.get("topic_id") or pdf_topic.get("id") or f"pdf_topic_{idx}")
            pdf_text = " ".join(
                str(pdf_topic.get(key, ""))
                for key in ("title", "topic", "summary", "keywords")
            )
            scored = [
                (self._text_similarity(pdf_text, latex_text), topic_id)
                for topic_id, latex_text in latex_texts.items()
            ]
            scored.sort(reverse=True)
            for score, topic_id in scored[:3]:
                if score <= 0:
                    continue
                alignments.append(
                    {
                        "pdf_topic_id": pdf_id,
                        "latex_topic_id": topic_id,
                        "score": round(float(score), 4),
                        "reason": "tfidf_or_token_overlap",
                    }
                )
        return alignments

    def _load_structure(self, default_file: str | None, tex_files: list[Path]) -> list[StructureItem]:
        if self.structure_path and self.structure_path.exists():
            items = parse_colleague_structure(self.structure_path, default_file=default_file)
            if items:
                return self._normalize_structure_sources(items, default_file)
        return infer_structure_from_tex(self.root, tex_files)

    def _normalize_structure_sources(
        self, items: list[StructureItem], default_file: str | None
    ) -> list[StructureItem]:
        for item in items:
            if not item.source.file and default_file:
                item.source.file = default_file
        return items

    def _read_tex_lines(self, tex_files: list[Path]) -> dict[str, list[str]]:
        return {str(path.relative_to(self.root)): read_lines(path) for path in tex_files}

    def _load_figure_analysis(self) -> dict[str, dict[str, Any]]:
        if not self.figures_analysis_path or not self.figures_analysis_path.exists():
            return {}
        raw = json.loads(self.figures_analysis_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            items = raw.get("figures", raw.get("items", raw.values()))
        else:
            items = raw
        result: dict[str, dict[str, Any]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in ("figure_id", "object_id", "label", "path"):
                value = item.get(key)
                if value:
                    result[str(value)] = item
        return result

    def _fallback_file_topics(self, lines_by_file: dict[str, list[str]]) -> list[StructureItem]:
        return [
            StructureItem(
                kind="topic",
                title=Path(file).stem,
                source=SourceRange(file=file, line_start=1, line_end=max(1, len(lines))),
            )
            for file, lines in lines_by_file.items()
        ]

    def _build_objects(
        self,
        object_items: list[StructureItem],
        lines_by_file: dict[str, list[str]],
        figure_analysis: dict[str, dict[str, Any]],
    ) -> list[LatexObject]:
        objects: list[LatexObject] = []
        seen: set[tuple[str, int, int, str]] = set()
        counters: dict[str, int] = {}
        for item in object_items:
            if item.source.file not in lines_by_file:
                continue
            key = (item.source.file, item.source.line_start, item.source.line_end, item.kind)
            if key in seen:
                continue
            seen.add(key)
            counters[item.kind] = counters.get(item.kind, 0) + 1
            raw = self._slice_lines(lines_by_file, item.source)
            label = item.label or self._extract_first_label(raw)
            object_id = label or f"{item.kind}_{counters[item.kind]:03d}"
            path = item.path or self._extract_graphics_path(raw)
            caption = item.caption or self._extract_caption(raw)
            nearby_text = self._nearby_text(lines_by_file, item.source, window=10 if item.kind in {"table", "figure"} else 5)
            analysis = self._match_figure_analysis(object_id, label, path, figure_analysis)

            objects.append(
                LatexObject(
                    object_id=object_id,
                    type=item.kind,  # type: ignore[arg-type]
                    source=item.source,
                    section_path=self._section_path_for_item(item),
                    label=label,
                    title=item.title,
                    latex=raw if item.kind in {"equation", "table", "algorithm"} else None,
                    path=path,
                    caption=caption,
                    nearby_text=nearby_text,
                    visual_summary=analysis.get("visual_summary") or analysis.get("summary"),
                    ocr_text=[str(x) for x in analysis.get("ocr_text", [])][:30],
                )
            )
        return objects

    def _build_citation_objects(self, lines_by_file: dict[str, list[str]]) -> list[LatexObject]:
        bibliography = load_bibliography(self.root)
        blocks_by_file = {
            file: find_citation_blocks(lines)
            for file, lines in lines_by_file.items()
        }
        counts = citation_counts(blocks_by_file)
        objects: list[LatexObject] = []
        counter = 0
        for file, blocks in blocks_by_file.items():
            for block in blocks:
                counter += 1
                keys = [str(key) for key in block["keys"]]  # type: ignore[index]
                line = int(block["line"])
                bib_snippets = [
                    f"{key}: {bibliography.get(key, '')}".strip()
                    for key in keys
                    if bibliography.get(key)
                ]
                objects.append(
                    LatexObject(
                        object_id=f"citation_{counter:03d}",
                        type="citation",
                        source=SourceRange(file=file, line_start=line, line_end=line),
                        section_path=[f"Citation block: {', '.join(keys)}"],
                        title=f"Citation block: {', '.join(keys)}",
                        latex=str(block["command"]),
                        caption=", ".join(keys),
                        nearby_text="\n".join(bib_snippets)[:2500],
                    )
                )

        for key, entry in bibliography.items():
            objects.append(
                LatexObject(
                    object_id=f"ref:{key}",
                    type="reference",
                    source=SourceRange(file="bibliography", line_start=1, line_end=1),
                    section_path=["Bibliography"],
                    label=key,
                    title=f"{key} cited {counts.get(key, 0)} time(s)",
                    latex=entry,
                    caption=key,
                    nearby_text=f"Citation count: {counts.get(key, 0)}. {entry}",
                )
            )
        return objects

    def _build_topics(
        self,
        topic_items: list[StructureItem],
        lines_by_file: dict[str, list[str]],
        objects: list[LatexObject],
    ) -> list[LatexTopic]:
        topics: list[LatexTopic] = []
        title_to_id: dict[str, str] = {}
        for idx, item in enumerate(topic_items, start=1):
            if item.source.file not in lines_by_file:
                continue
            raw = self._slice_lines(lines_by_file, item.source)
            text = latex_to_text(raw)
            summary = self._cheap_summary(text)
            topic_id = f"latex_topic_{idx:03d}"
            title_to_id[item.title] = topic_id
            related = [obj.object_id for obj in objects if item.source.overlaps(obj.source)]
            topics.append(
                LatexTopic(
                    topic_id=topic_id,
                    title=item.title,
                    summary=summary,
                    section_path=self._section_path_for_item(item),
                    source=item.source,
                    keywords=extract_keywords(f"{item.title} {text}", limit=14),
                    equations=[oid for oid in related if self._object_type(objects, oid) == "equation"],
                    figures=[oid for oid in related if self._object_type(objects, oid) == "figure"],
                    tables=[oid for oid in related if self._object_type(objects, oid) == "table"],
                    parent_id=title_to_id.get(item.parent_title or ""),
                    level=item.level,
                )
            )
        return topics

    def _build_chunks(
        self,
        topics: list[LatexTopic],
        lines_by_file: dict[str, list[str]],
        objects: list[LatexObject],
    ) -> list[LatexChunk]:
        chunks: list[LatexChunk] = []
        for topic in topics:
            raw = self._slice_lines(lines_by_file, topic.source)
            splits = self._split_latex(raw)
            if not splits:
                splits = [raw]
            cursor = 0
            for local_idx, split in enumerate(splits, start=1):
                line_start, line_end, cursor = self._approximate_line_range(raw, split, topic.source, cursor)
                source = SourceRange(file=topic.source.file, line_start=line_start, line_end=line_end)
                labels = re.findall(LABEL_RE, split)
                nearby_objects = [
                    obj
                    for obj in objects
                    if obj.source.file == source.file
                    and (
                        source.overlaps(obj.source)
                        or abs(obj.source.line_start - source.line_end) <= 8
                        or abs(source.line_start - obj.source.line_end) <= 8
                    )
                ]
                chunks.append(
                    LatexChunk(
                        chunk_id=f"{topic.topic_id}_chunk_{local_idx:02d}",
                        source=source,
                        section_path=topic.section_path,
                        raw_latex=split,
                        normalized_text=latex_to_text(split),
                        labels=labels,
                        nearby_formulas=[obj.object_id for obj in nearby_objects if obj.type == "equation"],
                        nearby_figures=[obj.object_id for obj in nearby_objects if obj.type == "figure"],
                        nearby_tables=[obj.object_id for obj in nearby_objects if obj.type == "table"],
                        topic_id=topic.topic_id,
                    )
                )
        return chunks

    def _attach_chunks(
        self,
        topics: list[LatexTopic],
        chunks: list[LatexChunk],
        objects: list[LatexObject],
    ) -> None:
        for topic in topics:
            topic.chunks = [chunk.chunk_id for chunk in chunks if chunk.topic_id == topic.topic_id]
        for obj in objects:
            obj.related_chunks = [
                chunk.chunk_id
                for chunk in chunks
                if chunk.source.file == obj.source.file
                and (
                    chunk.source.overlaps(obj.source)
                    or obj.object_id in chunk.nearby_formulas
                    or obj.object_id in chunk.nearby_figures
                    or obj.object_id in chunk.nearby_tables
                )
            ]

    def _build_label_map(
        self,
        topics: list[LatexTopic],
        chunks: list[LatexChunk],
        objects: list[LatexObject],
    ) -> dict[str, str]:
        label_map: dict[str, str] = {}
        for obj in objects:
            if obj.label:
                label_map[obj.label] = obj.object_id
        for chunk in chunks:
            for label in chunk.labels:
                label_map.setdefault(label, chunk.chunk_id)
        for topic in topics:
            for label in re.findall(LABEL_RE, self._safe_raw_topic(topic)):
                label_map.setdefault(label, topic.topic_id)
        return label_map

    def _safe_raw_topic(self, topic: LatexTopic) -> str:
        path = self.root / topic.source.file
        if not path.exists():
            return ""
        return "\n".join(read_lines(path)[topic.source.line_start - 1 : topic.source.line_end])

    def _split_latex(self, raw: str) -> list[str]:
        if len(raw) <= self.chunk_size:
            return [raw]
        try:
            from langchain_text_splitters import LatexTextSplitter

            splitter = LatexTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                strip_whitespace=True,
            )
            splits = splitter.split_text(raw)
            if splits:
                return splits
        except Exception:
            pass
        return self._split_by_chars(raw)

    def _split_by_chars(self, raw: str) -> list[str]:
        chunks: list[str] = []
        start = 0
        step = max(1, self.chunk_size - self.chunk_overlap)
        while start < len(raw):
            end = min(len(raw), start + self.chunk_size)
            chunks.append(raw[start:end])
            if end == len(raw):
                break
            start += step
        return chunks

    def _approximate_line_range(
        self,
        section_raw: str,
        split: str,
        section_source: SourceRange,
        cursor: int,
    ) -> tuple[int, int, int]:
        position = section_raw.find(split, cursor)
        if position < 0:
            position = section_raw.find(split[: min(80, len(split))], cursor)
        if position < 0:
            position = cursor
        before = section_raw[:position]
        inside = section_raw[position : position + len(split)]
        line_start = section_source.line_start + before.count("\n")
        line_end = max(line_start, line_start + inside.count("\n"))
        return line_start, min(section_source.line_end, line_end), position + max(1, len(split) - self.chunk_overlap)

    def _slice_lines(self, lines_by_file: dict[str, list[str]], source: SourceRange) -> str:
        lines = lines_by_file.get(source.file, [])
        if not lines:
            return ""
        start = max(1, source.line_start)
        end = min(len(lines), source.line_end)
        return "\n".join(lines[start - 1 : end])

    def _nearby_text(self, lines_by_file: dict[str, list[str]], source: SourceRange, window: int = 5) -> str:
        lines = lines_by_file.get(source.file, [])
        if not lines:
            return ""
        start = max(1, source.line_start - window)
        end = min(len(lines), source.line_end + window)
        return latex_to_text("\n".join(lines[start - 1 : end]))

    def _section_path_for_item(self, item: StructureItem) -> list[str]:
        if item.parent_title and item.parent_title != item.title:
            return [item.parent_title, item.title]
        return [item.title]

    def _extract_first_label(self, raw: str) -> str | None:
        match = re.search(LABEL_RE, raw)
        return match.group(1) if match else None

    def _extract_caption(self, raw: str) -> str | None:
        match = re.search(r"\\caption(?:\[[^\]]*\])?\{([^{}]+)\}", raw, re.DOTALL)
        return normalize_whitespace(latex_to_text(match.group(1))) if match else None

    def _extract_graphics_path(self, raw: str) -> str | None:
        match = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", raw)
        return match.group(1) if match else None

    def _match_figure_analysis(
        self,
        object_id: str,
        label: str | None,
        path: str | None,
        analysis: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        for key in (object_id, label, path):
            if key and key in analysis:
                return analysis[key]
        return {}

    def _cheap_summary(self, text: str, max_chars: int = 650) -> str:
        text = normalize_whitespace(text)
        if len(text) <= max_chars:
            return text
        cut = text[:max_chars]
        last_period = max(cut.rfind("."), cut.rfind(";"))
        if last_period > 180:
            return cut[: last_period + 1]
        return cut.rstrip() + "..."

    def _object_type(self, objects: list[LatexObject], object_id: str) -> str | None:
        for obj in objects:
            if obj.object_id == object_id:
                return obj.type
        return None

    def _text_similarity(self, left: str, right: str) -> float:
        left_terms = set(extract_keywords(left, limit=40))
        right_terms = set(extract_keywords(right, limit=40))
        if not left_terms or not right_terms:
            return 0.0
        overlap = len(left_terms & right_terms)
        return overlap / max(1, min(len(left_terms), len(right_terms)))

    def write_debug_snapshot(self, memory: LatexMemory, path: Path) -> None:
        path.write_text(json.dumps(asdict(memory), ensure_ascii=False, indent=2), encoding="utf-8")
