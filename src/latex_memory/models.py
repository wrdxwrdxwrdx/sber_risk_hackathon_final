from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


ObjectType = Literal["equation", "figure", "table", "algorithm", "label", "citation", "reference"]


@dataclass
class SourceRange:
    file: str
    line_start: int
    line_end: int

    def contains(self, line: int) -> bool:
        return self.line_start <= line <= self.line_end

    def overlaps(self, other: "SourceRange") -> bool:
        if self.file != other.file:
            return False
        return self.line_start <= other.line_end and other.line_start <= self.line_end


@dataclass
class LatexTopic:
    topic_id: str
    title: str
    summary: str
    section_path: list[str]
    source: SourceRange
    keywords: list[str] = field(default_factory=list)
    chunks: list[str] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    parent_id: str | None = None
    level: int = 1

    @property
    def search_text(self) -> str:
        parts = [
            self.title,
            self.summary,
            " ".join(self.section_path),
            " ".join(self.keywords),
        ]
        return "\n".join(x for x in parts if x)


@dataclass
class LatexChunk:
    chunk_id: str
    source: SourceRange
    section_path: list[str]
    raw_latex: str
    normalized_text: str
    labels: list[str] = field(default_factory=list)
    nearby_formulas: list[str] = field(default_factory=list)
    nearby_figures: list[str] = field(default_factory=list)
    nearby_tables: list[str] = field(default_factory=list)
    topic_id: str | None = None

    @property
    def search_text(self) -> str:
        parts = [
            " ".join(self.section_path),
            self.normalized_text,
            self.raw_latex,
            " ".join(self.labels),
            " ".join(self.nearby_formulas),
            " ".join(self.nearby_figures),
        ]
        return "\n".join(x for x in parts if x)


@dataclass
class LatexObject:
    object_id: str
    type: ObjectType
    source: SourceRange
    section_path: list[str]
    label: str | None = None
    title: str | None = None
    latex: str | None = None
    path: str | None = None
    caption: str | None = None
    nearby_text: str | None = None
    visual_summary: str | None = None
    ocr_text: list[str] = field(default_factory=list)
    related_chunks: list[str] = field(default_factory=list)

    @property
    def search_text(self) -> str:
        parts = [
            self.object_id,
            self.type,
            self.label or "",
            self.title or "",
            self.caption or "",
            self.nearby_text or "",
            self.visual_summary or "",
            " ".join(self.ocr_text),
            self.latex or "",
            self.path or "",
            " ".join(self.section_path),
        ]
        return "\n".join(x for x in parts if x)


@dataclass
class SearchHit:
    id: str
    kind: Literal["topic", "chunk", "object"]
    score: float
    reason: str


@dataclass
class QuestionPlan:
    question_type: str
    requires: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    constraints: dict[str, str] = field(default_factory=dict)
    operations: list[str] = field(default_factory=list)
    completeness: Literal["single", "multiple", "all"] = "single"
    search_queries: list[str] = field(default_factory=list)

    @property
    def needs_exhaustive_search(self) -> bool:
        return self.completeness == "all" or any(
            op in self.operations
            for op in ("count", "co_citation", "list_all", "substitute_parameters")
        )


@dataclass
class EvidenceFact:
    fact: str
    source_id: str
    importance: Literal["high", "medium", "low"] = "medium"


@dataclass
class EvidencePack:
    question: str
    question_type: str
    topics: list[LatexTopic] = field(default_factory=list)
    chunks: list[LatexChunk] = field(default_factory=list)
    objects: list[LatexObject] = field(default_factory=list)
    key_facts: list[EvidenceFact] = field(default_factory=list)
    confidence: float = 0.0
    missing_info: list[str] = field(default_factory=list)

    def to_prompt_context(self, max_chunk_chars: int = 1800) -> str:
        lines: list[str] = [f"Question: {self.question}", ""]
        if self.topics:
            lines.append("Relevant topics:")
            for topic in self.topics:
                loc = f"{topic.source.file}:{topic.source.line_start}-{topic.source.line_end}"
                lines.append(f"- [{topic.topic_id}] {topic.title} ({loc}): {topic.summary}")
            lines.append("")
        if self.key_facts:
            lines.append("Question-focused facts:")
            for fact in self.key_facts:
                lines.append(f"- [{fact.source_id}] {fact.fact}")
            lines.append("")
        if self.objects:
            lines.append("Relevant formulas, figures and tables:")
            for obj in self.objects:
                loc = f"{obj.source.file}:{obj.source.line_start}-{obj.source.line_end}"
                header = f"- [{obj.object_id}] {obj.type} ({loc})"
                if obj.label:
                    header += f" label={obj.label}"
                lines.append(header)
                if obj.caption:
                    lines.append(f"  Caption: {obj.caption}")
                if obj.visual_summary:
                    lines.append(f"  Visual summary: {obj.visual_summary}")
                if obj.ocr_text:
                    lines.append(f"  OCR: {' | '.join(obj.ocr_text[:12])}")
                if obj.latex:
                    lines.append(f"  LaTeX: {obj.latex[:1200]}")
                if obj.nearby_text:
                    lines.append(f"  Nearby text: {obj.nearby_text[:900]}")
            lines.append("")
        if self.chunks:
            lines.append("Raw text evidence:")
            for chunk in self.chunks:
                loc = f"{chunk.source.file}:{chunk.source.line_start}-{chunk.source.line_end}"
                text = chunk.normalized_text or chunk.raw_latex
                lines.append(f"[{chunk.chunk_id}] {loc} | {' > '.join(chunk.section_path)}")
                lines.append(text[:max_chunk_chars])
                lines.append("")
        if self.missing_info:
            lines.append("Missing or weak evidence:")
            for item in self.missing_info:
                lines.append(f"- {item}")
        return "\n".join(lines).strip()


@dataclass
class LatexMemory:
    root: str
    topics: list[LatexTopic] = field(default_factory=list)
    chunks: list[LatexChunk] = field(default_factory=list)
    objects: list[LatexObject] = field(default_factory=list)
    label_map: dict[str, str] = field(default_factory=dict)
    pdf_latex_alignment: list[dict[str, Any]] = field(default_factory=list)

    def topic_by_id(self) -> dict[str, LatexTopic]:
        return {x.topic_id: x for x in self.topics}

    def chunk_by_id(self) -> dict[str, LatexChunk]:
        return {x.chunk_id: x for x in self.chunks}

    def object_by_id(self) -> dict[str, LatexObject]:
        return {x.object_id: x for x in self.objects}

    def save(self, directory: Path) -> None:
        import json

        directory.mkdir(parents=True, exist_ok=True)
        (directory / "latex_topics.json").write_text(
            json.dumps([asdict(x) for x in self.topics], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        with (directory / "latex_chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
        (directory / "latex_objects.json").write_text(
            json.dumps([asdict(x) for x in self.objects], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (directory / "latex_label_map.json").write_text(
            json.dumps(self.label_map, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if self.pdf_latex_alignment:
            (directory / "pdf_latex_alignment.json").write_text(
                json.dumps(self.pdf_latex_alignment, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    @classmethod
    def load(cls, directory: Path, root: str | None = None) -> "LatexMemory":
        import json

        def source_range(data: dict[str, Any]) -> SourceRange:
            return SourceRange(**data)

        topics_raw = json.loads((directory / "latex_topics.json").read_text(encoding="utf-8"))
        objects_raw = json.loads((directory / "latex_objects.json").read_text(encoding="utf-8"))
        label_map = json.loads((directory / "latex_label_map.json").read_text(encoding="utf-8"))

        chunks: list[LatexChunk] = []
        with (directory / "latex_chunks.jsonl").open(encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                item["source"] = source_range(item["source"])
                chunks.append(LatexChunk(**item))

        topics: list[LatexTopic] = []
        for item in topics_raw:
            item["source"] = source_range(item["source"])
            topics.append(LatexTopic(**item))

        objects: list[LatexObject] = []
        for item in objects_raw:
            item["source"] = source_range(item["source"])
            objects.append(LatexObject(**item))

        alignment_path = directory / "pdf_latex_alignment.json"
        alignment = []
        if alignment_path.exists():
            alignment = json.loads(alignment_path.read_text(encoding="utf-8"))

        return cls(
            root=root or str(directory),
            topics=topics,
            chunks=chunks,
            objects=objects,
            label_map=label_map,
            pdf_latex_alignment=alignment,
        )
