from __future__ import annotations

import re
from difflib import SequenceMatcher

from src.latex_memory.models import EvidenceFact, LatexMemory, LatexObject, QuestionPlan, SearchHit
from src.latex_memory.normalization import extract_keywords, normalize_whitespace


class SpecializedRetrievalTools:
    """Deterministic tools for universal scientific-paper objects."""

    def __init__(self, memory: LatexMemory) -> None:
        self.memory = memory
        self.object_map = memory.object_by_id()
        self.chunk_map = memory.chunk_by_id()
        self.topic_map = memory.topic_by_id()

    def run(self, question: str, plan: QuestionPlan) -> tuple[list[SearchHit], list[EvidenceFact]]:
        hits: list[SearchHit] = []
        facts: list[EvidenceFact] = []
        if "co_citation" in plan.operations:
            extra_hits, extra_facts = self.find_co_citations(question, plan)
            hits.extend(extra_hits)
            facts.extend(extra_facts)
        if "count" in plan.operations and ("citations" in plan.requires or "references" in plan.requires):
            extra_hits, extra_facts = self.find_top_references()
            hits.extend(extra_hits)
            facts.extend(extra_facts)
        hits.extend(self.entity_exact_hits(plan))
        hits.extend(self.object_type_hits(plan))
        hits.extend(self.neighbor_formula_hits(plan))
        return hits, facts

    def find_co_citations(
        self,
        question: str,
        plan: QuestionPlan,
    ) -> tuple[list[SearchHit], list[EvidenceFact]]:
        reference_keys = self._resolve_reference_keys(question, plan.entities)
        hits: list[SearchHit] = []
        facts: list[EvidenceFact] = []
        if len(reference_keys) < 2:
            return hits, facts

        for obj in self.memory.objects:
            if obj.type != "citation" or not obj.caption:
                continue
            cited_keys = {key.strip() for key in obj.caption.split(",")}
            if all(key in cited_keys for key in reference_keys):
                hits.append(SearchHit(obj.object_id, "object", 2.0, "deterministic_co_citation"))
                facts.append(
                    EvidenceFact(
                        fact=f"Co-citation block contains all requested papers: {obj.caption}",
                        source_id=obj.object_id,
                        importance="high",
                    )
                )
        if reference_keys:
            facts.insert(
                0,
                EvidenceFact(
                    fact=f"Resolved requested papers to bibliography keys: {', '.join(reference_keys)}",
                    source_id="citation_analyzer",
                    importance="high",
                ),
            )
        return hits, facts

    def find_top_references(self, limit: int = 8) -> tuple[list[SearchHit], list[EvidenceFact]]:
        refs: list[tuple[int, LatexObject]] = []
        for obj in self.memory.objects:
            if obj.type != "reference" or not obj.title:
                continue
            match = re.search(r"cited\s+(\d+)\s+time", obj.title)
            if match:
                refs.append((int(match.group(1)), obj))
        refs.sort(reverse=True, key=lambda item: item[0])
        hits = [
            SearchHit(obj.object_id, "object", 1.8 - idx * 0.03, "deterministic_reference_count")
            for idx, (count, obj) in enumerate(refs[:limit])
            if count > 0
        ]
        facts = [
            EvidenceFact(
                fact=f"{obj.label or obj.object_id} is cited {count} time(s): {(obj.latex or obj.nearby_text or '')[:280]}",
                source_id=obj.object_id,
                importance="high" if idx < 3 else "medium",
            )
            for idx, (count, obj) in enumerate(refs[:limit])
            if count > 0
        ]
        return hits, facts

    def entity_exact_hits(self, plan: QuestionPlan) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for entity in plan.entities + list(plan.constraints.values()):
            if not entity or len(entity) < 2:
                continue
            needle = normalize_for_match(entity)
            for obj in self.memory.objects:
                if needle in normalize_for_match(obj.search_text):
                    score = 1.25 if obj.type in {"equation", "figure", "table"} else 1.05
                    hits.append(SearchHit(obj.object_id, "object", score, f"entity_exact:{entity[:30]}"))
            for chunk in self.memory.chunks:
                if needle in normalize_for_match(chunk.search_text):
                    hits.append(SearchHit(chunk.chunk_id, "chunk", 1.05, f"entity_exact:{entity[:30]}"))
            for topic in self.memory.topics:
                if needle in normalize_for_match(topic.search_text):
                    hits.append(SearchHit(topic.topic_id, "topic", 0.95, f"entity_exact:{entity[:30]}"))
        return hits

    def object_type_hits(self, plan: QuestionPlan) -> list[SearchHit]:
        desired_types: set[str] = set()
        if "equations" in plan.requires:
            desired_types.add("equation")
        if "figures" in plan.requires:
            desired_types.add("figure")
        if "tables" in plan.requires:
            desired_types.add("table")
        if "citations" in plan.requires:
            desired_types.add("citation")
        if "references" in plan.requires:
            desired_types.add("reference")
        if not desired_types:
            return []

        query_terms = set(extract_keywords(" ".join(plan.search_queries + plan.entities), limit=60))
        hits: list[SearchHit] = []
        for obj in self.memory.objects:
            if obj.type not in desired_types:
                continue
            text_terms = set(extract_keywords(obj.search_text, limit=100))
            overlap = len(query_terms & text_terms)
            if overlap > 0:
                hits.append(SearchHit(obj.object_id, "object", 0.9 + min(0.5, overlap / 10), "typed_object_overlap"))
        hits.sort(reverse=True, key=lambda hit: hit.score)
        return hits[:40 if plan.needs_exhaustive_search else 16]

    def neighbor_formula_hits(self, plan: QuestionPlan) -> list[SearchHit]:
        if "find_previous_formula" not in plan.operations:
            return []
        equation_objects = [obj for obj in self.memory.objects if obj.type == "equation"]
        query = " ".join(plan.search_queries)
        scored: list[tuple[float, LatexObject]] = []
        query_terms = set(extract_keywords(query, limit=50))
        for obj in equation_objects:
            terms = set(extract_keywords(obj.search_text, limit=100))
            overlap = len(query_terms & terms)
            if overlap:
                scored.append((float(overlap), obj))
        scored.sort(reverse=True, key=lambda x: x[0])
        hits: list[SearchHit] = []
        for _, obj in scored[:8]:
            hits.append(SearchHit(obj.object_id, "object", 1.2, "formula_match_for_previous_formula"))
            for previous in previous_equations(equation_objects, obj, window=3):
                hits.append(SearchHit(previous.object_id, "object", 1.15, "previous_equation_context"))
        return hits

    def _resolve_reference_keys(self, question: str, entities: list[str]) -> list[str]:
        requested = [entity for entity in entities if len(entity) > 20]
        if not requested:
            requested = extract_numbered_items(question)
        refs = [obj for obj in self.memory.objects if obj.type == "reference"]
        keys: list[str] = []
        for requested_text in requested:
            best_key = None
            best_score = 0.0
            for ref in refs:
                haystack = f"{ref.label or ''} {ref.latex or ''} {ref.nearby_text or ''}"
                score = fuzzy_score(requested_text, haystack)
                if score > best_score:
                    best_key = ref.label or ref.object_id.replace("ref:", "")
                    best_score = score
            if best_key and best_score >= 0.42 and best_key not in keys:
                keys.append(best_key)
        return keys


def previous_equations(equations: list[LatexObject], obj: LatexObject, window: int = 2) -> list[LatexObject]:
    same_file = [item for item in equations if item.source.file == obj.source.file]
    same_file.sort(key=lambda item: item.source.line_start)
    for idx, item in enumerate(same_file):
        if item.object_id == obj.object_id:
            return same_file[max(0, idx - window) : idx]
    return []


def extract_numbered_items(question: str) -> list[str]:
    items: list[str] = []
    for line in question.splitlines():
        match = re.match(r"\s*\d+[.)]\s*(.+)", line)
        if match:
            items.append(match.group(1).strip().rstrip("."))
    return items


def normalize_for_match(text: str) -> str:
    normalized = text.lower().replace("−", "-")
    normalized = re.sub(r"\s+", " ", normalized)
    normalized = re.sub(r"\s*_\s*", "_", normalized)
    normalized = re.sub(r"\s*\^\s*", "^", normalized)
    normalized = normalized.replace("{", "").replace("}", "")
    normalized = normalized.replace("$", "")
    return normalized.strip()


def fuzzy_score(needle: str, haystack: str) -> float:
    needle_norm = normalize_for_match(needle)
    haystack_norm = normalize_for_match(haystack)
    if not needle_norm or not haystack_norm:
        return 0.0
    if needle_norm in haystack_norm:
        return 1.0
    needle_terms = set(extract_keywords(needle_norm, limit=80))
    haystack_terms = set(extract_keywords(haystack_norm, limit=160))
    overlap = len(needle_terms & haystack_terms) / max(1, len(needle_terms))
    sequence = SequenceMatcher(None, needle_norm[:240], haystack_norm[:600]).ratio()
    return max(overlap, sequence)
