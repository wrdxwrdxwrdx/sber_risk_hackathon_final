from __future__ import annotations

import json
import pickle
import re
from dataclasses import asdict
from typing import Any

from src.latex_memory.models import (
    EvidenceFact,
    EvidencePack,
    LatexChunk,
    LatexMemory,
    LatexObject,
    LatexTopic,
    QuestionPlan,
    SearchHit,
)
from src.latex_memory.normalization import extract_keywords, important_sentences, normalize_whitespace
from src.latex_memory.planner import QuestionPlanner
from src.latex_memory.tools import SpecializedRetrievalTools
from src.latex_memory.verifier import EvidenceVerifier


class TfidfStore:
    def __init__(self, ids: list[str], texts: list[str]) -> None:
        self.ids = ids
        self.texts = texts
        self.vectorizer: Any | None = None
        self.matrix: Any | None = None
        self._fit()

    def search(self, query: str, k: int = 8) -> list[tuple[str, float]]:
        if not self.ids:
            return []
        if self.vectorizer is not None and self.matrix is not None:
            try:
                from sklearn.metrics.pairwise import cosine_similarity

                query_vec = self.vectorizer.transform([query])
                scores = cosine_similarity(query_vec, self.matrix).ravel()
                ranked = sorted(
                    ((self.ids[idx], float(score)) for idx, score in enumerate(scores)),
                    reverse=True,
                    key=lambda x: x[1],
                )
                return [(idx, score) for idx, score in ranked[:k] if score > 0]
            except Exception:
                pass
        return self._lexical_search(query, k)

    def _fit(self) -> None:
        if not self.ids:
            return
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.vectorizer = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                min_df=1,
                max_features=20_000,
            )
            self.matrix = self.vectorizer.fit_transform(self.texts)
        except Exception:
            self.vectorizer = None
            self.matrix = None

    def _lexical_search(self, query: str, k: int) -> list[tuple[str, float]]:
        query_terms = set(extract_keywords(query, limit=30))
        ranked: list[tuple[str, float]] = []
        for item_id, text in zip(self.ids, self.texts, strict=False):
            terms = set(extract_keywords(text, limit=80))
            if not terms or not query_terms:
                continue
            score = len(terms & query_terms) / max(1, len(query_terms))
            if score > 0:
                ranked.append((item_id, score))
        ranked.sort(reverse=True, key=lambda x: x[1])
        return ranked[:k]


class LocalLatexRetriever:
    def __init__(self, memory: LatexMemory) -> None:
        self.memory = memory
        self.topic_map = memory.topic_by_id()
        self.chunk_map = memory.chunk_by_id()
        self.object_map = memory.object_by_id()
        self.topic_store = TfidfStore(
            [topic.topic_id for topic in memory.topics],
            [topic.search_text for topic in memory.topics],
        )
        self.chunk_store = TfidfStore(
            [chunk.chunk_id for chunk in memory.chunks],
            [chunk.search_text for chunk in memory.chunks],
        )
        self.object_store = TfidfStore(
            [obj.object_id for obj in memory.objects],
            [obj.search_text for obj in memory.objects],
        )

    def search(
        self,
        question: str,
        topic_k: int = 8,
        chunk_k: int = 12,
        object_k: int = 8,
    ) -> list[SearchHit]:
        hits: list[SearchHit] = []
        hits.extend(SearchHit(id=item_id, kind="topic", score=score, reason="tfidf_topic") for item_id, score in self.topic_store.search(question, topic_k))
        hits.extend(SearchHit(id=item_id, kind="chunk", score=score, reason="tfidf_chunk") for item_id, score in self.chunk_store.search(question, chunk_k))
        hits.extend(SearchHit(id=item_id, kind="object", score=score, reason="tfidf_object") for item_id, score in self.object_store.search(question, object_k))
        hits.extend(self._label_hits(question))
        hits.extend(self._ordinal_object_hits(question))
        hits.extend(self._special_citation_hits(question))
        boosted = self._boost_object_hits(question, hits)
        dedup: dict[tuple[str, str], SearchHit] = {}
        for hit in boosted:
            key = (hit.kind, hit.id)
            if key not in dedup or hit.score > dedup[key].score:
                dedup[key] = hit
        return sorted(dedup.values(), reverse=True, key=lambda x: x.score)

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    def _label_hits(self, question: str) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for label, target_id in self.memory.label_map.items():
            if label and label.lower() in question.lower():
                kind = "object" if target_id in self.object_map else "chunk"
                hits.append(SearchHit(id=target_id, kind=kind, score=1.4, reason="exact_label"))
        return hits

    def _ordinal_object_hits(self, question: str) -> list[SearchHit]:
        hits: list[SearchHit] = []
        lowered = question.lower()
        if re.search(r"next-to-last|penultimate|предпоследн", lowered):
            figures = [obj for obj in self.memory.objects if obj.type == "figure"]
            if len(figures) >= 2:
                hits.append(SearchHit(id=figures[-2].object_id, kind="object", score=1.5, reason="penultimate_figure"))
        elif re.search(r"\blast (?:picture|figure|image)\b|последн.*(?:рисунок|картин)", lowered):
            figures = [obj for obj in self.memory.objects if obj.type == "figure"]
            if figures:
                hits.append(SearchHit(id=figures[-1].object_id, kind="object", score=1.45, reason="last_figure"))

        patterns = [
            (r"(?:fig(?:ure)?\.?|рис(?:унок)?\.?)\s*\(?(\d+)\)?", "figure"),
            (r"(?:eq(?:uation)?\.?|equation|формул[аеы]?\.?)\s*\(?(\d+)\)?", "equation"),
            (r"(?:table|таблиц[аеы]?\.?)\s*\(?(\d+)\)?", "table"),
        ]
        for pattern, kind in patterns:
            match = re.search(pattern, question, flags=re.IGNORECASE)
            if not match:
                continue
            number = int(match.group(1))
            objects = [obj for obj in self.memory.objects if obj.type == kind]
            if 1 <= number <= len(objects):
                hits.append(SearchHit(id=objects[number - 1].object_id, kind="object", score=1.3, reason=f"{kind}_ordinal"))
        return hits

    def _special_citation_hits(self, question: str) -> list[SearchHit]:
        lowered = question.lower()
        if not (
            re.search(r"most\s+(?:referenced|cited)|referenced\s+the\s+most|цитиру", lowered)
            and re.search(r"paper|reference|current paper|стать", lowered)
        ):
            return []
        refs: list[tuple[int, str]] = []
        for obj in self.memory.objects:
            if obj.type != "reference" or not obj.title:
                continue
            match = re.search(r"cited\s+(\d+)\s+time", obj.title)
            if match:
                refs.append((int(match.group(1)), obj.object_id))
        refs.sort(reverse=True)
        return [
            SearchHit(id=object_id, kind="object", score=1.35 - rank * 0.03, reason="top_cited_reference")
            for rank, (count, object_id) in enumerate(refs[:8])
            if count > 0
        ]

    def _boost_object_hits(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        question_type = classify_question(question)
        boosted: list[SearchHit] = []
        for hit in hits:
            score = hit.score
            if hit.kind == "object":
                obj = self.object_map.get(hit.id)
                if obj and question_type == "figure" and obj.type == "figure":
                    score += 0.35
                if obj and question_type == "formula" and obj.type == "equation":
                    score += 0.35
                if obj and question_type == "table" and obj.type == "table":
                    score += 0.35
            boosted.append(SearchHit(hit.id, hit.kind, score, hit.reason))
        return boosted


class QuestionEvidenceBuilder:
    """Local retrieval + optional LLM selector + focused evidence extraction."""

    def __init__(self, memory: LatexMemory, llm: Any | None = None) -> None:
        self.memory = memory
        self.llm = llm
        self.retriever = LocalLatexRetriever(memory)
        self.planner = QuestionPlanner(llm=llm)
        self.tools = SpecializedRetrievalTools(memory)
        self.verifier = EvidenceVerifier()

    def build(
        self,
        question: str,
        use_llm: bool = True,
        max_topics: int = 4,
        max_chunks: int = 7,
        max_objects: int = 5,
    ) -> EvidencePack:
        plan = self.planner.plan(question, use_llm=False)
        if plan.needs_exhaustive_search:
            max_topics = max(max_topics, 6)
            max_chunks = max(max_chunks, 12)
            max_objects = max(max_objects, 16)

        hits = self._planned_search(question, plan)
        tool_hits, tool_facts = self.tools.run(question, plan)
        hits = self._deduplicate_hits([*tool_hits, *hits])
        candidates = self._hits_to_candidates(hits)
        selected = self._llm_select(question, candidates, plan) if use_llm and self.llm else {}
        topics, chunks, objects = self._select_items(
            hits=hits,
            selected=selected,
            max_topics=max_topics,
            max_chunks=max_chunks,
            max_objects=max_objects,
        )
        objects = self._ensure_required_object_types(plan, objects, hits, max_objects)
        chunks, objects = self._expand_neighbors(chunks, objects)
        key_facts = self._deduplicate_facts([
            *tool_facts,
            *self._extract_facts(question, chunks, objects, selected, plan),
        ])
        pack = EvidencePack(
            question=question,
            question_type=plan.question_type,
            topics=topics,
            chunks=chunks,
            objects=objects,
            key_facts=key_facts,
            confidence=0.0,
            missing_info=[],
        )
        verification = self.verifier.verify(plan, pack)
        if not verification.enough and verification.followup_queries:
            followup_hits = self._planned_search(" ".join(verification.followup_queries), plan)
            hits = self._deduplicate_hits([*hits, *followup_hits])
            topics, chunks, objects = self._select_items(
                hits=hits,
                selected=selected,
                max_topics=max_topics,
                max_chunks=max_chunks,
                max_objects=max_objects,
            )
            objects = self._ensure_required_object_types(plan, objects, hits, max_objects)
            chunks, objects = self._expand_neighbors(chunks, objects)
            key_facts = self._deduplicate_facts([
                *tool_facts,
                *self._extract_facts(question, chunks, objects, selected, plan),
            ])
            pack = EvidencePack(
                question=question,
                question_type=plan.question_type,
                topics=topics,
                chunks=chunks,
                objects=objects,
                key_facts=key_facts,
                confidence=0.0,
                missing_info=verification.missing,
            )
            verification = self.verifier.verify(plan, pack)

        confidence = self._estimate_confidence(hits, selected, key_facts)
        missing = []
        missing.extend(verification.missing)
        if not chunks and not objects:
            missing.append("No relevant LaTeX evidence was found by local retrieval.")

        return EvidencePack(
            question=question,
            question_type=plan.question_type,
            topics=topics,
            chunks=chunks,
            objects=objects,
            key_facts=key_facts,
            confidence=confidence,
            missing_info=missing,
        )

    def _planned_search(self, question: str, plan: QuestionPlan) -> list[SearchHit]:
        queries = list(dict.fromkeys([question, *plan.search_queries]))
        hits: list[SearchHit] = []
        for query in queries[:10]:
            hits.extend(
                self.retriever.search(
                    query,
                    topic_k=12 if plan.needs_exhaustive_search else 8,
                    chunk_k=24 if plan.needs_exhaustive_search else 12,
                    object_k=24 if plan.needs_exhaustive_search else 8,
                )
            )
        return self._deduplicate_hits(hits)

    def _hits_to_candidates(self, hits: list[SearchHit]) -> dict[str, list[dict[str, Any]]]:
        topic_map = self.memory.topic_by_id()
        chunk_map = self.memory.chunk_by_id()
        object_map = self.memory.object_by_id()
        topics: list[dict[str, Any]] = []
        chunks: list[dict[str, Any]] = []
        objects: list[dict[str, Any]] = []
        for hit in hits:
            if hit.kind == "topic" and hit.id in topic_map and len(topics) < 10:
                topic = topic_map[hit.id]
                topics.append(
                    {
                        "id": topic.topic_id,
                        "title": topic.title,
                        "summary": topic.summary[:900],
                        "section_path": topic.section_path,
                        "score": round(hit.score, 4),
                    }
                )
            elif hit.kind == "chunk" and hit.id in chunk_map and len(chunks) < 16:
                chunk = chunk_map[hit.id]
                chunks.append(
                    {
                        "id": chunk.chunk_id,
                        "section_path": chunk.section_path,
                        "text": chunk.normalized_text[:1000],
                        "nearby_formulas": chunk.nearby_formulas,
                        "nearby_figures": chunk.nearby_figures,
                        "score": round(hit.score, 4),
                    }
                )
            elif hit.kind == "object" and hit.id in object_map and len(objects) < 12:
                obj = object_map[hit.id]
                objects.append(
                    {
                        "id": obj.object_id,
                        "type": obj.type,
                        "label": obj.label,
                        "caption": obj.caption,
                        "latex": (obj.latex or "")[:900],
                        "visual_summary": obj.visual_summary,
                        "nearby_text": (obj.nearby_text or "")[:700],
                        "score": round(hit.score, 4),
                    }
                )
        return {"topics": topics, "chunks": chunks, "objects": objects}

    def _llm_select(
        self,
        question: str,
        candidates: dict[str, list[dict[str, Any]]],
        plan: QuestionPlan,
    ) -> dict[str, Any]:
        prompt = self._selection_prompt(question, candidates, plan)
        try:
            print("LLM retrieval planner call...")
            response = self.llm.invoke(prompt)
            content = getattr(response, "content", response)
            return parse_json_object(str(content))
        except Exception:
            return {}

    def _selection_prompt(
        self,
        question: str,
        candidates: dict[str, list[dict[str, Any]]],
        plan: QuestionPlan,
    ) -> str:
        payload = json.dumps(candidates, ensure_ascii=False, indent=2)
        plan_payload = json.dumps(plan.__dict__, ensure_ascii=False, indent=2)
        return f"""You are a retrieval planner for scientific paper QA.

Question:
{question}

Question retrieval plan:
{plan_payload}

Candidate LaTeX evidence:
{payload}

Select all evidence needed to answer the exact question. If the question asks for all/list/count/both, keep enough evidence for a complete answer. Extract short question-focused facts.
Do not answer the question. Return valid JSON with this schema:
{{
  "question_type": "factual|global|formula|figure|table|method|comparison|citation",
  "selected_topics": ["topic_id"],
  "selected_chunks": ["chunk_id"],
  "selected_objects": ["object_id"],
  "key_facts": [
    {{"fact": "short fact relevant to the question", "source_id": "chunk_or_object_id", "importance": "high|medium|low"}}
  ],
  "need_neighbors": [
    {{"chunk_id": "chunk_id", "direction": "before|after|both", "reason": "why"}}
  ],
  "confidence": 0.0
}}"""

    def _select_items(
        self,
        hits: list[SearchHit],
        selected: dict[str, Any],
        max_topics: int,
        max_chunks: int,
        max_objects: int,
    ) -> tuple[list[LatexTopic], list[LatexChunk], list[LatexObject]]:
        topic_map = self.memory.topic_by_id()
        chunk_map = self.memory.chunk_by_id()
        object_map = self.memory.object_by_id()

        selected_topics = [x for x in selected.get("selected_topics", []) if x in topic_map]
        selected_chunks = [x for x in selected.get("selected_chunks", []) if x in chunk_map]
        selected_objects = [x for x in selected.get("selected_objects", []) if x in object_map]

        for hit in hits:
            if hit.kind == "topic" and hit.id in topic_map and hit.id not in selected_topics:
                selected_topics.append(hit.id)
            if hit.kind == "chunk" and hit.id in chunk_map and hit.id not in selected_chunks:
                selected_chunks.append(hit.id)
            if hit.kind == "object" and hit.id in object_map and hit.id not in selected_objects:
                selected_objects.append(hit.id)

        for chunk_id in list(selected_chunks):
            chunk = chunk_map[chunk_id]
            if chunk.topic_id and chunk.topic_id not in selected_topics:
                selected_topics.append(chunk.topic_id)
            for object_id in chunk.nearby_formulas + chunk.nearby_figures + chunk.nearby_tables:
                if object_id in object_map and object_id not in selected_objects:
                    selected_objects.append(object_id)

        for object_id in list(selected_objects):
            obj = object_map[object_id]
            for chunk_id in obj.related_chunks:
                if chunk_id in chunk_map and chunk_id not in selected_chunks:
                    selected_chunks.append(chunk_id)

        topics = [topic_map[x] for x in selected_topics[:max_topics]]
        chunks = [chunk_map[x] for x in selected_chunks[:max_chunks]]
        objects = [object_map[x] for x in selected_objects[:max_objects]]
        return topics, chunks, objects

    def _ensure_required_object_types(
        self,
        plan: QuestionPlan,
        objects: list[LatexObject],
        hits: list[SearchHit],
        max_objects: int,
    ) -> list[LatexObject]:
        required: set[str] = set()
        if "equations" in plan.requires:
            required.add("equation")
        if "figures" in plan.requires:
            required.add("figure")
        if "tables" in plan.requires:
            required.add("table")
        if "citations" in plan.requires:
            required.add("citation")
        if "references" in plan.requires:
            required.add("reference")
        present = {obj.type for obj in objects}
        object_map = self.memory.object_by_id()
        object_ids = {obj.object_id for obj in objects}
        for wanted in sorted(required - present):
            for hit in hits:
                obj = object_map.get(hit.id) if hit.kind == "object" else None
                if obj and obj.type == wanted and obj.object_id not in object_ids:
                    objects.append(obj)
                    object_ids.add(obj.object_id)
                    break
        return objects[: max(max_objects, len(required))]

    def _expand_neighbors(
        self,
        chunks: list[LatexChunk],
        objects: list[LatexObject],
    ) -> tuple[list[LatexChunk], list[LatexObject]]:
        chunk_map = self.memory.chunk_by_id()
        object_map = self.memory.object_by_id()
        chunk_ids = {chunk.chunk_id for chunk in chunks}
        object_ids = {obj.object_id for obj in objects}

        for obj in objects:
            for chunk_id in obj.related_chunks[:2]:
                if chunk_id in chunk_map and chunk_id not in chunk_ids:
                    chunks.append(chunk_map[chunk_id])
                    chunk_ids.add(chunk_id)
        for chunk in chunks:
            for object_id in chunk.nearby_formulas + chunk.nearby_figures + chunk.nearby_tables:
                if object_id in object_map and object_id not in object_ids:
                    objects.append(object_map[object_id])
                    object_ids.add(object_id)
        return chunks[:9], objects[:7]

    def _extract_facts(
        self,
        question: str,
        chunks: list[LatexChunk],
        objects: list[LatexObject],
        selected: dict[str, Any],
        plan: QuestionPlan,
    ) -> list[EvidenceFact]:
        facts: list[EvidenceFact] = []
        for item in selected.get("key_facts", []):
            if not isinstance(item, dict):
                continue
            fact = normalize_whitespace(str(item.get("fact", "")))
            source_id = str(item.get("source_id", "llm_selected"))
            if fact:
                facts.append(
                    EvidenceFact(
                        fact=fact,
                        source_id=source_id,
                        importance=item.get("importance", "medium"),
                    )
                )
        limit = 26 if plan.needs_exhaustive_search else 12
        if facts:
            return facts[:limit]

        for obj in objects:
            if obj.caption:
                facts.append(EvidenceFact(fact=f"Caption: {obj.caption}", source_id=obj.object_id, importance="high"))
            if obj.visual_summary:
                facts.append(EvidenceFact(fact=f"Visual summary: {obj.visual_summary}", source_id=obj.object_id, importance="high"))
            if obj.nearby_text:
                for sentence in important_sentences(obj.nearby_text, question, limit=2):
                    facts.append(EvidenceFact(fact=sentence, source_id=obj.object_id))
            if obj.type == "citation" and obj.caption:
                facts.append(EvidenceFact(fact=f"Citation block: {obj.caption}", source_id=obj.object_id, importance="high"))
            if obj.type == "reference" and obj.nearby_text:
                facts.append(EvidenceFact(fact=obj.nearby_text[:700], source_id=obj.object_id, importance="high"))
            if obj.latex and ("equations" in plan.requires or plan.question_type == "formula"):
                facts.append(EvidenceFact(fact=f"Formula LaTeX: {obj.latex[:700]}", source_id=obj.object_id, importance="high"))

        for chunk in chunks:
            if "complete_parameter_list" in plan.operations and re.search(
                r"conformal weight|line label|primary|representation|h_",
                chunk.search_text,
                flags=re.IGNORECASE,
            ):
                facts.append(
                    EvidenceFact(
                        fact=f"Candidate complete table/list evidence: {(chunk.normalized_text or chunk.raw_latex)[:1200]}",
                        source_id=chunk.chunk_id,
                        importance="high",
                    )
                )
            for sentence in important_sentences(chunk.normalized_text, question, limit=2):
                facts.append(EvidenceFact(fact=sentence, source_id=chunk.chunk_id))
        return facts[:limit]

    def _estimate_confidence(
        self,
        hits: list[SearchHit],
        selected: dict[str, Any],
        facts: list[EvidenceFact],
    ) -> float:
        if selected.get("confidence") is not None:
            try:
                return max(0.0, min(1.0, float(selected["confidence"])))
            except (TypeError, ValueError):
                pass
        if not hits:
            return 0.0
        top = hits[0].score
        second = hits[1].score if len(hits) > 1 else 0.0
        margin = max(0.0, top - second)
        fact_bonus = min(0.25, len(facts) * 0.035)
        return round(max(0.1, min(0.95, top + margin + fact_bonus)), 3)

    def _deduplicate_hits(self, hits: list[SearchHit]) -> list[SearchHit]:
        dedup: dict[tuple[str, str], SearchHit] = {}
        for hit in hits:
            key = (hit.kind, hit.id)
            if key not in dedup or hit.score > dedup[key].score:
                dedup[key] = hit
        return sorted(dedup.values(), reverse=True, key=lambda hit: hit.score)

    def _deduplicate_facts(self, facts: list[EvidenceFact]) -> list[EvidenceFact]:
        seen: set[tuple[str, str]] = set()
        result: list[EvidenceFact] = []
        for fact in facts:
            key = (fact.source_id, normalize_whitespace(fact.fact)[:220])
            if key in seen:
                continue
            seen.add(key)
            result.append(fact)
        return result[:30]


def classify_question(question: str) -> str:
    lowered = question.lower()
    if re.search(r"\b(fig|figure|image|diagram|plot|chart|panel)\b|рисунок|картин|схем|график", lowered):
        return "figure"
    if re.search(r"\b(eq|equation|formula|loss|objective)\b|формул|уравнен", lowered):
        return "formula"
    if re.search(r"\btable\b|таблиц", lowered):
        return "table"
    if re.search(r"\bcompare|difference|versus|vs\.?\b|сравн|отлич", lowered):
        return "comparison"
    if re.search(r"\bcite|reference|related work\b|ссылк|цит", lowered):
        return "citation"
    if re.search(r"\bmain contribution|overall|summary|conclusion\b|главн|вывод", lowered):
        return "global"
    if re.search(r"\bmethod|approach|algorithm|train|architecture\b|метод|алгоритм|архитект", lowered):
        return "method"
    return "factual"


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def evidence_pack_to_dict(pack: EvidencePack) -> dict[str, Any]:
    return asdict(pack)
