from __future__ import annotations

import re
from typing import Any

from src.latex_memory.models import QuestionPlan


MATH_ENTITY_RE = re.compile(
    r"(\$[^$]{2,80}\$|[A-Z][A-Za-z]*\([^)]+\)_[{−\-\w}]+|[A-Z][A-Za-z]*\([^)]+\)|"
    r"[A-Z][A-Za-z]*\{? ?\(?[A-Za-z0-9, ]+\)?\}?_[{−\-\w}]+|\\mathcal\{[^{}]+\}_?\{?[^{}\s]*\}?)"
)


class QuestionPlanner:
    """Build a generic retrieval plan before searching the paper."""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm

    def plan(self, question: str, use_llm: bool = False) -> QuestionPlan:
        base = self._rule_based_plan(question)
        if not use_llm or self.llm is None:
            return base
        llm_plan = self._llm_plan(question, base)
        return merge_plans(base, llm_plan)

    def _rule_based_plan(self, question: str) -> QuestionPlan:
        lowered = question.lower()
        requires: set[str] = {"topics", "evidence"}
        operations: set[str] = set()
        completeness = "single"

        if re.search(r"\ball\b|every|find all|write down all|list all|все\b|кажд", lowered):
            completeness = "all"
            operations.add("list_all")
        elif re.search(r"both|several|multiple|нескольк|оба|обе", lowered):
            completeness = "multiple"

        question_type = "factual"
        if re.search(r"co-citation|co citation|same citation block|цитирован", lowered):
            question_type = "citation"
            requires.update({"citations", "references"})
            operations.add("co_citation")
            completeness = "all"
        elif re.search(r"most\s+(?:referenced|cited)|referenced\s+the\s+most|цитиру", lowered):
            question_type = "citation"
            requires.update({"citations", "references"})
            operations.add("count")
            completeness = "all"
        elif re.search(r"\b(fig|figure|image|diagram|picture|plot|chart|panel)\b|рисунок|картин|схем|график", lowered):
            question_type = "figure"
            requires.update({"figures", "nearby_text"})
            if re.search(r"part|panel|three|две|три|част", lowered):
                operations.add("describe_parts")
        elif re.search(r"\b(eq|equation|formula|loss|objective|duality)\b|формул|уравнен|дуальност", lowered):
            question_type = "formula"
            requires.update({"equations", "nearby_text"})
        elif re.search(r"\btable\b|таблиц", lowered):
            question_type = "table"
            requires.update({"tables", "nearby_text"})

        if re.search(r"particular case|case\s+|for\s+the\s+case|when\s+|set\s+|при\s+", lowered):
            operations.add("substitute_parameters")
            requires.update({"equations", "nearby_text"})
        if re.search(r"conformal weights?|weights?|спин|вес", lowered):
            requires.update({"tables", "equations", "nearby_text"})
            operations.add("complete_parameter_list")
            completeness = "multiple"
        if re.search(r"source|original|to which .* applied|were applied|исходн", lowered):
            operations.add("find_previous_formula")
            requires.update({"equations", "nearby_text"})

        constraints = extract_constraints(question)
        entities = extract_entities(question)
        search_queries = build_search_queries(question, entities, constraints, operations)
        return QuestionPlan(
            question_type=question_type,
            requires=sorted(requires),
            entities=entities,
            constraints=constraints,
            operations=sorted(operations),
            completeness=completeness,  # type: ignore[arg-type]
            search_queries=search_queries,
        )

    def _llm_plan(self, question: str, base: QuestionPlan) -> QuestionPlan:
        prompt = f"""You are planning retrieval for a scientific paper QA system.
Return only valid JSON. Do not answer the question.

Question:
{question}

Rule-based initial plan:
{base}

JSON schema:
{{
  "question_type": "factual|formula|figure|table|citation|global|comparison|method",
  "requires": ["topics", "equations", "figures", "tables", "citations", "references", "nearby_text", "evidence"],
  "entities": ["important literal entity or formula string"],
  "constraints": {{"symbol": "value"}},
  "operations": ["list_all", "count", "co_citation", "substitute_parameters", "find_previous_formula", "describe_parts"],
  "completeness": "single|multiple|all",
  "search_queries": ["short focused query"]
}}"""
        try:
            response = self.llm.invoke(prompt)
            data = parse_json_object(str(getattr(response, "content", response)))
            return plan_from_dict(data)
        except Exception:
            return QuestionPlan(question_type=base.question_type)


def extract_constraints(question: str) -> dict[str, str]:
    constraints: dict[str, str] = {}
    for match in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*)\s*=\s*([−\-]?\d+)\b", question):
        constraints[match.group(1)] = match.group(2).replace("−", "-")
    for match in re.finditer(r"\b([NnKkQq])\s*=\s*([−\-]?\d+)\b", question):
        constraints[match.group(1)] = match.group(2).replace("−", "-")
    return constraints


def extract_entities(question: str) -> list[str]:
    entities: list[str] = []
    for item in MATH_ENTITY_RE.findall(question):
        cleaned = item.strip().strip("$")
        if cleaned and cleaned not in entities:
            entities.append(cleaned)
    for quoted in re.findall(r"['\"]([^'\"]{5,120})['\"]", question):
        if quoted not in entities:
            entities.append(quoted)
    for line in question.splitlines():
        if not re.match(r"^\s*\d+[.)]\s+", line):
            continue
        stripped = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
        if len(stripped) > 25:
            entities.append(stripped.rstrip("."))
    return entities[:16]


def build_search_queries(
    question: str,
    entities: list[str],
    constraints: dict[str, str],
    operations: set[str],
) -> list[str]:
    queries = [question]
    for entity in entities[:8]:
        queries.append(entity)
    if constraints:
        queries.append(" ".join(f"{key}={value}" for key, value in constraints.items()))
    if "find_previous_formula" in operations:
        queries.append("reversing orientation tensoring obtain applied")
    if "substitute_parameters" in operations:
        queries.append("particular case algebra object")
    if "complete_parameter_list" in operations:
        queries.append("conformal weights representations primary fields")
    return list(dict.fromkeys(q for q in queries if q.strip()))


def plan_from_dict(data: dict[str, Any]) -> QuestionPlan:
    if not data:
        return QuestionPlan(question_type="factual")
    completeness = data.get("completeness", "single")
    if completeness not in {"single", "multiple", "all"}:
        completeness = "single"
    return QuestionPlan(
        question_type=str(data.get("question_type") or "factual"),
        requires=[str(x) for x in data.get("requires", [])],
        entities=[str(x) for x in data.get("entities", [])],
        constraints={str(k): str(v) for k, v in data.get("constraints", {}).items()},
        operations=[str(x) for x in data.get("operations", [])],
        completeness=completeness,
        search_queries=[str(x) for x in data.get("search_queries", [])],
    )


def merge_plans(base: QuestionPlan, override: QuestionPlan) -> QuestionPlan:
    return QuestionPlan(
        question_type=override.question_type or base.question_type,
        requires=list(dict.fromkeys([*base.requires, *override.requires])),
        entities=list(dict.fromkeys([*base.entities, *override.entities])),
        constraints={**base.constraints, **override.constraints},
        operations=list(dict.fromkeys([*base.operations, *override.operations])),
        completeness="all" if "all" in (base.completeness, override.completeness) else (
            "multiple" if "multiple" in (base.completeness, override.completeness) else "single"
        ),
        search_queries=list(dict.fromkeys([*base.search_queries, *override.search_queries])),
    )


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        parsed = __import__("json").loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return {}
    try:
        parsed = __import__("json").loads(match.group(0))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}
