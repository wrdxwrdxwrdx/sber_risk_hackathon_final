from __future__ import annotations

from dataclasses import dataclass, field

from src.latex_memory.models import EvidencePack, QuestionPlan


@dataclass
class VerificationResult:
    enough: bool
    missing: list[str] = field(default_factory=list)
    followup_queries: list[str] = field(default_factory=list)


class EvidenceVerifier:
    """Cheap completeness checks before the final answer call."""

    def verify(self, plan: QuestionPlan, pack: EvidencePack) -> VerificationResult:
        missing: list[str] = []
        followup: list[str] = []
        object_types = {obj.type for obj in pack.objects}

        if "equations" in plan.requires and "equation" not in object_types:
            missing.append("Question appears to require equations/formulas, but no equation object was selected.")
            followup.append(" ".join([*plan.entities, "formula equation"]).strip())
        if "figures" in plan.requires and "figure" not in object_types:
            missing.append("Question appears to require a figure/image, but no figure object was selected.")
            followup.append(" ".join([*plan.entities, "figure diagram picture"]).strip())
        has_table_like_chunk = any(
            any(token in (chunk.normalized_text or chunk.raw_latex).lower() for token in ("conformal weight", "line label", "table"))
            for chunk in pack.chunks
        )
        if "tables" in plan.requires and "table" not in object_types and not has_table_like_chunk:
            missing.append("Question appears to require a table, but no table object was selected.")
            followup.append(" ".join([*plan.entities, "table"]).strip())
        if ("citations" in plan.requires or "references" in plan.requires) and not (
            {"citation", "reference"} & object_types
        ):
            missing.append("Question appears to require citation/reference analysis, but no citation evidence was selected.")
            followup.append(" ".join([*plan.entities, "citation reference"]).strip())

        if plan.completeness == "all":
            if len(pack.objects) < 2 and any(req in plan.requires for req in ("equations", "figures", "tables", "citations", "references")):
                missing.append("Question asks for all/list/count evidence, but too few objects were selected.")
                followup.extend(plan.search_queries[:3])
            if len(pack.key_facts) < 2:
                missing.append("Question asks for exhaustive evidence, but only a small number of facts were extracted.")

        if "complete_parameter_list" in plan.operations and len(pack.key_facts) < 3:
            missing.append("Question asks for a complete parameter/weight list; selected evidence may be incomplete.")
            followup.append("conformal weights primary fields representations table")

        enough = not missing
        return VerificationResult(
            enough=enough,
            missing=missing,
            followup_queries=list(dict.fromkeys(q for q in followup if q)),
        )
