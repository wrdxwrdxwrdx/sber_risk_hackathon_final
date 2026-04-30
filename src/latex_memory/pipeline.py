from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from src.latex_memory.builder import LatexMemoryBuilder
from src.latex_memory.models import EvidencePack
from src.latex_memory.search import LocalLatexRetriever, QuestionEvidenceBuilder, evidence_pack_to_dict
from src.latex_memory.structure import discover_tex_files


def make_latex_memory_submission(data_dir: Path, output_dir: Path, llm: Any | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    questions = read_questions(data_dir / "questions.txt")
    structure_path = find_first_existing(
        [
            data_dir / "latex_structure.json",
            data_dir / "latex_structure.txt",
            data_dir / "structure.json",
            data_dir / "structure.txt",
        ]
    )
    figures_analysis_path = find_first_existing(
        [
            data_dir / "figures_analysis.json",
            cache_dir / "figures_analysis.json",
            output_dir / "figures_analysis.json",
        ]
    )
    pdf_topics_path = find_first_existing(
        [
            data_dir / "pdf_topics.json",
            cache_dir / "pdf_topics.json",
            output_dir / "pdf_topics.json",
        ]
    )

    tex_root = find_tex_root(data_dir)
    memory = LatexMemoryBuilder(
        root=tex_root,
        structure_path=structure_path,
        figures_analysis_path=figures_analysis_path,
        cache_dir=cache_dir,
    ).build(pdf_topics_path=pdf_topics_path)

    retriever = LocalLatexRetriever(memory)
    retriever.save(str(cache_dir / "latex_index.pkl"))
    evidence_builder = QuestionEvidenceBuilder(memory, llm=llm)
    evidence_builder.retriever = retriever
    answers: list[str] = []
    packs: list[dict[str, Any]] = []
    for number, question in questions:
        pack = evidence_builder.build(question, use_llm=llm is not None)
        packs.append(evidence_pack_to_dict(pack))
        answer = answer_from_pack(question, pack, llm)
        answers.append(f"## Answer {number}\n{answer.strip() or 'no answer'}")

    (output_dir / "answers.txt").write_text("\n\n".join(answers) + "\n", encoding="utf-8")
    (cache_dir / "question_evidence.json").write_text(
        json.dumps(packs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def read_questions(path: Path) -> list[tuple[int, str]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks: list[tuple[int, list[str]]] = []
    current_number: int | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_number, current_lines
        if current_number is not None and any(line.strip() for line in current_lines):
            blocks.append((current_number, [line.rstrip() for line in current_lines if line.strip()]))
        current_number = None
        current_lines = []

    for raw_line in lines:
        line = raw_line.strip()
        heading = re.match(r"^#+\s*Question\s+(?P<num>\d+)\s*$", line, flags=re.IGNORECASE)
        if heading:
            flush()
            current_number = int(heading.group("num"))
            current_lines = []
            continue

        one_line = re.match(r"^(?:Question\s+)?(?P<num>\d+)[.)\-\s]+(?P<question>.+)$", line, flags=re.IGNORECASE)
        if one_line and current_number is None:
            blocks.append((int(one_line.group("num")), [one_line.group("question").strip()]))
            continue

        if current_number is not None:
            current_lines.append(raw_line)
        elif line:
            blocks.append((len(blocks) + 1, [line]))

    flush()
    return [(number, "\n".join(question_lines).strip()) for number, question_lines in blocks]


def answer_from_pack(question: str, pack: EvidencePack, llm: Any | None = None) -> str:
    context = pack.to_prompt_context()
    if llm is None:
        return fallback_answer(pack)
    prompt = f"""You answer questions about a scientific paper.
Use only the provided evidence and perform simple symbolic substitution/counting when the evidence explicitly supports it.
Answer the exact task: if it asks for all/list/both, provide every supported item; if it asks for a formula, write the formula; if it asks about a figure, describe the figure using caption/visual evidence.
If evidence is insufficient, name exactly what is missing instead of giving a generic refusal.
Be concise and precise.

{context}

Answer the question:
{question}
"""
    try:
        print("LLM answer call...")
        response = llm.invoke(prompt)
        return str(getattr(response, "content", response)).strip()
    except Exception:
        return fallback_answer(pack)


def fallback_answer(pack: EvidencePack) -> str:
    if not pack.key_facts and not pack.objects and not pack.chunks:
        return "no answer"
    lines: list[str] = []
    if pack.key_facts:
        for fact in pack.key_facts[:6]:
            lines.append(fact.fact)
    elif pack.objects:
        for obj in pack.objects[:3]:
            if obj.caption:
                lines.append(obj.caption)
            elif obj.nearby_text:
                lines.append(obj.nearby_text[:500])
            elif obj.latex:
                lines.append(obj.latex[:500])
    else:
        for chunk in pack.chunks[:2]:
            lines.append((chunk.normalized_text or chunk.raw_latex)[:700])
    return "\n".join(dict.fromkeys(line for line in lines if line)).strip() or "no answer"


def find_first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def find_tex_root(data_dir: Path) -> Path:
    candidates = [path for path in data_dir.iterdir() if path.is_dir()]
    scored: list[tuple[int, Path]] = []
    for candidate in [data_dir, *candidates]:
        score = len(discover_tex_files(candidate))
        if score:
            scored.append((score, candidate))
    if not scored:
        return data_dir
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[0][1]


def can_build_gigachat() -> bool:
    return bool(os.getenv("GIGACHAT_CREDENTIALS") and os.getenv("GIGACHAT_SCOPE"))
