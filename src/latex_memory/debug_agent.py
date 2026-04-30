from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from src.latex_memory.pipeline import answer_from_pack, find_tex_root, read_questions
from src.latex_memory.builder import LatexMemoryBuilder
from src.latex_memory.search import LocalLatexRetriever, QuestionEvidenceBuilder, evidence_pack_to_dict


def load_env_for_debug(data_dir: Path) -> None:
    """Load .env via python-dotenv if available, otherwise parse simple KEY=VALUE lines."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
        return
    except Exception:
        pass

    candidates = [
        Path.cwd() / ".env",
        data_dir / ".env",
        data_dir.parent / ".env",
    ]
    for path in candidates:
        if path.exists():
            load_simple_env(path)


def load_simple_env(path: Path) -> None:
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def build_gigachat_for_debug(required: bool = False) -> Any | None:
    missing_env = [
        name
        for name in ("GIGACHAT_CREDENTIALS", "GIGACHAT_SCOPE")
        if not os.getenv(name)
    ]
    if missing_env:
        message = f"Missing environment variables for GigaChat: {', '.join(missing_env)}"
        if required:
            raise RuntimeError(message)
        print(f"LLM disabled: {message}")
        return None
    try:
        from langchain_gigachat.chat_models import GigaChat

        return GigaChat(
            credentials=os.environ["GIGACHAT_CREDENTIALS"],
            scope=os.environ["GIGACHAT_SCOPE"],
            model="GigaChat-2-Max",
            temperature=0.1,
            timeout=120,
            verify_ssl_certs=False,
        )
    except Exception as exc:
        message = f"Could not initialize GigaChat: {type(exc).__name__}: {exc}"
        if required:
            raise RuntimeError(message) from exc
        print(f"LLM disabled: {message}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Debug LaTeX memory retrieval on a local article folder."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("docs"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/debug_latex"))
    parser.add_argument("--structure", type=Path, default=None)
    parser.add_argument("--figures-analysis", type=Path, default=None)
    parser.add_argument("--pdf-topics", type=Path, default=None)
    parser.add_argument("--llm", action="store_true", help="Use GigaChat for evidence selection and answers.")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions for quick debugging.")
    parser.add_argument("--print-context", action="store_true", help="Print evidence context for each question.")
    args = parser.parse_args()

    load_env_for_debug(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tex_root = find_tex_root(args.data_dir)
    questions_path = args.data_dir / "questions.txt"
    questions = read_questions(questions_path)
    if args.limit > 0:
        questions = questions[: args.limit]

    llm = build_gigachat_for_debug(required=args.llm) if args.llm else None
    memory = LatexMemoryBuilder(
        root=tex_root,
        structure_path=args.structure,
        figures_analysis_path=args.figures_analysis,
        cache_dir=cache_dir,
    ).build(pdf_topics_path=args.pdf_topics)
    retriever = LocalLatexRetriever(memory)
    retriever.save(str(cache_dir / "latex_index.pkl"))
    evidence_builder = QuestionEvidenceBuilder(memory, llm=llm)
    evidence_builder.retriever = retriever

    packs: list[dict[str, Any]] = []
    answers: list[str] = []
    print(f"TeX root: {tex_root}")
    print(f"Topics: {len(memory.topics)} | chunks: {len(memory.chunks)} | objects: {len(memory.objects)}")
    print(f"Questions: {len(questions)} | LLM: {'on' if llm else 'off'}")

    for number, question in questions:
        pack = evidence_builder.build(question, use_llm=llm is not None)
        answer = answer_from_pack(question, pack, llm)
        packs.append(evidence_pack_to_dict(pack))
        answers.append(f"## Answer {number}\n{answer.strip() or 'no answer'}")
        topic_ids = ", ".join(topic.topic_id for topic in pack.topics[:3]) or "-"
        object_ids = ", ".join(obj.object_id for obj in pack.objects[:4]) or "-"
        print(
            f"Q{number}: {pack.question_type}, confidence={pack.confidence:.2f}, "
            f"topics={topic_ids}, objects={object_ids}"
        )
        if args.print_context:
            print(pack.to_prompt_context(max_chunk_chars=900))
            print("=" * 80)

    (args.output_dir / "answers.txt").write_text("\n\n".join(answers) + "\n", encoding="utf-8")
    (args.output_dir / "question_evidence.json").write_text(
        json.dumps(packs, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
