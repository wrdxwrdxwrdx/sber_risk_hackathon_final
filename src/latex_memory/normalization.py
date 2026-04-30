from __future__ import annotations

import re
from collections import Counter


COMMAND_WITH_ARG_RE = re.compile(r"\\(?:[a-zA-Z]+)\*?(?:\[[^\]]*\])?\{([^{}]*)\}")
LATEX_COMMAND_RE = re.compile(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?")
WHITESPACE_RE = re.compile(r"\s+")


def strip_latex_comments(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        cut_at: int | None = None
        escaped = False
        for idx, char in enumerate(line):
            if char == "\\" and not escaped:
                escaped = True
                continue
            if char == "%" and not escaped:
                cut_at = idx
                break
            escaped = False
        lines.append(line if cut_at is None else line[:cut_at])
    return "\n".join(lines)


def latex_to_text(text: str) -> str:
    """Best-effort LaTeX to plain text conversion for retrieval."""
    text = strip_latex_comments(text)
    try:
        from pylatexenc.latex2text import LatexNodes2Text

        converted = LatexNodes2Text(math_mode="with-delimiters").latex_to_text(text)
        return normalize_whitespace(converted)
    except Exception:
        pass

    text = re.sub(r"\\label\{([^{}]+)\}", r" [LABEL:\1] ", text)
    text = re.sub(r"\\(?:ref|eqref|autoref|cite|citep|citet)\{([^{}]+)\}", r" \1 ", text)
    text = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{([^{}]+)\}", r" [FIGURE:\1] ", text)
    text = re.sub(r"\\begin\{([^{}]+)\}|\\end\{([^{}]+)\}", " ", text)
    previous = None
    while previous != text:
        previous = text
        text = COMMAND_WITH_ARG_RE.sub(r" \1 ", text)
    text = LATEX_COMMAND_RE.sub(" ", text)
    text = text.replace("{", " ").replace("}", " ")
    return normalize_whitespace(text)


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def extract_keywords(text: str, limit: int = 12) -> list[str]:
    words = re.findall(r"[A-Za-zА-Яа-я][A-Za-zА-Яа-я0-9_\-]{2,}", text.lower())
    stop = {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "which",
        "using",
        "used",
        "can",
        "not",
        "section",
        "figure",
        "table",
        "equation",
        "для",
        "что",
        "как",
        "это",
        "или",
        "при",
        "над",
        "под",
    }
    counts = Counter(word for word in words if word not in stop)
    return [word for word, _ in counts.most_common(limit)]


def important_sentences(text: str, query: str, limit: int = 5) -> list[str]:
    query_terms = set(extract_keywords(query, limit=20))
    if not text.strip():
        return []
    sentences = re.split(r"(?<=[.!?])\s+", normalize_whitespace(text))
    scored: list[tuple[float, str]] = []
    for sentence in sentences:
        terms = set(extract_keywords(sentence, limit=30))
        if not terms:
            continue
        overlap = len(terms & query_terms)
        score = overlap + min(len(sentence), 240) / 1000
        if overlap or len(scored) < limit:
            scored.append((score, sentence))
    scored.sort(reverse=True, key=lambda x: x[0])
    return [sentence for _, sentence in scored[:limit]]
