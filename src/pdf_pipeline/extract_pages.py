"""Батчевая обработка markdown-страниц через GigaChat.

Страницы группируются в батчи по `batch_size` штук. Каждый батч уходит одним
запросом, на выходе — JSON `{topics, description}`: плоский список тем (если
батч про несколько тем — всё лежит в одном массиве) и связное описание.

Батчи прогоняются ПОСЛЕДОВАТЕЛЬНО: каждый следующий видит список тем из всех
предыдущих батчей, чтобы переиспользовать названия и не плодить дубли.

Парсинг JSON ручной — `model_validate_json` после чистки типичных
GigaChat-квирков; retry до `max_retries` с накоплением конверсации.

На диск пишется:
- `output_dir/batch_NNN.json` — кэш по каждому батчу (с метаданными: pages).
- `output_dir/all_batches.json` — финальный агрегат для следующего шага.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_gigachat.chat_models import GigaChat
from loguru import logger
from pydantic import BaseModel, Field


class BatchExtraction(BaseModel):
    """Что просим у LLM на каждый батч."""

    topics: list[str] = Field(
        description="Короткие названия тем (1-3 слова), которым посвящены страницы батча."
    )
    description: str = Field(
        description="Связное описание содержимого страниц: о чём они, что в них есть."
    )


class BatchEntry(BaseModel):
    """То, что сохраняется на диск: ответ LLM + метаданные батча."""

    batch_no: int
    pages: list[int]
    topics: list[str]
    description: str


class FullExtraction(BaseModel):
    """Финальный агрегат для следующей модели в пайплайне."""

    batches: list[BatchEntry]


SYSTEM_PROMPT = """\
Ты строишь ИНДЕКС научной статьи по батчам страниц. По этому индексу другая
модель будет маршрутизировать вопросы на нужные страницы. Поэтому topics и
description должны описывать КОНКРЕТНОЕ содержимое страниц, а не общие категории.

Схема (СТРОГО валидный JSON, без markdown-обёрток):
{
  "topics": ["конкретный объект 1", "конкретный объект 2", ...],
  "description": "перечисление того, что в точности есть на этих страницах"
}

Что класть в topics:
- Конкретные методы, алгоритмы, архитектурные решения (с именами/деталями).
- Таблицы с кратким описанием что в них ("Table 3: bench results on MMLU").
- Формулы / уравнения с краткой подписью.
- Датасеты, гиперпараметры, конкретные числа, версии моделей.
- Имена секций/подсекций, если это структурно важно.

Чего в topics быть НЕ ДОЛЖНО:
- Общих категорий уровня домена ("Языковые модели", "Машинное обучение",
  "Нейронные сети", "Искусственный интеллект").
- Размытых формулировок ("Анализ", "Обучение", "Результаты").

description — краткое перечисление того, что лежит на этих страницах:
какие подсекции, методы, таблицы, выводы. Именно по нему следующая модель
должна решить "вопрос про X — смотреть в эти страницы". 3-6 предложений.

Переиспользуй topic из истории ТОЛЬКО если страница реально продолжает ту же
узкую тему (а не просто относится к той же области). Лучше создать новую
конкретную тему, чем повторять размытую старую.
"""


def _clean_json_text(text: str) -> str:
    """Снимает markdown-обёртки и чинит типичные GigaChat-квирки."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0].strip()
    text = text.replace("{{", "{").replace("}}", "}")
    text = text.replace("\\'", "'")
    text = re.sub(r":\s*'([^']*?)'", r': "\1"', text)
    return text


def _parse_page_no(md_path: Path) -> int:
    m = re.search(r"page_(\d+)\.md$", md_path.name)
    if not m:
        raise ValueError(f"Не могу извлечь номер страницы из {md_path.name}")
    return int(m.group(1))


def _format_history(history: list[BatchEntry]) -> str:
    """Плоский dedup-список тем из всех прошлых батчей."""
    seen: dict[str, None] = {}
    for entry in history:
        for t in entry.topics:
            seen.setdefault(t.strip(), None)
    if not seen:
        return "(пока пусто — это первый батч)"
    return "\n".join(f"- {t}" for t in seen)


def _format_batch(batch_files: list[Path]) -> str:
    parts: list[str] = []
    for f in batch_files:
        page_no = _parse_page_no(f)
        parts.append(f"### Страница {page_no}\n\n{f.read_text(encoding='utf-8').strip()}")
    return "\n\n".join(parts)


async def extract_batch(
    model: GigaChat,
    batch_idx: int,
    batch_md: str,
    prev_topics: str,
    *,
    max_retries: int = 3,
) -> BatchExtraction | None:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"## Темы из предыдущих батчей\n\n{prev_topics}\n\n"
                f"## Батч #{batch_idx}\n\n{batch_md}\n\n"
                "Ответь ТОЛЬКО валидным JSON по схеме."
            )
        ),
    ]

    for attempt in range(max_retries + 1):
        try:
            response = await model.ainvoke(messages)
        except Exception as e:
            logger.warning("batch {} attempt {}: ainvoke failed: {}", batch_idx, attempt, e)
            if attempt < max_retries:
                continue
            return None

        text = _clean_json_text(response.content)
        try:
            return BatchExtraction.model_validate_json(text)
        except Exception as e:
            logger.warning("batch {} attempt {}: JSON parse failed: {}", batch_idx, attempt, e)
            if attempt < max_retries:
                messages.append(response)
                messages.append(
                    HumanMessage(
                        content='Ответ невалидный. Ответь ТОЛЬКО валидным JSON: '
                        '{"topics": [...], "description": "..."}'
                    )
                )

    logger.error("batch {} failed after {} retries", batch_idx, max_retries)
    return None


async def extract_all_batches(
    model: GigaChat,
    pages_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    batch_size: int = 5,
    max_retries: int = 3,
    skip_cached: bool = True,
) -> FullExtraction:
    """Последовательно прогоняет батчи страниц через GigaChat.

    Args:
        model: инстанс `GigaChat`.
        pages_dir: папка с `page_NNN.md`.
        output_dir: куда писать кэш и агрегат (по умолчанию `pages_dir.parent / "extracted"`).
        batch_size: число страниц в одном запросе.
        max_retries: число повторов на батч при ошибке/невалидном JSON.
        skip_cached: пропускать батчи, для которых JSON уже есть.

    Returns:
        `FullExtraction` со всеми успешно обработанными батчами в порядке батчей.
    """
    pages_dir = Path(pages_dir).resolve()
    if output_dir is None:
        output_dir = pages_dir.parent / "extracted"
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    md_files = sorted(pages_dir.glob("page_*.md"), key=_parse_page_no)
    if not md_files:
        logger.warning("В {} нет page_*.md", pages_dir)
        return FullExtraction(batches=[])

    batches = [md_files[i : i + batch_size] for i in range(0, len(md_files), batch_size)]
    logger.info(
        "extract_all_batches: {} страниц → {} батчей (по {})",
        len(md_files), len(batches), batch_size,
    )

    history: list[BatchEntry] = []
    for batch_idx, batch_files in enumerate(batches, start=1):
        pages = [_parse_page_no(f) for f in batch_files]
        cache_path = output_dir / f"batch_{batch_idx:03d}.json"

        if skip_cached and cache_path.exists():
            try:
                cached = BatchEntry.model_validate_json(
                    cache_path.read_text(encoding="utf-8")
                )
                history.append(cached)
                continue
            except Exception:
                logger.warning("Битый кэш {}, перегенерирую", cache_path.name)

        batch_md = _format_batch(batch_files)
        prev_topics = _format_history(history)
        extraction = await extract_batch(
            model, batch_idx, batch_md, prev_topics, max_retries=max_retries
        )
        if extraction is None:
            continue

        entry = BatchEntry(
            batch_no=batch_idx,
            pages=pages,
            topics=extraction.topics,
            description=extraction.description,
        )
        history.append(entry)
        cache_path.write_text(
            json.dumps(entry.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    full = FullExtraction(batches=history)
    aggregate_path = output_dir / "all_batches.json"
    aggregate_path.write_text(
        json.dumps(full.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    logger.info(
        "extract_all_batches: {}/{} батчей обработано → {} (агрегат: {})",
        len(history), len(batches), output_dir, aggregate_path.name,
    )
    return full


__all__ = [
    "BatchEntry",
    "BatchExtraction",
    "FullExtraction",
    "extract_all_batches",
    "extract_batch",
]
