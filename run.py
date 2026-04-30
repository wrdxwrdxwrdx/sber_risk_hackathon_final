"""Точка входа: `python run.py` — генерация `output/answers.txt`."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat

from src.latex_memory.pipeline import can_build_gigachat, make_latex_memory_submission
from src.utils.baseline import make_baseline_submission

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")


def build_gigachat(config: dict[str, Any] | None = None) -> GigaChat:
    config = config or {}
    gc_cfg = config.get("gigachat", {})
    credentials = os.getenv("GIGACHAT_CREDENTIALS")
    scope = os.getenv("GIGACHAT_SCOPE")
    if not credentials:
        raise RuntimeError("Missing GIGACHAT_CREDENTIALS in environment")
    if not scope:
        raise RuntimeError("Missing GIGACHAT_SCOPE in environment")

    return GigaChat(
        credentials=credentials,
        scope=scope,
        model=gc_cfg.get("model", "GigaChat-2-Max"),
        temperature=float(gc_cfg.get("temperature", 0.2)),
        timeout=int(gc_cfg.get("timeout", 120)),
        verify_ssl_certs=bool(gc_cfg.get("verify_ssl_certs", False)),
    )


def main() -> None:
    load_dotenv()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if (DATA_DIR / "questions.txt").exists():
        gigachat = build_gigachat() if can_build_gigachat() else None
        make_latex_memory_submission(DATA_DIR, OUTPUT_DIR, llm=gigachat)
        return

    if (DATA_DIR / "train.csv").exists() and (DATA_DIR / "test.csv").exists():
        make_baseline_submission()
        return

    (OUTPUT_DIR / "answers.txt").write_text("", encoding="utf-8")


if __name__ == "__main__":
    main()
