from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _count_questions(questions_path: Path) -> int:
    if not questions_path.exists():
        raise FileNotFoundError(questions_path)
    lines = [ln for ln in questions_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("data/questions.txt: нет непустых строк с вопросами")
    return len(lines)


def make_baseline_submission() -> None:
    """Writes a tiny fallback submission for either local contest scaffold."""
    Path("output").mkdir(parents=True, exist_ok=True)
    questions_path = Path("data/questions.txt")
    if not questions_path.exists() and Path("data/train.csv").exists() and Path("data/test.csv").exists():
        df_train = pd.read_csv("data/train.csv")
        df_test = pd.read_csv("data/test.csv")
        rng = np.random.default_rng(42)
        df_train[[f"ft_{i + 1}" for i in range(5)]] = rng.normal(size=(df_train.shape[0], 5))
        df_test[[f"ft_{i + 1}" for i in range(5)]] = rng.normal(size=(df_test.shape[0], 5))
        df_train.to_csv("output/train.csv", index=False)
        df_test.to_csv("output/test.csv", index=False)
        return

    n = _count_questions(questions_path)
    out = "\n".join(
        f"## Answer {i + 1}\nno answer"
        for i in range(n)
    )
    Path("output/answers.txt").write_text(out + "\n", encoding="utf-8")
