# src/utils

Вспомогательные скрипты к пайплайну.

## `tex_to_md.py` — выгрузка структуры `.tex` в Markdown

Скрипт парсит `.tex` файл через AST `pylatexenc` и собирает Markdown-индекс с диапазонами строк для каждого раздела, формулы, рисунка и таблицы.

### Установка зависимостей

```bash
python3 -m pip install pylatexenc
# либо одной командой все зависимости проекта:
python3 -m pip install -e .
```

### Запуск

Из корня проекта:

```bash
# вывод в файл
python3 src/utils/tex_to_md.py path/to/file.tex -o output/outline.md

# вывод в stdout
python3 src/utils/tex_to_md.py path/to/file.tex

# реальные границы \begin..\end вместо "до следующего пункта"
python3 src/utils/tex_to_md.py path/to/file.tex --mode actual -o output/outline.md
```

Пример на репозиторном файле:

```bash
python3 src/utils/tex_to_md.py "data/TeX source/main.tex" -o output/main_outline.md
```

### Аргументы

| Аргумент | Описание |
|----------|----------|
| `tex` | путь к входному `.tex` (позиционный, обязателен) |
| `-o`, `--output` | путь к выходному `.md` (по умолчанию stdout) |
| `--mode {consecutive,actual}` | `consecutive` (по умолчанию): диапазон каждой записи идёт до начала следующей; `actual`: реальные границы (`\begin..\end` для окружений, строка макроса для разделов) |

### Формат вывода

Одна запись на строку: `<start>-<end> <Метка> <N>[: подпись]`. Например:

```
199-205 Раздел 1: Introduction
205-216 Формула 1
249-252 Подраздел 1.1: An Invitational Example with Fibonacci Anyons
426-444 Рисунок 1: CosetBoundary.pdf, TopologicalWall.pdf
2065-2088 Таблица 12
```

- **Разделы**: `Раздел`, `Подраздел`, `Подподраздел`, `Глава`, `Параграф`, `Подпараграф`. Нумерация иерархическая (`1`, `1.1`, `1.2.1`) — счётчики сбрасываются при появлении секции более высокого уровня, как в LaTeX. После двоеточия — заголовок (математика в нём сохраняется как `$...$`).
- **Формулы**: окружения `equation`, `align`, `gather`, `multline`, `eqnarray`, `displaymath`, `flalign`, `alignat` (со звёздочкой), а также display-math `\[ ... \]` и `$$ ... $$`. Inline-математика (`$...$`, `\(...\)`) намеренно не учитывается.
- **Рисунки**: окружения `figure`, `subfigure`, `wrapfigure`, `sidewaysfigure`. Если внутри есть `subfigure` — считается только внешний `figure`, а пути всех `\includegraphics{...}` собираются в одну строку через запятую. `\includegraphics` вне `figure` (например, как символ внутри формулы) не учитывается.
- **Таблицы**: окружения `table`, `longtable`, `sidewaystable`, `tabular`, `tabularx`, `tabulary`, `array`. Внутренний `tabular`, обёрнутый в `table`, не дублируется.

### Что внутри

- `_blank_preamble` — заменяет преамбулу до `\begin{document}` пробелами (с сохранением переносов строк, чтобы номера строк не сбились). Это нужно, чтобы `\def\foo{\begin{equation}...}` не сбивал балансировку окружений у парсера.
- `walk` — рекурсивный обход AST с пробросом контекста `current_figure` / `inside_table` для дедупликации вложенных рисунков и таблиц.
- `_arg_text` — берёт первый аргумент `{...}` макроса и прогоняет через `pylatexenc.latex2text` (для заголовков). `_arg_raw` — берёт сырое содержимое скобок (для путей в `\includegraphics`, чтобы не покалечить точки/подчёркивания).

### Программное использование

```python
from src.utils.tex_to_md import build_outline, to_markdown

text = open('paper.tex', encoding='utf-8').read()
entries = build_outline(text, mode='consecutive')  # [(start, end, label), ...]
md = to_markdown(entries)
```
