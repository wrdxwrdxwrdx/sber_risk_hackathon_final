"""Build a Markdown outline of sections and formulas in a .tex file.

Uses `pylatexenc` to walk the LaTeX AST so we correctly handle nested
environments, comments, `\\\\[2cm]` line breaks (vs. `\\[` math), and
ignore preamble macro definitions like `\\def\\ie{\\begin{equation}...}`.

Usage:
    python3 src/utils/tex_outline.py path/to/file.tex -o outline.md
"""

import argparse
import sys
from pathlib import Path

from pylatexenc.latexwalker import (
    LatexWalker,
    LatexEnvironmentNode,
    LatexMacroNode,
    LatexMathNode,
    LatexGroupNode,
)
from pylatexenc.latex2text import LatexNodes2Text

_TO_TEXT = LatexNodes2Text(math_mode='verbatim', strict_latex_spaces=False)


def _arg_text(node) -> str:
    """Return the first `{...}` argument of a macro as plain text."""
    nodeargd = getattr(node, 'nodeargd', None)
    if not nodeargd or not nodeargd.argnlist:
        return ''
    for arg in nodeargd.argnlist:
        if isinstance(arg, LatexGroupNode) and arg.delimiters == ('{', '}'):
            return _TO_TEXT.nodelist_to_text(arg.nodelist).strip()
    return ''


def _arg_raw(node) -> str:
    """Return the first `{...}` argument of a macro as a raw string."""
    nodeargd = getattr(node, 'nodeargd', None)
    if not nodeargd or not nodeargd.argnlist:
        return ''
    for arg in nodeargd.argnlist:
        if isinstance(arg, LatexGroupNode) and arg.delimiters == ('{', '}'):
            v = arg.latex_verbatim()
            if v.startswith('{') and v.endswith('}'):
                return v[1:-1].strip()
            return v.strip()
    return ''

SECTION_LABELS = {
    'chapter': 'Глава',
    'section': 'Раздел',
    'subsection': 'Подраздел',
    'subsubsection': 'Подподраздел',
    'paragraph': 'Параграф',
    'subparagraph': 'Подпараграф',
}
SECTION_HIERARCHY = list(SECTION_LABELS.keys())

MATH_ENVS = {
    'equation', 'align', 'gather', 'multline', 'eqnarray',
    'displaymath', 'flalign', 'alignat',
}

FIGURE_ENVS = {'figure', 'subfigure', 'wrapfigure', 'sidewaysfigure'}
TABLE_ENVS = {
    'table', 'longtable', 'sidewaystable',
    'tabular', 'tabularx', 'tabulary', 'array',
}


def offset_to_line(text: str, offset: int) -> int:
    return text.count('\n', 0, offset) + 1


def walk(nodes, found, in_doc, current_figure=None, inside_table=False):
    for node in nodes or ():
        if node is None:
            continue

        if isinstance(node, LatexEnvironmentNode):
            name = node.environmentname
            if name == 'document':
                walk(node.nodelist, found, in_doc=True)
                continue
            if not in_doc:
                continue
            base = name.rstrip('*')
            if base in MATH_ENVS:
                found.append({'kind': 'formula', 'pos': node.pos, 'len': node.len})
            elif base in FIGURE_ENVS:
                if current_figure is None:
                    rec = {'kind': 'figure', 'pos': node.pos, 'len': node.len, 'paths': []}
                    found.append(rec)
                    walk(node.nodelist, found, True,
                         current_figure=rec, inside_table=inside_table)
                else:
                    walk(node.nodelist, found, True,
                         current_figure=current_figure, inside_table=inside_table)
            elif base in TABLE_ENVS:
                if not inside_table:
                    found.append({'kind': 'table', 'pos': node.pos, 'len': node.len})
                walk(node.nodelist, found, True,
                     current_figure=current_figure, inside_table=True)
            else:
                walk(node.nodelist, found, True,
                     current_figure=current_figure, inside_table=inside_table)

        elif isinstance(node, LatexMacroNode):
            if not in_doc:
                continue
            if node.macroname in SECTION_LABELS:
                found.append({
                    'kind': 'section',
                    'level': node.macroname,
                    'title': _arg_text(node),
                    'pos': node.pos,
                    'len': node.len,
                })
            elif node.macroname == 'includegraphics' and current_figure is not None:
                path = _arg_raw(node)
                if path:
                    current_figure['paths'].append(path)

        elif isinstance(node, LatexMathNode):
            if not in_doc:
                continue
            delim = node.delimiters[0] if node.delimiters else ''
            if delim in (r'\[', '$$'):
                found.append({'kind': 'formula', 'pos': node.pos, 'len': node.len})

        elif isinstance(node, LatexGroupNode):
            walk(node.nodelist, found, in_doc,
                 current_figure=current_figure, inside_table=inside_table)


def _blank_preamble(text: str) -> str:
    """Replace everything before `\\begin{document}` with whitespace.

    Keeps offsets/line numbers identical so reported positions stay valid.
    Preamble often contains `\\def\\foo{\\begin{equation}...}` style macros
    that confuse the LaTeX walker's environment matching.
    """
    marker = r'\begin{document}'
    i = text.find(marker)
    if i == -1:
        return text
    end = i + len(marker)
    head = text[:end]
    blanked = ''.join(c if c == '\n' else ' ' for c in head[:i]) + marker
    return blanked + text[end:]


def build_outline(text: str, mode: str = 'consecutive'):
    parse_text = _blank_preamble(text)
    walker = LatexWalker(parse_text, tolerant_parsing=True)
    nodes, _, _ = walker.get_latex_nodes(pos=0)

    found = []
    has_doc_env = any(
        isinstance(n, LatexEnvironmentNode) and n.environmentname == 'document'
        for n in nodes
    )
    walk(nodes, found, in_doc=not has_doc_env)
    found.sort(key=lambda x: x['pos'])

    total_lines = text.count('\n') + 1
    counters = {k: 0 for k in SECTION_LABELS}
    n_formula = n_figure = n_table = 0
    out = []
    for i, it in enumerate(found):
        start = offset_to_line(text, it['pos'])
        if it['kind'] == 'section':
            level = it['level']
            counters[level] += 1
            for lower in SECTION_HIERARCHY[SECTION_HIERARCHY.index(level) + 1:]:
                counters[lower] = 0
            number = '.'.join(
                str(counters[lvl])
                for lvl in SECTION_HIERARCHY[:SECTION_HIERARCHY.index(level) + 1]
                if counters[lvl] > 0
            )
            kind_label = f'{SECTION_LABELS[level]} {number}'
            title = it.get('title', '')
            label = f'{kind_label}: {title}' if title else kind_label
        elif it['kind'] == 'formula':
            n_formula += 1
            label = f'Формула {n_formula}'
        elif it['kind'] == 'figure':
            n_figure += 1
            paths = it.get('paths') or []
            tail = ', '.join(paths)
            label = f'Рисунок {n_figure}: {tail}' if tail else f'Рисунок {n_figure}'
        else:  # table
            n_table += 1
            label = f'Таблица {n_table}'
        if mode == 'consecutive':
            end = (offset_to_line(text, found[i + 1]['pos'])
                   if i + 1 < len(found) else total_lines)
        else:
            end_off = max(it['pos'] + it['len'] - 1, it['pos'])
            end = offset_to_line(text, end_off)
        out.append((start, end, label))
    return out


def to_markdown(entries):
    return '\n'.join(f'{s}-{e} {label}' for s, e, label in entries) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('tex', type=Path, help='Input .tex file')
    ap.add_argument('-o', '--output', type=Path, help='Output .md file (default: stdout)')
    ap.add_argument('--mode', choices=('consecutive', 'actual'), default='consecutive',
                    help='consecutive: range until next item (default). '
                         'actual: real extent of each item.')
    args = ap.parse_args()

    text = args.tex.read_text(encoding='utf-8')
    md = to_markdown(build_outline(text, mode=args.mode))
    if args.output:
        args.output.write_text(md, encoding='utf-8')
    else:
        sys.stdout.write(md)


if __name__ == '__main__':
    main()
