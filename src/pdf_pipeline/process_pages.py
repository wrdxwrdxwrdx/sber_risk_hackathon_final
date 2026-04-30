"""Постраничная конвертация PDF в markdown через docling (slim-конфиг).

Slim = OCR выключен, формулы / классификация / описание картинок — тоже off
(это дефолт). Грузятся layout-модель и TableFormer. Текст берётся напрямую
из PDF-слоя (`force_backend_text=True`) — для born-digital arxiv-PDF это
заметно быстрее без потерь качества. Таблицы парсятся в нормальную
markdown-структуру (`do_table_structure=True`). Картинки страницы
извлекаются (`generate_picture_images=True`) и сохраняются в отдельную папку.

Выход:
    output_dir/
        pages/page_001.md, page_002.md, ...   # markdown по странице
        images/<файлы фигур>                  # извлечённые рисунки
"""

from __future__ import annotations

import shutil
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import ImageRefMode


def _build_converter(images_scale: float) -> DocumentConverter:
    pipeline_options = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        generate_picture_images=True,
        images_scale=images_scale,
        force_backend_text=True,
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def process_pdf_to_pages(
    pdf_path: str | Path,
    output_dir: str | Path,
    *,
    images_scale: float = 2.0,
    clean: bool = True,
) -> Path:
    """Конвертирует PDF в постраничный markdown через docling.

    Args:
        pdf_path: путь к исходному PDF.
        output_dir: корень выходной папки.
        images_scale: масштаб для извлечённых картинок (2.0 = ~144 DPI).
        clean: предварительно очищать `output_dir/pages` и `output_dir/images`.

    Returns:
        Путь к `output_dir/pages/`.
    """
    pdf_path = Path(pdf_path).resolve()
    output_dir = Path(output_dir).resolve()
    pages_dir = output_dir / "pages"
    images_dir = output_dir / "images"

    if clean:
        for d in (pages_dir, images_dir):
            if d.exists():
                shutil.rmtree(d)
    pages_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    converter = _build_converter(images_scale=images_scale)
    result = converter.convert(pdf_path)
    doc = result.document

    page_numbers = sorted(doc.pages.keys())
    if not page_numbers:
        return pages_dir
    width = max(3, len(str(page_numbers[-1])))

    for page_no in page_numbers:
        md_path = pages_dir / f"page_{page_no:0{width}d}.md"
        doc.save_as_markdown(
            filename=md_path,
            artifacts_dir=images_dir,
            image_mode=ImageRefMode.REFERENCED,
            page_no=page_no,
        )

    return pages_dir
