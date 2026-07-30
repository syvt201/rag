"""Layout-aware PDF chunking with PyMuPDF.

The important rule is: tables are extracted as tables, not as ordinary text.
Text chunks are grouped by section headings and retain page/source metadata.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import math
import re
from typing import Any, Iterable

import fitz  # PyMuPDF


@dataclass
class Chunk:
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Element:
    kind: str
    text: str
    page: int
    bbox: tuple[float, float, float, float]
    font_size: float = 0.0
    bold: bool = False
    table_rows: list[list[str]] | None = None


class Chunker:
    """Extract semantic text and table chunks from digitally generated PDFs."""

    def __init__(self) -> None:
        # Populated by chunk_pdf. Useful for detecting PDFs that need OCR.
        self.last_warnings: list[str] = []

    def chunk_pdf(
        self,
        pdf_path: str,
        max_chunk_size: int = 1200,
        overlap: int = 120,
    ) -> list[Chunk]:
        if max_chunk_size < 200:
            raise ValueError("max_chunk_size must be at least 200 characters")
        if overlap < 0 or overlap >= max_chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than max_chunk_size")

        source = Path(pdf_path)
        self.last_warnings = []

        with fitz.open(source) as doc:
            repeated_margins = self._find_repeated_margins(doc)
            body_size = self._estimate_body_font_size(doc)
            elements: list[_Element] = []

            for page_index, page in enumerate(doc):
                page_elements = self._extract_page_elements(
                    page=page,
                    page_number=page_index + 1,
                    repeated_margins=repeated_margins,
                )
                if not page_elements:
                    self.last_warnings.append(
                        f"Page {page_index + 1}: no extractable text; OCR may be required."
                    )
                elements.extend(page_elements)

        return self._elements_to_chunks(
            elements=elements,
            source=source.name,
            body_size=body_size,
            max_size=max_chunk_size,
            overlap=overlap,
        )

    def _extract_page_elements(
        self,
        page: fitz.Page,
        page_number: int,
        repeated_margins: set[str],
    ) -> list[_Element]:
        tables = self._extract_tables(page, page_number)
        table_rects = [fitz.Rect(item.bbox) for item in tables]
        elements: list[_Element] = []

        page_dict = page.get_text("dict", sort=True)
        for block in page_dict.get("blocks", []):
            if block.get("type", 0) != 0 or not block.get("lines"):
                continue

            bbox = tuple(float(value) for value in block["bbox"])
            rect = fitz.Rect(bbox)
            # Table text is already represented by a structured table chunk.
            if any(self._overlap_ratio(rect, table_rect) > 0.45 for table_rect in table_rects):
                continue

            lines: list[str] = []
            sizes: list[tuple[float, int]] = []
            fonts: list[str] = []
            for line in block["lines"]:
                spans = line.get("spans", [])
                line_text = "".join(span.get("text", "") for span in spans).strip()
                if line_text:
                    lines.append(line_text)
                for span in spans:
                    text = span.get("text", "")
                    if text.strip():
                        sizes.append((float(span.get("size", 0.0)), len(text.strip())))
                        fonts.append(str(span.get("font", "")))

            text = self._clean_text("\n".join(lines))
            if not text or self._margin_key(text) in repeated_margins:
                continue

            weighted_size = self._weighted_font_size(sizes)
            is_bold = any("bold" in font.lower() for font in fonts)
            elements.append(
                _Element("text", text, page_number, bbox, weighted_size, is_bold)
            )

        elements.extend(tables)
        # PyMuPDF's sort=True helps, while this also places a table correctly
        # relative to surrounding prose.
        return sorted(elements, key=lambda item: (round(item.bbox[1], 1), item.bbox[0]))

    def _extract_tables(self, page: fitz.Page, page_number: int) -> list[_Element]:
        elements: list[_Element] = []
        try:
            finder = page.find_tables()
        except (AttributeError, RuntimeError) as exc:
            self.last_warnings.append(
                f"Page {page_number}: table detection unavailable ({exc})."
            )
            return elements

        for table in finder.tables:
            raw_rows = table.extract()
            rows = [
                [self._clean_cell(cell) for cell in row]
                for row in raw_rows
                if row is not None
            ]
            rows = [row for row in rows if any(row)]
            if not rows:
                continue
            bbox = tuple(float(value) for value in table.bbox)
            elements.append(
                _Element("table", "", page_number, bbox, table_rows=rows)
            )
        return elements

    def _elements_to_chunks(
        self,
        elements: list[_Element],
        source: str,
        body_size: float,
        max_size: int,
        overlap: int,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        text_buffer: list[_Element] = []
        section = ""

        def flush_text() -> None:
            nonlocal text_buffer
            if not text_buffer:
                return
            # A heading immediately followed by a table is already retained in
            # the table prefix; do not create a tiny heading-only chunk.
            if (
                len(text_buffer) == 1
                and section
                and text_buffer[0].text.replace("\n", " ") == section
            ):
                text_buffer = []
                return
            text = "\n\n".join(item.text for item in text_buffer)
            pages = sorted({item.page for item in text_buffer})
            for part_index, part in enumerate(self._split_text(text, max_size, overlap), 1):
                chunks.append(
                    Chunk(
                        content=part,
                        metadata={
                            "source": source,
                            "type": "text",
                            "section": section or None,
                            "pages": pages,
                            "page_start": pages[0],
                            "page_end": pages[-1],
                            "part": part_index,
                        },
                    )
                )
            text_buffer = []

        table_number = 0
        for element in elements:
            if element.kind == "table":
                flush_text()
                table_number += 1
                chunks.extend(
                    self._table_chunks(
                        rows=element.table_rows or [],
                        source=source,
                        page=element.page,
                        section=section,
                        table_number=table_number,
                        max_size=max_size,
                    )
                )
                continue

            if self._is_heading(element, body_size):
                flush_text()
                section = element.text.replace("\n", " ")
            text_buffer.append(element)

        flush_text()
        return chunks

    def _table_chunks(
        self,
        rows: list[list[str]],
        source: str,
        page: int,
        section: str,
        table_number: int,
        max_size: int,
    ) -> list[Chunk]:
        if not rows:
            return []

        width = max(len(row) for row in rows)
        normalized = [row + [""] * (width - len(row)) for row in rows]
        header = normalized[0]
        # A blank/merged first row is often a table title, not a useful header.
        if sum(bool(cell) for cell in header) <= 1 and len(normalized) > 1:
            header = [f"column_{index + 1}" for index in range(width)]
            data_rows = normalized
        else:
            header = [cell or f"column_{index + 1}" for index, cell in enumerate(header)]
            data_rows = normalized[1:]

        prefix = f"Table {table_number}"
        if section:
            prefix += f" - {section}"

        # Wide tables (especially marking rubrics) retrieve much better as
        # vertical key/value records than as one extremely wide Markdown row.
        if width >= 5:
            return self._wide_table_chunks(
                header=header,
                data_rows=data_rows,
                prefix=prefix,
                source=source,
                page=page,
                section=section,
                table_number=table_number,
                max_size=max_size,
            )

        header_md = self._markdown_row(header) + "\n" + self._markdown_row(["---"] * width)
        groups: list[list[str]] = []
        current: list[str] = []

        for row in data_rows:
            row_md = self._markdown_row(row)
            candidate = "\n".join([prefix, header_md, *current, row_md])
            if current and len(candidate) > max_size:
                groups.append(current)
                current = [row_md]
            else:
                current.append(row_md)
        if current or not data_rows:
            groups.append(current)

        contents = ["\n".join([prefix, header_md, *group]) for group in groups]
        return self._build_table_chunks(
            contents, source, page, section, table_number, max_size
        )

    def _wide_table_chunks(
        self,
        header: list[str],
        data_rows: list[list[str]],
        prefix: str,
        source: str,
        page: int,
        section: str,
        table_number: int,
        max_size: int,
    ) -> list[Chunk]:
        records: list[str] = []
        context_columns = min(2, len(header))
        for row in data_rows:
            context = [
                f"{header[index]}: {row[index]}"
                for index in range(context_columns)
                if row[index]
            ]
            for index in range(context_columns, len(header)):
                if not row[index]:
                    continue
                record = [*context, f"{header[index]}: {row[index]}"]
                records.append("\n".join(record))

        if not records:
            records = [
                "\n".join(
                    f"{header[index]}: {cell}"
                    for index, cell in enumerate(row)
                    if cell
                )
                for row in data_rows
                if any(row)
            ]

        contents: list[str] = []
        current = prefix
        for record in records:
            candidate = current + "\n\n" + record
            if current != prefix and len(candidate) > max_size:
                contents.append(current)
                current = prefix + "\n\n" + record
            else:
                current = candidate
        if current != prefix:
            contents.append(current)

        return self._build_table_chunks(
            contents, source, page, section, table_number, max_size
        )

    def _build_table_chunks(
        self,
        contents: list[str],
        source: str,
        page: int,
        section: str,
        table_number: int,
        max_size: int,
    ) -> list[Chunk]:
        bounded: list[str] = []
        for content in contents:
            bounded.extend(self._split_text(content, max_size, overlap=0))

        result: list[Chunk] = []
        for part, content in enumerate(bounded, 1):
            result.append(
                Chunk(
                    content=content,
                    metadata={
                        "source": source,
                        "type": "table",
                        "section": section or None,
                        "pages": [page],
                        "page_start": page,
                        "page_end": page,
                        "table": table_number,
                        "part": part,
                    },
                )
            )
        return result

    def _find_repeated_margins(self, doc: fitz.Document) -> set[str]:
        if doc.page_count < 2:
            return set()
        counts: Counter[str] = Counter()
        for page in doc:
            height = page.rect.height
            seen_on_page: set[str] = set()
            for block in page.get_text("blocks", sort=True):
                if len(block) < 5:
                    continue
                x0, y0, x1, y1, text = block[:5]
                if y1 <= height * 0.10 or y0 >= height * 0.90:
                    key = self._margin_key(str(text))
                    if key:
                        seen_on_page.add(key)
            counts.update(seen_on_page)
        threshold = max(2, math.ceil(doc.page_count * 0.5))
        return {key for key, count in counts.items() if count >= threshold}

    def _estimate_body_font_size(self, doc: fitz.Document) -> float:
        sizes: list[tuple[float, int]] = []
        for page in doc:
            for block in page.get_text("dict").get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text:
                            sizes.append((float(span.get("size", 0.0)), len(text)))
        return self._weighted_font_size(sizes) or 10.0

    @staticmethod
    def _weighted_font_size(sizes: Iterable[tuple[float, int]]) -> float:
        values = sorted((size, weight) for size, weight in sizes if size > 0 and weight > 0)
        total = sum(weight for _, weight in values)
        midpoint = total / 2
        running = 0
        for size, weight in values:
            running += weight
            if running >= midpoint:
                return size
        return 0.0

    @staticmethod
    def _is_heading(element: _Element, body_size: float) -> bool:
        text = element.text.replace("\n", " ").strip()
        if not text or len(text) > 180:
            return False
        lines = element.text.splitlines()
        # Forms commonly render both a bold label and its value in one block.
        # Treat "Module title:\n..." as a field, not a new section heading.
        if len(lines) > 1 and lines[0].rstrip().endswith(":"):
            return False
        large = element.font_size >= body_size * 1.18
        bold_heading = element.bold and element.font_size >= body_size and len(text) <= 100
        numbered = bool(re.match(r"^(?:\d+(?:\.\d+)*[.)]?|[A-Z][.)])\s+\S", text))
        return large or bold_heading or (numbered and len(text) <= 100)

    @staticmethod
    def _split_text(text: str, max_size: int, overlap: int) -> list[str]:
        text = text.strip()
        if len(text) <= max_size:
            return [text] if text else []

        chunks: list[str] = []
        start = 0
        while start < len(text):
            hard_end = min(start + max_size, len(text))
            end = hard_end
            if hard_end < len(text):
                candidates = [
                    text.rfind("\n\n", start + max_size // 2, hard_end),
                    text.rfind(". ", start + max_size // 2, hard_end),
                    text.rfind("\n", start + max_size // 2, hard_end),
                    text.rfind(" ", start + max_size // 2, hard_end),
                ]
                best = max(candidates)
                if best > start:
                    end = best + (2 if text[best : best + 2] == ". " else 0)
            part = text[start:end].strip()
            if part:
                chunks.append(part)
            if end >= len(text):
                break
            next_start = max(end - overlap, start + 1)
            # Avoid starting the overlap in the middle of a word.
            space = text.find(" ", next_start, end)
            start = space + 1 if space != -1 else next_start
        return chunks

    @staticmethod
    def _markdown_row(row: list[str]) -> str:
        escaped = [cell.replace("|", "\\|").replace("\n", "<br>") for cell in row]
        return "| " + " | ".join(escaped) + " |"

    @staticmethod
    def _clean_cell(value: Any) -> str:
        if value is None:
            return ""
        return re.sub(r"\s+", " ", str(value)).strip()

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("\u00ad", "")
        text = re.sub(r"(?<=\w)-\n(?=\w)", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r" *\n *", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _margin_key(text: str) -> str:
        text = re.sub(r"\d+", "#", text.lower())
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _overlap_ratio(first: fitz.Rect, second: fitz.Rect) -> float:
        intersection = first & second
        if intersection.is_empty or first.get_area() == 0:
            return 0.0
        return intersection.get_area() / first.get_area()
