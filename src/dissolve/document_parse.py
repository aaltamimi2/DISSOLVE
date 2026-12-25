"""One document, from its file to the canonical text the chunker cuts.

A parser reads the file: Docling, or pypdf where it is asked for by name. Its items and tables are checked and put in
one shape (``parse_experiment_document``); ``build_canonical_document`` repairs the text and gives every block its place
in it. ``rebound_text`` puts a table's caption and footnotes around the table's own text.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_PARSED_DOCUMENT_SCHEMA = "dissolve.parsed-document.v1"
_CANONICAL_DOCUMENT_SCHEMA = "dissolve.canonical-document.v1"
_PARSED_BLOCK_KINDS = {
    "title", "heading", "paragraph", "list_item", "caption", "footnote",
    "formula", "table", "claim", "header", "footer", "other",
}
_DOCLING_BLOCK_KINDS = {
    "title": "title", "section_header": "heading", "heading": "heading",
    "paragraph": "paragraph", "text": "paragraph", "list_item": "list_item",
    "caption": "caption", "footnote": "footnote", "formula": "formula",
    "table": "table", "tableitem": "table",
    "page_header": "header", "header": "header", "page_footer": "footer",
    "footer": "footer", "claim": "claim",
}
_EXPERIMENT_DOCLING_VERSION = "2.121.0"
_EXPERIMENT_PARSE_BACKENDS = {"docling", "pypdf"}
_CANONICAL_STORED_KINDS = {
    "title", "heading", "paragraph", "list_item", "caption", "footnote",
    "formula", "table", "header", "footer", "other",
}
_TEXT_REPAIRS = (
    "white_bullet_to_degree",
    "strip_soft_hyphen",
    "elsevier_split_acute",
    "degree_c_collapse",
)
_SPLIT_ACUTE_RE = re.compile(r"\s+\u00B4\s+([A-Za-z])")
_DEGREE_C_WS_RE = re.compile(r"\u00B0\s+[Cc]")
_HEADING_FILL_KEY = "_heading_fill"
_CANONICAL_DROP_KEYS = {
    "section_path", _HEADING_FILL_KEY, "text", "char_start", "char_end",
    "nearest_preceding_heading", "nearest_preceding_heading_origin",
    "caption_ref_origin",
}
_TABLE_LABEL_RE = re.compile(r"^\s*Table\s+(\d+)\b", re.IGNORECASE)
_FOOTNOTE_MARKER_RE = re.compile(r"^[*†‡§]+$")
_PARSE_QUALITY_FLAGS = {
    "ocr_used", "rotation_corrected", "reading_order_uncertain",
    "table_grid_incomplete", "encrypted", "truncated", "low_confidence",
    "layout_degraded",
}


class LiteratureContractError(ValueError):
    """A refusal of the literature code, with its code and the details a tool reports."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _local_acquisition(path: Path, library_id: str) -> dict[str, Any]:
    """The envelope the parsers read for one local file: its scope, its identity and where it is."""
    source = path.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(str(source))
    source_sha = _sha256_file(source)
    return {
        "schema": "dissolve.acquire.v1", "library_id": library_id,
        "document": {
            "library_id": library_id, "document_id": f"DOC-{source_sha[:20].upper()}",
            "document_kind": "patent" if "patent" in source.name.casefold() else "paper",
            "content_sha256": source_sha,
        },
        "artifacts": [{
            "artifact_id": f"ART-{source_sha[:20].upper()}", "sha256": source_sha, "packed_path": str(source),
        }],
    }


def _enum_text(value: Any) -> str:
    """Normalize enum-like third-party labels without depending on their classes."""
    text = str(getattr(value, "value", value) or "").strip().casefold()
    return text.rsplit(".", 1)[-1].replace("-", "_").replace(" ", "_")


def _object_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _reference_id(value: Any) -> str:
    return str(_object_value(value, "cref", value))


def _bbox_from(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, Mapping)):
        if len(value) < 4:
            raise LiteratureContractError(
                "invalid_parser_bbox", "Parser bounding-box sequence must have four coordinates."
            )
        value = {"x0": value[0], "y0": value[1], "x1": value[2], "y1": value[3]}
    names = (("x0", "y0", "x1", "y1"), ("l", "b", "r", "t"), ("left", "top", "right", "bottom"))
    for fields in names:
        coordinates = [_object_value(value, field) for field in fields]
        if all(item is not None for item in coordinates):
            try:
                x0, y0, x1, y1 = (float(item) for item in coordinates)
            except (TypeError, ValueError) as error:
                raise LiteratureContractError(
                    "invalid_parser_bbox", "Parser bounding-box coordinates must be numeric."
                ) from error
            return {
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "coordinate_space": str(_object_value(value, "coordinate_space", "page_points")),
            }
    raise LiteratureContractError(
        "invalid_parser_bbox", "Parser bounding box is missing a complete coordinate set."
    )


def _provenance(item: Any) -> tuple[int | None, dict[str, Any] | None, float]:
    rows = _object_value(item, "prov", []) or _object_value(item, "provenance", []) or []
    row = rows[0] if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)) and rows else None
    page = _object_value(item, "page") or _object_value(item, "page_no")
    bbox = _object_value(item, "bbox")
    confidence = _object_value(item, "confidence", 1.0)
    if row is not None:
        page = page or _object_value(row, "page_no") or _object_value(row, "page")
        bbox = bbox or _object_value(row, "bbox")
        confidence = _object_value(row, "confidence", confidence)
    try:
        page_value = int(page) if page is not None else None
        confidence_value = max(0.0, min(1.0, float(confidence)))
    except (TypeError, ValueError) as error:
        raise LiteratureContractError(
            "invalid_parser_provenance", "Parser page and confidence fields must be numeric."
        ) from error
    return page_value, _bbox_from(bbox), confidence_value


def _docling_table_cells(raw_cells: Any) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for cell in raw_cells or []:
        cells.append({
            "row": _object_value(cell, "start_row_offset_idx", _object_value(cell, "row", 0)),
            "column": _object_value(cell, "start_col_offset_idx", _object_value(cell, "column", 0)),
            "row_end": _object_value(cell, "end_row_offset_idx"),
            "column_end": _object_value(cell, "end_col_offset_idx"),
            "row_span": _object_value(cell, "row_span"),
            "column_span": _object_value(cell, "col_span", _object_value(cell, "column_span")),
            "is_header": bool(
                _object_value(cell, "column_header", False)
                or _object_value(cell, "row_header", False)
                or _object_value(cell, "row_section", False)
            ),
            "text": str(_object_value(cell, "text", "")),
            "block_refs": [],
        })
    return cells


def _table_grid_text(
    cells: Sequence[Mapping[str, Any]], *, table_id: Any, page: Any,
    row_count: Any, column_count: Any,
) -> str:
    """Serialize structured cells so a table item has retrievable text.

    Empty cells stay empty strings, not invented dashes. Offsets into a later
    canonical document can wrap this same span; this helper does not invent them.
    """
    if not cells:
        return ""
    parsed: list[tuple[int, int, str]] = []
    for cell in cells:
        try:
            row = int(cell.get("row") or 0)
            column = int(cell.get("column") or 0)
        except (TypeError, ValueError):
            continue
        parsed.append((row, column, str(cell.get("text") or "")))
    if not parsed:
        return ""
    try:
        n_rows = int(row_count) if row_count not in (None, "") else 0
        n_cols = int(column_count) if column_count not in (None, "") else 0
    except (TypeError, ValueError):
        n_rows, n_cols = 0, 0
    n_rows = n_rows or (max(row for row, _, _ in parsed) + 1)
    n_cols = n_cols or (max(column for _, column, _ in parsed) + 1)
    grid = [[""] * n_cols for _ in range(n_rows)]
    for row, column, text in parsed:
        if 0 <= row < n_rows and 0 <= column < n_cols:
            grid[row][column] = text
    lines = [f"[TABLE {table_id} page={page}]"]
    lines.extend("| " + " | ".join(row) + " |" for row in grid)
    lines.append("[/TABLE]")
    return "\n".join(lines)


def _docling_bridge(document: Any, *, version: str) -> dict[str, Any]:
    """A DoclingDocument as the items and tables ``_normalize_parser_bridge`` reads."""
    iterate = getattr(document, "iterate_items", None)
    if not callable(iterate):
        raise LiteratureContractError(
            "docling_contract_mismatch", "Docling result has no iterate_items() document interface."
        )
    items: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    for order, pair in enumerate(iterate()):
        item, level = pair if isinstance(pair, tuple) and len(pair) == 2 else (pair, 0)
        label = _enum_text(_object_value(item, "label", item.__class__.__name__))
        page, bbox, confidence = _provenance(item)
        data = _object_value(item, "data")
        raw_cells = _object_value(data, "table_cells", []) if data is not None else []
        if raw_cells or "table" in label:
            captions = _object_value(item, "captions", []) or []
            table_id = _object_value(item, "self_ref") or _object_value(item, "id")
            row_count = _object_value(data, "num_rows")
            column_count = _object_value(data, "num_cols")
            cells = _docling_table_cells(raw_cells)
            tables.append({
                "id": table_id,
                "page": page,
                "caption_id": _reference_id(captions[0]) if captions else None,
                "row_count": row_count,
                "column_count": column_count,
                "cells": cells,
            })
            # A table is an item as well, so that its cells are part of the text that is chunked and searched.
            text = _table_grid_text(
                cells, table_id=table_id, page=page,
                row_count=row_count, column_count=column_count,
            )
            if str(text).strip():
                items.append({
                    "id": table_id, "label": "table", "level": int(level or 0),
                    "order": order, "page": page, "bbox": bbox, "text": text,
                    "confidence": confidence,
                    "caption_ref": (
                        _reference_id(captions[0]) if captions
                        else _object_value(item, "caption_ref")
                    ),
                    "footnote_refs": [
                        _reference_id(value)
                        for value in (_object_value(item, "footnotes", []) or [])
                    ],
                })
            continue
        text = _object_value(item, "text") or _object_value(item, "orig") or ""
        if not str(text).strip():
            continue
        items.append({
            "id": _object_value(item, "self_ref") or _object_value(item, "id"),
            "label": label, "level": int(level or 0), "order": order,
            "page": page, "bbox": bbox, "text": str(text), "confidence": confidence,
            "caption_ref": _object_value(item, "caption_ref"),
            "footnote_refs": [_reference_id(value) for value in (_object_value(item, "footnotes", []) or [])],
        })
    return {
        "backend": "docling", "version": version, "items": items, "tables": tables,
        "quality_flags": [], "fallback_reason": None,
    }


def _run_docling(path: Path) -> dict[str, Any]:
    try:
        module = importlib.import_module("docling.document_converter")
        converter_type = module.DocumentConverter
        version = getattr(importlib.import_module("docling"), "__version__", "unknown")
    except (ImportError, AttributeError) as error:
        raise LiteratureContractError(
            "parser_backend_unavailable",
            f"Docling is unavailable; install docling {_EXPERIMENT_DOCLING_VERSION} before parsing documents.",
            backend="docling",
        ) from error
    try:
        result = converter_type().convert(path)
        bridge = _docling_bridge(result.document, version=str(version))
        if _enum_text(getattr(result, "status", "success")) not in {"success", "partial_success"}:
            raise LiteratureContractError(
                "parser_backend_failed", "Docling returned a non-success conversion status.",
                backend="docling", status=str(getattr(result, "status", "unknown")),
            )
        if _enum_text(getattr(result, "status", "success")) == "partial_success":
            bridge["quality_flags"] = ["truncated"]
        return bridge
    except LiteratureContractError:
        raise
    except Exception as error:  # backend failures vary by document and Docling release
        raise LiteratureContractError(
            "parser_backend_failed", "Docling could not parse the acquired artifact.",
            backend="docling", error_type=type(error).__name__,
        ) from error


def _pypdf_bridge(path: Path, fallback_reason: str) -> dict[str, Any]:
    try:
        import pypdf
        from pypdf import PdfReader
    except ImportError as error:
        raise LiteratureContractError(
            "parser_backend_unavailable", "The typed pypdf fallback is unavailable.",
            backend="pypdf", fallback_reason=fallback_reason,
        ) from error
    try:
        reader = PdfReader(str(path))
        items = []
        for page_number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            for paragraph in (part for part in re.split(r"\n\s*\n|(?<=\.)\s*\n", text) if part.strip()):
                items.append({
                    "id": f"PDF-P{page_number:04d}-B{len(items) + 1:05d}", "label": "text",
                    "order": len(items), "page": page_number, "text": " ".join(paragraph.split()),
                    "confidence": 0.75,
                })
        if not items:
            raise LiteratureContractError(
                "parser_backend_failed", "pypdf extracted no text from the PDF.",
                backend="pypdf", fallback_reason=fallback_reason,
            )
        return {
            "backend": "pypdf", "version": getattr(pypdf, "__version__", "unknown"),
            "items": items, "tables": [], "quality_flags": ["layout_degraded"],
            "fallback_reason": fallback_reason,
        }
    except Exception as error:
        if isinstance(error, LiteratureContractError):
            raise
        raise LiteratureContractError(
            "parser_backend_failed", "pypdf could not parse the acquired PDF.",
            backend="pypdf", error_type=type(error).__name__, fallback_reason=fallback_reason,
        ) from error


def _source_artifact(acquisition: Mapping[str, Any]) -> Mapping[str, Any]:
    document = acquisition.get("document") or {}
    source_sha = document.get("content_sha256")
    artifacts = list(acquisition.get("artifacts") or [])
    matches = [item for item in artifacts if item.get("sha256") == source_sha]
    if len(matches) != 1:
        raise LiteratureContractError(
            "source_artifact_ambiguous",
            "AcquireEnvelope must contain exactly one artifact matching document.content_sha256.",
            source_sha256=source_sha, match_count=len(matches),
        )
    return matches[0]


def _parsed_blocks(document: Mapping[str, Any], items: Iterable[Any]) -> list[dict[str, Any]]:
    """The parser's items in reading order, each with the headings it stands under."""
    headings: list[str] = []
    blocks: list[dict[str, Any]] = []
    block_ids: set[str] = set()
    for raw in sorted(items, key=lambda item: (
        int(_object_value(item, "order", 0)), str(_object_value(item, "id", "")),
    )):
        label = _enum_text(_object_value(raw, "label", "other"))
        kind = _DOCLING_BLOCK_KINDS.get(label, label if label in _PARSED_BLOCK_KINDS else "other")
        text = str(_object_value(raw, "text", ""))
        if not text.strip():
            continue
        supplied_path = list(_object_value(raw, "section_path", []) or [])
        if document.get("document_kind") == "patent" and any(
            part.casefold().startswith("claim") for part in supplied_path
        ):
            kind = "claim"
        level = max(1, int(_object_value(raw, "level", 1) or 1))
        if kind == "heading":
            headings = headings[:level - 1] + [text.strip()]
        block_id = str(_object_value(raw, "id") or f"{document.get('document_id')}-B{len(blocks) + 1:05d}")
        if block_id in block_ids:
            raise LiteratureContractError(
                "duplicate_parser_block_id", "Parser emitted a duplicate block identifier.",
                block_id=block_id,
            )
        page, bbox, confidence = _provenance(raw)
        block_ids.add(block_id)
        blocks.append({
            "block_id": block_id, "kind": kind, "reading_order": len(blocks),
            "page": page, "bbox": bbox, "section_path": supplied_path or list(headings),
            "text": text, "confidence": confidence,
            "caption_ref": _object_value(raw, "caption_ref"),
            "footnote_refs": list(_object_value(raw, "footnote_refs", []) or []),
            # Whether section_path came from the parser or from the headings above can only be told here.
            _HEADING_FILL_KEY: "parser_supplied" if supplied_path else "inherited_from_stack",
        })
    return blocks


def _parsed_cell(raw: Any, block_ids: set[str]) -> dict[str, Any]:
    try:
        row = int(_object_value(raw, "row", 0))
        column = int(_object_value(raw, "column", 0))
        row_end = _object_value(raw, "row_end")
        column_end = _object_value(raw, "column_end")
        row_span = int(_object_value(raw, "row_span") or (int(row_end) - row if row_end is not None else 1))
        column_span = int(
            _object_value(raw, "column_span") or (int(column_end) - column if column_end is not None else 1)
        )
    except (TypeError, ValueError) as error:
        raise LiteratureContractError(
            "invalid_table_cell_coordinates", "Table-cell coordinates and spans must be integers."
        ) from error
    if min(row, column) < 0 or min(row_span, column_span) < 1:
        raise LiteratureContractError(
            "invalid_table_cell_coordinates", "Table-cell coordinates and spans are out of bounds."
        )
    refs = list(_object_value(raw, "block_refs", []) or [])
    if not set(refs) <= block_ids:
        raise LiteratureContractError(
            "unknown_table_block_reference", "Table cell references an unknown parsed block.",
            block_refs=refs,
        )
    return {
        "row": row, "column": column, "row_span": row_span, "column_span": column_span,
        "is_header": bool(_object_value(raw, "is_header", False)),
        "text": str(_object_value(raw, "text", "")), "block_refs": refs,
    }


def _parsed_table(raw: Any, table_id: str, block_ids: set[str]) -> dict[str, Any]:
    """One table; ``grid_complete`` says whether its cells fill its rows and columns exactly."""
    cells = [_parsed_cell(cell, block_ids) for cell in _object_value(raw, "cells", []) or []]
    if not cells:
        raise LiteratureContractError(
            "empty_parsed_table", "A parsed table must contain at least one cell.", table_id=table_id,
        )
    row_count = int(_object_value(raw, "row_count") or max(cell["row"] + cell["row_span"] for cell in cells))
    column_count = int(
        _object_value(raw, "column_count") or max(cell["column"] + cell["column_span"] for cell in cells)
    )
    occupied = {
        (row, column)
        for cell in cells
        for row in range(cell["row"], cell["row"] + cell["row_span"])
        for column in range(cell["column"], cell["column"] + cell["column_span"])
    }
    caption_id = _object_value(raw, "caption_id")
    if caption_id is not None and caption_id not in block_ids:
        raise LiteratureContractError(
            "unknown_table_caption_reference", "Parsed table references an unknown caption block.",
            caption_block_id=caption_id,
        )
    return {
        "table_id": table_id, "page": _object_value(raw, "page"),
        "caption_block_id": caption_id, "row_count": row_count,
        "column_count": column_count, "cells": cells,
        "grid_complete": len(occupied) == row_count * column_count and all(
            row < row_count and column < column_count for row, column in occupied
        ),
    }


def _normalize_parser_bridge(
    acquisition: Mapping[str, Any], bridge: Mapping[str, Any], *, parsed_at: str | None,
) -> dict[str, Any]:
    """The parsed document: a parser's blocks and tables, checked and in one shape whichever parser read the file."""
    document = acquisition.get("document") or {}
    library_id, document_id = acquisition.get("library_id"), document.get("document_id")
    if acquisition.get("schema") != "dissolve.acquire.v1" or not library_id or not document_id:
        raise LiteratureContractError(
            "invalid_acquire_envelope", "Structure parsing requires a scoped AcquireEnvelope."
        )
    if document.get("library_id") != library_id:
        raise LiteratureContractError(
            "library_scope_mismatch", "AcquireEnvelope and document library_id values must match."
        )
    source = _source_artifact(acquisition)
    backend = str(bridge.get("backend") or "").casefold()
    if backend not in {"docling", "pypdf"}:
        raise LiteratureContractError(
            "unknown_parser_backend", "Parser bridge backend must be docling or pypdf.", backend=backend,
        )
    fallback_reason = bridge.get("fallback_reason")
    if backend == "docling" and fallback_reason:
        raise LiteratureContractError(
            "parser_identity_lie",
            "A Docling parse cannot carry a fallback_reason; that is a fallback labeled as Docling.",
            fallback_reason=str(fallback_reason),
        )
    if backend == "pypdf" and not fallback_reason:
        raise LiteratureContractError(
            "undisclosed_parser_fallback",
            "Fallback parser output requires a non-empty fallback_reason."
        )
    quality_flags = {str(item) for item in bridge.get("quality_flags") or []}
    unknown_flags = quality_flags - _PARSE_QUALITY_FLAGS
    if unknown_flags:
        raise LiteratureContractError(
            "unknown_parse_quality_flag", "Parser emitted unsupported quality flags.",
            quality_flags=sorted(unknown_flags),
        )

    blocks = _parsed_blocks(document, bridge.get("items") or [])
    block_ids = {block["block_id"] for block in blocks}
    tables: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(bridge.get("tables") or [], 1):
        table_id = str(_object_value(raw, "id") or f"{document_id}-T{index:05d}")
        if table_id in tables:
            raise LiteratureContractError(
                "duplicate_parser_table_id", "Parser emitted a duplicate table identifier.",
                table_id=table_id,
            )
        tables[table_id] = _parsed_table(raw, table_id, block_ids)
        if not tables[table_id]["grid_complete"]:
            quality_flags.add("table_grid_incomplete")

    attachments = [
        dict(item) for item in acquisition.get("artifacts") or []
        if item.get("artifact_id") != source.get("artifact_id")
    ]
    return {
        "schema": _PARSED_DOCUMENT_SCHEMA, "library_id": library_id,
        "document_id": document_id, "source_sha256": source["sha256"],
        "parser_backend": backend, "parser_version": str(bridge.get("version") or "unknown"),
        "fallback_reason": str(fallback_reason) if fallback_reason else None,
        "blocks": blocks, "tables": list(tables.values()), "attachments": attachments,
        "quality_flags": sorted(quality_flags),
        "parsed_at": parsed_at or str(bridge.get("parsed_at") or _now()),
    }


def _experiment_source_path(
    acquisition: Mapping[str, Any], *, asset_root: str | Path | None,
) -> Path:
    source = _source_artifact(acquisition)
    path = Path(str(source.get("packed_path") or ""))
    if not path.is_absolute():
        path = Path(asset_root or ".").resolve() / path
    if not path.is_file():
        raise LiteratureContractError(
            "parser_source_missing", "The acquired content artifact is not present on disk.",
            artifact_id=source.get("artifact_id"), packed_path=str(path),
        )
    return path


def parse_experiment_document(
    acquisition: Mapping[str, Any],
    *,
    backend: str,
    parsed_at: str | None = None,
    asset_root: str | Path | None = None,
) -> dict[str, Any]:
    """Parse one acquired document with the parser that ``backend`` names, ``docling`` or ``pypdf``.

    There is no default and no fallback: a Docling failure raises and never reaches pypdf. A pypdf parse carries
    ``fallback_reason=explicit_control_arm``, so that it cannot pass for a Docling one.
    """
    requested = str(backend or "").casefold()
    if requested not in _EXPERIMENT_PARSE_BACKENDS:
        raise LiteratureContractError(
            "unknown_experiment_backend",
            "Experiment parses name backend='docling' or backend='pypdf'.",
            backend=requested,
        )
    path = _experiment_source_path(acquisition, asset_root=asset_root)
    if requested == "docling":
        try:
            version = str(importlib.import_module("docling").__version__)
        except (ImportError, AttributeError) as error:
            raise LiteratureContractError(
                "parser_backend_unavailable",
                f"Docling is unavailable; install docling {_EXPERIMENT_DOCLING_VERSION} before parsing documents.",
                backend="docling",
            ) from error
        if version != _EXPERIMENT_DOCLING_VERSION:
            raise LiteratureContractError(
                "parser_version_mismatch",
                "Experiment Docling parses require exactly version 2.121.0.",
                backend="docling", parser_version=version,
                required=_EXPERIMENT_DOCLING_VERSION,
            )
        bridge = _run_docling(path)
    else:
        bridge = _pypdf_bridge(path, "explicit_control_arm")
    produced = str(bridge.get("backend") or "").casefold()
    if produced != requested:
        raise LiteratureContractError(
            "parser_identity_lie",
            "Experiment parse backend must match the named backend argument.",
            requested=requested, produced=produced,
        )
    return _normalize_parser_bridge(acquisition, bridge, parsed_at=parsed_at)


def _repair_text(text: str) -> str:
    """The repairs named in _TEXT_REPAIRS, in that order, once."""
    repaired = str(text).replace("\u25e6", "\u00b0").replace("\u00ad", "")
    repaired = _SPLIT_ACUTE_RE.sub(lambda match: match.group(1) + "\u0301", repaired)
    repaired = unicodedata.normalize("NFC", repaired)
    return _DEGREE_C_WS_RE.sub("\u00b0C", repaired)


def _json_safe(value: Any) -> bool:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, list):
        return all(_json_safe(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _json_safe(item) for key, item in value.items())
    return False


def _canonical_kind(kind: Any) -> str:
    label = str(kind or "other")
    if label in _CANONICAL_STORED_KINDS:
        return label
    return "other"


def _copy_parser_block_fields(block: Mapping[str, Any]) -> dict[str, Any]:
    """The parser's fields of ``block`` that JSON can hold, without those the canonical document sets itself."""
    copied: dict[str, Any] = {}
    for key, value in block.items():
        if key in _CANONICAL_DROP_KEYS:
            continue
        if _json_safe(value):
            copied[key] = copy.deepcopy(value)
    copied.setdefault("bbox", None)
    copied.setdefault("confidence", None)
    copied.setdefault("footnote_refs", [])
    return copied


def build_canonical_document(
    parsed: Mapping[str, Any],
    *,
    parse_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The canonical document of one paper: its repaired text, and each block and table with its place in that text.

    Every block and cell is repaired first; ``char_start`` and ``char_end`` count in the repaired text, whose blocks are
    joined with ``\\n\\n``.
    """
    if not isinstance(parsed, Mapping):
        raise LiteratureContractError(
            "invalid_parsed_document", "Canonical build requires a parsed document mapping.",
        )
    metrics = dict(parse_metrics or parsed.get("parse_metrics") or {})
    if "wall_s" not in metrics or "peak_rss_bytes" not in metrics:
        raise LiteratureContractError(
            "missing_parse_metrics",
            "Canonical envelope requires parse_metrics.wall_s and parse_metrics.peak_rss_bytes.",
        )

    tables = [copy.deepcopy(table) for table in (parsed.get("tables") or [])]
    table_by_id: dict[str, dict[str, Any]] = {}
    for table in tables:
        table_id = str(table.get("table_id") or "")
        if not table_id:
            raise LiteratureContractError(
                "missing_table_id", "A parsed table must carry table_id.",
            )
        for cell in table.get("cells") or []:
            cell["text"] = _repair_text(str(cell.get("text") or ""))
        table_by_id[table_id] = table

    blocks: list[dict[str, Any]] = []
    table_spans: dict[str, tuple[int, int]] = {}
    cursor = 0
    for raw_block in parsed.get("blocks") or []:
        if raw_block.get(_HEADING_FILL_KEY) not in {"parser_supplied", "inherited_from_stack"}:
            raise LiteratureContractError(
                "missing_heading_fill_stamp",
                "Canonical build requires heading origin stamped at fill time.",
                block_id=raw_block.get("block_id"),
            )
        kind = _canonical_kind(raw_block.get("kind"))
        block_id = str(raw_block.get("block_id") or "")
        text = str(raw_block.get("text") or "")
        if kind == "table" and block_id in table_by_id:
            table = table_by_id[block_id]
            text = _table_grid_text(
                table.get("cells") or [], table_id=table.get("table_id"), page=table.get("page"),
                row_count=table.get("row_count"), column_count=table.get("column_count"),
            )
        text = _repair_text(text)
        if not text.strip():
            continue
        char_start = cursor + 2 if blocks else 0  # after the "\n\n" between blocks
        cursor = char_start + len(text)
        blocks.append({
            **_copy_parser_block_fields(raw_block),
            "kind": kind,
            "text": text,
            "char_start": char_start,
            "char_end": cursor,
            "nearest_preceding_heading": list(raw_block.get("section_path") or []),
            "nearest_preceding_heading_origin": raw_block[_HEADING_FILL_KEY],
            "caption_ref_origin": "bound" if raw_block.get("caption_ref") not in (None, "") else "unbound",
        })
        if kind == "table":
            table_spans[block_id] = (char_start, cursor)

    for table in tables:
        table_id = str(table["table_id"])
        if table_id not in table_spans:
            raise LiteratureContractError(
                "table_block_missing",
                "Every tables[] row must have exactly one kind=table block with the same id.",
                table_id=table_id,
            )
        table["char_start"], table["char_end"] = table_spans[table_id]

    pages = [item.get("page") for item in (*blocks, *tables)]
    return {
        "schema": _CANONICAL_DOCUMENT_SCHEMA,
        "source_pdf_sha256": str(parsed.get("source_sha256") or ""),
        "parser_backend": parsed.get("parser_backend"),
        "parser_version": parsed.get("parser_version"),
        "fallback_reason": parsed.get("fallback_reason"),
        "quality_flags": list(parsed.get("quality_flags") or []),
        "pages": max([0, *(page for page in pages if isinstance(page, int))]),
        "canonical_text": "\n\n".join(block["text"] for block in blocks),
        "blocks": blocks,
        "tables": tables,
        "attachments": [],
        "parse_metrics": {
            "wall_s": metrics["wall_s"],
            "peak_rss_bytes": metrics["peak_rss_bytes"],
        },
        "parsed_at": parsed.get("parsed_at") or _now(),
        "normalization": {
            "applied_during_build": True,
            "rules": list(_TEXT_REPAIRS),
            "post_pass": False,
        },
    }


def _chunk_header(heading: Sequence[str] | None) -> str:
    return " > ".join(str(part) for part in (heading or []) if str(part).strip())


def _join_match_parts(*parts: Any) -> str:
    return "\n".join(str(part) for part in parts if part and str(part).strip())


def _is_footnote_marker(text: str) -> bool:
    return bool(_FOOTNOTE_MARKER_RE.match(str(text or "").strip()))


def _caption_needs_continuation(text: str) -> bool:
    """True for a bare `Table N`, a cut-off label, or a caption that does not end as a sentence."""
    stripped = " ".join(str(text or "").split())
    if not stripped:
        return True
    if re.fullmatch(r"Table\s+\d+[.:]?", stripped, flags=re.IGNORECASE):
        return True
    match = re.match(r"^Table\s+\d+\b(.*)$", stripped, flags=re.IGNORECASE)
    if match is not None and len(match.group(1).strip()) < 24:
        return True
    return stripped[-1] not in ".!?"


def rebound_blocks_for_table(
    canonical: Mapping[str, Any], table: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """The blocks that belong to ``table``, in text order: its caption, the rest of a caption the parser cut off, and the
    footnotes that follow. The document itself is not changed."""
    blocks = list(canonical.get("blocks") or [])
    table_id = str(table.get("table_id") or "")
    by_index = {str(block.get("block_id")): i for i, block in enumerate(blocks)}
    idx = by_index.get(table_id)
    associated: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add(block: Mapping[str, Any]) -> None:
        bid = str(block.get("block_id") or "")
        if not bid or bid == table_id or bid in seen:
            return
        if str(block.get("kind") or "") == "table":
            return
        seen.add(bid)
        associated.append(dict(block))

    table_block: Mapping[str, Any] = blocks[idx] if idx is not None else {}
    cap_id = table.get("caption_block_id") or table_block.get("caption_ref")
    caption_text = ""
    if cap_id not in (None, "") and str(cap_id) in by_index:
        cap_block = blocks[by_index[str(cap_id)]]
        add(cap_block)
        caption_text = str(cap_block.get("text") or "")
    for ref in table_block.get("footnote_refs") or []:
        if str(ref) in by_index:
            add(blocks[by_index[str(ref)]])
    unbound = cap_id in (None, "")
    needs = unbound or _caption_needs_continuation(caption_text)
    if idx is not None:
        for prev in range(idx - 1, -1, -1):
            block = blocks[prev]
            kind = str(block.get("kind") or "")
            text = str(block.get("text") or "")
            if kind in {"header", "footer"} or _is_footnote_marker(text):
                continue
            if kind in {"table", "heading", "footnote"}:
                break
            if kind == "caption":
                if _TABLE_LABEL_RE.match(text):
                    add(block)
                    if not caption_text:
                        caption_text = text
                        needs = needs or _caption_needs_continuation(text)
                break
            if kind == "paragraph" and needs:
                add(block)
                continue
            break
        for nxt in range(idx + 1, len(blocks)):
            block = blocks[nxt]
            kind = str(block.get("kind") or "")
            text = str(block.get("text") or "")
            if kind in {"header", "footer"} or _is_footnote_marker(text):
                continue
            if kind in {"table", "heading"}:
                break
            if kind == "footnote":
                add(block)
                continue
            if kind == "caption" and _TABLE_LABEL_RE.match(text):
                add(block)
                continue
            break
    associated.sort(key=lambda block: (int(block.get("char_start") or 0), str(block.get("block_id") or "")))
    return associated


def rebound_text(body: str, canonical: Mapping[str, Any], table: Mapping[str, Any]) -> str:
    """``body``, the text of ``table``, with the blocks that belong to the table before and after it."""
    before: list[str] = []
    after: list[str] = []
    for block in rebound_blocks_for_table(canonical, table):
        span = _span(block)
        (before if span and span[1] <= int(table["char_start"]) else after).append(str(block.get("text") or ""))
    return _join_match_parts(*before, body, *after)


def _span(block: Mapping[str, Any]) -> tuple[int, int] | tuple[()]:
    """Where ``block`` lies in the canonical text; () for a block that does not say."""
    try:
        return int(block["char_start"]), int(block["char_end"])
    except (KeyError, TypeError, ValueError):
        return ()
