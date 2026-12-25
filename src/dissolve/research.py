"""The five literature tools, and what they search: the served corpus release and the libraries of the user.

This file holds the pins of the corpus and its encoder, the loading and checking of the served release, ingest, the
query encoder, the search itself and the tools. The parts it uses have files of their own: document_parse.py,
literature_sources.py, passage_ranking.py, pair_reranker.py and strict_check.py. corpus.py builds the releases.
"""

from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import math
import os
import re
import statistics
import struct
import sys
import tempfile
import threading
import time
import zlib
from array import array
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Optional, Sequence
from urllib.parse import urlparse
from xml.etree import ElementTree

from .contracts import tool_error, tool_success
from .document_parse import LiteratureContractError, _now, _sha256_file
from .literature_sources import (
    ResearchNetworkError, _clean, _in_years, _request_bytes, _search_arxiv, _search_google_patents,
    _search_google_scholar, _search_patentsview, _search_wos,
)
from .pair_reranker import (
    PAIR_RERANK_MODE, PAIR_RERANKER_ID, PAIR_RERANKER_REVISION, WINDOW, pair_rerank_enabled, reorder_window,
)
from .passage_ranking import (
    _HYBRID_DENSE_WEIGHT, _HYBRID_SPARSE_WEIGHT, Candidate, _abstention_floor, _boosted_ranking, _match_words,
    _RankedCandidates, _tokens, _zscore_ranking, coverage_star, fuse_rrf60,
)
from .strict_check import STRICT_DEPTHS, _strictly_verified

_INDEX_SCHEMA = "dissolve.literature-index.v1"
_MAX_DOCUMENTS = 40
_SUPPORTED_SCHOLAR = {"arxiv", "google_scholar", "web_of_science"}
_SUPPORTED_PATENTS = {"google_patents", "patentsview"}
_INGEST_SUFFIXES = frozenset({".pdf", ".html", ".htm", ".xhtml", ".md", ".markdown", ".txt", ".json"})
_REFUSE_RULE_SPARSE_GATED = "sparse_gated"
_PRODUCT_KNOWLEDGEBASE = "t5-indexed-unsealed"
_ENV_BGE10_MANIFEST = "DISSOLVE_BGE10_MANIFEST"
_ENV_CORPUS_DIR = "DISSOLVE_CORPUS_DIR"
#: DISSOLVE_LITERATURE_GATE=on refuses a query whose words the corpus covers too little (the release's abstention
#: floor). It is off by default: it turned away far more questions the corpus answers than questions it does not, and a
#: model that is told ANSWER_RULE declines the latter itself.
_ENV_LITERATURE_GATE = "DISSOLVE_LITERATURE_GATE"
ANSWER_RULE = (
    "Answer only from these passages. If they do not establish every element the question asks for, say that the "
    "corpus passages do not support an answer, and do not answer from general knowledge."
)
#: The release the package ships: 89 papers, 4,432 T5 chunks, BGE-base vectors.
_SHIPPED_CORPUS_DIR = Path(__file__).resolve().parent / "data" / "corpus"
_RELEASE_MANIFEST = "manifest.json"
#: Titles, authors and DOIs of a release's papers; corpus_papers.py writes it.
_PAPERS_FILE = "papers.json"
_PAPERS_SCHEMA = "dissolve.corpus-papers.v1"
_BGE_MODEL_ID = "BAAI/bge-base-en-v1.5"
_BGE_DIM = 768
_BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_BGE_PASSAGE_INSTRUCTION = ""
_BGE_ENCODER_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
#: What an index and its manifest record about their vectors.
_BGE_RECIPE = {
    "model": _BGE_MODEL_ID, "dim": _BGE_DIM, "query_instruction": _BGE_QUERY_INSTRUCTION,
    "passage_instruction": _BGE_PASSAGE_INSTRUCTION, "encoder_revision": _BGE_ENCODER_REVISION,
}
_BGE_UNIT_NORM_TOLERANCE = 1e-5


def _items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = [value]
        value = parsed
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _table(headers: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    if not rows:
        return ""
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def _save_pdfs(rows: list[dict[str, Any]], knowledgebase: str, max_save: int, kind: str) -> dict[str, Any]:
    """Ingest the PDFs of the first search results that have one, at most five; a failure is reported, not raised."""
    urls = [row["pdf_url"] for row in rows if row.get("pdf_url")][:max(1, min(max_save, 5))]
    failure = f"No downloadable {kind} was returned."
    if urls:
        try:
            return _ingest_inputs([], urls, knowledgebase, len(urls), {row.get("pdf_url"): row for row in rows})
        except (OSError, ValueError, RuntimeError) as error:
            failure = str(error)[:200]
    return {"documents_added": 0, "chunks_added": 0, "failures": [failure]}


def search_scholarly_literature(
    query: str,
    sources: Optional[list[str]] = None,
    max_results: int = 6,
    year_low: Optional[int] = None,
    year_high: Optional[int] = None,
    save_to_corpus: bool = False,
    knowledgebase: str = "user-library",
    max_save: int = 2,
) -> str:
    """Search arXiv, Google Scholar, and/or Web of Science with bounded metadata."""
    tool = "search_scholarly_literature"
    if not str(query or "").strip():
        return tool_error(tool, "Search query cannot be empty.", error_code="empty_query")
    requested = [item.casefold() for item in (_items(sources) or ["arxiv"])]
    if "all" in requested:
        requested = ["arxiv", "google_scholar", "web_of_science"]
    unknown = sorted(set(requested) - _SUPPORTED_SCHOLAR)
    if unknown:
        return tool_error(tool, f"Unknown scholarly source(s): {', '.join(unknown)}.", error_code="unknown_source")
    limit = max(1, min(int(max_results), 10))
    found: list[list[dict[str, Any]]] = []
    completed: list[str] = []
    unavailable: list[dict[str, str]] = []
    clients = {
        "arxiv": lambda: _search_arxiv(query, limit, year_low, year_high),
        "google_scholar": lambda: _search_google_scholar(query, limit, year_low, year_high),
        "web_of_science": lambda: _search_wos(query, limit, year_low, year_high),
    }
    for source in dict.fromkeys(requested):
        try:
            found.append([row for row in clients[source]() if _in_years(row, year_low, year_high)])
            completed.append(source)
        except KeyError as error:
            unavailable.append({"source": source, "reason": "missing_credentials", "required_env": str(error).strip("'")})
        except (ResearchNetworkError, ElementTree.ParseError) as error:
            unavailable.append({"source": source, "reason": "request_failed", "message": str(error)})
    deduplicated: list[dict[str, Any]] = []
    seen: set[str] = set()
    # The sources take turns, best result first, so that the cut to ``limit`` leaves room for each of them.
    for row in (row for turn in zip_longest(*found) for row in turn if row is not None):
        key = str(row.get("doi") or row.get("url") or row.get("title")).casefold()
        if key and key not in seen:
            seen.add(key)
            deduplicated.append(row)
    deduplicated = deduplicated[:limit]
    for index, row in enumerate(deduplicated, 1):
        row["citation_id"] = f"C{index}"
    save_result = _save_pdfs(deduplicated, knowledgebase, max_save, "PDF") if save_to_corpus else None
    if not completed and not deduplicated:
        return tool_error(
            tool, "No requested scholarly source was available.", error_code="research_sources_unavailable",
            sources_requested=requested, sources_unavailable=unavailable,
        )
    return tool_success(
        tool,
        display=_table(("Citation", "Year", "Source", "Title"), [
            (row["citation_id"], row.get("year") or "—", row["source"], row["title"])
            for row in deduplicated
        ]),
        analysis_type="scholarly_search", query=query, sources_requested=requested,
        sources_completed=completed, sources_unavailable=unavailable,
        result_count=len(deduplicated), results=deduplicated,
        evidence_scope="provider_metadata_and_available_abstracts",
        fetched_at=_now(), save_requested=bool(save_to_corpus), save_result=save_result,
        warnings=[
            "Search metadata and abstracts do not establish full experimental conditions; inspect the cited full text before lab use.",
            "Results are not attached automatically to thermodynamic calculations or plots.",
        ],
    )


def search_patent_literature(
    query: str = "",
    source: Literal["google_patents", "patentsview"] = "google_patents",
    patent_number: Optional[str] = None,
    max_results: int = 6,
    after: Optional[str] = None,
    before: Optional[str] = None,
    assignee: Optional[str] = None,
    save_to_corpus: bool = False,
    knowledgebase: str = "user-library",
    max_save: int = 2,
) -> str:
    """Search patents or retrieve a known patent through one explicit source."""
    tool = "search_patent_literature"
    source = str(source or "").casefold()
    if source not in _SUPPORTED_PATENTS:
        return tool_error(tool, f"Unknown patent source: {source}.", error_code="unknown_source")
    search_query = str(patent_number or query or "").strip()
    if not search_query:
        return tool_error(tool, "Patent query or patent_number is required.", error_code="empty_query")
    limit = max(1, min(int(max_results), 10))
    try:
        if source == "google_patents":
            rows = _search_google_patents(search_query, limit, after, before, assignee)
        else:
            rows = _search_patentsview(query or search_query, limit, after, before, assignee, patent_number)
    except KeyError as error:
        return tool_error(
            tool, f"{source} requires {str(error).strip(chr(39))}.", error_code="missing_credentials",
            source=source, required_env=str(error).strip("'"),
        )
    except ResearchNetworkError as error:
        return tool_error(tool, str(error), error_code="research_request_failed", source=source)
    for index, row in enumerate(rows, 1):
        row["citation_id"] = f"C{index}"
    save_result = _save_pdfs(rows, knowledgebase, max_save, "patent PDF") if save_to_corpus else None
    return tool_success(
        tool,
        display=_table(("Citation", "Patent", "Year", "Assignee", "Title"), [
            (row["citation_id"], row.get("patent_id") or "—", row.get("year") or "—", row.get("assignee") or "—", row["title"])
            for row in rows
        ]),
        analysis_type="patent_search", query=search_query, source=source,
        patent_number=patent_number, result_count=len(rows), results=rows,
        evidence_scope="provider_metadata_and_available_abstracts",
        fetched_at=_now(), save_requested=bool(save_to_corpus), save_result=save_result,
        warnings=[
            "Patent metadata and abstracts are not a claim-construction or freedom-to-operate analysis.",
            "Inspect the full patent and legal status before drawing process or legal conclusions.",
        ],
    )


def _research_root() -> Path:
    return Path(os.getenv("DISSOLVE_RESEARCH_HOME", "~/.dissolve/research")).expanduser().resolve()


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", str(value or "").casefold()).strip("-.")
    if not slug or slug in {".", ".."}:
        raise ValueError("knowledgebase must contain letters or numbers")
    return slug[:80]


def _corpus_dir() -> Path:
    """The working corpus release (manifest.json and index.json.gz); ingest grows it."""
    return Path(os.getenv(_ENV_CORPUS_DIR, "~/.dissolve/corpus")).expanduser()


def _index_path(knowledgebase: str) -> Path:
    return _research_root() / f"{_slug(knowledgebase)}.json.gz"


def _empty_index(knowledgebase: str) -> dict[str, Any]:
    return {"schema": _INDEX_SCHEMA, "knowledgebase": _slug(knowledgebase), "documents": [], "chunks": [], "dense": None}


def _is_product_knowledgebase(knowledgebase: str) -> bool:
    return _slug(knowledgebase) == _PRODUCT_KNOWLEDGEBASE


def _sums_in_order(products: Any) -> Any:
    """The sum of each row, added strictly left to right as Python's sum() adds it: numpy's own sum and dot product
    group the terms, which can change the last digit."""
    import numpy
    return numpy.add.accumulate(products, axis=1)[:, -1]


def _row_blocks(rows: Sequence[Sequence[float]], size: int = 512) -> Iterator[Any]:
    """``rows`` as matrices of at most ``size`` rows, so that working on all of them never needs a second full copy."""
    import numpy
    for start in range(0, len(rows), size):
        yield numpy.array(rows[start:start + size], dtype=float)


def _unit_vectors(vectors: Any, count: int) -> list[array] | None:
    """``vectors`` as rows of doubles, or None unless they are ``count`` rows of _BGE_DIM finite numbers, none of them
    a boolean, and each row has length 1 within the tolerance."""
    import numpy
    if not isinstance(vectors, list) or len(vectors) != count:
        return None
    rows: list[array] = []
    for row in vectors:
        if not isinstance(row, (list, tuple)) or len(row) != _BGE_DIM:
            return None
        if any(kind is bool or not issubclass(kind, (int, float)) for kind in set(map(type, row))):
            return None
        try:
            rows.append(array("d", row))
        except OverflowError:  # an integer beyond the largest double
            return None
    with numpy.errstate(over="ignore"):
        for block in _row_blocks(rows):
            lengths = numpy.sqrt(_sums_in_order(block * block))
            if not (abs(lengths - 1.0) <= _BGE_UNIT_NORM_TOLERANCE).all():  # false for NaN and infinity as well
                return None
    return rows


def _resolve_against(base: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _declared_bge10_manifest_path() -> Path | None:
    """The BGE10 release to serve: DISSOLVE_BGE10_MANIFEST if set (a blank value is missing), else the
    working release in DISSOLVE_CORPUS_DIR, else the release the package ships."""
    raw = os.getenv(_ENV_BGE10_MANIFEST)
    if raw is not None:
        return Path(raw.strip()).expanduser() if raw.strip() else None
    working = _corpus_dir() / _RELEASE_MANIFEST
    return working if working.is_file() else _SHIPPED_CORPUS_DIR / _RELEASE_MANIFEST


def _declared_bge10_index_path() -> Path | None:
    """The index that the manifest to serve names, if there is one that can be read."""
    manifest_path = _declared_bge10_manifest_path()
    if manifest_path is None:
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    raw_path = manifest.get("index_path") if isinstance(manifest, dict) else None
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    return _resolve_against(manifest_path.parent, raw_path)


def _is_bge_recipe(dense: Any) -> bool:
    """True when ``dense``, the block of an index or a manifest, records the pinned BGE recipe."""
    return isinstance(dense, Mapping) and {key: dense.get(key) for key in _BGE_RECIPE} == _BGE_RECIPE


def _need(condition: Any, code: str, message: str) -> None:
    if not condition:
        raise LiteratureContractError(code, message)


def _load_bge10_manifest() -> tuple[Path, dict[str, Any]]:
    path = _declared_bge10_manifest_path()
    _need(path is not None and path.is_file(), "bge10_manifest_missing", "BGE serving manifest is missing.")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise LiteratureContractError("bge10_manifest_malformed", "BGE serving manifest is malformed.") from error
    except (OSError, UnicodeDecodeError) as error:
        raise LiteratureContractError("bge10_manifest_unreadable", "BGE serving manifest is unreadable.") from error
    _need(isinstance(manifest, dict), "bge10_manifest_invalid", "BGE serving manifest is not an object.")
    return path, manifest


def _check_bge10_manifest(manifest: Mapping[str, Any]) -> None:
    """Refuse a manifest that does not name the product corpus, the pinned recipe and a finite floor."""
    name = manifest.get("knowledgebase")
    try:
        product = isinstance(name, str) and _is_product_knowledgebase(name)
    except ValueError:  # a name without letters or numbers
        product = False
    _need(product, "bge10_index_knowledgebase", "BGE serving knowledgebase is mismatched.")
    _need(_is_bge_recipe(manifest.get("dense")), "bge10_recipe_mismatch", "BGE serving recipe is incompatible.")
    _need("abstention" in manifest, "bge10_abstention_missing", "BGE serving abstention floor is missing.")
    abstention = manifest["abstention"]
    _need(isinstance(abstention, Mapping) and "floor" in abstention,
          "canonical_abstention_invalid", "Canonical abstention block is invalid.")
    floor = abstention["floor"]
    finite = type(floor) in (int, float) and abs(floor) <= sys.float_info.max  # false for NaN as well
    _need(finite, "canonical_abstention_floor_invalid", "Canonical abstention floor is invalid.")


def _parse_served_index(raw: bytes) -> Any:
    try:
        return json.loads(gzip.decompress(raw).decode("utf-8"))
    except (json.JSONDecodeError, gzip.BadGzipFile, zlib.error) as error:
        raise LiteratureContractError("bge10_index_malformed", "BGE serving index is malformed.") from error
    except (OSError, UnicodeDecodeError, EOFError) as error:
        raise LiteratureContractError("bge10_index_unreadable", "BGE serving index is unreadable.") from error


def _served_index(payload: Any, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The index as it is served, refused unless it is the one that ``manifest`` describes."""
    _need(isinstance(payload, dict), "bge10_index_invalid", "BGE serving index is not an object.")
    _need(payload.get("schema") == _INDEX_SCHEMA, "bge10_index_schema", "BGE serving index schema is incompatible.")
    _need(payload.get("knowledgebase") == _PRODUCT_KNOWLEDGEBASE,
          "bge10_index_knowledgebase", "BGE serving knowledgebase is mismatched.")
    dense = payload.get("dense")
    _need(_is_bge_recipe(dense), "bge10_recipe_mismatch", "BGE serving recipe is incompatible.")
    chunk_ids = [str(chunk.get("chunk_id") or "") for chunk in payload.get("chunks") or []]
    recorded = (dense.get("chunk_ids"), manifest["dense"].get("chunk_ids"))
    _need(all(isinstance(ids, list) and [str(item) for item in ids] == chunk_ids for ids in recorded)
          and len(set(chunk_ids)) == len(chunk_ids),
          "bge10_chunk_membership", "BGE serving chunk membership is incompatible.")
    rows = _unit_vectors(dense.get("vectors"), len(chunk_ids))
    _need(rows is not None and "" not in chunk_ids, "dense_union_incompatible", "Dense union members are incompatible.")
    # The same doubles in 8 bytes each, not a Python float object each: about 80 MB less for the 89-paper release.
    return dict(payload, abstention=dict(manifest["abstention"]), dense=dict(dense, vectors=rows))


#: The served index this process has read and validated, under the manifest and index digest it came from.
_SERVED_INDEX: dict[tuple[str, str, str], dict[str, Any]] = {}


def _load_bge10_product_index() -> dict[str, Any]:
    """The served index. The manifest is checked and the index file hashed on every call (10 ms), so a changed or
    damaged release is refused; an index already parsed and validated from those same bytes is not parsed again
    (0.38 s, and a second copy in memory). The returned index is shared: never modify it."""
    manifest_path, manifest = _load_bge10_manifest()
    _check_bge10_manifest(manifest)
    raw_path = manifest.get("index_path")
    _need(isinstance(raw_path, str) and raw_path.strip(),
          "bge10_index_path_missing", "BGE serving index path is missing.")
    index_path = _resolve_against(manifest_path.parent, raw_path)
    _need(index_path.is_file(), "bge10_index_missing", "BGE serving index is missing.")
    declared = manifest.get("gzip_sha256")
    declared = declared.strip().casefold() if isinstance(declared, str) else ""
    _need(re.fullmatch("[0-9a-f]{64}", declared), "bge10_index_digest", "BGE serving index digest is invalid.")
    try:
        raw = index_path.read_bytes()
    except OSError as error:
        raise LiteratureContractError("bge10_index_unreadable", "BGE serving index is unreadable.") from error
    digest = hashlib.sha256(raw).hexdigest()
    _need(digest == declared, "bge10_index_digest", "BGE serving index digest is invalid.")
    manifest_digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()
    served = (str(manifest_path), manifest_digest, digest)
    index = _SERVED_INDEX.get(served)
    if index is None:
        index = _served_index(_parse_served_index(raw), manifest)
        _SERVED_INDEX.clear()  # one served release at a time
        _SERVED_INDEX[served] = index
    return index


def _load_index(knowledgebase: str) -> dict[str, Any]:
    """The product knowledgebase is the served release; any other name is a library under DISSOLVE_RESEARCH_HOME."""
    if _is_product_knowledgebase(knowledgebase):
        return _load_bge10_product_index()
    path = _index_path(knowledgebase)
    if not path.exists():
        return _empty_index(knowledgebase)
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema") != _INDEX_SCHEMA or payload.get("knowledgebase") != _slug(knowledgebase):
        raise ValueError("unsupported or mismatched literature index")
    return payload


def _save_index(index: dict[str, Any]) -> Path:
    path = _index_path(index["knowledgebase"])
    _need(path.resolve() != _declared_bge10_index_path(),
          "protected_serving_index", "Ingest must not overwrite a protected serving index.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    body = json.dumps(index, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    with temporary.open("wb") as handle:
        with gzip.GzipFile(fileobj=handle, mode="wb", mtime=0) as compressed:
            compressed.write(body)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    return path


#: The encoders this process holds, by (class, model), each with the library object it was built from.
_ENCODERS: dict[tuple[Any, str], tuple[Any, Any]] = {}
_ENCODERS_LOCK = threading.Lock()


def _held_encoder(library: Any, selected: str) -> Any:
    """One encoder per model for the life of the process: each is hundreds of MB, and a second copy would stay in memory
    until the garbage collector runs. A different library object (a test's stand-in) gets its own encoder."""
    model_type = library.SentenceTransformer
    with _ENCODERS_LOCK:
        held = _ENCODERS.get((model_type, selected))
        if held is not None and held[0] is library:
            return held[1]
        if selected == _BGE_MODEL_ID:
            model = model_type(
                selected,
                revision=_BGE_ENCODER_REVISION,
                device="cpu",
            )
        else:
            model = model_type(selected)
        _ENCODERS[(model_type, selected)] = (library, model)
        return model


#: The query encoder a host without torch uses: the pinned BGE revision's own ONNX export (onnx/model.onnx), its
#: weights quantized to int8 by onnxruntime 1.23.2 quantize_dynamic(QInt8), which gives identical bytes on every run.
#: DISSOLVE_BGE_ONNX_INT8 names that file; it is hash-checked before first use and refused if it differs. Only the
#: query is encoded this way; the served chunk vectors stay the full-precision ones.
_ENV_BGE_ONNX_INT8 = "DISSOLVE_BGE_ONNX_INT8"
BGE_ONNX_FP32_SHA256 = "9bc579acdba21c253c62a9bf866891355a63ffa3442b52c8a37d75b2ccb91848"
BGE_ONNX_INT8_SHA256 = "520f3e21f4be0c8683013523608b22396648827e5d3e7b721149c9fdb8d8068d"
_BGE_ONNX_MAX_TOKENS = 512


class _OnnxQueryEncoder:
    """BGE-base as its own pipeline runs it (modules.json, 1_Pooling): its tokenizer truncating at 512 tokens, the CLS
    token of the last hidden state, then L2 normalization, on ONNX Runtime with no torch."""

    def __init__(self, model_path: Path, tokenizer_path: Path):
        try:
            onnxruntime = importlib.import_module("onnxruntime")
        except ImportError as error:
            raise RuntimeError(f"{_ENV_BGE_ONNX_INT8} needs the onnxruntime package: {error}") from error
        tokenizers = importlib.import_module("tokenizers")
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = int(os.getenv("OMP_NUM_THREADS") or 0)
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(_BGE_ONNX_MAX_TOKENS)
        self.tokenizer.enable_padding()
        # One query at a time: ONNX Runtime's arena keeps its peak, so searches run together would each add their own
        # working memory for good, and a one-CPU host gains nothing from running them together.
        self.lock = threading.Lock()

    def encode(self, texts: list[str]) -> list[list[float]]:
        import numpy
        batch = self.tokenizer.encode_batch(list(texts))
        feed = {"input_ids": numpy.array([item.ids for item in batch], dtype=numpy.int64),
                "attention_mask": numpy.array([item.attention_mask for item in batch], dtype=numpy.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = numpy.array([item.type_ids for item in batch], dtype=numpy.int64)
        with self.lock:
            cls = self.session.run(None, feed)[0][:, 0]
        return (cls / numpy.linalg.norm(cls, axis=1, keepdims=True)).tolist()


def _onnx_query_encoder() -> _OnnxQueryEncoder | None:
    """The int8 ONNX query encoder when DISSOLVE_BGE_ONNX_INT8 names it, held once per process; None when unset."""
    raw = (os.getenv(_ENV_BGE_ONNX_INT8) or "").strip()
    if not raw:
        return None
    model_path = Path(raw).expanduser()
    with _ENCODERS_LOCK:
        held = _ENCODERS.get(("onnx-int8", str(model_path)))
        if held is not None:
            return held[1]
        if not model_path.is_file() or _sha256_file(model_path) != BGE_ONNX_INT8_SHA256:
            raise RuntimeError("bge_onnx_model_mismatch")
        hub = importlib.import_module("huggingface_hub")
        tokenizer = Path(hub.hf_hub_download(_BGE_MODEL_ID, "tokenizer.json", revision=_BGE_ENCODER_REVISION))
        encoder = _OnnxQueryEncoder(model_path, tokenizer)
        _ENCODERS[("onnx-int8", str(model_path))] = (None, encoder)
        return encoder


def query_encoder_label() -> str:
    """Which encoder turns a query into its vector on this deployment, as a search result names it."""
    return "BAAI/bge-base-en-v1.5 int8 (ONNX)" if (os.getenv(_ENV_BGE_ONNX_INT8) or "").strip() else _BGE_MODEL_ID


def _dense_vectors(texts: list[str], model_name: str | None = None) -> tuple[str, list[list[float]]]:
    try:
        library = importlib.import_module("sentence_transformers")
        library.SentenceTransformer  # noqa: B018  the class must exist before anything is built
    except (ImportError, AttributeError) as error:
        raise RuntimeError("Dense indexing requires pip install '.[literature]'.") from error
    selected = model_name or _BGE_MODEL_ID
    try:
        model = _held_encoder(library, selected)
        encoded = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    except Exception as error:  # third-party model/cache failures vary by backend
        raise RuntimeError(f"Dense embedding model {selected!r} could not be loaded or evaluated.") from error
    return selected, [[round(float(value), 8) for value in row] for row in encoded]


def _expand_paths(paths: list[str], maximum: int) -> list[Path]:
    expanded: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            expanded.extend(item for item in sorted(path.rglob("*")) if item.is_file() and item.suffix.casefold() in _INGEST_SUFFIXES)
        else:
            expanded.append(path)
        if len(expanded) >= maximum:
            break
    return expanded[:maximum]


def _ingest_sources(
    paths: list[str], urls: list[str], maximum: int,
    metadata_by_url: Optional[dict[str, dict[str, Any]]], scratch: Path,
) -> tuple[list[tuple[Path, dict[str, Any]]], list[str]]:
    """Files Docling can read, each with its citation labels. URLs are downloaded into ``scratch``;
    plain text is handed to Docling as Markdown."""
    sources: list[tuple[Path, dict[str, Any]]] = []
    failures: list[str] = []
    for path in _expand_paths(paths, maximum):
        suffix = path.suffix.casefold()
        if not path.is_file():
            failures.append(f"{path.name}: path is not a file")
        elif suffix not in _INGEST_SUFFIXES:
            failures.append(f"{path.name}: unsupported document type {suffix or '(none)'}")
        else:
            title = path.stem.replace("_", " ").replace("-", " ").strip() or path.name
            sources.append((path, {"title": title, "source": str(path)}))
    for url in urls[:max(0, maximum - len(sources))]:
        if urlparse(url).scheme not in {"http", "https"}:
            failures.append("URL must use http or https")
            continue
        try:
            data = _request_bytes(url, source="document download", timeout=60)
        except (ResearchNetworkError, ValueError, RuntimeError) as error:
            failures.append(f"download: {str(error)[:160]}")
            continue
        suffix = ".pdf" if data.startswith(b"%PDF") else Path(urlparse(url).path).suffix.casefold() or ".html"
        target = scratch / f"{hashlib.sha256(data).hexdigest()[:16]}{suffix}"
        target.write_bytes(data)
        labels = {"title": Path(urlparse(url).path).stem or url, "source": url, "url": url}
        labels.update({
            key: value for key, value in ((metadata_by_url or {}).get(url) or {}).items()
            if key in ("title", "url", "doi", "year") and value is not None
        })
        sources.append((target, labels))
    ready = []
    for path, labels in sources[:maximum]:
        if path.suffix.casefold() in {".txt", ".markdown"}:
            markdown = scratch / _sha256_file(path)[:16] / f"{path.stem}.md"  # two folders may hold the same file name
            markdown.parent.mkdir(exist_ok=True)
            markdown.write_bytes(path.read_bytes())
            path = markdown
        ready.append((path, labels))
    return ready, failures


def _ingest_inputs(
    paths: list[str], urls: list[str], knowledgebase: str, max_documents: int,
    metadata_by_url: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Add documents with the recipe the served corpus was built with (``dissolve.corpus``):
    Docling canonical document, T5 chunks, BGE-base vectors one paper per batch.

    The product knowledgebase grows the working release (seeded from the shipped one); any other
    name is a separate library, served by the same engine.
    """
    from . import corpus
    maximum = max(1, min(int(max_documents or 1), _MAX_DOCUMENTS))
    slug = _slug(knowledgebase)
    product = _is_product_knowledgebase(slug)
    release = None
    if product:
        if os.getenv(_ENV_BGE10_MANIFEST) is not None:
            raise LiteratureContractError(
                "protected_serving_index",
                "The served corpus is pinned by DISSOLVE_BGE10_MANIFEST; unset it to grow the working release.",
            )
        release = corpus.working_release()
        index = corpus.read_release(release)[1]
    else:
        index = _load_index(slug)
        if not index["chunks"]:
            index = None
        elif not _is_bge_recipe(index.get("dense")):
            raise LiteratureContractError(
                "ingest_recipe_mismatch",
                f"Knowledgebase {slug!r} was built with an older ingest recipe; ingest into a new knowledgebase.",
            )
    present = {doc["sha256"] for doc in (index or {}).get("documents") or []}
    before = len((index or {}).get("chunks") or [])
    added = 0
    with tempfile.TemporaryDirectory(prefix="dissolve-ingest-") as scratch:
        sources, failures = _ingest_sources(paths, urls, maximum, metadata_by_url, Path(scratch))
        for path, labels in sources:
            try:
                for sha, canonical in corpus._papers([path], present):
                    index = corpus.build_index(
                        [(sha, canonical)], corpus.BASE_KB if product else slug,
                        previous=index, metadata={sha: labels},
                    )
                    added += 1
            except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
                failures.append(f"{path.name}: {str(error)[:160]}")
    if index is None:
        index = _empty_index(slug)
    if release is not None:
        if added:
            corpus.write_release(release, index)
        location = release / corpus.RELEASE_MANIFEST
    elif added:
        index = dict(index, abstention={"floor": corpus.ABSTENTION["floor"]})
        location = _save_index(index)
    else:
        location = _index_path(slug)
    dense = index.get("dense") or {}
    return {
        "knowledgebase": index["knowledgebase"], "index_path": str(location),
        "documents_added": added, "chunks_added": len(index["chunks"]) - before,
        "document_count": len(index["documents"]), "chunk_count": len(index["chunks"]),
        "encoder": dense.get("model"), "encoder_revision": dense.get("encoder_revision"),
        "chunker": f"T5 block pack, target {corpus.T5_TARGET}",
        "failures": failures, "warnings": [],
    }


def ingest_literature_documents(
    paths: Optional[list[str]] = None,
    urls: Optional[list[str]] = None,
    knowledgebase: str = "user-library",
    max_documents: int = 20,
) -> str:
    """Ingest PDF, HTML or Markdown documents with the served corpus's recipe (Docling, T5 chunks, BGE-base)."""
    tool = "ingest_literature_documents"
    path_items, url_items = _items(paths), _items(urls)
    if not path_items and not url_items:
        return tool_error(tool, "At least one path or URL is required.", error_code="missing_document_source")
    try:
        result = _ingest_inputs(path_items, url_items, knowledgebase, max_documents)
    except LiteratureContractError as error:
        return tool_error(tool, str(error), error_code=error.code, **error.details)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        return tool_error(tool, str(error), error_code="corpus_ingestion_failed")
    if not result["documents_added"] and result["failures"]:
        return tool_error(tool, "No document was ingested.", error_code="corpus_ingestion_failed", **result)
    return tool_success(
        tool,
        display=_table(("Knowledgebase", "Documents", "Chunks", "Encoder"), [(
            result["knowledgebase"], result["document_count"], result["chunk_count"], result["encoder"],
        )]),
        analysis_type="corpus_ingestion", **result,
        corpus_schema=_INDEX_SCHEMA,
    )


def _chunk_paper_sha256(index: Mapping[str, Any], chunk: Mapping[str, Any]) -> str | None:
    """Document identity. Never the chunk content hash."""
    sha = chunk.get("paper_sha256")
    if sha:
        return str(sha)
    doc_id = chunk.get("document_id")
    for document in index.get("documents") or []:
        if document.get("document_id") == doc_id:
            value = str(document.get("sha256") or "")
            return value or None
    return None


def _query_vector(dense: Mapping[str, Any], query: str) -> list[float]:
    """``query`` as the encoder of the ``dense`` vectors turns it into one."""
    model = dense.get("model")
    text = str(dense.get("query_instruction") or "") + query
    onnx = _onnx_query_encoder() if model == _BGE_MODEL_ID else None
    if onnx is not None:
        return [round(float(value), 8) for value in onnx.encode([text])[0]]
    loaded_model, vectors = _dense_vectors([text], model)
    if model and loaded_model != model:
        raise ValueError("dense_index_unavailable")
    return vectors[0]


def _dense_query_scores(
    index: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]], query: str,
) -> tuple[list[float], list[float]]:
    """The cosine of each chunk with ``query``, none below zero, and the query's vector. Vectors are matched to chunks
    by id, never by position."""
    import numpy
    dense = index.get("dense") or {}
    vectors = list(dense.get("vectors") or [])
    recorded_ids = [str(item) for item in dense.get("chunk_ids") or []]
    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    if not recorded_ids or not len(recorded_ids) == len(vectors) == len(chunks) or set(recorded_ids) != set(chunk_ids):
        raise ValueError("dense_index_unavailable")
    by_id = dict(zip(recorded_ids, vectors))
    ordered = [by_id[chunk_id] for chunk_id in chunk_ids]
    query_vector = _query_vector(dense, query)
    dim = len(ordered[0]) if dense.get("dim") is None else int(dense["dim"])
    if any(len(vector) != dim for vector in (query_vector, *ordered)):
        raise ValueError("dense_index_unavailable")
    query_row = numpy.array(query_vector, dtype=float)
    cosines = (value for block in _row_blocks(ordered) for value in _sums_in_order(block * query_row).tolist())
    return [max(0.0, value) for value in cosines], query_vector


def _rerank_mode(index: Mapping[str, Any], mode: str) -> str:
    """The reranker of a search: the pinned one after a hybrid ranking on BGE vectors, unless it is switched off."""
    if mode == "hybrid" and _is_bge_recipe(index.get("dense")) and pair_rerank_enabled():
        return PAIR_RERANK_MODE
    return "off"


#: A search returns each chunk whole, so that no table cell or number late in it is kept from the model. The longest
#: shipped chunk is 7,579 characters; this bound only keeps an outsized parser block in a grown corpus from flooding the
#: context, and a row it cuts says so (excerpt_complete false).
EXCERPT_LIMIT = 8_000


def _ranked_search_rows(
    index: dict[str, Any],
    ranked: list[Candidate],
    top_k: int,
    coverage_by_id: Mapping[str, float] | None = None,
    floor: float | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for index_number, candidate in enumerate(ranked[:top_k], 1):
        chunk = candidate.chunk
        origin = chunk.get("section_origin")
        if origin == "inherited_from_stack":
            served_section = None
        else:
            served_section = chunk.get("section")
        excerpt_source = str(chunk.get("body_plus_rebound") or "").strip() or " ".join(
            str(part) for part in (
                chunk.get("caption"), chunk.get("basis"), chunk.get("footnotes"), chunk.get("text"),
            )
            if part
        )
        excerpt = _clean(excerpt_source, EXCERPT_LIMIT + 1)
        coverage = 0.0 if coverage_by_id is None else float(coverage_by_id.get(str(chunk["chunk_id"]), 0.0))
        rows.append({
            "citation_id": f"C{index_number}", "chunk_id": chunk["chunk_id"],
            "paper_sha256": _chunk_paper_sha256(index, chunk),
            "title": chunk.get("title"), "source": chunk.get("source"),
            "url": chunk.get("url"), "doi": chunk.get("doi"), "year": chunk.get("year"),
            "page": chunk.get("page"), "section": served_section,
            "section_origin": origin,
            "char_start": chunk.get("char_start"),
            "char_end": chunk.get("char_end"),
            "caption": chunk.get("caption"),
            "basis": chunk.get("basis"),
            "footnotes": chunk.get("footnotes"),
            "excerpt": excerpt[:EXCERPT_LIMIT], "excerpt_complete": len(excerpt) <= EXCERPT_LIMIT,
            "sparse_score": round(candidate.sparse, 6), "dense_score": round(candidate.dense, 6),
            "sparse_raw_score": round(candidate.sparse_raw, 6),
            "query_idf_coverage": round(coverage, 6),
            "floor": None if floor is None else round(float(floor), 6),
            "section_boost": candidate.boost, "final_score": round(candidate.score, 6),
        })
    return rows


def _rank_candidates(
    index: Mapping[str, Any],
    query: str,
    mode: str,
    *,
    w_dense: float = _HYBRID_DENSE_WEIGHT,
    w_sparse: float = _HYBRID_SPARSE_WEIGHT,
    rerank_mode: str = "off",
    apply_gate: bool = True,
) -> _RankedCandidates:
    """Rank one query against one index, and record what the ranking rested on.

    With ``apply_gate`` a query below the floor stops before any ranking, as the served tool stops. The observer clears
    it to record the ranking that the gate suppressed.
    """
    found = _match_words(index, query)
    if found.zero_hit_reason(gate=apply_gate):
        return found
    chunks, sparse_raw = found.chunks, found.sparse_raw
    if mode == "sparse":
        found.ranked = _boosted_ranking(chunks, sparse_raw, [0.0] * len(chunks), 0.0, 1.0, words_only=True)
        return found
    dense, found.query_vector = _dense_query_scores(index, chunks, query)
    if mode == "dense":
        found.ranked = _boosted_ranking(chunks, sparse_raw, dense, 1.0, 0.0)
    elif not _is_bge_recipe(index.get("dense")):
        found.ranked = _boosted_ranking(chunks, sparse_raw, dense, w_dense, w_sparse)
    else:
        fused = _zscore_ranking(chunks, sparse_raw, dense, w_dense, w_sparse)
        found.ranked = reorder_window(query, fused, rerank_mode)
        if rerank_mode == PAIR_RERANK_MODE:
            window = found.ranked[:WINDOW]
            found.pair_logits = {item.chunk_id: item.score for item in window}
            found.ranked = fuse_rrf60(fused[:WINDOW], window) + fused[WINDOW:]
    return found


def _search_index(
    index: dict[str, Any],
    query: str,
    top_k: int,
    mode: str,
    *,
    w_dense: float = _HYBRID_DENSE_WEIGHT,
    w_sparse: float = _HYBRID_SPARSE_WEIGHT,
    rerank_mode: str = "off",
    apply_gate: bool | None = None,
) -> list[dict[str, Any]]:
    """Ranked rows to ``top_k``; the lexical gate applies as served (off unless DISSOLVE_LITERATURE_GATE=on)."""
    ranking = _rank_candidates(
        index, query, mode, w_dense=w_dense, w_sparse=w_sparse, rerank_mode=rerank_mode,
        apply_gate=literature_gate_on() if apply_gate is None else apply_gate,
    )
    return _ranked_search_rows(index, ranking.ranked, top_k, ranking.coverage_by_id, floor=ranking.floor)


def literature_gate_on() -> bool:
    """True where DISSOLVE_LITERATURE_GATE=on: the search refuses below the floor."""
    return os.getenv(_ENV_LITERATURE_GATE, "").strip().casefold() in {"on", "1", "true", "yes"}


#: DISSOLVE_LITERATURE_ENGINE=rag90 serves the 89-paper Sol design (rag90-final-v1-r03-sol) for hybrid, non-strict
#: searches of the corpus it was built on; the user's own libraries keep the served ranking. Unset, the served hybrid
#: ranking is unchanged.
_ENV_LITERATURE_ENGINE = "DISSOLVE_LITERATURE_ENGINE"
RAG90_ENGINE_ID = "rag90-final-v1-r03-sol"
#: The RAG-90 design fills a budget of text, not a number of passages: 1,400 characters per passage asked for.
RAG90_CHARS_PER_PASSAGE = 1_400


def literature_engine() -> str:
    """'rag90' where DISSOLVE_LITERATURE_ENGINE=rag90 selects the RAG-90 design; otherwise 'served'."""
    return "rag90" if os.getenv(_ENV_LITERATURE_ENGINE, "").strip().casefold() == "rag90" else "served"


def _rag90_rows(index: dict[str, Any], query: str, top_k: int) -> list[dict[str, Any]]:
    """The RAG-90 design's packed passages, whole and in its order, within top_k x 1,400 characters of text.

    It was built and frozen on the 89-paper corpus, so it refuses any other chunk set rather than rank a corpus it
    has never seen."""
    from . import rag90_search  # loads the frozen runtime only when the engine is selected

    chunks = {str(chunk["chunk_id"]): chunk for chunk in index["chunks"]}
    if frozenset(chunks) != rag90_search.chunk_ids():
        raise RuntimeError("rag90_corpus_mismatch")
    ids = rag90_search.search(query, int(top_k) * RAG90_CHARS_PER_PASSAGE)
    ranked = [Candidate(round(1.0 / place, 6), 0.0, 0.0, 0.0, chunks[chunk_id], 0.0)
              for place, chunk_id in enumerate(ids, 1)]
    return _ranked_search_rows(index, ranked, len(ranked))


_PAPERS: dict[tuple[str, float], dict[str, Any]] = {}


def _release_dir() -> Path:
    """The release the search serves: DISSOLVE_BGE10_MANIFEST, the working release, else the shipped one."""
    manifest = _declared_bge10_manifest_path()
    return manifest.parent if manifest is not None else _SHIPPED_CORPUS_DIR


def _papers_file(directory: Path) -> dict[str, Any]:
    """The papers.json of the release in ``directory``; {} if it has none of the known schema. Read again only when
    it changes."""
    path = directory / _PAPERS_FILE
    if not path.is_file():
        return {}
    key = (str(path), path.stat().st_mtime)
    if key not in _PAPERS:
        payload = json.loads(path.read_text(encoding="utf-8"))
        _PAPERS[key] = payload if payload.get("schema") == _PAPERS_SCHEMA else {}
    return _PAPERS[key]


def _paper_records() -> dict[str, Any]:
    """sha256 -> bibliographic record: the served release's own, then the shipped one's for papers it does not cover."""
    return {**(_papers_file(_SHIPPED_CORPUS_DIR).get("papers") or {}),
            **(_papers_file(_release_dir()).get("papers") or {})}


def _attach_paper_records(index: Mapping[str, Any], rows: list[dict[str, Any]]) -> None:
    """Give each returned passage its paper's title, authors, year, venue and DOI where the index has none. After the
    ranking, so nothing ranked changes; the passage text and its scores are untouched."""
    if not rows:
        return
    records = _paper_records()
    if not records:
        return
    wanted = {str(row.get("chunk_id")) for row in rows}
    paper_of = {str(chunk["chunk_id"]): str(chunk.get("paper_sha256") or "")
                for chunk in index.get("chunks") or [] if str(chunk.get("chunk_id")) in wanted}
    for row in rows:
        record = records.get(paper_of.get(str(row.get("chunk_id")), ""))
        if not record or row.get("title"):
            continue
        authors = list(record.get("authors") or [])
        lead = authors[0].split()[-1] if authors else None
        who = (f"{lead} et al." if len(authors) > 2 else " and ".join(a.split()[-1] for a in authors)) or None
        row.update({
            "title": record.get("title"), "year": record.get("year"), "venue": record.get("venue"),
            "doi": record.get("doi"), "url": f"https://doi.org/{record['doi']}" if record.get("doi") else row.get("url"),
            "authors": who, "citation": _citation(who, record),
        })


def _citation(who: str | None, record: Mapping[str, Any]) -> str:
    """'Smith et al. (2021). Title. Venue 14(19), 4317–4329. https://doi.org/...': only the parts the record has."""
    issue = f"({record['issue']})" if record.get("issue") else ""
    where = " ".join(part for part in (record.get("venue"), f"{record.get('volume') or ''}{issue}") if part)
    if record.get("page_range"):
        where = f"{where}, {record['page_range']}" if where else str(record["page_range"])
    parts = [f"{who} ({record['year']})" if who and record.get("year") else who or record.get("year"),
             record.get("title"), where or None, f"https://doi.org/{record['doi']}" if record.get("doi") else None]
    return ". ".join(str(part).rstrip(".") for part in parts if part) + "."


def search_literature_corpus(
    query: str,
    knowledgebase: str = _PRODUCT_KNOWLEDGEBASE,
    top_k: int = 5,
    retrieval_mode: Literal["sparse", "dense", "hybrid"] = "hybrid",
    strict_question: str | None = None,
    strict_verifier: Callable[[str], str] | None = None,
) -> str:
    """Retrieve bounded, citable passages; the parent model authors the answer.

    ``strict_verifier`` (set by the agent under /literature strict, never by the model) is one model call per check:
    the passages come back only once it finds that they establish every element of ``strict_question``.
    """
    tool = "search_literature_corpus"
    if not str(query or "").strip():
        return tool_error(tool, "Corpus query cannot be empty.", error_code="empty_query")
    mode = str(retrieval_mode or "").casefold()
    if mode not in {"sparse", "dense", "hybrid"}:
        return tool_error(tool, f"Unknown retrieval mode: {mode}.", error_code="unknown_retrieval_mode")
    try:
        index = _load_index(knowledgebase)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return tool_error(tool, str(error), error_code="corpus_read_failed")
    if not index["chunks"]:
        return tool_error(
            tool, f"Knowledgebase {_slug(knowledgebase)!r} is empty.", error_code="empty_corpus",
            knowledgebase=_slug(knowledgebase),
            reason="empty_corpus",
        )
    engine = literature_engine()
    if mode != "hybrid" or strict_verifier is not None or not _is_product_knowledgebase(knowledgebase):
        engine = "served"
    gate = strict_verifier is None and literature_gate_on() and engine == "served"
    extra: dict[str, Any] = {}
    if engine == "rag90":
        extra["literature_engine"] = RAG90_ENGINE_ID
    try:
        rerank_mode = "off" if engine == "rag90" else _rerank_mode(index, mode)
        if engine == "rag90":
            rows = _rag90_rows(index, query, max(1, min(int(top_k), 20)))
        elif strict_verifier is None:
            rows = _search_index(index, query, max(1, min(int(top_k), 20)), mode, rerank_mode=rerank_mode,
                                 apply_gate=gate)
        else:
            ranked = _search_index(index, query, max(STRICT_DEPTHS), mode, rerank_mode=rerank_mode, apply_gate=False)
    except (ValueError, RuntimeError) as error:
        if str(error) == "dense_index_unavailable":
            return tool_error(
                tool, "Dense retrieval was requested but this corpus has no complete dense index.",
                error_code="dense_index_unavailable", knowledgebase=index["knowledgebase"],
                remediation="Reingest with build_dense_index=true or use sparse retrieval.",
            )
        return tool_error(tool, str(error), error_code="retrieval_failed")
    if strict_verifier is not None:
        try:
            rows, extra = _strictly_verified(index, ranked, str(strict_question or query), strict_verifier)
        except Exception as error:  # noqa: BLE001  the provider failed: say the check did not run, never "unsupported"
            return tool_error(
                tool, f"The strict check could not run: {type(error).__name__}: {error}",
                error_code="strict_verification_failed", knowledgebase=index["knowledgebase"],
            )
    _attach_paper_records(index, rows)
    top_score = rows[0]["final_score"] if rows else 0.0
    floor = _abstention_floor(index)
    served_floor = None if floor is None else round(float(floor), 6)
    if not rows and "reason" not in extra:
        refusal = _match_words(index, query).zero_hit_reason(gate=gate)
        if refusal:
            extra["reason"] = refusal
    if not gate:
        extra["answer_rule"] = ANSWER_RULE
    return tool_success(
        tool,
        display=_table(("Citation", "Score", "Source", "Section"), [
            (row["citation_id"], row["final_score"], row["title"], row.get("section") or "—") for row in rows
        ]),
        analysis_type="corpus_retrieval", query=query, knowledgebase=index["knowledgebase"],
        retrieval_mode=mode, dense_index_available=bool(index.get("dense")),
        refuse_rule=_REFUSE_RULE_SPARSE_GATED,
        hybrid_weights={"dense": _HYBRID_DENSE_WEIGHT, "sparse": _HYBRID_SPARSE_WEIGHT},
        pair_reranker=PAIR_RERANKER_ID if rerank_mode == PAIR_RERANK_MODE else None,
        query_encoder=query_encoder_label() if mode != "sparse" else None,
        result_count=len(rows), results=rows, top_score=top_score,
        coverage_star=round(coverage_star(index, query), 6),
        floor=served_floor,
        literature_gate="on" if gate else "off",
        low_retrieval_confidence=not rows or top_score < 0.15,
        evidence_scope="retrieved_corpus_passages",
        warnings=[
            "Cite passage identifiers and distinguish retrieved text from independent experimental validation.",
            "Validation or external-test results in a passage are author-reported and were not independently reproduced by DISSOLVE.",
            "Absence from the returned passages is not evidence that the corpus contains no relevant document.",
        ],
        **extra,
    )


#: How deep the observer below records a ranking. The search tool has its own cap of 20.
OBSERVER_DEPTH = 50
OBSERVER_SCHEMA = "dissolve.search-observation.v1"


def observe_search_ranking(
    query: str,
    knowledgebase: str = _PRODUCT_KNOWLEDGEBASE,
    top_k: int = OBSERVER_DEPTH,
    retrieval_mode: Literal["sparse", "dense", "hybrid"] = "hybrid",
) -> dict[str, Any]:
    """Record what `search_literature_corpus` ranked, to `top_k`, with its gate decision and component scores.

    For evaluating the search from outside. It resolves the index and the rerank mode as the tool does and calls the
    ranking function the tool calls, so it holds no ranking, no encoder and no threshold of its own. The gate is read,
    not applied: `ranked_chunk_ids` is the ranking before the gate. With DISSOLVE_LITERATURE_GATE=on the tool serves
    that list when `gated` is false and nothing when it is true; by default it serves the list either way.

    It returns identifiers, scores and digests. The query itself never appears in the result.
    """
    started = time.perf_counter()
    mode = str(retrieval_mode or "").casefold()
    if mode not in {"sparse", "dense", "hybrid"}:
        raise ValueError("unknown_retrieval_mode")
    if not str(query or "").strip():
        raise ValueError("empty_query")
    index = _load_index(knowledgebase)
    rerank_mode = _rerank_mode(index, mode)
    ranking = _rank_candidates(index, query, mode, rerank_mode=rerank_mode, apply_gate=False)
    depth = max(1, int(top_k))
    window = ranking.ranked[:depth]
    vector = ranking.query_vector
    return {
        "schema": OBSERVER_SCHEMA,
        "knowledgebase": index["knowledgebase"],
        "retrieval_mode": mode,
        "depth": depth,
        "ranked_chunk_ids": [candidate.chunk_id for candidate in window],
        "eligible_count": len(ranking.ranked),
        "coverage_star": ranking.coverage_star,
        "floor": ranking.floor,
        "gated": ranking.gated,
        "reason": ranking.zero_hit_reason(),
        "components": [
            {
                "rank": rank,
                "chunk_id": candidate.chunk_id,
                "final_score": candidate.score,
                "sparse_score": candidate.sparse,
                "dense_score": candidate.dense,
                "section_boost": candidate.boost,
                "sparse_raw_score": candidate.sparse_raw,
                "pair_logit": ranking.pair_logits.get(candidate.chunk_id),
            }
            for rank, candidate in enumerate(window, 1)
        ],
        "query_vector_sha256": None if vector is None else hashlib.sha256(
            struct.pack(f"<{len(vector)}f", *vector),
        ).hexdigest(),
        "query_vector_dim": None if vector is None else len(vector),
        "query_encoder": query_encoder_label() if mode != "sparse" else None,
        "pair_reranker": PAIR_RERANKER_ID if rerank_mode == PAIR_RERANK_MODE else None,
        "pair_reranker_revision": PAIR_RERANKER_REVISION if rerank_mode == PAIR_RERANK_MODE else None,
        "elapsed_s": time.perf_counter() - started,
    }


def _correlation(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    mean_left, mean_right = statistics.fmean(left), statistics.fmean(right)
    numerator = sum((a - mean_left) * (b - mean_right) for a, b in zip(left, right))
    denominator = math.sqrt(sum((a - mean_left) ** 2 for a in left) * sum((b - mean_right) ** 2 for b in right))
    return numerator / denominator if denominator else None


def _expanded_query(query: str) -> str:
    aliases = {
        "ldpe": "low density polyethylene", "hdpe": "high density polyethylene",
        "pet": "polyethylene terephthalate", "evoh": "ethylene vinyl alcohol",
        "strap": "solvent targeted recovery precipitation",
    }
    additions = [phrase for token, phrase in aliases.items() if token in _tokens(query)]
    return " ".join([query, *additions]).strip()


_INSPECT = "inspect_literature_corpus"


def _corpus_status() -> str:
    """Every corpus on this machine: the served release, then the libraries."""
    rows = []
    served = _declared_bge10_manifest_path()
    if served is not None and served.is_file():
        try:
            manifest = json.loads(served.read_text(encoding="utf-8"))
            rows.append({
                "knowledgebase": manifest.get("knowledgebase"), "documents": manifest.get("n_documents"),
                "chunks": manifest.get("n_chunks"), "dense_index_available": True,
                "index_path": str(served.parent / str(manifest.get("index_path") or "")), "served_release": True,
            })
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            rows.append({"knowledgebase": _PRODUCT_KNOWLEDGEBASE, "error": "unreadable manifest", "index_path": str(served)})
    root = _research_root()
    for path in sorted(root.glob("*.json.gz")) if root.exists() else []:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                item = json.load(handle)
            rows.append({
                "knowledgebase": item.get("knowledgebase"), "documents": len(item.get("documents") or []),
                "chunks": len(item.get("chunks") or []), "dense_index_available": bool(item.get("dense")),
                "index_path": str(path),
            })
        except (OSError, json.JSONDecodeError):
            rows.append({"knowledgebase": path.stem, "error": "unreadable index", "index_path": str(path)})
    return tool_success(
        _INSPECT, display=_table(("Knowledgebase", "Documents", "Chunks", "Dense"), [
            (row.get("knowledgebase"), row.get("documents", "—"), row.get("chunks", "—"), row.get("dense_index_available", "—")) for row in rows
        ]), analysis_type="corpus_status", operation="status",
        knowledgebase_count=len(rows), results=rows, corpus_root=str(root), corpus_schema=_INDEX_SCHEMA,
    )


def _chunk_quality(index: Mapping[str, Any]) -> str:
    chunks = index["chunks"]
    sizes = [len(item["text"]) for item in chunks]
    duplicate_count = len(sizes) - len({item["sha256"] for item in chunks})
    result = {
        "chunk_count": len(chunks), "document_count": len(index["documents"]),
        "minimum_chars": min(sizes), "median_chars": statistics.median(sizes), "maximum_chars": max(sizes),
        "short_chunks": sum(value < 120 for value in sizes), "long_chunks": sum(value > 2_000 for value in sizes),
        "duplicate_chunks": duplicate_count,
    }
    return tool_success(_INSPECT, analysis_type="corpus_chunk_quality", operation="chunk_quality",
                        knowledgebase=index["knowledgebase"], result=result,
                        warnings=["Chunk-length checks describe index structure, not retrieval relevance."])


def _document_similarity(index: Mapping[str, Any]) -> str:
    """The 20 pairs of documents that share the largest part of their words."""
    by_document: dict[str, set[str]] = {}
    titles: dict[str, str] = {}
    for item in index["chunks"]:
        by_document.setdefault(item["document_id"], set()).update(_tokens(item["text"]))
        titles[item["document_id"]] = item.get("title") or item["document_id"]
    pairs = []
    ids = sorted(by_document)
    for left_index, left_id in enumerate(ids):
        for right_id in ids[left_index + 1:]:
            union = by_document[left_id] | by_document[right_id]
            score = len(by_document[left_id] & by_document[right_id]) / len(union) if union else 0.0
            pairs.append({"left": titles[left_id], "right": titles[right_id], "token_jaccard": round(score, 6)})
    pairs.sort(key=lambda item: (-item["token_jaccard"], item["left"], item["right"]))
    return tool_success(_INSPECT, analysis_type="corpus_document_similarity", operation="document_similarity",
                        knowledgebase=index["knowledgebase"], results=pairs[:20],
                        similarity_basis="document token-set Jaccard, not semantic embedding")


def _query_expansion(index: dict[str, Any], query: str) -> str:
    """What the word search finds with a few abbreviations spelled out, against what it finds without."""
    expanded = _expanded_query(query)
    original = _search_index(index, query, 10, "sparse")
    expanded_rows = _search_index(index, expanded, 10, "sparse")
    original_ids = {row["chunk_id"] for row in original}
    expanded_ids = {row["chunk_id"] for row in expanded_rows}
    return tool_success(
        _INSPECT, analysis_type="corpus_query_expansion", operation="query_expansion",
        knowledgebase=index["knowledgebase"], query=query, expanded_query=expanded,
        original_result_count=len(original), expanded_result_count=len(expanded_rows),
        added_chunks=sorted(expanded_ids - original_ids), lost_chunks=sorted(original_ids - expanded_ids),
        expansion_basis="transparent polymer-name aliases only",
    )


def _retrieval_comparison(index: dict[str, Any], query: str) -> str:
    """The hybrid ranking, and how its vector scores go with the word scores of the word search."""
    sparse = _search_index(index, query, 10, "sparse")
    if not index.get("dense"):
        return tool_success(
            _INSPECT, analysis_type="corpus_retrieval_comparison", operation="retrieval_comparison",
            knowledgebase=index["knowledgebase"], query=query, dense_index_available=False,
            results=sparse, correlation=None,
            warnings=["Dense-versus-sparse comparison is unavailable until an explicit dense index is built."],
        )
    hybrid = _search_index(index, query, 10, "hybrid")
    sparse_by_id = {row["chunk_id"]: row["sparse_score"] for row in sparse}
    common = [row for row in hybrid if row["chunk_id"] in sparse_by_id]
    correlation = _correlation([sparse_by_id[row["chunk_id"]] for row in common], [row["dense_score"] for row in common])
    return tool_success(
        _INSPECT, analysis_type="corpus_retrieval_comparison", operation="retrieval_comparison",
        knowledgebase=index["knowledgebase"], query=query, dense_index_available=True,
        results=hybrid, correlation=correlation,
        scoring_basis="0.55 dense + 0.40 BM25 + transparent section boost",
    )


def inspect_literature_corpus(
    operation: Literal["status", "chunk_quality", "retrieval_comparison", "query_expansion", "document_similarity"] = "status",
    knowledgebase: str = "user-library",
    query: Optional[str] = None,
) -> str:
    """Inspect corpus state and retrieval quality without manufacturing prose."""
    tool = _INSPECT
    operation = str(operation or "").casefold()
    allowed = {"status", "chunk_quality", "retrieval_comparison", "query_expansion", "document_similarity"}
    if operation not in allowed:
        return tool_error(tool, f"Unknown diagnostic operation: {operation}.", error_code="unknown_diagnostic")
    if operation == "status":
        return _corpus_status()
    try:
        index = _load_index(knowledgebase)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        return tool_error(tool, str(error), error_code="corpus_read_failed")
    if not index.get("chunks"):
        return tool_error(tool, "The requested knowledgebase is empty.", error_code="empty_corpus", knowledgebase=index["knowledgebase"])
    if operation == "chunk_quality":
        return _chunk_quality(index)
    if operation == "document_similarity":
        return _document_similarity(index)
    if not str(query or "").strip():
        return tool_error(tool, f"query is required for {operation}.", error_code="missing_query")
    if operation == "query_expansion":
        return _query_expansion(index, query)
    return _retrieval_comparison(index, query)
