"""The pinned cross-encoder that reorders the top of a hybrid ranking.

It scores the first WINDOW passages against the query, or the search stops: a missing file, a wrong hash or a failed
load raises RerankBlocked, and nothing is put in its place.
"""

from __future__ import annotations

import importlib
import math
import os
from pathlib import Path
from typing import Any, Sequence

from .document_parse import _sha256_file
from .passage_ranking import Candidate, _places, chunk_sparse_corpus


WINDOW = 20
PAIR_RERANK_MODE = "bge_pair"
PAIR_RERANKER_ID = "BAAI/bge-reranker-base"
PAIR_RERANKER_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"
PAIR_RERANKER_MODEL_TYPE = "xlm-roberta"
PAIR_RERANKER_NUM_LABELS = 1
PAIR_BATCH_SIZE = 8
PAIR_MAX_LENGTH = 512
PAIR_CPU_THREADS = 8
PAIR_INTEROP_THREADS = 1
_ENV_BGE_RERANKER_DIR = "DISSOLVE_BGE_RERANKER_DIR"
_ENV_PAIR_RERANK = "DISSOLVE_PAIR_RERANK"
PAIR_RERANKER_FILE_SHA256 = {
    "config.json": "289adf7ada1eb6b4afa7589a48a032d45a076cf2e46dcdb3b4cabc33be14f708",
    "model.safetensors": "ced967c45fd1902eb92716c9ceeca7c95a936770ea9db611f5a841b926e33fbd",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "d5469a60db23249c7f8945013d78df30b44b6bf686c6bb4740f4223f77b1b535",
    "tokenizer.json": "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
}
#: (tokenizer, model, torch, directory) of the reranker this process holds.
_PAIR_BACKEND: tuple[Any, Any, Any, str] | None = None


def pair_rerank_enabled() -> bool:
    """False where the deployment serves BGE hybrid without the bge-reranker-base pass (DISSOLVE_PAIR_RERANK=off, as the
    2 GB hosted image does). Measured 2026-09-28 in that image on one CPU: hybrid alone is 0.26 s and 0.8 GB per
    search, and the reranker adds 14 s and 1.3 GB. The recall is then the BGE-base control's (202 raw, 193 served of
    228) rather than BGE10's (205, 196)."""
    return os.getenv(_ENV_PAIR_RERANK, "").strip().casefold() not in {"off", "0", "false", "no"}


class RerankBlocked(RuntimeError):
    """The pinned reranker could not be loaded, or gave no usable scores. Never a bi-encoder fallback."""

    def __init__(self) -> None:
        super().__init__("rerank_blocked")


def _pinned_reranker_snapshot() -> Path:
    """The pinned reranker's Hugging Face snapshot, downloaded on first use."""
    hub = importlib.import_module("huggingface_hub")
    return Path(hub.snapshot_download(
        PAIR_RERANKER_ID, revision=PAIR_RERANKER_REVISION, allow_patterns=sorted(PAIR_RERANKER_FILE_SHA256),
    ))


def _pair_dir() -> Path:
    """The pinned reranker: DISSOLVE_BGE_RERANKER_DIR if set (a blank value blocks), else the Hugging
    Face snapshot at the pinned revision, downloaded on first use. Its files are hash-checked either way."""
    raw = os.getenv(_ENV_BGE_RERANKER_DIR)
    if raw is not None:
        directory = Path(raw).expanduser() if raw.strip() else None
    else:
        try:
            directory = _pinned_reranker_snapshot()
        except Exception as error:  # no hub client, offline without a cached snapshot, or a failed download
            raise RerankBlocked from error
    if directory is None or not directory.is_dir():
        raise RerankBlocked
    return directory


def _verify_pair_artifacts(directory: Path) -> str:
    """The resolved path of ``directory``, once every file of the reranker there has its pinned hash."""
    for name, expected in PAIR_RERANKER_FILE_SHA256.items():
        path = directory / name
        if not path.is_file() or _sha256_file(path) != expected:
            raise RerankBlocked
    return str(directory.resolve())


def _configure_pair_threads(torch: Any) -> None:
    torch.set_num_threads(PAIR_CPU_THREADS)
    try:
        torch.set_num_interop_threads(PAIR_INTEROP_THREADS)
    except RuntimeError:  # torch takes this setting once per process, and only before its first parallel work
        pass
    if torch.get_num_interop_threads() != PAIR_INTEROP_THREADS:
        raise RerankBlocked


def _load_pair_backend(directory: str) -> tuple[Any, Any, Any, str]:
    try:
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        _configure_pair_threads(torch)
        pinned = {"revision": PAIR_RERANKER_REVISION, "local_files_only": True}
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            directory, use_fast=True, truncation_side="right", **pinned)
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            directory, torch_dtype=torch.float32, **pinned)
    except (ImportError, AttributeError, OSError, ValueError, RuntimeError, TypeError) as error:
        raise RerankBlocked from error
    if (model.config.model_type, model.config.num_labels) != (PAIR_RERANKER_MODEL_TYPE, PAIR_RERANKER_NUM_LABELS):
        raise RerankBlocked
    return tokenizer, model.to("cpu").float().eval(), torch, directory


def _pair_backend() -> tuple[Any, Any, Any, str]:
    """The reranker, its files hash-checked when it is loaded and held until the directory changes or a load fails."""
    global _PAIR_BACKEND
    held = _PAIR_BACKEND
    try:
        directory = _pair_dir()
        if held is None or held[-1] != str(directory.resolve()):
            held = _PAIR_BACKEND = None
            held = _PAIR_BACKEND = _load_pair_backend(_verify_pair_artifacts(directory))
    except RerankBlocked:
        _PAIR_BACKEND = None
        raise
    return held


def _score_bge_pairs(query: str, passages: Sequence[str]) -> list[float]:
    """The reranker's score of each passage for ``query``."""
    tokenizer, model, torch, _directory = _pair_backend()
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(passages), PAIR_BATCH_SIZE):
            batch = list(passages[start:start + PAIR_BATCH_SIZE])
            encoded = tokenizer([query] * len(batch), batch, padding=True, truncation="longest_first",
                                max_length=PAIR_MAX_LENGTH, return_tensors="pt")
            try:
                logits = model(**encoded).logits
                usable = tuple(logits.shape) == (len(batch), 1) and logits.dtype == torch.float32
            except (AttributeError, TypeError, ValueError, RuntimeError) as error:
                raise RerankBlocked from error
            if not usable:
                raise RerankBlocked
            scores += [float(logits[row, 0].item()) for row in range(len(batch))]
    if not all(map(math.isfinite, scores)):
        raise RerankBlocked
    return scores


def reorder_window(query: str, ranked: list[Candidate], rerank_mode: str = "off") -> list[Candidate]:
    """``ranked`` with its first WINDOW candidates in the order of the reranker's scores, each carrying its score.
    Equal scores keep their order. Unchanged when the reranker is off."""
    if rerank_mode not in ("off", PAIR_RERANK_MODE):
        raise ValueError("unknown_rerank_mode")
    if rerank_mode == "off" or not ranked:
        return ranked
    window = ranked[:WINDOW]
    _places(window)  # refuse a passage listed twice before the reranker is loaded
    scores = _score_bge_pairs(query, [chunk_sparse_corpus(item.chunk) for item in window])
    reordered = [item._replace(score=score) for item, score in zip(window, scores)]
    return sorted(reordered, key=lambda item: -item.score) + ranked[WINDOW:]
