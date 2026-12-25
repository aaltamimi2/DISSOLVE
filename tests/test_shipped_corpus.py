"""Checks of the release the package ships that need neither the query encoder nor the reranker, nor the canonical
documents it was built from: its ranking, its chunks and its text."""
import json
import re
from hashlib import sha256
from pathlib import Path

import pytest

from dissolve import corpus, pair_reranker, research
from dissolve.contracts import parse_tool_result

ANSWERS = Path(__file__).with_name("fixtures") / "shipped_ranking_answer.v1.json"
WAYS = {"sparse": ("sparse", "off"), "dense": ("dense", "off"), "hybrid": ("hybrid", "off"),
        "hybrid, reranked": ("hybrid", "on")}


@pytest.fixture(scope="module")
def shipped() -> dict:
    return corpus.read_release(corpus.SHIPPED)[1]


def _ranking(monkeypatch, shipped: dict, query: str, vector_of: str) -> dict:
    """The served top ten in each way of searching. The stored vector of the passage ``vector_of`` stands in for the
    query's, and the share of the query's words that a passage holds for the reranker's score."""
    vector = shipped["dense"]["vectors"][shipped["dense"]["chunk_ids"].index(vector_of)]
    words = set(re.findall(r"\w+", query.casefold()))

    def encoder(texts, model_name=None):
        assert texts == [f"Represent this sentence for searching relevant passages: {query}"]
        return model_name, [vector]

    monkeypatch.setattr(research, "_dense_vectors", encoder)
    monkeypatch.setattr(pair_reranker, "_score_bge_pairs", lambda asked, passages: [
        len(words & set(re.findall(r"\w+", passage.casefold()))) / len(words) for passage in passages])
    found = {}
    for name, (mode, rerank) in WAYS.items():
        monkeypatch.setenv("DISSOLVE_PAIR_RERANK", rerank)
        data = parse_tool_result(research.search_literature_corpus(query, top_k=10, retrieval_mode=mode))["data"]
        assert data["pair_reranker"] == ("BAAI/bge-reranker-base" if rerank == "on" else None)
        found[name] = [[row["chunk_id"], row["final_score"]] for row in data["results"]]
    return found


def _as_installed(monkeypatch, home: Path) -> None:
    for name in ("DISSOLVE_LITERATURE_ENGINE", "DISSOLVE_LITERATURE_GATE", "DISSOLVE_CORPUS_DIR",
                 "DISSOLVE_BGE10_MANIFEST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DISSOLVE_RESEARCH_HOME", str(home))


def test_the_served_ranking_is_unchanged(monkeypatch, tmp_path, shipped):
    _as_installed(monkeypatch, tmp_path)
    for case in json.loads(ANSWERS.read_text(encoding="utf-8"))["cases"]:
        found = _ranking(monkeypatch, shipped, case["query"], case["query_vector_of"])
        for name, expected in case["top_ten"].items():
            assert [row[0] for row in found[name]] == [row[0] for row in expected], (case["query"], name)
            assert [row[1] for row in found[name]] == pytest.approx([row[1] for row in expected], abs=1e-6)


def test_the_shipped_chunks_come_out_of_the_chunker_again(shipped):
    """The canonical documents are not published. Each paper is put together again from its chunks, each as one
    block, and has to be cut at the same places under the same ids."""
    papers: dict[str, list[dict]] = {}
    for row in shipped["chunks"]:
        papers.setdefault(row["paper_sha256"], []).append(row)
    assert len(papers) == 89 and len(shipped["chunks"]) == 4432
    keys = ("chunk_id", "sha256", "document_id", "paper_sha256", "char_start", "char_end", "body", "token_estimate")
    for sha, rows in papers.items():
        text, blocks = "", []
        for row in sorted(rows, key=lambda row: row["char_start"]):
            text = text.ljust(row["char_start"]) + row["body"]
            blocks.append({"char_start": row["char_start"], "char_end": row["char_end"]})
        again = corpus.chunk_records({"canonical_text": text, "blocks": blocks}, sha)
        assert [[row[key] for key in keys] for row in again] == [[row[key] for key in keys] for row in rows]


def test_the_shipped_text_is_clean_and_its_hashes_hold(shipped):
    assert len({row["chunk_id"] for row in shipped["chunks"]}) == len(shipped["chunks"])
    assert shipped["dense"]["chunk_ids"] == [row["chunk_id"] for row in shipped["chunks"]]
    for row in shipped["chunks"]:
        assert row["char_end"] - row["char_start"] == len(row["body"]), row["chunk_id"]
        assert row["sha256"] == sha256(row["body"].encode("utf-8")).hexdigest(), row["chunk_id"]
        assert "\u25e6" not in row["body"], row["chunk_id"]  # the white bullet some PDFs give for a degree sign
        assert "\u00ad" not in row["body"], row["chunk_id"]  # a soft hyphen splits a word for the search
