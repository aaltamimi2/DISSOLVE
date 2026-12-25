from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from dissolve import rag90_search, research
from dissolve.contracts import parse_tool_result

FIXTURE = Path(__file__).with_name("fixtures") / "rag90_known_answer.v1.json"
STORED_VECTOR_FIXTURE = FIXTURE.with_name("rag90_stored_vector_answer.v1.json")
PAPER = "a" * 64


def _chunk(chunk_id: str, body: str) -> dict:
    return {
        "chunk_id": chunk_id, "document_id": "d1", "paper_sha256": PAPER, "title": "Fixture", "body": body,
        "text": body, "section": "methods", "section_origin": "parser_supplied", "char_start": 0,
        "char_end": len(body), "page": 1,
    }


def _index(ids: list[str]) -> dict:
    return {
        "schema": research._INDEX_SCHEMA, "knowledgebase": research._PRODUCT_KNOWLEDGEBASE,
        "documents": [{"document_id": "d1", "sha256": PAPER, "title": "Fixture"}],
        "chunks": [_chunk(chunk_id, f"passage {chunk_id}") for chunk_id in ids],
    }


def _search(monkeypatch, index: dict, *, top_k: int = 5, mode: str = "hybrid",
            query: str = "solvents for polystyrene", library: str = research._PRODUCT_KNOWLEDGEBASE) -> dict:
    monkeypatch.setattr(research, "_load_index", lambda kb: index)
    return parse_tool_result(research.search_literature_corpus(query, library, top_k=top_k, retrieval_mode=mode))


def test_the_served_ranking_stays_unless_the_rag90_engine_is_selected(monkeypatch):
    monkeypatch.delenv("DISSOLVE_LITERATURE_ENGINE", raising=False)
    assert research.literature_engine() == "served"
    monkeypatch.setenv("DISSOLVE_LITERATURE_ENGINE", "rag90")
    assert research.literature_engine() == "rag90"


def test_rag90_rows_keep_the_designs_order_and_ask_for_equal_text(monkeypatch):
    ids = ["T5-c", "T5-a", "T5-d", "T5-b"]
    asked = []
    monkeypatch.setenv("DISSOLVE_LITERATURE_ENGINE", "rag90")
    monkeypatch.setattr(rag90_search, "chunk_ids", lambda: frozenset(ids))
    monkeypatch.setattr(rag90_search, "search", lambda query, budget: asked.append(budget) or ["T5-d", "T5-a"])
    result = _search(monkeypatch, _index(ids), top_k=5)
    rows = result["data"]["results"]
    assert [row["chunk_id"] for row in rows] == ["T5-d", "T5-a"]
    assert [row["citation_id"] for row in rows] == ["C1", "C2"]
    assert asked == [5 * research.RAG90_CHARS_PER_PASSAGE]
    assert result["data"]["literature_engine"] == research.RAG90_ENGINE_ID


def test_rag90_refuses_a_corpus_it_was_not_built_on(monkeypatch):
    monkeypatch.setenv("DISSOLVE_LITERATURE_ENGINE", "rag90")
    monkeypatch.setattr(rag90_search, "chunk_ids", lambda: frozenset({"T5-a", "T5-b"}))
    monkeypatch.setattr(rag90_search, "search", lambda query, budget: pytest.fail("ranked a foreign corpus"))
    result = _search(monkeypatch, _index(["T5-a", "T5-b", "T5-extra"]))
    assert result["data"]["error_code"] == "retrieval_failed"
    assert "rag90_corpus_mismatch" in result["data"]["error"]


def test_a_library_of_the_user_keeps_the_served_ranking(monkeypatch):
    index = {**_index(["a", "b"]), "knowledgebase": "user-library"}
    index["dense"] = {**research._BGE_RECIPE, "chunk_ids": ["a", "b"], "vectors": [[1.0] + [0.0] * 767] * 2}
    monkeypatch.setattr(research, "_query_vector", lambda dense, query: [1.0] + [0.0] * 767)
    monkeypatch.setenv("DISSOLVE_PAIR_RERANK", "off")
    monkeypatch.delenv("DISSOLVE_LITERATURE_ENGINE", raising=False)
    served = _search(monkeypatch, index, query="passage", library="user-library")
    monkeypatch.setenv("DISSOLVE_LITERATURE_ENGINE", "rag90")
    monkeypatch.setattr(rag90_search, "search", lambda query, budget: pytest.fail("ranked a library of the user"))
    assert _search(monkeypatch, index, query="passage", library="user-library") == served
    assert [row["chunk_id"] for row in served["data"]["results"]] == ["a", "b"]


def test_without_onnxruntime_the_search_tool_answers_with_its_own_error(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)  # as if it were not installed
    index = _index(["T5-a", "T5-b"])
    monkeypatch.setenv("DISSOLVE_LITERATURE_ENGINE", "rag90")
    monkeypatch.setattr(rag90_search, "chunk_ids", lambda: frozenset({"T5-a", "T5-b"}))
    refused = _search(monkeypatch, index)["data"]
    assert (refused["success"], refused["error_code"]) == (False, "retrieval_failed")
    assert refused["error"].startswith("rag90 search needs the onnxruntime package: ")
    # the int8 query encoder of the served ranking needs it as well
    monkeypatch.delenv("DISSOLVE_LITERATURE_ENGINE")
    monkeypatch.setattr(research, "_onnx_query_encoder", lambda: research._OnnxQueryEncoder(tmp_path, tmp_path))
    index["dense"] = {**research._BGE_RECIPE, "chunk_ids": ["T5-a", "T5-b"], "vectors": [[1.0] + [0.0] * 767] * 2}
    refused = _search(monkeypatch, index, query="passage")["data"]
    assert (refused["success"], refused["error_code"]) == (False, "retrieval_failed")
    assert refused["error"].startswith("DISSOLVE_BGE_ONNX_INT8 needs the onnxruntime package: ")


def test_sparse_and_dense_requests_keep_the_served_ranking(monkeypatch):
    monkeypatch.setenv("DISSOLVE_LITERATURE_ENGINE", "rag90")
    monkeypatch.setattr(rag90_search, "search", lambda query, budget: pytest.fail("rag90 answered a sparse request"))
    result = _search(monkeypatch, _index(["T5-a", "T5-b"]), mode="sparse")
    assert "literature_engine" not in result["data"]


def test_the_packaged_tree_has_no_absolute_paths_and_no_coverage_package():
    sources = list(rag90_search.ROOT.rglob("*.py"))
    assert sources
    assert not [str(path) for path in sources if "/home/" in path.read_text(encoding="utf-8")]
    assert not list(rag90_search.ROOT.rglob("coverage/__init__.py"))


def test_both_designs_rank_the_same_passages_and_unknown_designs_are_refused():
    passages = [rag90_search.ROOT / "candidates" / design / "passages.jsonl" for design in rag90_search.DESIGNS.values()]
    assert len({path.read_bytes() for path in passages}) == 1
    with pytest.raises(ValueError, match="unknown rag90 design"):
        rag90_search.search("solvents for polystyrene", 7_000, design="combo-v3")


def test_rag90_chunk_set_matches_the_complete_shipped_89_paper_release():
    from dissolve import corpus
    release = corpus.read_release(corpus.SHIPPED)[1]
    assert len(release["documents"]) == 89
    assert len(rag90_search.chunk_ids()) == 4432
    assert rag90_search.chunk_ids() == frozenset(row["chunk_id"] for row in release["chunks"])


@pytest.mark.skipif(not os.getenv("DISSOLVE_BGE_ONNX_INT8"), reason="needs the pinned int8 BGE encoder")
@pytest.mark.parametrize(("design", "fixture"), [
    ("rag90-final-v1", FIXTURE),
    ("ensemble-v4", FIXTURE.with_name("rag90_ensemble_v4_known_answer.v1.json")),
])
def test_the_package_reproduces_the_frozen_candidates_lists(design, fixture):
    fixture = json.loads(fixture.read_text(encoding="utf-8"))
    for case in fixture["cases"]:
        for budget in fixture["budgets"]:
            assert rag90_search.search(case["query"], budget, design=design) == case["lists"][str(budget)], (
                case["query"], budget)


class _StoredVectors:
    """Stands in for the query encoder, which few machines have: a query gets the stored vector of the passage whose
    words match it best."""

    def __init__(self, searcher):
        self.searcher = searcher

    def encode_query(self, query: str) -> list[float]:
        scores = self.searcher.sparse_scores(query)
        return self.searcher.vectors[scores.index(max(scores))].tolist()


def _stored_vector_lists() -> dict:
    """Both designs' lists for the known-answer questions, with stored vectors for the queries. Run in a process of its
    own: the frozen code fills sys.modules. What else it changes must be back after a search."""
    import huggingface_hub
    sys.modules["onnxruntime"] = types.SimpleNamespace(InferenceSession=None)
    huggingface_hub.hf_hub_download = lambda *args, **kwargs: "no-tokenizer"
    os.environ["DISSOLVE_BGE_ONNX_INT8"] = "no-encoder"
    os.environ["OMP_NUM_THREADS"] = "3"
    for name in ("CUDA_VISIBLE_DEVICES", "MKL_NUM_THREADS"):
        os.environ.pop(name, None)
    before = (dict(os.environ), list(sys.path), sys.dont_write_bytecode)
    lists = {}
    for design in rag90_search.DESIGNS:
        with rag90_search._process_kept():
            module = rag90_search._module(design)
            ensemble = module._ensemble() if design == "rag90-final-v1" else module
            rankers = ensemble._rankers()
        for arm in rankers.values():
            frozen = arm.Searcher.__init__.__globals__
            tokenizer = json.loads((Path(arm.__file__).parent / "index" / "meta.json").read_text(encoding="utf-8"))
            frozen["sha256_file"] = lambda path, real=frozen["sha256_file"], wanted=tokenizer["tokenizer_sha256"]: (
                wanted if path.name == "no-tokenizer" else real(path))
            arm._engine().encoder = _StoredVectors(arm._engine())
        known = json.loads(FIXTURE.read_text(encoding="utf-8"))
        lists[design] = [[rag90_search.search(case["query"], budget, design=design) for budget in known["budgets"]]
                         for case in known["cases"]]
        assert (dict(os.environ), list(sys.path), sys.dont_write_bytecode) == before
    return lists


def test_the_ranking_is_unchanged_with_stored_vectors_for_the_queries():
    """The known answers above need the pinned encoder; this check of the same questions runs everywhere. It also checks
    that a search leaves the environment, sys.path and the bytecode switch of its process as they were."""
    done = subprocess.run([sys.executable, __file__], capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == json.loads(STORED_VECTOR_FIXTURE.read_text(encoding="utf-8"))["lists"]


def test_rankers_asking_for_the_same_encoder_file_share_one_session(monkeypatch):
    try:
        import onnxruntime
    except ImportError:
        onnxruntime = types.SimpleNamespace(SessionOptions=lambda: types.SimpleNamespace(
            intra_op_num_threads=0, inter_op_num_threads=0))
        monkeypatch.setitem(sys.modules, "onnxruntime", onnxruntime)
    opened = []

    class Session:
        def __init__(self, path, options=None, providers=None, **kwargs):
            opened.append((path, kwargs))

    monkeypatch.setattr(onnxruntime, "InferenceSession", Session, raising=False)
    monkeypatch.setattr(rag90_search, "_SESSIONS", {})
    one, four = onnxruntime.SessionOptions(), onnxruntime.SessionOptions()
    one.intra_op_num_threads = one.inter_op_num_threads = 1
    four.intra_op_num_threads = 4
    with rag90_search._shared_sessions():
        first = onnxruntime.InferenceSession("encoder.onnx", one, providers=["CPUExecutionProvider"])
        again = onnxruntime.InferenceSession("encoder.onnx", one, providers=["CPUExecutionProvider"])
        other_file = onnxruntime.InferenceSession("reranker.onnx", one, providers=["CPUExecutionProvider"])
        other_threads = onnxruntime.InferenceSession("encoder.onnx", four, providers=["CPUExecutionProvider"])
        unusual = onnxruntime.InferenceSession("encoder.onnx", one, providers=["CPUExecutionProvider"], provider_options=[{}])
    assert again is first
    assert len({id(first), id(other_file), id(other_threads), id(unusual)}) == 4
    assert [path for path, _ in opened] == ["encoder.onnx", "reranker.onnx", "encoder.onnx", "encoder.onnx"]
    assert onnxruntime.InferenceSession is Session


if __name__ == "__main__":  # the child process of the stored-vector check; its output is the fixture's "lists"
    print(json.dumps(_stored_vector_lists()))
