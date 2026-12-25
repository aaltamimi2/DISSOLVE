"""How the literature search ranks passages: word scores, their mix with vector scores, and the fusion of two orders.

Word scores are BM25 over the passages, with a small lexicon that lets an abbreviation find the full name and the other
way round. Every order here is part of the answer: terms are added, and equal scores kept, in a fixed order.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from array import array
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "their",
    "this", "to", "was", "were", "what", "which", "with",
}
_HYBRID_DENSE_WEIGHT = 0.55
_HYBRID_SPARSE_WEIGHT = 0.40
RRF_K = 60


def _tokens(value: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z0-9]+", value.casefold())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def _chunk_body_text(chunk: Mapping[str, Any]) -> str:
    if chunk.get("body") is not None:
        return str(chunk.get("body") or "")
    return str(chunk.get("text") or "")


def chunk_sparse_corpus(chunk: Mapping[str, Any]) -> str:
    """The text a passage is ranked and embedded on: for a table, its caption and footnotes too (``body_plus_rebound``).
    What a search returns is the passage's own text."""
    rebound = str(chunk.get("body_plus_rebound") or "").strip()
    if rebound:
        return rebound
    return _chunk_body_text(chunk)


class _PassageTerms:
    """What BM25 and the coverage statistic need to know of a corpus: which passages hold a word, how often, and how
    long each passage is."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.lengths: list[int] = []
        self.postings: dict[str, tuple[array, array]] = {}  # word -> numbers of the passages with it, counts there
        for number, text in enumerate(texts):
            tokens = _tokens(text)
            self.lengths.append(len(tokens))
            for token, count in Counter(tokens).items():
                numbers, counts = self.postings.setdefault(token, (array("i"), array("i")))
                numbers.append(number)
                counts.append(count)
        self.average_length = max(statistics.fmean(self.lengths), 1.0) if texts else 1.0

    def passages_with(self, token: str) -> tuple[Sequence[int], Sequence[int]]:
        return self.postings.get(token, ((), ()))

    def idf(self, token: str) -> float:
        count = len(self.passages_with(token)[0])
        return math.log(1.0 + (len(self.texts) - count + 0.5) / (count + 0.5))


#: The terms of the last two corpora counted (the served one and a library), newest first. They are looked up by the
#: passage texts themselves, so a corpus that grew, was replaced or was edited in memory is counted again.
_PASSAGE_TERMS: tuple[_PassageTerms, ...] = ()


def _passage_terms(chunks: Sequence[Mapping[str, Any]]) -> _PassageTerms:
    """The terms of ``chunks``, counted on the first search of a corpus: 0.5 s for the shipped 4,432 passages."""
    global _PASSAGE_TERMS
    texts = [chunk_sparse_corpus(chunk) for chunk in chunks]
    for held in _PASSAGE_TERMS:
        if held.texts == texts:  # a comparison of references where the index is the one already held
            return held
    terms = _PassageTerms(texts)
    _PASSAGE_TERMS = (terms, *_PASSAGE_TERMS[:1])
    return terms


def _bm25(query_tokens: list[str], terms: _PassageTerms) -> list[float]:
    scores = [0.0] * len(terms.lengths)
    for token in set(query_tokens):
        inverse = terms.idf(token)
        for number, count in zip(*terms.passages_with(token)):
            scores[number] += inverse * count * 2.2 / (
                count + 1.2 * (0.25 + 0.75 * terms.lengths[number] / terms.average_length))
    return scores


_LEXICON_KINDS = frozenset({
    "general_chemistry", "iupac_nomenclature", "engine_data_table",
})
_LEXICON_PATH = Path(__file__).resolve().parent / "data" / "lexicon.v1.json"


@lru_cache(maxsize=1)
def _committed_lexicon() -> list[dict[str, Any]]:
    """Abbreviations and the phrases they stand for. An entry whose source is evaluation material is refused."""
    lexicon = []
    for item in json.loads(_LEXICON_PATH.read_text(encoding="utf-8")).get("entries") or []:
        token = str(item.get("token") or "").strip().casefold()
        expansions = [str(phrase).strip() for phrase in item.get("expansions") or [] if str(phrase).strip()]
        provenance = item.get("provenance") or {}
        source = str(provenance.get("source") or "").strip().casefold()
        if not token or not expansions:
            raise ValueError("lexicon_entry_incomplete")
        if str(provenance.get("kind") or "").strip() not in _LEXICON_KINDS:
            raise ValueError("lexicon_kind_forbidden")
        if not source or any(marker in source for marker in ("gold", "error_analysis", "error-analysis", "needle")):
            raise ValueError("lexicon_source_forbidden")
        lexicon.append({"token": token, "expansions": expansions})
    return lexicon


_EXPANSION_STOP = frozenset({
    "low", "high", "linear", "density", "vinyl", "alcohol", "solvent",
    "methyl", "ethyl", "ether", "acid", "targeted", "recovery",
    "precipitation", "poly", "ethylene", "common", "name",
})


def _bm25_query_tokens(query: str) -> list[str]:
    """The query's words, then what the lexicon adds: the telling words of an abbreviation's phrases if the query has
    the abbreviation, and the abbreviation if it has one of the phrases."""
    tokens = _tokens(query)
    present, seen = set(tokens), set(tokens)
    folded_query = str(query or "").casefold()

    def asked(phrase: str) -> bool:
        words = _tokens(phrase)
        return phrase.casefold() in folded_query or len(words) >= 2 and present.issuperset(words)

    extra: list[str] = []
    for entry in _committed_lexicon():
        added: list[str] = []
        if entry["token"] in present:
            words = [word for phrase in entry["expansions"] for word in _tokens(phrase)]
            added = [word for word in words if len(word) >= 6 and word not in _EXPANSION_STOP]
        elif any(map(asked, entry["expansions"])):
            added = [entry["token"]]
        for word in added:
            if word not in seen:
                seen.add(word)
                extra.append(word)
    return tokens + extra


def _query_sparse_raw(query: str, terms: _PassageTerms) -> list[float]:
    """The BM25 score of every passage. A passage that shares a word with the query as asked keeps that score; the words
    the lexicon adds only let further passages in, at most level with the best of those."""
    tokens, expanded = _tokens(query), _bm25_query_tokens(query)
    scores = _bm25(tokens, terms)
    if expanded == tokens:
        return scores
    best = max(scores, default=0.0) or math.inf
    return [score or min(added, best) for score, added in zip(scores, _bm25(expanded, terms))]


def _coverage_from_sparse(
    query: str,
    chunks: Sequence[Mapping[str, Any]],
    terms: _PassageTerms,
    sparse_raw: Sequence[float],
) -> tuple[dict[str, float], float]:
    query_tokens = set(_tokens(query))
    query_mass = sum(terms.idf(token) for token in query_tokens)
    matched: list[list[float]] = [[] for _ in terms.texts]
    for token in query_tokens:
        value = terms.idf(token)
        for number in terms.passages_with(token)[0]:
            matched[number].append(value)
    coverage_by_id: dict[str, float] = {}
    gated: list[float] = []
    for chunk, values, raw in zip(chunks, matched, sparse_raw):
        coverage = sum(values) / query_mass if query_mass > 0 else 0.0
        coverage_by_id[str(chunk["chunk_id"])] = coverage
        if float(raw) > 0:
            gated.append(coverage)
    return coverage_by_id, (max(gated) if gated else 0.0)


def coverage_star(index: Mapping[str, Any], query: str) -> float:
    chunks = list(index.get("chunks") or [])
    terms = _passage_terms(chunks)
    _coverage_by_id, star = _coverage_from_sparse(query, chunks, terms, _bm25(_tokens(query), terms))
    return star


def _abstention_floor(index: Mapping[str, Any]) -> float | None:
    block = index.get("abstention")
    if not isinstance(block, Mapping) or block.get("floor") is None:
        return None
    return float(block["floor"])


class Candidate(NamedTuple):
    """One passage of a ranking and the scores that placed it."""

    score: float
    sparse: float
    dense: float
    boost: float
    chunk: Mapping[str, Any]
    sparse_raw: float

    @property
    def chunk_id(self) -> str:
        return str(self.chunk["chunk_id"])


@dataclass
class _RankedCandidates:
    """One search: what the query's words say about the corpus, then the ranking. The served tool renders ``ranked``
    into rows and the observer reads the same object, so an observation cannot drift from what the tool answers.

    ``coverage_star``, which the gate reads, is the largest share of the query's word weight that a passage matched by
    the expanded query holds. The ``coverage_star()`` that a served result displays goes by the query as it was typed.
    """

    chunks: list[dict[str, Any]]
    sparse_raw: list[float]
    coverage_by_id: dict[str, float]
    coverage_star: float
    floor: float | None
    ranked: list[Candidate] = field(default_factory=list)
    pair_logits: dict[str, float] = field(default_factory=dict)
    query_vector: list[float] | None = None

    @property
    def gated(self) -> bool:
        return self.floor is not None and self.coverage_star < self.floor

    def zero_hit_reason(self, *, gate: bool = True) -> str | None:
        """Why nothing is ranked, if nothing is; ``gate`` says whether the floor is applied."""
        if not self.chunks:
            return "empty_corpus"
        if gate and self.gated:
            return "abstained_below_floor"
        if max(self.sparse_raw) <= 0:
            return "no_sparse_match"
        return None


def _match_words(index: Mapping[str, Any], query: str, expand: bool = True) -> _RankedCandidates:
    """A search before anything is ranked; without ``expand``, by the query's own words only."""
    chunks = list(index.get("chunks") or [])
    terms = _passage_terms(chunks)
    sparse_raw = _query_sparse_raw(query, terms) if expand else _bm25(_tokens(query), terms)
    coverage_by_id, star = _coverage_from_sparse(query, chunks, terms, sparse_raw)
    return _RankedCandidates(chunks, sparse_raw, coverage_by_id, star, _abstention_floor(index))


def _section_boost(chunk: Mapping[str, Any]) -> float:
    origin = chunk.get("section_origin")
    if origin == "inherited_from_stack":
        section = ""
    else:
        section = str(chunk.get("section") or "").casefold()
    return 0.05 if any(word in section for word in ("abstract", "result", "conclusion", "method")) else 0.0


def _population_zscores(values: Sequence[float]) -> list[float]:
    """Standard deviations above the mean; zeros where the values do not differ."""
    variance = statistics.pvariance(values) if len(values) > 1 else 0.0
    if variance <= 0.0:
        return [0.0] * len(values)
    mean, scale = statistics.fmean(values), math.sqrt(variance)
    return [(value - mean) / scale for value in values]


def _best_first(candidates: Iterable[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda item: (-item.score, str(item.chunk.get("title")), item.chunk["chunk_id"]))


def _zscore_ranking(
    chunks: Sequence[Mapping[str, Any]], sparse_raw: Sequence[float], dense: Sequence[float],
    w_dense: float, w_sparse: float,
) -> list[Candidate]:
    """The served hybrid: word score and cosine, each standardized over the passages with a word of the query."""
    matched = [number for number, raw in enumerate(sparse_raw) if raw > 0]
    z_dense = _population_zscores([dense[number] for number in matched])
    z_sparse = _population_zscores([sparse_raw[number] for number in matched])
    return _best_first(
        Candidate(w_dense * dense_z + w_sparse * sparse_z, sparse_z, dense_z, 0.0, chunks[number], sparse_raw[number])
        for number, dense_z, sparse_z in zip(matched, z_dense, z_sparse)
    )


def _boosted_ranking(
    chunks: Sequence[Mapping[str, Any]], sparse_raw: Sequence[float], dense: Sequence[float],
    w_dense: float, w_sparse: float, *, words_only: bool = False,
) -> list[Candidate]:
    """Sparse and dense search, and the hybrid of a library built with another encoder: the word score as a share of
    the best one, the cosine as it is, and a boost for some sections. A passage without a word of the query is left out,
    except that by ``words_only`` its boost can bring it in."""
    best = max(sparse_raw)
    candidates = []
    for chunk, raw, cosine in zip(chunks, sparse_raw, dense):
        sparse, boost = raw / best, _section_boost(chunk)
        score = w_dense * cosine + w_sparse * sparse + boost
        if (score if words_only else raw) > 0:
            candidates.append(Candidate(score, sparse, cosine, boost, chunk, raw))
    return _best_first(candidates)


def _places(ranked: Sequence[Candidate]) -> dict[str, int]:
    """chunk id -> its place in ``ranked``, from one. A passage listed twice is refused."""
    places = {item.chunk_id: place for place, item in enumerate(ranked, 1)}
    if len(places) != len(ranked):
        raise ValueError("rrf_duplicate")
    return places


def fuse_rrf60(before: Sequence[Candidate], pair: Sequence[Candidate]) -> list[Candidate]:
    """``before`` by reciprocal-rank fusion with ``pair``, another order of the same candidates. Equal scores keep the
    order of ``before``."""
    place_before, place_pair = _places(before), _places(pair)
    if place_before.keys() != place_pair.keys():
        raise ValueError("rrf_membership")
    fused = [
        item._replace(score=1.0 / (RRF_K + place_before[item.chunk_id]) + 1.0 / (RRF_K + place_pair[item.chunk_id]))
        for item in before
    ]
    return sorted(fused, key=lambda item: -item.score)
