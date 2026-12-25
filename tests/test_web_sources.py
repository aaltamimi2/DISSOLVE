"""The searches of outside literature and patent sources, on canned replies: what is asked and what is read from it.
The stand-in sits under urllib, so the search code runs whole wherever it lives."""
import email.message
import io
import json
import urllib.error
import urllib.request
from urllib.parse import parse_qsl, urlsplit
from urllib.response import addinfourl

import pytest

from dissolve.contracts import parse_tool_result
from dissolve.research import search_patent_literature, search_scholarly_literature

KEYS = {"SERPAPI_KEY": "serp-secret", "WOS_STARTER_API_KEY": "wos-secret", "PATENTSVIEW_API_KEY": "patents-secret"}


class _Web(urllib.request.HTTPSHandler):
    """Answers every request from `pages` (host -> body, status or error) and keeps what was asked."""

    def __init__(self):
        super().__init__()
        self.pages, self.asked, self.length = {}, [], None

    def https_open(self, request):
        address = urlsplit(request.full_url)
        self.asked.append(
            (address.hostname + address.path, dict(parse_qsl(address.query)), dict(request.header_items())))
        page = self.pages[address.hostname]
        if isinstance(page, Exception):
            raise page
        headers = email.message.Message()
        if self.length is not None:
            headers["Content-Length"] = str(self.length)
        status = page if isinstance(page, int) else 200
        body = page if isinstance(page, bytes) else b"" if status != 200 else json.dumps(page).encode()
        reply = addinfourl(io.BytesIO(body), headers, request.full_url, status)
        reply.msg = "reason"
        return reply


@pytest.fixture
def web(monkeypatch):
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)
    handler = _Web()
    urllib.request.install_opener(urllib.request.build_opener(handler))
    yield handler
    urllib.request.install_opener(None)


def _scholarly(query="LDPE dissolution", **options) -> dict:
    return parse_tool_result(search_scholarly_literature(query, **options))["data"]


def _patents(query="LDPE dissolution", **options) -> dict:
    return parse_tool_result(search_patent_literature(query, **options))["data"]


ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
 <entry><id>http://arxiv.org/abs/2401.00001v1</id><published>2024-01-05T00:00:00Z</published>
  <title>Polymer
   dissolution &amp;amp; recovery</title><summary> An &lt;i&gt;abstract&lt;/i&gt;. </summary>
  <author><name>A. One</name></author><author><name>B. Two</name></author>
  <arxiv:doi>10.1/abc</arxiv:doi><arxiv:journal_ref>J. Poly. 1</arxiv:journal_ref>
  <link href="http://arxiv.org/abs/2401.00001v1" rel="alternate" type="text/html"/>
  <link href="http://arxiv.org/pdf/2401.00001v1" rel="related" type="application/pdf"/></entry>
 <entry><id>http://arxiv.org/abs/1901.00002v2</id><published>2019-01-05T00:00:00Z</published>
  <title>Older</title></entry>
</feed>"""


def test_arxiv_feed(web):
    web.pages["export.arxiv.org"] = ATOM
    found = _scholarly("The LDPE dissolution of a film", max_results=3)
    [(address, asked, headers)] = web.asked
    assert address == "export.arxiv.org/api/query"
    assert asked == {"search_query": "all:ldpe AND all:dissolution AND all:film", "start": "0", "max_results": "3",
                     "sortBy": "relevance"}
    assert "DISSOLVE" in headers["User-agent"]
    first, second = found["results"]
    assert first == {
        "title": "Polymer dissolution & recovery", "source": "arXiv", "authors": ["A. One", "B. Two"], "year": 2024,
        "doi": "10.1/abc", "url": "https://arxiv.org/abs/2401.00001v1", "pdf_url": "http://arxiv.org/pdf/2401.00001v1",
        "abstract": "An abstract .", "journal": "J. Poly. 1", "citation_id": "C1"}
    assert second == {"title": "Older", "source": "arXiv", "authors": [], "year": 2019, "doi": None, "pdf_url": None,
                      "url": "https://arxiv.org/abs/1901.00002v2", "abstract": None, "citation_id": "C2"}
    assert (found["result_count"], found["sources_completed"], found["sources_unavailable"]) == (2, ["arxiv"], [])


ARXIV_PAGE = b"""<html><body><ol>
<li class="arxiv-result"><p class="list-title"><a href="https://arxiv.org/abs/2401.00001">arXiv:2401.00001</a>
 <span>[<a href="https://arxiv.org/pdf/2401.00001">pdf</a>]</span></p>
 <p class="title is-5 mathjax">Polymer <span class="search-hit">dissolution</span></p>
 <p class="authors"><span>Authors:</span> <a href="/a/one">A. One</a>, <a href="/a/two">B. Two</a></p>
 <p class="abstract mathjax"><span class="abstract-short">Cut ...</span>
  <span class="abstract-full" style="display: none;">The whole <span class="search-hit">text</span>.</span> after</p>
 <p class="is-size-7"><span>Submitted</span> 5 January, 2024; <span>announced</span> January 2024.</p></li>
<li class="arxiv-result"><p class="title is-5 mathjax">Second</p></li>
<li class="arxiv-result"><p class="title is-5 mathjax">Third</p></li></ol></body></html>"""


@pytest.mark.parametrize("feed", [503, b"<feed", urllib.error.URLError("refused")])
def test_arxiv_search_page_when_the_feed_fails(web, feed):
    web.pages.update({"export.arxiv.org": feed, "arxiv.org": ARXIV_PAGE})
    found = _scholarly(max_results=2)
    address, asked, _ = web.asked[1]
    assert (address, asked["query"], asked["searchtype"]) == ("arxiv.org/search/", "LDPE dissolution", "all")
    assert found["results"] == [
        {"title": "Polymer dissolution", "source": "arXiv", "authors": ["A. One", "B. Two"], "year": 2024, "doi": None,
         "url": "https://arxiv.org/abs/2401.00001", "pdf_url": "https://arxiv.org/pdf/2401.00001",
         "abstract": "The whole text .", "citation_id": "C1"},
        {"title": "Second", "source": "arXiv", "authors": [], "year": None, "doi": None, "url": None, "pdf_url": None,
         "abstract": None, "citation_id": "C2"}]


SCHOLAR = {"organic_results": [
    {"title": "Solvent recycling", "link": "https://example.org/1", "snippet": "We dissolve ...",
     "publication_info": {"summary": "A One, B Two - Journal, 2021 - example.org", "authors": [{"name": "A One"}]},
     "resources": [{"file_format": "HTML", "link": "https://example.org/1.html"},
                   {"file_format": "PDF", "link": "https://example.org/1.pdf"}],
     "inline_links": {"cited_by": {"total": 12}}},
    {"title": "No details"}]}


def test_google_scholar(web):
    web.pages["serpapi.com"] = SCHOLAR
    found = _scholarly(sources=["google_scholar"], year_low=2020)
    [(address, asked, _)] = web.asked
    assert address == "serpapi.com/search"
    assert asked == {"engine": "google_scholar", "api_key": "serp-secret", "q": "LDPE dissolution", "num": "6",
                     "as_ylo": "2020"}
    assert found["results"] == [
        {"title": "Solvent recycling", "source": "Google Scholar", "authors": ["A One"], "year": 2021, "doi": None,
         "url": "https://example.org/1", "pdf_url": "https://example.org/1.pdf", "abstract": "We dissolve ...",
         "cited_by": 12, "citation_id": "C1"},
        {"title": "No details", "source": "Google Scholar", "authors": [], "year": None, "doi": None, "url": None,
         "pdf_url": None, "abstract": None, "citation_id": "C2"}]


WOS = {"hits": [
    {"uid": "WOS:1", "title": "Polyolefin solvents", "names": {"authors": [{"displayName": "One, A."}]},
     "source": {"publishYear": 2022, "sourceTitle": "GREEN CHEM"}, "identifiers": {"doi": "10.1/ABC"},
     "citations": [{"db": "WOS", "count": 3}]}]}


@pytest.mark.parametrize("query,years,sent", [
    ("LDPE dissolution", {}, "TS=(LDPE dissolution)"),
    ("LDPE dissolution", {"year_low": 2020}, "TS=(LDPE dissolution) AND PY=(2020-2100)"),
    ("AU=One", {"year_high": 2022}, "AU=One AND PY=(1900-2022)"),
    ("TS=(LDPE) AND PY=(2021)", {"year_low": 2020}, "TS=(LDPE) AND PY=(2021)"),
])
def test_web_of_science(web, query, years, sent):
    web.pages["api.clarivate.com"] = WOS
    found = _scholarly(query, sources=["web_of_science"], **years)
    [(address, asked, headers)] = web.asked
    assert address == "api.clarivate.com/apis/wos-starter/v1/documents"
    assert asked == {"db": "WOS", "q": sent, "limit": "6", "page": "1", "sortField": "PY+D"}
    assert headers["X-apikey"] == "wos-secret"
    assert found["results"] == [
        {"title": "Polyolefin solvents", "source": "Web of Science", "authors": ["One, A."], "year": 2022,
         "doi": "10.1/ABC", "url": "https://www.webofscience.com/wos/woscc/full-record/WOS:1", "pdf_url": None,
         "abstract": None, "journal": "GREEN CHEM", "cited_by": 3, "citation_id": "C1"}]


def test_all_scholarly_sources_together(web, monkeypatch):
    web.pages.update({"export.arxiv.org": ATOM, "serpapi.com": SCHOLAR, "api.clarivate.com": WOS})
    found = _scholarly(sources=["all"])
    assert found["sources_completed"] == ["arxiv", "google_scholar", "web_of_science"]
    # the same DOI from arXiv and Web of Science is one result
    assert {row["title"] for row in found["results"]} == {
        "Polymer dissolution & recovery", "Older", "Solvent recycling", "No details"}
    assert [row["citation_id"] for row in found["results"]] == ["C1", "C2", "C3", "C4"]
    # a year that is not known is kept, one outside the range is not
    found = _scholarly(sources=["all"], year_low=2022, year_high=2024)
    assert {row["title"] for row in found["results"]} == {"Polymer dissolution & recovery", "No details"}
    # a source that cannot answer is named with its reason; the others still count
    monkeypatch.delenv("SERPAPI_KEY")
    web.pages["api.clarivate.com"] = 500
    found = _scholarly(sources=["all"])
    assert found["sources_completed"] == ["arxiv"] and found["result_count"] == 2
    assert found["sources_unavailable"] == [
        {"source": "google_scholar", "reason": "missing_credentials", "required_env": "SERPAPI_KEY"},
        {"source": "web_of_science", "reason": "request_failed",
         "message": "Web of Science request failed with HTTP 500"}]
    refused = _scholarly(sources=["google_scholar", "web_of_science"])
    assert (refused["success"], refused["error_code"]) == (False, "research_sources_unavailable")


def _atom(*published) -> bytes:
    """An arXiv feed with one paper per year of ``published``, in this order."""
    return b'<feed xmlns="http://www.w3.org/2005/Atom">' + "".join(
        f"<entry><id>http://arxiv.org/abs/{n}</id><published>{year}-06-01T00:00:00Z</published><title>arXiv {n}</title>"
        "</entry>" for n, year in enumerate(published, 1)).encode() + b"</feed>"


def test_the_sources_take_turns_before_the_cut(web):
    scholar = {"organic_results": [{"title": f"Scholar {n}", "link": f"https://example.org/{n}"} for n in range(1, 7)]}
    wos = {"hits": [{"uid": f"WOS:{n}", "title": f"WoS {n}"} for n in range(1, 3)]}
    web.pages.update({"export.arxiv.org": _atom(*[2024] * 6), "serpapi.com": scholar, "api.clarivate.com": wos})

    def titles(**options):
        return [row["title"] for row in _scholarly(**options)["results"]]

    assert titles(sources=["all"]) == ["arXiv 1", "Scholar 1", "WoS 1", "arXiv 2", "Scholar 2", "WoS 2"]
    # a source that has no more is passed over, and the order asked for is the order of the turns
    assert titles(sources=["all"], max_results=8)[6:] == ["arXiv 3", "Scholar 3"]
    assert titles(sources=["web_of_science", "arxiv"], max_results=5) == [
        "WoS 1", "arXiv 1", "WoS 2", "arXiv 2", "arXiv 3"]
    assert titles(sources=["arxiv"], max_results=3) == ["arXiv 1", "arXiv 2", "arXiv 3"]
    # a paper outside the years asked for takes no turn, and does not stand in for its copy inside them
    web.pages["export.arxiv.org"] = ATOM.replace(b"10.1/abc", b"").replace(
        b"<title>Older</title>", b"<title>Older</title><arxiv:doi>10.1/ABC</arxiv:doi>")
    web.pages["api.clarivate.com"] = WOS
    assert titles(sources=["arxiv", "web_of_science"], year_low=2020) == [
        "Polymer dissolution & recovery", "Polyolefin solvents"]


@pytest.mark.parametrize("years,sent", [
    ({"year_low": 2020, "year_high": 2021}, "submittedDate:[202001010000 TO 202112312359]"),
    ({"year_low": 2020}, "submittedDate:[202001010000 TO 210012312359]"),
    ({"year_high": 2019}, "submittedDate:[190001010000 TO 201912312359]"),
])
def test_arxiv_is_asked_for_the_years(web, years, sent):
    web.pages["export.arxiv.org"] = _atom()
    _scholarly(**years)
    [(_, asked, _)] = web.asked
    assert asked["search_query"] == f"all:ldpe AND all:dissolution AND {sent}"


def test_the_arxiv_search_page_is_cut_after_the_years(web):
    page = "".join(f'<li class="arxiv-result"><p class="title is-5 mathjax">Page {year}</p>'
                   f'<p class="is-size-7">Submitted 5 June, {year}</p></li>' for year in (2024, 2023, 2020, 2019))
    web.pages.update({"export.arxiv.org": 503, "arxiv.org": page.encode()})
    found = _scholarly(max_results=2, year_high=2020)
    assert [row["title"] for row in found["results"]] == ["Page 2020", "Page 2019"]


PATENTS = {"organic_results": [
    {"patent_id": "patent/US1234567B2/en", "title": "Film recycling",
     "link": "https://patents.google.com/patent/US1234567B2", "inventor": "Ann One, Bo Two and Cy Three",
     "publication_date": "2020-05-01", "snippet": "A method ...",
     "pdf": "https://example.org/p.pdf", "assignee": "Acme"},
    {"title": "Second", "inventors": ["Di Four"], "filing_date": "2018-01-01"}]}


def test_google_patents(web):
    web.pages["serpapi.com"] = PATENTS
    found = _patents(after="2015-01-01", assignee="Acme", max_results=99)
    [(address, asked, _)] = web.asked
    assert address == "serpapi.com/search"
    assert asked == {"engine": "google_patents", "api_key": "serp-secret", "q": "LDPE dissolution", "num": "10",
                     "after": "2015-01-01", "assignee": "Acme"}
    assert found["results"] == [
        {"title": "Film recycling", "source": "Google Patents", "authors": ["Ann One", "Bo Two", "Cy Three"],
         "year": 2020, "doi": None, "url": "https://patents.google.com/patent/US1234567B2",
         "pdf_url": "https://example.org/p.pdf",
         "abstract": "A method ...", "patent_id": "patent/US1234567B2/en", "assignee": "Acme", "citation_id": "C1"},
        {"title": "Second", "source": "Google Patents", "authors": ["Di Four"], "year": 2018, "doi": None, "url": None,
         "pdf_url": None, "abstract": None, "citation_id": "C2"}]


US_PATENT = {"patent_id": "1234567", "patent_title": "Film recycling", "patent_date": "2020-05-01",
             "patent_abstract": "A method.", "assignees": [{"assignee_organization": "Acme"}],
             "inventors": [{"inventor_name_first": "Ann", "inventor_name_last": "One"}, {"inventor_name_last": "Two"}]}
US_PATENT_ROW = {
    "title": "Film recycling", "source": "PatentsView", "authors": ["Ann One", "Two"], "year": 2020, "doi": None,
    "url": "https://patents.google.com/patent/US1234567", "abstract": "A method.", "patent_id": "1234567",
    "pdf_url": "https://patents.google.com/patent/US1234567/download", "assignee": "Acme", "citation_id": "C1"}


def test_patentsview_search(web):
    web.pages["search.patentsview.org"] = {"patents": [US_PATENT]}
    assert _patents(source="patentsview", max_results=2)["results"] == [US_PATENT_ROW]
    _patents(source="patentsview", after="2015-01-01", before="2021-01-01", assignee="Acme")
    (address, simple, headers), (_, narrowed, _) = web.asked
    assert address == "search.patentsview.org/api/v1/patent/" and headers["X-api-key"] == "patents-secret"
    words = {"_or": [{"_text_any": {"patent_title": "LDPE dissolution"}},
                     {"_text_any": {"patent_abstract": "LDPE dissolution"}}]}
    assert json.loads(simple["q"]) == words and json.loads(simple["o"]) == {"size": 2}
    assert json.loads(simple["f"]) == [
        "patent_id", "patent_title", "patent_date", "patent_abstract", "assignees.assignee_organization",
        "inventors.inventor_name_first", "inventors.inventor_name_last"]
    assert json.loads(narrowed["q"]) == {"_and": [
        words, {"_gte": {"patent_date": "2015-01-01"}}, {"_lte": {"patent_date": "2021-01-01"}},
        {"_contains": {"assignees.assignee_organization": "Acme"}}]}


def test_patentsview_by_number(web):
    web.pages["search.patentsview.org"] = US_PATENT
    found = _patents("", source="patentsview", patent_number="US 1,234,567")
    [(address, asked, _)] = web.asked
    assert (address, asked) == ("search.patentsview.org/api/v1/patent/1234567/", {})
    assert found["results"] == [US_PATENT_ROW] and found["patent_number"] == "US 1,234,567"


@pytest.mark.parametrize("source,name", [("google_patents", "SERPAPI_KEY"), ("patentsview", "PATENTSVIEW_API_KEY")])
def test_a_patent_source_without_its_key_says_which(web, monkeypatch, source, name):
    monkeypatch.delenv(name)
    refused = _patents(source=source)
    assert (refused["success"], refused["error_code"], refused["required_env"]) == (False, "missing_credentials", name)
    assert web.asked == []


@pytest.mark.parametrize("page,said", [
    (403, "Google Patents request failed with HTTP 403"),
    (urllib.error.URLError("https://serpapi.com/search?api_key=serp-secret"), "Google Patents request failed"),
    (TimeoutError("serp-secret"), "Google Patents request failed"),
    (b"<html>", "Google Patents returned invalid JSON"),
    ([1], "Google Patents returned an invalid payload"),
])
def test_a_failed_request_never_shows_the_key(web, page, said):
    web.pages["serpapi.com"] = page
    reply = _patents()
    assert (reply["error"], reply["error_code"]) == (said, "research_request_failed")
    assert "serp-secret" not in json.dumps(reply)


def test_a_reply_over_the_size_limit_is_refused(web):
    limit = 25 * 1024 * 1024
    web.pages["serpapi.com"] = PATENTS
    web.length = limit + 1
    assert _patents()["error"] == "Google Patents response exceeded the 25 MB limit"  # as announced, before reading it
    web.length = None
    web.pages["serpapi.com"] = b" " * limit + b"1"
    assert _patents()["error"] == "Google Patents response exceeded the 25 MB limit"
    web.pages["serpapi.com"] = json.dumps(PATENTS).encode().ljust(limit)
    assert _patents()["result_count"] == 2
