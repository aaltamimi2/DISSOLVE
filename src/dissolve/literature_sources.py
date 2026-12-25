"""The outside sources of papers and patents: arXiv, Google Scholar, Web of Science, Google Patents and PatentsView.

Each search returns rows of one shape (``_citation_result``). A source that needs a key raises KeyError with the name of
the variable when it is not set; a failed request raises ResearchNetworkError, whose message never holds the key.
"""

from __future__ import annotations

import html
import json
import os
import re
from html.parser import HTMLParser
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from .passage_ranking import _tokens

_HTTP_LIMIT = 25 * 1024 * 1024
_USER_AGENT = "DISSOLVE-v11/0.4 literature client"


class ResearchNetworkError(RuntimeError):
    """Network failure whose message never contains a credential-bearing URL."""


def _clean(value: Any, limit: int = 4_000) -> str:
    text = html.unescape(str(value or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _request_bytes(
    endpoint: str,
    *,
    source: str,
    params: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: int = 30,
) -> bytes:
    query = urlencode(params or {}, doseq=True)
    url = endpoint + (("&" if "?" in endpoint else "?") + query if query else "")
    request = Request(url, headers={"User-Agent": _USER_AGENT, **(headers or {})})
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit user search/download
            declared = int(response.headers.get("Content-Length") or 0)
            if declared > _HTTP_LIMIT:
                raise ResearchNetworkError(f"{source} response exceeded the 25 MB limit")
            payload = response.read(_HTTP_LIMIT + 1)
    except HTTPError as error:
        raise ResearchNetworkError(f"{source} request failed with HTTP {error.code}") from error
    except (URLError, TimeoutError, OSError) as error:
        raise ResearchNetworkError(f"{source} request failed") from error
    if len(payload) > _HTTP_LIMIT:
        raise ResearchNetworkError(f"{source} response exceeded the 25 MB limit")
    return payload


def _request_json(*args: Any, **kwargs: Any) -> dict[str, Any]:
    try:
        value = json.loads(_request_bytes(*args, **kwargs).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResearchNetworkError(f"{kwargs.get('source', 'remote')} returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ResearchNetworkError(f"{kwargs.get('source', 'remote')} returned an invalid payload")
    return value


def _citation_result(
    *, title: Any, source: str, url: Any = None, authors: Any = None,
    year: Any = None, doi: Any = None, abstract: Any = None,
    pdf_url: Any = None, **extra: Any,
) -> dict[str, Any]:
    if isinstance(authors, str):
        authors = [part.strip() for part in re.split(r",| and ", authors) if part.strip()]
    authors = list(authors or [])[:12]
    try:
        parsed_year = int(str(year)[:4]) if year not in (None, "", "N/A") else None
    except (TypeError, ValueError):
        parsed_year = None
    return {
        "title": _clean(title, 400) or "Untitled",
        "source": source,
        "authors": [_clean(item, 120) for item in authors],
        "year": parsed_year,
        "doi": _clean(doi, 200) or None,
        "url": _clean(url, 1_000) or None,
        "pdf_url": _clean(pdf_url, 1_000) or None,
        "abstract": _clean(abstract, 1_200) or None,
        **{key: value for key, value in extra.items() if value not in (None, "")},
    }


def _in_years(row: dict[str, Any], year_low: int | None, year_high: int | None) -> bool:
    """True unless the year of ``row`` is known and outside the range asked for."""
    year = row.get("year")
    return year is None or ((year_low is None or year >= year_low) and (year_high is None or year <= year_high))


class _ArxivHTMLParser(HTMLParser):
    """Parse arXiv's structured search result cards without scraping prose."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = []
        self.row: Optional[dict[str, Any]] = None
        self.field: Optional[str] = None
        self.abstract_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, Optional[str]]]) -> None:
        attributes = dict(attrs)
        classes = set((attributes.get("class") or "").split())
        if tag == "li" and "arxiv-result" in classes:
            self.row = {key: [] for key in ("title", "authors", "abstract", "submitted")}
            return
        if self.row is None:
            return
        if self.abstract_depth:
            self.abstract_depth += 1
        if tag == "span" and "abstract-full" in classes:
            self.field, self.abstract_depth = "abstract", 1
        elif tag == "p":
            self.field = ("title" if {"title", "is-5"} <= classes else
                          "authors" if "authors" in classes else
                          "submitted" if "is-size-7" in classes else None)
        elif tag == "a" and attributes.get("href"):
            href = str(attributes["href"])
            if "/abs/" in href and not self.row.get("url"):
                self.row["url"] = href
            if "/pdf/" in href and not self.row.get("pdf_url"):
                self.row["pdf_url"] = href

    def handle_endtag(self, tag: str) -> None:
        if self.row is None:
            return
        if self.abstract_depth:
            self.abstract_depth -= 1
            if not self.abstract_depth:
                self.field = None
        elif tag == "p":
            self.field = None
        if tag == "li":
            text = {key: _clean(" ".join(self.row[key])) for key in ("title", "abstract", "submitted")}
            authors = [_clean(value, 120) for value in self.row["authors"]
                       if re.search(r"[A-Za-z]", value) and "authors:" not in value.casefold()]
            year = re.search(r"\b(?:19|20)\d{2}\b", text["submitted"])
            self.rows.append(_citation_result(
                title=text["title"], source="arXiv", authors=authors, year=year.group() if year else None,
                url=self.row.get("url"), pdf_url=self.row.get("pdf_url"), abstract=text["abstract"],
            ))
            self.row = None

    def handle_data(self, data: str) -> None:
        if self.row is not None and self.field and _clean(data):
            self.row[self.field].append(data)


def _search_arxiv_html(query: str, limit: int, year_low: int | None, year_high: int | None) -> list[dict[str, Any]]:
    parser = _ArxivHTMLParser()
    payload = _request_bytes("https://arxiv.org/search/", source="arXiv search",
        params={"query": query, "searchtype": "all", "abstracts": "show", "size": 25, "order": ""})
    parser.feed(payload.decode("utf-8", errors="replace"))
    return [row for row in parser.rows if _in_years(row, year_low, year_high)][:limit]


def _search_arxiv(query: str, limit: int, year_low: int | None, year_high: int | None) -> list[dict[str, Any]]:
    terms = _tokens(query)[:10]
    search = " AND ".join(f"all:{term}" for term in terms) or f'all:"{query.strip()}"'
    if year_low or year_high:
        search += f" AND submittedDate:[{year_low or 1900}01010000 TO {year_high or 2100}12312359]"
    try:
        payload = _request_bytes("https://export.arxiv.org/api/query", source="arXiv",
            params={"search_query": search, "start": 0, "max_results": limit, "sortBy": "relevance"})
        root = ElementTree.fromstring(payload)
    except (ResearchNetworkError, ElementTree.ParseError):
        return _search_arxiv_html(query, limit, year_low, year_high)
    atom = "{http://www.w3.org/2005/Atom}"
    arxiv = "{http://arxiv.org/schemas/atom}"
    rows: list[dict[str, Any]] = []
    for entry in root.findall(f"{atom}entry"):
        url = (entry.findtext(f"{atom}id") or "").replace("http://", "https://")
        links = {item.attrib.get("type"): item.attrib.get("href") for item in entry.findall(f"{atom}link")}
        rows.append(_citation_result(
            title=entry.findtext(f"{atom}title"), source="arXiv", url=url,
            authors=[node.findtext(f"{atom}name") for node in entry.findall(f"{atom}author")],
            year=entry.findtext(f"{atom}published"), doi=entry.findtext(f"{arxiv}doi"),
            abstract=entry.findtext(f"{atom}summary"), pdf_url=links.get("application/pdf"),
            journal=entry.findtext(f"{arxiv}journal_ref"),
        ))
    return rows


def _search_google_scholar(query: str, limit: int, year_low: int | None, year_high: int | None) -> list[dict[str, Any]]:
    key = os.getenv("SERPAPI_KEY")
    if not key:
        raise KeyError("SERPAPI_KEY")
    data = _request_json(
        "https://serpapi.com/search", source="Google Scholar",
        params={"engine": "google_scholar", "api_key": key, "q": query, "num": limit,
                "as_ylo": year_low or "", "as_yhi": year_high or ""},
    )
    rows = []
    for item in list(data.get("organic_results") or [])[:limit]:
        publication = item.get("publication_info") or {}
        raw_authors = publication.get("authors") or []
        authors = [entry.get("name") for entry in raw_authors if isinstance(entry, dict)]
        resources = item.get("resources") or []
        pdf = next((entry.get("link") for entry in resources if str(entry.get("file_format")).casefold() == "pdf"), None)
        summary = str(publication.get("summary") or "")
        year_match = re.search(r"\b(?:19|20)\d{2}\b", summary)
        rows.append(_citation_result(
            title=item.get("title"), source="Google Scholar", url=item.get("link"),
            authors=authors, year=year_match.group() if year_match else None,
            abstract=item.get("snippet"), pdf_url=pdf,
            cited_by=((item.get("inline_links") or {}).get("cited_by") or {}).get("total"),
        ))
    return rows


def _search_wos(query: str, limit: int, year_low: int | None, year_high: int | None) -> list[dict[str, Any]]:
    key = os.getenv("WOS_STARTER_API_KEY")
    if not key:
        raise KeyError("WOS_STARTER_API_KEY")
    wos_query = query if re.search(r"\b(?:TS|TI|AU|SO|PY)=", query, re.I) else f"TS=({query})"
    if (year_low or year_high) and "PY=" not in wos_query.upper():
        wos_query += f" AND PY=({year_low or 1900}-{year_high or 2100})"
    data = _request_json(
        "https://api.clarivate.com/apis/wos-starter/v1/documents", source="Web of Science",
        params={"db": "WOS", "q": wos_query, "limit": limit, "page": 1, "sortField": "PY+D"},
        headers={"X-ApiKey": key, "Accept": "application/json"},
    )
    rows = []
    for item in list(data.get("hits") or [])[:limit]:
        source = item.get("source") or {}
        identifiers = item.get("identifiers") or {}
        authors = [entry.get("displayName") for entry in ((item.get("names") or {}).get("authors") or [])]
        uid = item.get("uid")
        rows.append(_citation_result(
            title=item.get("title"), source="Web of Science",
            url=f"https://www.webofscience.com/wos/woscc/full-record/{uid}" if uid else None,
            authors=authors, year=source.get("publishYear"), doi=identifiers.get("doi"),
            journal=source.get("sourceTitle"),
            cited_by=((item.get("citations") or [{}])[0]).get("count", 0),
        ))
    return rows


def _search_google_patents(
    query: str, limit: int, after: str | None, before: str | None, assignee: str | None,
) -> list[dict[str, Any]]:
    key = os.getenv("SERPAPI_KEY")
    if not key:
        raise KeyError("SERPAPI_KEY")
    data = _request_json(
        "https://serpapi.com/search", source="Google Patents",
        params={"engine": "google_patents", "api_key": key, "q": query, "num": limit,
                "after": after or "", "before": before or "", "assignee": assignee or ""},
    )
    rows = []
    for item in list(data.get("organic_results") or [])[:limit]:
        patent_id = _clean(item.get("patent_id"), 100)
        rows.append(_citation_result(
            title=item.get("title"), source="Google Patents", url=item.get("link"),
            authors=item.get("inventor") or item.get("inventors"), year=item.get("publication_date") or item.get("filing_date"),
            abstract=item.get("snippet"), pdf_url=item.get("pdf"), patent_id=patent_id,
            assignee=_clean(item.get("assignee"), 200) or None,
        ))
    return rows


def _search_patentsview(
    query: str, limit: int, after: str | None, before: str | None, assignee: str | None,
    patent_number: str | None,
) -> list[dict[str, Any]]:
    key = os.getenv("PATENTSVIEW_API_KEY")
    if not key:
        raise KeyError("PATENTSVIEW_API_KEY")
    endpoint = "https://search.patentsview.org/api/v1/patent/"
    params: dict[str, Any] = {}
    if patent_number:
        endpoint += re.sub(r"^US", "", re.sub(r"[^A-Za-z0-9]", "", patent_number), flags=re.I) + "/"
    else:
        conditions: list[dict[str, Any]] = [{"_or": [
            {"_text_any": {"patent_title": query}}, {"_text_any": {"patent_abstract": query}},
        ]}]
        if after:
            conditions.append({"_gte": {"patent_date": after}})
        if before:
            conditions.append({"_lte": {"patent_date": before}})
        if assignee:
            conditions.append({"_contains": {"assignees.assignee_organization": assignee}})
        query_object = conditions[0] if len(conditions) == 1 else {"_and": conditions}
        fields = ["patent_id", "patent_title", "patent_date", "patent_abstract", "assignees.assignee_organization", "inventors.inventor_name_first", "inventors.inventor_name_last"]
        params = {"q": json.dumps(query_object), "f": json.dumps(fields), "o": json.dumps({"size": limit})}
    data = _request_json(endpoint, source="PatentsView", params=params, headers={"X-Api-Key": key, "Accept": "application/json"})
    hits = data.get("patents") if isinstance(data.get("patents"), list) else [data]
    rows = []
    for item in hits[:limit]:
        patent_id = _clean(item.get("patent_id"), 100)
        inventors = [
            " ".join(filter(None, (entry.get("inventor_name_first"), entry.get("inventor_name_last"))))
            for entry in (item.get("inventors") or [])
        ]
        assignees = item.get("assignees") or []
        rows.append(_citation_result(
            title=item.get("patent_title"), source="PatentsView",
            url=f"https://patents.google.com/patent/US{patent_id}", authors=inventors,
            year=item.get("patent_date"), abstract=item.get("patent_abstract"), patent_id=patent_id,
            assignee=_clean((assignees[0] if assignees else {}).get("assignee_organization"), 200) or None,
            pdf_url=f"https://patents.google.com/patent/US{patent_id}/download" if patent_id else None,
        ))
    return rows
