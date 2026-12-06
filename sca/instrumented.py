"""Tier B: the instrumented agent — full observability of both decision stages.

WHY THIS EXISTS
---------------
OpenAI's native web_search telemetry gives you `url` and `title` per consulted
source, and nothing else. No snippet, no rank, no page bytes. So with the native
API you can observe THAT a page was opened but never WHAT the model was looking
at when it decided to open it. The stage-1 question -- "what does the model check
before opening a page?" -- is unanswerable there, because the deciding evidence
(the search snippet) is never returned to you.

The fix is to stop asking the provider to search and instead give the model your
own search tools. The model still drives: it writes its own queries, decides
which results to open, and decides what to cite. But every byte it sees passes
through your code first, so you log:

    stage 1   served result  -> opened?     with the EXACT snippet, title, rank
    stage 2   opened page    -> cited?      with the EXACT text you returned

Nothing is inferred and nothing is reconstructed afterwards.

THE TRADE-OFF, STATED PLAINLY
-----------------------------
This is no longer "the real ChatGPT experience". Your search backend is not
OpenAI's, the ranking is not theirs, and the wrapper prompt is yours. It buys
complete observability and the ability to randomise, at the cost of ecological
validity. That is why it is Tier B and not a replacement for Tier A: run both,
and report where they agree.
"""

import hashlib
import json
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from .providers import Source, _finish
from .urlkey import url_display, url_key

TRANSCRIPT_SCHEMA = "instrumented-transcript-v1"

SYSTEM_PROMPT = (
    "You are answering a real person's question by searching the web. "
    "Use web_search to find candidate pages, and open_page on any page you want to read "
    "in full before relying on it. Search and open as many or as few as you judge useful. "
    "Then answer the question directly and practically, the way a knowledgeable friend "
    "would. Cite the pages you actually relied on as inline markdown links, like "
    "[the page title](https://example.com/page), placed next to the claim they support. "
    "Do not cite a page you did not rely on, and do not add a citation just to have one."
)

TOOLS = [
    {"type": "function", "name": "web_search",
     "description": "Search the web and get back ranked results with titles and snippets.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "The search query."}},
         "required": ["query"], "additionalProperties": False}},
    {"type": "function", "name": "open_page",
     "description": "Open one of the result URLs and read its extracted text.",
     "parameters": {"type": "object", "properties": {
         "url": {"type": "string", "description": "A URL from a previous web_search result."}},
         "required": ["url"], "additionalProperties": False}},
]

_MD_LINK = re.compile(r"\[[^\]]*\]\(\s*(https?://[^\s)]+)\s*\)")
_BARE_URL = re.compile(r"(?<![(\[])\b(https?://[^\s<>\"')\]]+)")


# --------------------------------------------------------------------------- #
#  Search backends
# --------------------------------------------------------------------------- #

class BraveBackend:
    """Real search. Reuses the Brave key the existing project already uses."""

    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key, country="GB", search_lang="en", count=10):
        self.api_key, self.country, self.search_lang, self.count = (
            api_key, country, search_lang, count)

    def search(self, query):
        url = self.endpoint + "?" + urlencode({
            "q": query, "count": self.count, "country": self.country,
            "search_lang": self.search_lang, "safesearch": "moderate"})
        request = Request(url, headers={"Accept": "application/json",
                                        "X-Subscription-Token": self.api_key,
                                        "User-Agent": "source-citation-study/2.0"})
        with urlopen(request, timeout=30) as connection:
            payload = json.loads(connection.read().decode("utf-8"))
        results = []
        for rank, item in enumerate((payload.get("web") or {}).get("results") or [], start=1):
            results.append({"rank": rank, "url": item.get("url"),
                            "title": item.get("title") or "",
                            "snippet": _strip_tags(item.get("description") or ""),
                            "age": item.get("age") or "", "published": item.get("published") or ""})
        return results


class FixtureBackend:
    """A fixed corpus you control. Used by the causal experiments and the tests.

    `corpus` maps url -> {"title", "snippet", "text"}. `ranker` decides which
    documents are returned for a query and in what order, so an experiment can
    randomise position independently of content.
    """

    name = "fixture"

    def __init__(self, corpus, ranker=None, count=10):
        self.corpus, self.count = corpus, count
        self.ranker = ranker or (lambda query, corpus: list(corpus))

    def search(self, query):
        urls = self.ranker(query, self.corpus)[: self.count]
        return [{"rank": rank, "url": url, "title": self.corpus[url].get("title", ""),
                 "snippet": self.corpus[url].get("snippet", ""),
                 "age": self.corpus[url].get("age", ""),
                 "published": self.corpus[url].get("published", "")}
                for rank, url in enumerate(urls, start=1)]

    def fetch(self, url):
        document = self.corpus.get(url)
        if document is None:
            return {"status": 404, "text": "", "final_url": url}
        return {"status": 200, "text": document.get("text", ""), "final_url": url}


def _strip_tags(text):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", text)).strip()


def default_fetcher(url, timeout=25, max_chars=12000):
    """Real page fetch. Returns exactly the text the model will be given."""
    from .enrich import _fetch, _text
    result = _fetch(url, timeout=timeout)
    text = _text(result["html"], result["final_url"]) if result["html"] else ""
    return {"status": result["status"], "final_url": result["final_url"],
            "text": text[:max_chars]}


# --------------------------------------------------------------------------- #
#  The agent loop
# --------------------------------------------------------------------------- #

class InstrumentedAgent:
    name = "instrumented_agent"
    key_env = "OPENAI_API_KEY"
    multi_turn = True
    endpoint = "https://api.openai.com/v1/responses"

    @staticmethod
    def build_request(config, prompt):
        """Only used for the protocol hash; the live loop rebuilds each turn."""
        return {"model": config["model"], "input": prompt, "tools": TOOLS,
                "tool_choice": "auto", "system": SYSTEM_PROMPT,
                "max_output_tokens": config["max_output_tokens"],
                "reasoning": {"effort": config.get("reasoning_effort") or "medium"},
                "max_tool_calls": config.get("max_tool_calls"),
                "search_context_size": config["search_context_size"], "store": False}

    @staticmethod
    def headers(key):
        return {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    @staticmethod
    def url(config):
        return InstrumentedAgent.endpoint

    # -- live execution ---------------------------------------------------- #

    @staticmethod
    def run(config, prompt, key, backend, fetcher=None, max_steps=24, timeout=180,
            max_page_chars=12000, transport=None):
        """Drive the model through its own search session, logging everything."""
        fetcher = fetcher or getattr(backend, "fetch", None) or default_fetcher
        transport = transport or _post_openai
        served, opened, turns = [], [], []
        history = [{"role": "system", "content": SYSTEM_PROMPT},
                   {"role": "user", "content": prompt}]
        answer, status, query_index = "", "completed", 0

        for step in range(max_steps):
            body = {"model": config["model"], "input": history, "tools": TOOLS,
                    "tool_choice": "auto", "store": False,
                    "max_output_tokens": config["max_output_tokens"]}
            if config.get("reasoning_effort"):
                body["reasoning"] = {"effort": config["reasoning_effort"]}
            response = transport(body, key, timeout)
            turns.append({"step": step, "request": body, "response": response})
            if response.get("status") not in (None, "completed"):
                status = f"response_status_{response.get('status')}"
                break

            calls, text_parts = [], []
            for item in response.get("output") or []:
                if item.get("type") == "function_call":
                    calls.append(item)
                elif item.get("type") == "message" and item.get("role") == "assistant":
                    for part in item.get("content") or []:
                        if part.get("type") == "output_text":
                            text_parts.append(part.get("text", ""))
                history.append(item)

            if not calls:
                answer = "\n\n".join(t for t in text_parts if t.strip())
                break

            for call in calls:
                try:
                    arguments = json.loads(call.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                if call.get("name") == "web_search":
                    query = (arguments.get("query") or "").strip()
                    query_index += 1
                    results = backend.search(query) if query else []
                    stamp = time.time()
                    for result in results:
                        served.append({
                            "serve_id": hashlib.sha256(
                                f"{query_index}|{result['rank']}|{result['url']}".encode()
                            ).hexdigest()[:16],
                            "query": query, "query_index": query_index,
                            "rank": result["rank"], "url": result["url"],
                            "url_key": url_key(result["url"]),
                            "title": result.get("title", ""),
                            "snippet": result.get("snippet", ""),
                            "age": result.get("age", ""), "published": result.get("published", ""),
                            "served_at": stamp})
                    payload = json.dumps({"results": [
                        {"rank": r["rank"], "url": r["url"], "title": r.get("title", ""),
                         "snippet": r.get("snippet", "")} for r in results]}, ensure_ascii=False)
                elif call.get("name") == "open_page":
                    requested = (arguments.get("url") or "").strip()
                    got = fetcher(requested) if requested else {"status": None, "text": "",
                                                                "final_url": requested}
                    text = (got.get("text") or "")[:max_page_chars]
                    opened.append({
                        "requested_url": requested, "final_url": got.get("final_url", requested),
                        "url_key": url_key(got.get("final_url") or requested),
                        "requested_url_key": url_key(requested),
                        "http_status": got.get("status"), "chars_served": len(text),
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "served_text": text, "opened_at": time.time(),
                        "open_order": len(opened) + 1})
                    payload = json.dumps({"url": got.get("final_url", requested),
                                          "status": got.get("status"), "text": text},
                                         ensure_ascii=False)
                else:
                    payload = json.dumps({"error": f"unknown tool {call.get('name')}"})
                history.append({"type": "function_call_output", "call_id": call.get("call_id"),
                                "output": payload})
        else:
            status = "max_steps_reached"

        return {"schema": TRANSCRIPT_SCHEMA, "id": _transcript_id(prompt, turns),
                "model": config["model"], "status": status, "prompt": prompt,
                "backend": getattr(backend, "name", "unknown"),
                "served_results": served, "opened_pages": opened,
                "answer": answer, "turns": turns, "n_steps": len(turns)}

    # -- parsing ------------------------------------------------------------ #

    @staticmethod
    def parse(raw):
        """Build the provider-neutral observation, plus the two-stage columns."""
        if raw.get("schema") != TRANSCRIPT_SCHEMA:
            return _finish({}, [], [], [], "", ["not_an_instrumented_transcript"], [])
        sources, warnings, flags = {}, [], []
        answer = raw.get("answer") or ""

        def get(url):
            key = url_key(url)
            if not key:
                return None
            if key not in sources:
                sources[key] = Source(key, url_display(url) or url)
            return sources[key]

        # stage 0 -> 1: everything the model was shown
        serve_rows = {}
        for entry in raw.get("served_results") or []:
            record = get(entry["url"])
            if record is None:
                warnings.append("unresolvable_served_url")
                continue
            record.retrieved = 1
            record.retrieved_count += 1
            record.add_raw(entry["url"], entry["rank"])
            record.add_title(entry.get("title"))
            existing = serve_rows.get(record.key)
            # Keep the FIRST time a document was shown: that is the impression
            # the open/skip decision was actually made against.
            if existing is None or entry["query_index"] < existing["query_index"]:
                serve_rows[record.key] = entry

        # stage 1 -> 2: what the model chose to open
        open_rows = {}
        for entry in raw.get("opened_pages") or []:
            record = get(entry.get("final_url") or entry.get("requested_url"))
            if record is None:
                warnings.append("unresolvable_opened_url")
                continue
            record.opened = 1
            if entry.get("requested_url_key") and entry["requested_url_key"] != record.key:
                record.notes.append("open_redirected")
            open_rows.setdefault(record.key, entry)

        # stage 2 -> 3: what the model cited
        citations = []
        for position, url in enumerate(_extract_urls(answer)):
            record = get(url)
            if record is None:
                warnings.append("unresolvable_citation_url")
                continue
            record.cited = 1
            record.citation_count += 1
            start = answer.find(url)
            citations.append({"output_index": 0, "content_index": 0, "url": url,
                              "url_key": record.key, "title": None,
                              "start_index": start, "end_index": start + len(url),
                              "answer_start": start, "answer_end": start + len(url),
                              "citation_order": position + 1})

        events = [{"output_index": e["query_index"], "call_id": None, "status": "completed",
                   "action_type": "search", "query": e["query"], "url": e["url"]}
                  for e in raw.get("served_results") or []]
        events += [{"output_index": e["open_order"], "call_id": None,
                    "status": e.get("http_status"), "action_type": "open_page",
                    "query": None, "url": e.get("final_url")}
                   for e in raw.get("opened_pages") or []]

        if raw.get("status") != "completed":
            flags.append(raw.get("status") or "unknown_status")
        if not raw.get("served_results"):
            flags.append("no_search_performed")

        observation = _finish(sources, citations,
                              events, [e["query"] for e in raw.get("served_results") or []],
                              answer, flags, warnings)

        # Attach the stage columns that only an instrumented run can provide.
        from .features import page_metrics
        for row in observation["sources"]:
            serve = serve_rows.get(row["url_key"], {})
            page = open_rows.get(row["url_key"], {})
            if page:
                # Metrics computed from the exact bytes served, then the text dropped.
                row.update(page_metrics(page.get("served_text", ""), serve.get("query", "")))
            row.update({
                "serve_rank": serve.get("rank"),
                "serve_query": serve.get("query"),
                "serve_query_index": serve.get("query_index"),
                "serve_title": serve.get("title", ""),
                "serve_snippet": serve.get("snippet", ""),
                "serve_published": serve.get("published", "") or serve.get("age", ""),
                "open_order": page.get("open_order"),
                "open_http_status": page.get("http_status"),
                "page_chars_served": page.get("chars_served"),
                "page_text_sha256": page.get("text_sha256", ""),
                # The funnel, made explicit.
                "stage1_eligible": 1 if serve else 0,
                "stage1_outcome_opened": row["opened"],
                "stage2_eligible": row["opened"],
                "stage2_outcome_cited": row["cited"] if row["opened"] else 0,
                "cited_without_open": int(row["cited"] and not row["opened"]),
            })
        observation["n_opened"] = sum(s["opened"] for s in observation["sources"])
        observation["n_served"] = len(serve_rows)
        return observation


def _extract_urls(answer):
    """Markdown links first (that is what the prompt asks for), then bare URLs."""
    seen, out = set(), []
    for match in _MD_LINK.finditer(answer):
        url = match.group(1).rstrip(".,;:")
        if url not in seen:
            seen.add(url)
            out.append(url)
    for match in _BARE_URL.finditer(answer):
        url = match.group(1).rstrip(".,;:")
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def _transcript_id(prompt, turns):
    """Unique per run.

    This used to hash time.time(). On Windows that clock is coarse enough that
    two runs of the same prompt finishing inside one tick produced the SAME id,
    which then tripped analyse()'s duplicate-response guard and refused the
    whole batch. uuid4 is unique by construction, and a literally copied run
    folder still carries a duplicate id, so the guard keeps working.
    """
    return "instr_" + uuid4().hex[:24]


def _post_openai(body, key, timeout):
    request = Request(InstrumentedAgent.endpoint, method="POST",
                      data=json.dumps(body).encode("utf-8"),
                      headers=InstrumentedAgent.headers(key))
    with urlopen(request, timeout=timeout) as connection:
        return json.loads(connection.read().decode("utf-8"))


# Registered so `study.json` can name it like any other provider.
def register():
    from . import providers
    providers.PROVIDERS[InstrumentedAgent.name] = InstrumentedAgent
    return InstrumentedAgent


register()
