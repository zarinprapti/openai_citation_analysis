"""Save every cited and retrieved page, then extract what the feature step needs.

Group A (cited) and group B (retrieved, not cited) come from source_trials.csv.
Nothing is sampled here: every usable page is saved once, keyed by url_key.

Three passes, so a parser fix never costs a second download:

  1. fetch    polite, robots-aware download of the raw HTML  -> html/<page_id>.html.gz
  2. extract  text + metadata + JSON-LD + links from the copy -> extracted/<page_id>.json
  3. browser  (optional) headless Chromium for pages that came back blocked or near-empty,
              then extract again

Progress is appended to fetch_log.jsonl after every page, so an interrupted run
resumes where it stopped. `--extract-only` re-runs pass 2 on what is saved.

What changed from the earlier scrape_sources.py, and why:
  - full text is kept (no 2,000-character cut): brand counts and BM25 need the whole page
  - raw HTML is stored with a hash and fetch time, so every feature can be re-derived
  - author, dates, JSON-LD (Product, Article, AggregateRating, FAQ), canonical URL and
    every outbound link are captured; product and category pages, half of all pilot
    citations, carry their facts in JSON-LD rather than article text
  - honest user agent and robots.txt; blocked pages are recorded as missing, never as
    empty text, so they cannot pass as zero-feature pages
  - Wayback snapshots are taken closest to the date the model saw the page, and flagged
  - pages are keyed by url_key, not by list position
"""

import gzip
import hashlib
import json
import re
import threading
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urljoin, urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

from .analyse import read_csv, write_csv

try:                                                     # pragma: no cover
    import trafilatura
except ImportError:                                      # pragma: no cover
    trafilatura = None

try:                                                     # pragma: no cover
    from bs4 import BeautifulSoup
except ImportError:                                      # pragma: no cover
    BeautifulSoup = None

UA = ("Mozilla/5.0 (compatible; UWE-source-citation-study/1.0; "
      "academic research; respects robots.txt)")
MAX_BYTES = 6_000_000
TIMEOUT = 25
SHORT_TEXT_WORDS = 150          # below this, a page is a candidate for the browser pass
EXTRACTOR_VERSION = "scrape-2"
RETRY_STATUSES = ("failed", "blocked_robots", "robots_unreachable", "challenge_page",
                  "stale_wayback")
WAYBACK_MAX_DAYS = 180   # an archive copy further than this from the collection date is
                         # treated as missing: products, prices and rankings will have changed

PAGE_FIELDS = [
    "page_id", "url_key", "url", "host", "kind", "group", "n_rows", "n_cited_rows",
    "n_uncited_rows", "prompts", "first_collected", "status", "http_status", "final_url",
    "content_type", "fetch_method", "fetched_at", "gap_days", "wayback_timestamp", "wayback_gap_days",
    "bytes", "sha256", "raw_path", "robots_allowed", "error", "extracted", "extraction_method",
    "title", "author", "published", "date_guess", "modified", "word_count", "word_count_full", "jsonld_types", "canonical",
    "subreddit",
]


# --------------------------------------------------------------------------- #
# which pages
# --------------------------------------------------------------------------- #
def page_id(url_key):
    return hashlib.sha1(url_key.encode("utf-8")).hexdigest()[:16]


def _host(url):
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def page_kind_for(url, content_type=None):
    host, path = _host(url), urlsplit(url).path.lower()
    if host == "reddit.com" or host.endswith(".reddit.com"):
        return "reddit"
    if path.endswith(".pdf") or (content_type or "").endswith("/pdf"):
        return "pdf"
    return "html"


def load_pages(analysis_path):
    """One record per url_key across every usable source row (groups A and B)."""
    rows = [r for r in read_csv(Path(analysis_path) / "source_trials.csv")
            if r.get("source_usable") == "1"]
    if not rows:
        raise ValueError("no usable rows in source_trials.csv; run analyse first")
    pages = {}
    for row in rows:
        key = row["url_key"]
        page = pages.setdefault(key, {
            "page_id": page_id(key), "url_key": key, "url": row.get("url") or key,
            "host": _host(key), "kind": page_kind_for(key), "n_rows": 0,
            "n_cited_rows": 0, "prompts": set(), "dates": set()})
        page["n_rows"] += 1
        page["n_cited_rows"] += int(row.get("cited") == "1")
        page["prompts"].add(row.get("prompt_id", ""))
        if row.get("collection_date"):
            page["dates"].add(row["collection_date"][:10])
    for page in pages.values():
        page["n_uncited_rows"] = page["n_rows"] - page["n_cited_rows"]
        page["group"] = ("A" if page["n_uncited_rows"] == 0 else
                         "B" if page["n_cited_rows"] == 0 else "A+B")
        page["prompts"] = ";".join(sorted(page["prompts"]))
        page["first_collected"] = min(page.pop("dates")) if page.get("dates") else ""
    return list(pages.values())


# --------------------------------------------------------------------------- #
# polite fetching
# --------------------------------------------------------------------------- #
class Politeness:
    """robots.txt (RFC 9309) and at most one request per `delay` seconds per host."""

    def __init__(self, delay=1.0, timeout=TIMEOUT, user_agent=UA):
        self.delay, self.timeout, self.user_agent = delay, timeout, user_agent
        self._robots, self._last = {}, defaultdict(float)
        self._host_locks = defaultdict(threading.Lock)
        self._guard = threading.Lock()

    def _lock(self, netloc):
        with self._guard:
            return self._host_locks[netloc]

    def wait(self, url, min_delay=0.0):
        netloc = urlsplit(url).netloc.lower()
        with self._lock(netloc):
            pause = self._last[netloc] + max(self.delay, min_delay) - time.monotonic()
            if pause > 0:
                time.sleep(pause)
            self._last[netloc] = time.monotonic()

    def allowed(self, url):
        """(allowed, reason). reason is 'blocked_robots' or 'robots_unreachable'."""
        parts = urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}".lower()
        with self._lock("robots:" + base):
            if base not in self._robots:
                self._robots[base] = self._load(base)
        parser = self._robots[base]
        if parser == "allow_all":
            return True, None
        if parser == "unreachable":
            return False, "robots_unreachable"
        if parser.can_fetch(self.user_agent, url):
            return True, None
        return False, "blocked_robots"

    def _load(self, base):
        self.wait(base + "/robots.txt")
        result = http_get(base + "/robots.txt", self.timeout, self.user_agent)
        if result["status"] is None or result["status"] >= 500:      # one more try
            time.sleep(5)
            self.wait(base + "/robots.txt")
            result = http_get(base + "/robots.txt", self.timeout * 2, self.user_agent)
        status = result["status"]
        if status == 200:
            parser = RobotFileParser()
            parser.parse(result["body"].decode("utf-8", errors="replace").splitlines())
            return parser
        if status is not None and 400 <= status < 500:
            return "allow_all"          # RFC 9309: no robots.txt means no restrictions
        return "unreachable"            # RFC 9309: unreachable or 5xx -> assume disallowed


def http_get(url, timeout=TIMEOUT, user_agent=UA, max_bytes=MAX_BYTES, extra_headers=None):
    """GET with gzip/deflate support. Never raises; returns a result dict."""
    headers = {"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
               "Accept-Language": "en-GB,en;q=0.9", "Accept-Encoding": "gzip, deflate"}
    headers.update(extra_headers or {})
    request = Request(url, headers=headers)
    out = {"status": None, "final_url": url, "body": b"", "content_type": None,
           "charset": None, "error": None, "truncated": False, "retry_after": None}
    try:
        try:
            connection = urlopen(request, timeout=timeout)
        except HTTPError as error:
            connection = error
        with connection:
            out["status"] = getattr(connection, "status", None) or connection.code
            out["final_url"] = connection.geturl() or url
            headers = connection.headers
            out["content_type"] = headers.get_content_type() if headers else None
            out["charset"] = headers.get_content_charset() if headers else None
            out["retry_after"] = headers.get("Retry-After") if headers else None
            body = connection.read(max_bytes + 1)
            if len(body) > max_bytes:
                body, out["truncated"] = body[:max_bytes], True
            encoding = (headers.get("Content-Encoding") or "").lower() if headers else ""
            try:
                if encoding == "gzip":
                    body = gzip.decompress(body)
                elif encoding == "deflate":
                    body = zlib.decompress(body)
            except (OSError, zlib.error):
                pass                    # truncated or mislabelled: keep the bytes we have
            out["body"] = body
    except (URLError, TimeoutError, OSError, ValueError) as error:
        out["error"] = f"{type(error).__name__}: {str(error)[:150]}"
    return out


def decode_html(body, charset=None):
    if not charset:
        match = re.search(rb'<meta[^>]+charset=["\']?([A-Za-z0-9_\-]+)', body[:4096], re.I)
        charset = match.group(1).decode("ascii", errors="ignore") if match else "utf-8"
    try:
        return body.decode(charset, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


# Bot-check pages come back as HTTP 200, so the status code alone cannot tell a real
# page from a block page. A title match counts at any size; vendor script markers and
# "enable JavaScript" only count on small pages, because real pages also load those scripts.
_CHALLENGE_TITLES = [
    (r"client challenge", "client challenge"), (r"just a moment", "cloudflare"),
    (r"attention required", "cloudflare"), (r"access denied", "access denied"),
    (r"request rejected", "request rejected"), (r"pardon our interruption", "imperva"),
    (r"are you a (?:human|robot)", "human check"), (r"security check", "security check"),
    (r"bot verification", "bot verification"),
]
_CHALLENGE_SMALL_PAGE = [
    (r"/_fs-ch-[a-z0-9]+/", "client challenge"), (r"challenges\.cloudflare\.com|cf_chl_", "cloudflare"),
    (r"incapsula incident|_incapsula_resource", "imperva"), (r"px-captcha", "perimeterx"),
    (r"captcha-delivery\.com", "datadome"), (r"verify you are (?:a )?human", "human check"),
    (r"enable javascript|javascript is disabled|requires javascript", "javascript required"),
]
SMALL_PAGE_BYTES = 30_000


def challenge_reason(body):
    """Name of the bot check if `body` is a block page rather than the real page, else None."""
    head = body[:SMALL_PAGE_BYTES].decode("utf-8", errors="ignore").lower()
    title = re.search(r"<title[^>]*>(.*?)</title>", head, re.S)
    if title:
        for pattern, name in _CHALLENGE_TITLES:
            if re.search(pattern, title.group(1)):
                return name
    if len(body) < SMALL_PAGE_BYTES:
        for pattern, name in _CHALLENGE_SMALL_PAGE:
            if re.search(pattern, head):
                return name
    return None


def fetch_with_retry(url, politeness, retries=2):
    """429 'too many requests' and 503 mean 'slow down', so wait (honouring Retry-After,
    up to 60 s, growing each time) and try again. Network errors get one more try."""
    politeness.wait(url)
    result = http_get(url, politeness.timeout, politeness.user_agent)
    for attempt in range(retries):
        throttled = result["status"] in (429, 503)
        network = result["status"] is None and result["error"]
        if not (throttled or (network and attempt == 0)):
            break
        try:
            pause = float(result.get("retry_after") or 0)
        except ValueError:
            pause = 0
        time.sleep(min(max(pause, 10 * (attempt + 1)), 60))
        politeness.wait(url)
        result = http_get(url, politeness.timeout, politeness.user_agent)
    return result


def wayback(url, date, politeness):
    """Closest archived copy to `date` (YYYY-MM-DD), fetched without the toolbar."""
    stamp = (date or "").replace("-", "")
    query = ("https://archive.org/wayback/available?url=" + quote(url, safe="")
             + (f"&timestamp={stamp}" if stamp else ""))
    politeness.wait(query)
    lookup = http_get(query, politeness.timeout, politeness.user_agent)
    if lookup["status"] != 200:
        return None
    try:
        closest = json.loads(lookup["body"]).get("archived_snapshots", {}).get("closest") or {}
    except ValueError:
        return None
    if not closest.get("available") or str(closest.get("status")) != "200":
        return None
    snapshot, timestamp = closest["url"], closest.get("timestamp", "")
    raw = snapshot.replace(f"/{timestamp}/", f"/{timestamp}id_/", 1)
    politeness.wait(raw)
    result = http_get(raw, politeness.timeout, politeness.user_agent)
    if result["status"] != 200:
        return None
    result["wayback_timestamp"] = timestamp
    return result


# --------------------------------------------------------------------------- #
# Common Crawl: a free public web archive crawled about monthly. Reading it never
# contacts the original website, so it works for sites that block us.
# --------------------------------------------------------------------------- #
CC_INDEX = "https://index.commoncrawl.org"
CC_DATA = "https://data.commoncrawl.org"
CC_MAX_CRAWLS = 4            # crawls checked per page, nearest to the collection date first
_cc_crawls_cache = {}
_cc_lock = threading.Lock()


def _crawl_midpoint(crawl):
    try:
        start = datetime.fromisoformat(str(crawl["from"]).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(crawl["to"]).replace("Z", "+00:00"))
        return (start + (end - start) / 2).replace(tzinfo=None)
    except (KeyError, ValueError, TypeError):
        match = re.match(r"CC-MAIN-(\d{4})-(\d{2})$", str(crawl.get("id", "")))
        if not match:
            return None
        try:                                              # ids are year + ISO week
            return datetime.fromisocalendar(int(match.group(1)), int(match.group(2)), 3)
        except ValueError:
            return None


CC_DELAY = 3.0                # seconds between requests to Common Crawl (a shared, free service)
CC_BREAKER = 6                # consecutive unanswered requests before giving up for this run
CC_CACHE_PATH = None          # set by scrape(): the crawl list is saved here between runs
_cc_state = {"consecutive_errors": 0, "disabled": False, "last_error": None}


def _cc_answered(result):
    """200 (found) and 404 (no captures) are answers. Anything else - no reply, 5xx,
    or a throttling 403/429 - means Common Crawl did not answer the question."""
    return result["status"] in (200, 404)


def _cc_get(url, politeness, **kwargs):
    """A paced, retried request that feeds the circuit breaker."""
    if _cc_state["disabled"]:
        return {"status": None, "body": b"", "error": "common crawl paused for this run"}
    politeness.wait(url, CC_DELAY)
    result = http_get(url, max(politeness.timeout, 60), politeness.user_agent, **kwargs)
    for pause in CC_RETRY_PAUSES:
        if result["status"] in (200, 206, 404):
            break
        time.sleep(pause)
        politeness.wait(url, CC_DELAY)
        result = http_get(url, max(politeness.timeout, 60), politeness.user_agent, **kwargs)
    with _cc_lock:
        if result["status"] in (200, 206, 404):
            _cc_state["consecutive_errors"] = 0
        else:
            _cc_state["consecutive_errors"] += 1
            _cc_state["last_error"] = result["error"] or f"HTTP {result['status']}"
            if _cc_state["consecutive_errors"] >= CC_BREAKER and not _cc_state["disabled"]:
                _cc_state["disabled"] = True
                print(f"  ! Common Crawl is not answering ({_cc_state['last_error']}); pausing "
                      "Common Crawl lookups for the rest of this run. Try again in a few hours.")
    return result


def _read_crawl_cache():
    path = Path(CC_CACHE_PATH) if CC_CACHE_PATH else None
    if path and path.is_file():
        try:
            return [c for c in json.loads(path.read_text(encoding="utf-8")) if _crawl_midpoint(c)]
        except ValueError:
            return []
    return []


def cc_crawls(politeness):
    """The list of Common Crawl snapshots: from memory, else a saved copy under a week
    old, else the network (then saved), else an older saved copy."""
    if CC_INDEX in _cc_crawls_cache:
        return _cc_crawls_cache[CC_INDEX]
    path = Path(CC_CACHE_PATH) if CC_CACHE_PATH else None
    saved = _read_crawl_cache()
    if saved and time.time() - path.stat().st_mtime < 7 * 86400:
        _cc_crawls_cache[CC_INDEX] = saved
        return saved
    result = _cc_get(CC_INDEX + "/collinfo.json", politeness)
    crawls = []
    if result["status"] == 200:
        try:
            crawls = [c for c in json.loads(result["body"]) if _crawl_midpoint(c)]
        except ValueError:
            crawls = []
    if crawls:
        _cc_crawls_cache[CC_INDEX] = crawls            # only a real list is remembered
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(crawls), encoding="utf-8")
        return crawls
    return saved                                       # stale copy beats nothing


def parse_warc_response(raw):
    """Body, content type and charset from one gzipped WARC 'response' record."""
    data = gzip.decompress(raw)
    _warc_headers, _, rest = data.partition(b"\r\n\r\n")
    http_head, _, body = rest.partition(b"\r\n\r\n")
    if body.endswith(b"\r\n\r\n"):
        body = body[:-4]
    lines = http_head.split(b"\r\n")
    status = None
    if lines and lines[0].startswith(b"HTTP/"):
        try:
            status = int(lines[0].split()[1])
        except (IndexError, ValueError):
            status = None
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(b":")
        headers[name.strip().lower().decode("latin-1")] = value.strip().decode("latin-1")
    # Common Crawl normally stores the payload already decoded (renaming the original
    # headers to X-Crawler-*); decode only if a live encoding header is still present.
    if headers.get("transfer-encoding", "").lower() == "chunked":
        chunks, rest_body = [], body
        while rest_body:
            size_line, _, rest_body = rest_body.partition(b"\r\n")
            try:
                size = int(size_line.split(b";")[0], 16)
            except ValueError:
                break
            if size == 0:
                break
            chunks.append(rest_body[:size])
            rest_body = rest_body[size + 2:]
        body = b"".join(chunks)
    encoding = headers.get("content-encoding", "").lower()
    try:
        if encoding == "gzip":
            body = gzip.decompress(body)
        elif encoding == "deflate":
            body = zlib.decompress(body)
    except (OSError, zlib.error):
        pass
    content_type = headers.get("content-type", "")
    charset = None
    match = re.search(r"charset=([\w\-]+)", content_type, re.I)
    if match:
        charset = match.group(1)
    return {"status": status, "body": body, "content_type": content_type.split(";")[0].strip() or None,
            "charset": charset}


CC_RETRY_PAUSES = (5, 20)     # seconds; the index server often answers 502/503/504 when busy


def _cc_index_query(query, politeness):
    """One index lookup, paced and retried: a busy server must not read as 'no copy'."""
    return _cc_get(query, politeness)


def commoncrawl(url_candidates, date, politeness, max_crawls=CC_MAX_CRAWLS, diagnostics=None):
    """The Common Crawl capture (HTTP 200, HTML) closest to `date` (YYYY-MM-DD).

    `diagnostics`, if given, is filled with {"queries", "index_errors", "statuses"} so a
    caller can tell "Common Crawl has no copy" from "Common Crawl did not answer"."""
    diagnostics = diagnostics if diagnostics is not None else {}
    diagnostics.update(queries=0, index_errors=0, statuses=[])
    crawls = cc_crawls(politeness)
    if not crawls:
        diagnostics["index_errors"] += 1
        return None
    try:
        seen = datetime.fromisoformat(str(date)[:10])
    except ValueError:
        seen = datetime.now()
    crawls = sorted(crawls, key=lambda c: abs((_crawl_midpoint(c) - seen).days))[:max_crawls]
    best = None
    for crawl in crawls:
        api = crawl.get("cdx-api") or f"{CC_INDEX}/{crawl['id']}-index"
        for candidate in url_candidates:
            query = f"{api}?url={quote(candidate, safe='')}&output=json"
            found = _cc_index_query(query, politeness)
            diagnostics["queries"] += 1
            diagnostics["statuses"].append(found["status"])
            if not _cc_answered(found):
                diagnostics["index_errors"] += 1          # busy or throttled, not "no copy"
            if found["status"] != 200:
                continue
            for line in found["body"].decode("utf-8", errors="replace").splitlines():
                try:
                    hit = json.loads(line)
                    stamp = datetime.strptime(hit["timestamp"][:8], "%Y%m%d")
                except (ValueError, KeyError):
                    continue
                mime = (hit.get("mime-detected") or hit.get("mime") or "").lower()
                if str(hit.get("status")) != "200" or "html" not in mime:
                    continue
                gap = abs((stamp - seen).days)
                if best is None or gap < best[0]:
                    best = (gap, hit)
        if best and best[0] <= 30:
            break
    if best is None:
        return None
    hit = best[1]
    try:
        start, length = int(hit["offset"]), int(hit["length"])
    except (KeyError, ValueError):
        return None
    data_url = f"{CC_DATA}/{hit['filename']}"
    raw = _cc_get(data_url, politeness,
                  extra_headers={"Range": f"bytes={start}-{start + length - 1}",
                                 "Accept-Encoding": "identity"})
    if raw["status"] not in (200, 206) or not raw["body"]:
        diagnostics["index_errors"] += 1                  # copy exists but did not download
        return None
    try:
        parsed = parse_warc_response(raw["body"])
    except (OSError, EOFError, ValueError):
        return None
    if parsed["status"] != 200 or not parsed["body"]:
        return None
    return {"status": 200, "final_url": hit.get("url"), "body": parsed["body"],
            "content_type": parsed["content_type"], "charset": parsed["charset"],
            "error": None, "truncated": False, "wayback_timestamp": hit["timestamp"]}


ARCTIC = "https://arctic-shift.photon-reddit.com/api"


def reddit_archive(url, politeness):
    """Thread text from the public Arctic Shift archive (as the earlier study did)."""
    match = re.search(r"/comments/([a-z0-9]+)", url)
    if not match:
        return None
    thread = match.group(1)
    post_url = f"{ARCTIC}/posts/ids?ids={thread}"
    comments_url = f"{ARCTIC}/comments/search?link_id={thread}&limit=100"
    politeness.wait(post_url)
    post = http_get(post_url, politeness.timeout, politeness.user_agent)
    politeness.wait(comments_url)
    comments = http_get(comments_url, politeness.timeout, politeness.user_agent)
    if post["status"] != 200:
        return None
    try:
        payload = {"post": json.loads(post["body"]).get("data", []),
                   "comments": (json.loads(comments["body"]).get("data", [])
                                if comments["status"] == 200 else [])}
    except ValueError:
        return None
    return {"status": 200, "final_url": url, "content_type": "application/json",
            "body": json.dumps(payload).encode("utf-8"), "charset": "utf-8",
            "error": None, "truncated": False}


def subreddit(url):
    match = re.search(r"/r/([^/]+)", url)
    return match.group(1).lower() if match else ""


# --------------------------------------------------------------------------- #
# extraction
# --------------------------------------------------------------------------- #
class _PageParser(HTMLParser):
    """Collects what trafilatura does not: meta tags, JSON-LD, links, headings, counts."""

    _SKIP = {"script", "style", "noscript", "template", "svg"}
    _VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
             "param", "source", "track", "wbr"}
    _HEADINGS = {"h1", "h2", "h3"}

    def __init__(self, base_url):
        super().__init__(convert_charrefs=True)
        self.base = base_url
        self.meta, self.links, self.jsonld_raw = {}, [], []
        self.headings = {h: [] for h in self._HEADINGS}
        self.canonical = self.lang = None
        self.title = ""
        self.rel_author = []
        self.counts = defaultdict(int)
        self._stack, self._buffer, self._script_type = [], [], None
        self._anchor = None
        self.visible = []

    def handle_starttag(self, tag, attrs):
        attrs = {k.lower(): (v or "") for k, v in attrs}
        if tag not in self._VOID:
            self._stack.append(tag)
        if tag == "html" and attrs.get("lang"):
            self.lang = attrs["lang"]
        elif tag == "meta":
            name = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
            if name and attrs.get("content") and name not in self.meta:
                self.meta[name] = attrs["content"].strip()
        elif tag == "link":
            rel = attrs.get("rel", "").lower().split()
            if "canonical" in rel and attrs.get("href"):
                self.canonical = urljoin(self.base, attrs["href"])
            if "author" in rel and attrs.get("href"):
                self.rel_author.append(urljoin(self.base, attrs["href"]))
        elif tag == "a" and attrs.get("href"):
            self._anchor = {"href": urljoin(self.base, attrs["href"]),
                            "rel": attrs.get("rel", "").lower(), "text": ""}
            if "author" in self._anchor["rel"]:
                self.rel_author.append(self._anchor["href"])
        elif tag == "script":
            self._script_type = attrs.get("type", "").lower()
            self._buffer = []
        elif tag in self._HEADINGS or tag == "title":
            self._buffer = []
        if tag in ("table", "ul", "ol", "img", "blockquote", "iframe", "video"):
            self.counts[tag] += 1

    def handle_endtag(self, tag):
        if tag == "script" and self._script_type == "application/ld+json":
            self.jsonld_raw.append("".join(self._buffer))
        if tag == "script":
            self._script_type = None
        elif tag == "title" and not self.title:
            self.title = "".join(self._buffer).strip()
        elif tag in self._HEADINGS:
            text = re.sub(r"\s+", " ", "".join(self._buffer)).strip()
            if text:
                self.headings[tag].append(text[:200])
        elif tag == "a" and self._anchor:
            self._anchor["text"] = re.sub(r"\s+", " ", self._anchor["text"]).strip()[:120]
            self.links.append(self._anchor)
            self._anchor = None
        if tag in self._stack:
            while self._stack and self._stack.pop() != tag:
                pass

    def handle_data(self, data):
        if self._script_type is not None:
            self._buffer.append(data)
            return
        if any(t in self._SKIP for t in self._stack):
            return
        if self._stack and self._stack[-1] in ("title", *self._HEADINGS):
            self._buffer.append(data)
        elif any(t in self._HEADINGS for t in self._stack):
            self._buffer.append(data)
        if self._anchor is not None:
            self._anchor["text"] += data
        if data.strip() and not self._in_boilerplate():
            self.visible.append(data.strip())

    def _in_boilerplate(self):
        """Menus, sidebars, forms and the <head>; page-level headers and footers too, but
        not a <header> inside an <article> or <main>, which usually holds the headline."""
        stack = self._stack
        if any(t in ("nav", "aside", "form", "iframe", "head", "title") for t in stack):
            return True
        in_content = any(t in ("article", "main") for t in stack)
        return not in_content and any(t in ("header", "footer") for t in stack)


def _jsonld_objects(raw_blocks):
    objects, errors = [], 0
    for block in raw_blocks:
        text = block.strip().removeprefix("<!--").removesuffix("-->").strip()
        if not text:
            continue
        try:
            data = json.loads(text, strict=False)
        except ValueError:
            try:                         # common breakage: trailing commas
                data = json.loads(re.sub(r",\s*([}\]])", r"\1", text), strict=False)
            except ValueError:
                errors += 1
                continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            item = stack.pop(0)
            if isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, dict):
                if "@graph" in item:
                    stack.extend(item["@graph"] if isinstance(item["@graph"], list)
                                 else [item["@graph"]])
                objects.append(item)
    return objects, errors


def _types(obj):
    value = obj.get("@type")
    return [str(v) for v in value] if isinstance(value, list) else [str(value)] if value else []


def _names(value):
    if isinstance(value, str):
        return [{"name": value, "type": None}]
    if isinstance(value, dict):
        return [{"name": value.get("name"), "type": (_types(value) or [None])[0]}]
    if isinstance(value, list):
        return [n for v in value for n in _names(v)]
    return []


def summarise_jsonld(objects):
    types = sorted({t for o in objects for t in _types(o)})
    out = {"types": types, "date_published": None, "date_modified": None, "authors": [],
           "rating_value": None, "review_count": None, "n_products": 0, "n_offers": 0,
           "has_faq": "FAQPage" in types, "has_itemlist": "ItemList" in types,
           "has_review": any(t in ("Review", "CriticReview") for t in types),
           "headline": None, "publisher": None}
    for obj in objects:
        kinds = _types(obj)
        if out["date_published"] is None and obj.get("datePublished"):
            out["date_published"] = str(obj["datePublished"])
        if out["date_modified"] is None and obj.get("dateModified"):
            out["date_modified"] = str(obj["dateModified"])
        if obj.get("author") and not out["authors"]:
            out["authors"] = [a for a in _names(obj["author"]) if a["name"]]
        if out["headline"] is None and obj.get("headline"):
            out["headline"] = str(obj["headline"])[:300]
        if out["publisher"] is None and obj.get("publisher"):
            names = _names(obj["publisher"])
            out["publisher"] = names[0]["name"] if names else None
        if "Product" in kinds or "ProductGroup" in kinds:
            out["n_products"] += 1
        offers = obj.get("offers")
        if offers:
            out["n_offers"] += len(offers) if isinstance(offers, list) else 1
        rating = obj.get("aggregateRating")
        if isinstance(rating, dict) and out["rating_value"] is None:
            out["rating_value"] = rating.get("ratingValue")
            out["review_count"] = rating.get("reviewCount") or rating.get("ratingCount")
    return out


def _trafilatura(html, url):
    if trafilatura is None:                              # pragma: no cover
        return None
    try:
        doc = trafilatura.bare_extraction(
            html, url=url, with_metadata=True, include_comments=False,
            include_tables=True, include_links=False, favor_recall=True)
    except Exception:                                    # noqa: BLE001  pragma: no cover
        return None
    if doc is None:
        return None
    data = doc.as_dict() if hasattr(doc, "as_dict") else dict(doc)
    return {k: data.get(k) for k in ("title", "author", "date", "sitename", "description",
                                     "categories", "tags", "text", "language")}


def _first(*values):
    for value in values:
        if value:
            return value
    return None


_BOILERPLATE_TAGS = ["head", "script", "style", "noscript", "template", "svg", "nav",
                     "aside", "form", "iframe"]


def full_text_bs4(html):
    """Every visible word except menus, headers, footers, sidebars and forms.

    Complements trafilatura, which keeps only the main article: on product and category
    pages trafilatura often drops the product grid, prices and size notes. Returns None
    when BeautifulSoup is not installed."""
    if BeautifulSoup is None:
        return None
    try:
        soup = BeautifulSoup(html, "lxml")
    except Exception:                                    # noqa: BLE001  lxml missing
        soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_BOILERPLATE_TAGS):
        tag.decompose()
    for tag in soup(["header", "footer"]):           # page-level only; keep an article's
        if not tag.find_parent(["article", "main"]):   # own <header>, which holds its h1
            tag.decompose()
    lines = (line.strip() for line in soup.get_text("\n").splitlines())
    return "\n".join(line for line in lines if line)


def extract_html(html, url):
    parser = _PageParser(url)
    try:
        parser.feed(html)
        parser.close()
    except Exception:                                    # noqa: BLE001  pragma: no cover
        pass                                             # partial parse is still useful
    objects, jsonld_errors = _jsonld_objects(parser.jsonld_raw)
    ld = summarise_jsonld(objects)
    traf = _trafilatura(html, url) or {}
    full = full_text_bs4(html)
    if full is None:
        full, full_method = "\n".join(parser.visible), "visible_text"
    else:
        full_method = "beautifulsoup"
    text, method = traf.get("text"), "trafilatura"
    if not text:
        text, method = full, full_method + "_fallback"
    meta = parser.meta
    page_host = _host(url)
    links = [{**l, "external": _host(l["href"]) not in ("", page_host)}
             for l in parser.links if l["href"].startswith("http")]
    author_meta = _first(meta.get("author"), meta.get("article:author"),
                         meta.get("parsely-author"), meta.get("sailthru.author"))
    return {
        "extractor_version": EXTRACTOR_VERSION, "extraction_method": method,
        "title": _first(meta.get("og:title"), parser.title, traf.get("title")),
        "html_title": parser.title, "description": _first(meta.get("description"),
                                                          meta.get("og:description"),
                                                          traf.get("description")),
        "lang": _first(parser.lang, traf.get("language")), "sitename": _first(
            meta.get("og:site_name"), traf.get("sitename")),
        "canonical": parser.canonical, "og_type": meta.get("og:type"),
        "author": {"jsonld": ld["authors"], "meta": author_meta,
                   "trafilatura": traf.get("author"), "rel_author_links": parser.rel_author[:5]},
        "dates": {"jsonld_published": ld["date_published"], "jsonld_modified": ld["date_modified"],
                  "meta_published": _first(meta.get("article:published_time"),
                                           meta.get("datepublished"), meta.get("date"),
                                           meta.get("pubdate"), meta.get("dc.date")),
                  "meta_modified": _first(meta.get("article:modified_time"),
                                          meta.get("og:updated_time"), meta.get("datemodified")),
                  "trafilatura": traf.get("date")},
        "jsonld": ld, "jsonld_parse_errors": jsonld_errors,
        "jsonld_objects": objects[:50],
        "headings": parser.headings,
        "counts": {**dict(parser.counts), "links": len(links),
                   "external_links": sum(l["external"] for l in links)},
        "links": links[:1500],
        "categories": traf.get("categories"), "tags": traf.get("tags"),
        "text": text or "", "word_count": len((text or "").split()),
        "text_full": full or "", "word_count_full": len((full or "").split()),
        "text_full_method": full_method,
    }


def extract_reddit(payload, url):
    post = (payload.get("post") or [{}])[0] if payload.get("post") else {}
    comments = sorted(payload.get("comments") or [], key=lambda c: -(c.get("score") or 0))
    body = [c.get("body", "") for c in comments
            if c.get("body") not in (None, "", "[removed]", "[deleted]")]
    text = "\n\n".join([post.get("title", ""), post.get("selftext", "") or ""] + body).strip()
    created = post.get("created_utc")
    return {
        "extractor_version": EXTRACTOR_VERSION, "extraction_method": "reddit_archive",
        "title": post.get("title"), "description": None, "lang": None,
        "sitename": "reddit", "canonical": url, "og_type": "forum",
        "author": {"jsonld": [], "meta": post.get("author"), "trafilatura": None,
                   "rel_author_links": []},
        "dates": {"jsonld_published": None, "jsonld_modified": None,
                  "meta_published": (datetime.fromtimestamp(created, timezone.utc).isoformat()
                                     if created else None),
                  "meta_modified": None, "trafilatura": None},
        "jsonld": summarise_jsonld([]), "jsonld_parse_errors": 0, "jsonld_objects": [],
        "headings": {"h1": [post.get("title", "")], "h2": [], "h3": []},
        "counts": {"comments": len(body), "post_score": post.get("score")},
        "links": [], "categories": None, "tags": None, "subreddit": subreddit(url),
        "text": text, "word_count": len(text.split()),
        "text_full": text, "word_count_full": len(text.split()), "text_full_method": "reddit_archive",
    }


# --------------------------------------------------------------------------- #
# the run
# --------------------------------------------------------------------------- #
def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# How useful a fetch outcome is. A retry may only replace a record with one at least as
# useful, so a site that starts blocking us later cannot wipe out what we already have.
STATUS_RANK = {"ok": 6, "stale_wayback": 5, "challenge_page": 4, "failed": 3,
               "blocked_robots": 2, "robots_unreachable": 2}


def merge_record(previous, new):
    """The record to keep. Re-labelling an existing copy (same fetch time: a bot-check or
    archive-age decision) always applies; a new fetch applies only if it is no worse."""
    if previous is None or new.get("fetched_at") == previous.get("fetched_at"):
        return new
    rank_new = STATUS_RANK.get(new.get("status"), 1)
    rank_old = STATUS_RANK.get(previous.get("status"), 1)
    if (rank_new == rank_old and new.get("archive_gap_days") is not None
            and previous.get("archive_gap_days") is not None):
        return new if abs(new["archive_gap_days"]) <= abs(previous["archive_gap_days"]) else previous
    return new if rank_new >= rank_old else previous


def _load_log(path):
    latest = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                latest[record["page_id"]] = merge_record(latest.get(record["page_id"]), record)
    return latest


def _gap_days(collected, fetched):
    try:
        a = datetime.fromisoformat(collected[:10])
        b = datetime.fromisoformat(fetched[:10])
        return (b - a).days
    except (TypeError, ValueError):
        return ""


def wayback_gap_days(wayback_timestamp, collected):
    """Days between the archive copy and the date ChatGPT saw the page (negative = older)."""
    try:
        copy = datetime.strptime(str(wayback_timestamp)[:8], "%Y%m%d")
        seen = datetime.fromisoformat(str(collected)[:10])
    except (TypeError, ValueError):
        return None
    return (copy - seen).days


def _save_raw(out, page, result, suffix):
    raw_dir = out / "html"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{page['page_id']}{suffix}.gz"
    path.write_bytes(gzip.compress(result["body"]))
    return path


ARCHIVE_METHODS = ("wayback", "commoncrawl")


def _fetch_one(page, out, politeness, use_wayback, use_reddit_archive, use_commoncrawl=False,
               archives_only=False, wayback_max_days=None):
    url = page["url"]
    record = {"page_id": page["page_id"], "url_key": page["url_key"], "fetched_at": _now(),
              "status": None, "http_status": None, "final_url": None, "content_type": None,
              "fetch_method": None, "wayback_timestamp": None, "bytes": 0, "sha256": None,
              "raw_path": None, "robots_allowed": None, "error": None, "charset": None}
    if page["kind"] == "pdf":
        record["status"] = "skipped_pdf"
        return record
    if page["kind"] == "reddit":
        if not use_reddit_archive:
            record["status"] = "skipped_reddit"
            return record
        result = reddit_archive(url, politeness)
        if result is None:
            record.update(status="failed", error="reddit archive returned nothing")
            return record
        path = _save_raw(out, page, result, ".json")
        record.update(status="ok", http_status=200, final_url=url, fetch_method="reddit_archive",
                      content_type="application/json", bytes=len(result["body"]),
                      sha256=hashlib.sha256(result["body"]).hexdigest(), raw_path=str(path.name))
        return record

    if archives_only:                          # never contact the website itself
        allowed, reason = False, "failed"
    else:
        allowed, reason = politeness.allowed(url)
        record["robots_allowed"] = int(allowed)
    result = None
    if allowed:
        result = fetch_with_retry(url, politeness)
        record.update(http_status=result["status"], final_url=result["final_url"],
                      content_type=result["content_type"], fetch_method="direct",
                      charset=result["charset"])
        if result["content_type"] and result["content_type"].endswith("/pdf"):
            record["status"] = "skipped_pdf"
            return record
    ok = bool(result and result["status"] == 200 and result["body"])
    challenge = challenge_reason(result["body"]) if ok else None
    if challenge:
        ok = False
    if not ok and (use_wayback or use_commoncrawl):
        collected = page.get("first_collected")
        copies = []
        if use_commoncrawl:
            urls = [page["url_key"]]          # the index normalises scheme/www itself
            cc_diag = {}
            copy = commoncrawl(urls, collected, politeness, diagnostics=cc_diag)
            if copy is not None and not challenge_reason(copy["body"]):
                copies.append(("commoncrawl", copy))
            elif copy is None and cc_diag.get("index_errors"):
                record["cc_unavailable"] = 1
        near = copies and abs(wayback_gap_days(copies[0][1]["wayback_timestamp"], collected)
                              or 0) <= 30
        if use_wayback and not near:
            copy = wayback(url, collected, politeness)
            if copy is not None and not challenge_reason(copy["body"]):
                copies.append(("wayback", copy))
        if copies:                              # the copy closest to when ChatGPT saw it
            method, archived = min(copies, key=lambda c: abs(
                wayback_gap_days(c[1]["wayback_timestamp"], collected) or 10 ** 6))
            result, ok, challenge = archived, True, None
            gap = wayback_gap_days(archived["wayback_timestamp"], collected)
            record.update(fetch_method=method, wayback_timestamp=archived["wayback_timestamp"],
                          content_type=archived["content_type"], charset=archived["charset"],
                          final_url=archived["final_url"], archive_gap_days=gap)
        elif record.get("cc_unavailable"):
            record["error"] = "common crawl index did not answer; retry later"
        elif archives_only:
            record["error"] = "no archive copy found"
    if not ok:
        if challenge:
            path = _save_raw(out, page, result, ".html")       # kept as evidence, never extracted
            record.update(status="challenge_page", error=f"bot check: {challenge}",
                          bytes=len(result["body"]), raw_path=str(path.name),
                          sha256=hashlib.sha256(result["body"]).hexdigest())
            return record
        record["status"] = reason if not allowed else "failed"
        if result is not None:
            record["error"] = result["error"] or f"HTTP {result['status']}"
        return record
    path = _save_raw(out, page, result, ".html")
    stale = (record.get("fetch_method") in ARCHIVE_METHODS and wayback_max_days is not None
             and record.get("archive_gap_days") is not None
             and abs(record["archive_gap_days"]) > wayback_max_days)
    record.update(status="stale_wayback" if stale else "ok", bytes=len(result["body"]),
                  raw_path=str(path.name), sha256=hashlib.sha256(result["body"]).hexdigest(),
                  error=(f"archive copy {record['archive_gap_days']} days from collection"
                         if stale else "truncated at 6 MB" if result["truncated"] else None))
    return record


def _extract_one(page, record, out):
    raw = out / "html" / (record.get("raw_path") or "")
    if record.get("status") != "ok" or not raw.is_file():
        return None
    body = gzip.decompress(raw.read_bytes())
    if record.get("fetch_method") == "reddit_archive":
        extracted = extract_reddit(json.loads(body), page["url"])
    else:
        html = decode_html(body, record.get("charset"))
        extracted = extract_html(html, record.get("final_url") or page["url"])
    extracted.update(page_id=page["page_id"], url_key=page["url_key"],
                     fetch_method=record.get("fetch_method"),
                     wayback_timestamp=record.get("wayback_timestamp"))
    target = out / "extracted"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{page['page_id']}.json").write_text(
        json.dumps(extracted, ensure_ascii=False), encoding="utf-8")
    return extracted


def _browser_pass(pages, log, out, politeness, log_path, log_lock):    # pragma: no cover
    """Headless Chromium for blocked or near-empty pages. Sequential: Playwright's sync
    API is not thread-safe. Needs: pip install playwright && playwright install chromium"""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  ! browser pass skipped: pip install playwright && playwright install chromium")
        return []
    redone = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        context = browser.new_context(user_agent=UA, locale="en-GB")
        skipped_robots = 0
        for page in pages:
            record = log[page["page_id"]]
            if not record.get("robots_allowed"):
                skipped_robots += 1
                continue
            politeness.wait(page["url"])
            tab = context.new_page()
            try:
                response = tab.goto(page["url"], timeout=45_000, wait_until="domcontentloaded")
                tab.wait_for_timeout(2500)
                html = tab.content()
                status = response.status if response else None
            except Exception:                                # noqa: BLE001
                html, status = "", None
            finally:
                tab.close()
            if status == 200 and html and challenge_reason(html.encode("utf-8")):
                record = {**record, "status": "challenge_page", "fetch_method": "browser",
                          "fetched_at": _now(),
                          "error": "bot check in browser: "
                                   + challenge_reason(html.encode("utf-8"))}
            elif status == 200 and html:
                body = html.encode("utf-8")
                path = _save_raw(out, page, {"body": body}, ".html")
                record = {**record, "status": "ok", "http_status": 200, "fetch_method": "browser",
                          "charset": "utf-8", "bytes": len(body), "raw_path": path.name,
                          "sha256": hashlib.sha256(body).hexdigest(), "error": None,
                          "fetched_at": _now()}
            else:
                record = {**record, "fetched_at": _now(),
                          "error": (record.get("error") or "") + " | browser failed"}
            log[page["page_id"]] = merge_record(log[page["page_id"]], record)
            with log_lock, log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            redone.append(page)
        browser.close()
    ok = sum(1 for page in redone if log[page["page_id"]].get("fetch_method") == "browser"
             and log[page["page_id"]]["status"] == "ok")
    print(f"  browser: tried {len(redone)}, recovered {ok}, skipped {skipped_robots} "
          "(robots.txt disallowed or unreachable)")
    return redone


def scrape(analysis_path, out_path, workers=4, delay=1.0, use_wayback=False,
           use_browser=False, use_reddit_archive=False, retry_failed=False,
           extract_only=False, limit=None, timeout=TIMEOUT, wayback_max_days=WAYBACK_MAX_DAYS,
           use_commoncrawl=False, archives_only=False):
    if trafilatura is None:
        raise ValueError("trafilatura is required: pip install trafilatura")
    out = Path(out_path)
    out.mkdir(parents=True, exist_ok=True)
    pages = load_pages(analysis_path)
    pages.sort(key=lambda p: (p["host"], p["url_key"]))
    log_path = out / "fetch_log.jsonl"
    log = _load_log(log_path)
    politeness = Politeness(delay=delay, timeout=timeout)
    global CC_CACHE_PATH
    CC_CACHE_PATH = out / "commoncrawl_crawls.json"
    _cc_state.update(consecutive_errors=0, disabled=False, last_error=None)
    log_lock = threading.Lock()

    def done(page):
        record = log.get(page["page_id"])
        if record is None:
            return False
        return not (retry_failed and record["status"] in RETRY_STATUSES)

    todo = [] if extract_only else [p for p in pages if not done(p)]
    # interleave websites: per-site delays rarely block a worker, and --limit gives a
    # test sample spread across many websites instead of the first one alphabetically
    by_host = defaultdict(list)
    for page in todo:
        by_host[page["host"]].append(page)
    todo = []
    while by_host:
        for host in list(by_host):
            todo.append(by_host[host].pop(0))
            if not by_host[host]:
                del by_host[host]
    if limit:
        todo = todo[:limit]
    counts = defaultdict(int)
    for page in pages:
        counts[page["kind"]] += 1
    print(f"pages: {len(pages)} ({dict(counts)}); to fetch now: {len(todo)}; "
          f"workers={workers} delay={delay}s per website")

    def work(page):
        record = _fetch_one(page, out, politeness, use_wayback, use_reddit_archive,
                            use_commoncrawl, archives_only, wayback_max_days)
        with log_lock:
            log[page["page_id"]] = merge_record(log.get(page["page_id"]), record)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            done_n = sum(1 for p in todo if p["page_id"] in log)
        if done_n % 25 == 0 or done_n == len(todo):
            print(f"  fetched {done_n}/{len(todo)}")
        return record

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            list(pool.map(work, todo))

    print("extracting text and metadata from saved copies ...")
    extracted = {}
    for page in pages:
        record = log.get(page["page_id"])
        if record and record.get("fetch_method") in ARCHIVE_METHODS and record.get("status") in (
                "ok", "stale_wayback"):
            gap = wayback_gap_days(record.get("wayback_timestamp"), page.get("first_collected"))
            stale = gap is not None and abs(gap) > wayback_max_days
            wanted = "stale_wayback" if stale else "ok"
            if record["status"] != wanted:            # also undoes it if the limit is raised
                record = {**record, "status": wanted,
                          "error": f"archive copy {gap} days from collection" if stale else None}
                log[page["page_id"]] = record
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                old_json = out / "extracted" / f"{page['page_id']}.json"
                if stale and old_json.exists():
                    old_json.unlink()
        if record and record.get("status") == "ok" and record.get("fetch_method") != "reddit_archive":
            raw = out / "html" / (record.get("raw_path") or "")
            reason = challenge_reason(gzip.decompress(raw.read_bytes())) if raw.is_file() else None
            if reason:
                record = {**record, "status": "challenge_page", "error": f"bot check: {reason}"}
                log[page["page_id"]] = record
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                stale = out / "extracted" / f"{page['page_id']}.json"
                if stale.exists():
                    stale.unlink()
        if record:
            extracted[page["page_id"]] = _extract_one(page, record, out)

    if use_browser:
        candidates = [p for p in pages if p["kind"] == "html" and log.get(p["page_id"]) and (
            log[p["page_id"]]["status"] in ("failed", "challenge_page", "stale_wayback") or
            (log[p["page_id"]]["status"] == "ok" and
             (extracted.get(p["page_id"]) or {}).get("word_count_full", 0) < SHORT_TEXT_WORDS))]
        print(f"browser pass on {len(candidates)} blocked or near-empty pages ...")
        for page in _browser_pass(candidates, log, out, politeness, log_path, log_lock):
            extracted[page["page_id"]] = _extract_one(page, log[page["page_id"]], out)

    rows = []
    for page in pages:
        record = log.get(page["page_id"]) or {"status": "not_fetched"}
        ex = extracted.get(page["page_id"]) or {}
        dates, author = ex.get("dates") or {}, ex.get("author") or {}
        jsonld_authors = [a["name"] for a in author.get("jsonld") or [] if a.get("name")]
        rows.append({
            **{k: page.get(k, "") for k in ("page_id", "url_key", "url", "host", "kind", "group",
                                            "n_rows", "n_cited_rows", "n_uncited_rows",
                                            "prompts", "first_collected")},
            **{k: record.get(k, "") for k in ("status", "http_status", "final_url",
                                              "content_type", "fetch_method", "fetched_at",
                                              "wayback_timestamp", "bytes", "sha256",
                                              "raw_path", "robots_allowed", "error")},
            "gap_days": _gap_days(page.get("first_collected"), record.get("fetched_at")),
            "wayback_gap_days": (wayback_gap_days(record.get("wayback_timestamp"),
                                                  page.get("first_collected"))
                                 if record.get("wayback_timestamp") else ""),
            "extracted": int(bool(ex)), "extraction_method": ex.get("extraction_method", ""),
            "title": (ex.get("title") or "")[:300],
            "author": "; ".join(jsonld_authors) or author.get("meta") or author.get("trafilatura") or "",
            "published": dates.get("jsonld_published") or dates.get("meta_published") or "",
            "date_guess": dates.get("trafilatura") or "",
            "modified": dates.get("jsonld_modified") or dates.get("meta_modified") or "",
            "word_count": ex.get("word_count", ""),
            "word_count_full": ex.get("word_count_full", ""),
            "jsonld_types": ";".join((ex.get("jsonld") or {}).get("types", [])),
            "canonical": ex.get("canonical") or "",
            "subreddit": subreddit(page["url"]) if page["kind"] == "reddit" else "",
        })
    write_csv(out / "pages.csv", rows, PAGE_FIELDS)
    summary = _summary(rows)
    (out / "scrape_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _print(summary, out)
    return summary


def _summary(rows):
    by_status, by_group = defaultdict(int), defaultdict(lambda: defaultdict(int))
    for row in rows:
        by_status[row["status"]] += 1
        state = ("extracted" if row["extracted"] else
                 "not fetched yet" if row["status"] == "not_fetched" else
                 "skipped" if str(row["status"]).startswith("skipped") else "missing")
        by_group[row["group"]][state] += 1
    words = [int(r["word_count"]) for r in rows if str(r["word_count"]).isdigit()]
    return {"pages": len(rows), "by_status": dict(by_status),
            "by_group": {g: dict(v) for g, v in by_group.items()},
            "with_author": sum(1 for r in rows if r["author"]),
            "with_published_date": sum(1 for r in rows if r["published"]),
            "with_date_guess_only": sum(1 for r in rows if r["date_guess"] and not r["published"]),
            "challenge_pages": sum(1 for r in rows if r["status"] == "challenge_page"),
            "stale_wayback_pages": sum(1 for r in rows if r["status"] == "stale_wayback"),
            "wayback_pages_used": sum(1 for r in rows if r["fetch_method"] in ARCHIVE_METHODS
                                      and r["status"] == "ok"),
            "commoncrawl_unanswered": sum(1 for r in rows if "common crawl index did not answer"
                                          in str(r["error"])),
            "commoncrawl_pages_used": sum(1 for r in rows if r["fetch_method"] == "commoncrawl"
                                          and r["status"] == "ok"),
            "short_text_pages": sum(1 for w in words if w < SHORT_TEXT_WORDS),
            "median_words": sorted(words)[len(words) // 2] if words else None,
            "note": "Missing pages are missing data, not empty pages. Report missing "
                    "rates by group: if cited pages fail more often, features are biased."}


def _print(summary, out):
    print(f"\npages: {summary['pages']}  statuses: {summary['by_status']}")
    for group, states in sorted(summary["by_group"].items()):
        print(f"  group {group:<4} {dict(states)}")
    if summary["challenge_pages"]:
        print(f"  ! {summary['challenge_pages']} pages were bot-check screens, not the real page "
              "(status challenge_page). Try --retry-failed --wayback, or --browser.")
    if summary["by_status"].get("robots_unreachable", 0) > 100:
        print("  ! many websites did not answer at all. They may be blocking your connection "
              "after repeated visits: wait a day before retrying them, and do not loop retries.")
    if summary["wayback_pages_used"] or summary["stale_wayback_pages"]:
        print(f"  archive copies used: {summary['wayback_pages_used']} "
              f"({summary['commoncrawl_pages_used']} from Common Crawl); set aside as too old: "
              f"{summary['stale_wayback_pages']} (limit: --wayback-max-days)")
    if summary["commoncrawl_unanswered"]:
        print(f"  ! Common Crawl's index was too busy to answer for "
              f"{summary['commoncrawl_unanswered']} pages (not the same as 'no copy'). "
              "Rerun the same command later; only those pages are retried.")
    print(f"author found: {summary['with_author']}  published date declared: "
          f"{summary['with_published_date']} (guessed only: {summary['with_date_guess_only']})  "
          f"under {SHORT_TEXT_WORDS} words: "
          f"{summary['short_text_pages']}  median words: {summary['median_words']}")
    print(f"tables in {out}  (pages.csv, extracted/, html/, fetch_log.jsonl)")
