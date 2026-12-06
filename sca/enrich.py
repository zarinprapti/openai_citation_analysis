"""Automatic page features, so humans only make judgement calls.

Fills in everything a machine can decide (reachability, final URL after
redirects, word count, published date, author presence, domain class) and
leaves blank only the three fields that genuinely need a person:
``source_type``, ``evidence_0_to_2``, ``first_hand_testing`` (plus
``relevance_0_to_2`` in the separate relevance sheet).

It also resolves Google's grounding redirect URIs to real publisher URLs. Until
that is done, every Gemini row has the same useless hostname and any
domain-level analysis is meaningless.

Optional dependency: trafilatura (much better text extraction). Falls back to a
tag-stripping heuristic when it is absent.
"""

import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .analyse import REVIEW_SOURCE_FIELDS, read_csv, write_csv
from .urlkey import registrable_host, url_display, url_key
from .features import page_metrics

UA = "Mozilla/5.0 (compatible; academic-source-study/1.0; +research use)"

try:                                                   # pragma: no cover
    import trafilatura
except ImportError:                                    # pragma: no cover
    trafilatura = None

_DATE_PATTERNS = [
    re.compile(r'"datePublished"\s*:\s*"([0-9]{4}-[0-9]{2}-[0-9]{2})', re.I),
    re.compile(r'"dateModified"\s*:\s*"([0-9]{4}-[0-9]{2}-[0-9]{2})', re.I),
    re.compile(r'property=["\']article:published_time["\']\s+content=["\']([0-9]{4}-[0-9]{2}-[0-9]{2})', re.I),
    re.compile(r'name=["\'](?:pubdate|publish-date|date)["\']\s+content=["\']([0-9]{4}-[0-9]{2}-[0-9]{2})', re.I),
    re.compile(r"<time[^>]+datetime=[\"']([0-9]{4}-[0-9]{2}-[0-9]{2})", re.I),
]
_AUTHOR = re.compile(r'(?:name=["\']author["\']|rel=["\']author["\']|"author"\s*:)', re.I)
_PAYWALL = re.compile(r"(subscribe to (?:read|continue)|this article is for subscribers|"
                      r"isAccessibleForFree\"\s*:\s*(?:false|\"False\"))", re.I)
_TAGS = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.S | re.I)
_ANY_TAG = re.compile(r"<[^>]+>")


def _fetch(url, timeout=25):
    request = Request(url, headers={"User-Agent": UA, "Accept": "text/html,*/*",
                                    "Accept-Encoding": "gzip"})
    try:
        with urlopen(request, timeout=timeout) as connection:
            body = connection.read(4_000_000)
            if connection.headers.get("Content-Encoding") == "gzip":
                try:
                    body = gzip.decompress(body)
                except OSError:
                    pass
            charset = connection.headers.get_content_charset() or "utf-8"
            return {"status": connection.status, "final_url": connection.geturl(),
                    "html": body.decode(charset, errors="replace"),
                    "content_type": connection.headers.get_content_type()}
    except HTTPError as error:
        return {"status": error.code, "final_url": error.url, "html": "", "content_type": None}
    except (URLError, TimeoutError, OSError, ValueError) as error:
        return {"status": None, "final_url": url, "html": "",
                "content_type": None, "error": type(error).__name__}


def _text(html, url):
    if trafilatura:                                    # pragma: no cover
        extracted = trafilatura.extract(html, url=url, include_comments=False,
                                        include_tables=False, favor_precision=True)
        if extracted:
            return extracted
    stripped = _ANY_TAG.sub(" ", _TAGS.sub(" ", html))
    return re.sub(r"\s+", " ", stripped).strip()


def _published(html):
    for pattern in _DATE_PATTERNS:
        match = pattern.search(html)
        if match:
            return match.group(1)
    return ""


def classify(host, domain_classes):
    for label, domains in domain_classes.items():
        if any(host == d or host.endswith("." + d) for d in domains):
            return label
    return ""


def enrich(template_path, out_path, domain_classes_path=None, delay=1.5, limit=None):
    if delay < 0 or (limit is not None and limit < 1):
        raise ValueError("delay cannot be negative; limit must be positive")
    out_path = Path(out_path)
    if out_path.exists():
        raise ValueError("Choose a new enrichment output file to preserve prior snapshots and scores.")
    rows = read_csv(template_path)
    domain_classes = json.loads(Path(domain_classes_path).read_text()) if domain_classes_path else {}
    if limit:
        rows = rows[:limit]
    metrics = [k for k in page_metrics("example") if k != "page_query_coverage"]
    extra = ["http_status", "final_url", "final_url_key", "url_changed", "word_count",
             "auto_published_date", "has_author_markup", "paywall_hint", "domain_class",
             "fetched_at", "fetch_error", "content_origin", "extraction_method",
             "snapshot_html", "snapshot_text", "html_sha256", "text_sha256"] + metrics
    snapshot_dir = out_path.parent / (out_path.stem + "_snapshots_" + str(time.time_ns()))
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    enriched = []
    print(f"fetching {len(rows)} pages "
          f"({'trafilatura' if trafilatura else 'fallback extractor'})")
    for index, row in enumerate(rows, start=1):
        url = row.get("url") or row.get("url_key")
        result = _fetch(url)
        html = result["html"]
        final_url = result.get("final_url") or url
        final_key = url_key(final_url) or ""
        text = _text(html, final_url) if html else ""
        words = len(text.split())
        status = result["status"]
        if status == 200 and _PAYWALL.search(html):
            content_status = "paywalled"
        elif status == 200 and words >= 120:
            content_status = "accessible"
        elif status == 200:
            content_status = "blocked"          # reachable but no extractable body
        elif status in (401, 402, 403, 429):
            content_status = "blocked"
        elif status is None or status >= 400:
            content_status = "missing"
        else:
            content_status = ""
        # A later fetch may differ from what the model could access. Save the
        # actual extracted material so measurements can be checked offline.
        name = hashlib.sha256(str(row.get("source_review_id") or url).encode()).hexdigest()[:24]
        html_path, text_path = snapshot_dir / (name + ".html"), snapshot_dir / (name + ".txt")
        if html:
            html_path.write_text(html, encoding="utf-8")
            text_path.write_text(text, encoding="utf-8")
        record = {field: row.get(field, "") for field in REVIEW_SOURCE_FIELDS}
        record.update({
            "content_status": content_status,
            "publication_or_update_date": row.get("publication_or_update_date") or _published(html),
            "http_status": status, "final_url": url_display(final_url) or final_url,
            "final_url_key": final_key,
            "url_changed": int(bool(final_key) and final_key != row.get("url_key")),
            "word_count": words if html else "", "auto_published_date": _published(html),
            "has_author_markup": int(bool(_AUTHOR.search(html))) if html else "",
            "paywall_hint": int(bool(_PAYWALL.search(html))) if html else "",
            "domain_class": classify(registrable_host(final_key or url or ""), domain_classes),
            "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "fetch_error": result.get("error", ""),
            "content_origin": "later_researcher_fetch",
            "extraction_method": "trafilatura_with_fallback" if trafilatura else "tag_stripping",
            "snapshot_html": str(html_path) if html else "",
            "snapshot_text": str(text_path) if html else "",
            "html_sha256": hashlib.sha256(html.encode()).hexdigest() if html else "",
            "text_sha256": hashlib.sha256(text.encode()).hexdigest() if html else "",
        })
        record.update({k: v if content_status == "accessible" else ""
                       for k, v in page_metrics(text).items() if k in metrics})
        enriched.append(record)
        flag = "->" if record["url_changed"] else "  "
        print(f"  [{index}/{len(rows)}] {flag} {content_status:<10} {words:>6}w  {url[:78]}")
        time.sleep(delay)

    write_csv(out_path, enriched, REVIEW_SOURCE_FIELDS + extra)
    changed = sum(r["url_changed"] for r in enriched)
    reachable = sum(r["content_status"] == "accessible" for r in enriched)
    print(f"\nwrote {out_path}")
    print(f"  accessible={reachable}/{len(enriched)}  redirected_to_new_key={changed}")
    if changed:
        print("  ! Redirects are proposals only. Confirm the same document before aliasing; "
              "home pages, login pages and challenge pages are not equivalent documents.")
    resolved = {r["url_key"]: r["final_url_key"] for r in enriched
                if r["url_changed"] and r["final_url_key"]}
    if resolved:
        path = Path(out_path).with_name(out_path.stem + "_proposed_url_aliases.json")
        path.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        print(f"  wrote {path} ({len(resolved)} mappings)")
    return enriched
