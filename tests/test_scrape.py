"""scrape: offline tests against a local HTTP server (no internet needed)."""
import gzip
import json
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from sca import analyse as A

import importlib.util

HAS_TRAF = importlib.util.find_spec("trafilatura") is not None

ARTICLE = """<!doctype html><html lang="en-GB"><head><meta charset="utf-8">
<title>Best petite jeans UK | Test Mag</title>
<meta name="author" content="Jane Writer">
<meta property="article:published_time" content="2026-05-12T09:00:00Z">
<link rel="canonical" href="/best-petite-jeans">
<script type="application/ld+json">{"@context":"https://schema.org","@graph":[
 {"@type":"Article","headline":"Best petite jeans","datePublished":"2026-05-12",
  "dateModified":"2026-09-01","author":{"@type":"Person","name":"Jane Writer"}},
 {"@type":"ItemList","itemListElement":[]},]}</script>
</head><body><nav>Home Shop</nav><article><h1>The best petite jeans in the UK</h1>
<p>We tested twelve pairs of petite jeans over three months. Our favourite is the
Levi's 501 in a 28 inch inseam, which fitted every tester at 5ft 2.</p>
<h2>Best overall: Levi's 501</h2><p>Price \xa380 at <a href="https://www.awin1.com/cread.php?p=1"
rel="sponsored nofollow">Levi's</a>. We may earn a commission when you buy.</p>
<h2>Best budget: M&amp;S Sienna</h2><p>The Marks and Spencer Sienna jeans cost \xa325 and
come in a short leg. They are soft, stretchy and wash well, according to our testers who
wore them weekly.</p><table><tr><td>Brand</td><td>Inseam</td></tr></table>
<script>var tracking = "do not extract me";</script></article></body></html>"""

PRODUCT = """<html><head><title>Sienna jeans</title>
<script type="application/ld+json">{"@type":"Product","name":"Sienna",
"offers":[{"@type":"Offer","price":"25"}],"aggregateRating":{"ratingValue":"4.3","reviewCount":"812"}}
</script></head><body><h1>Sienna straight jeans</h1><p>Short leg.</p></body></html>"""


CHALLENGE = """<!DOCTYPE html><html><head><title>Client Challenge</title>
<link href="/_fs-ch-1T1wmsGaOgGaSxcX/assets/styles.css" rel="stylesheet"></head>
<body><noscript>JavaScript is disabled in your browser.</noscript></body></html>"""


WARC_PAGE = ("<html><head><title>Next petite jeans</title></head><body><main>"
             "<h1>Petite jeans</h1><p>" + "Petite straight leg jeans with a 28 inch inseam. " * 30
             + "</p></main></body></html>")
WARC_RECORD = gzip.compress(
    b"WARC/1.0\r\nWARC-Type: response\r\nWARC-Target-URI: x\r\n\r\n"
    b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
    b"X-Crawler-Content-Encoding: gzip\r\n\r\n" + WARC_PAGE.encode() + b"\r\n\r\n")
WARC_FILE = b"x" * 500 + WARC_RECORD + b"y" * 300          # the record sits mid-file


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _commoncrawl(self):
        if self.path == "/cc/collinfo.json":
            return self._send(200, json.dumps([
                {"id": "CC-MAIN-2026-44", "cdx-api": f"{self.server.base}/cc/CC-MAIN-2026-44-index",
                 "from": "2026-10-20T00:00:00", "to": "2026-11-02T00:00:00"},
                {"id": "CC-MAIN-2019-04", "cdx-api": f"{self.server.base}/cc/CC-MAIN-2019-04-index",
                 "from": "2019-01-15T00:00:00", "to": "2019-01-24T00:00:00"}]).encode())
        if self.path.startswith("/cc/CC-MAIN-2026-44-index") and "busy" in self.path:
            Handler.busy_hits = getattr(Handler, "busy_hits", 0) + 1
            if Handler.busy_hits <= Handler.busy_fail_first:
                return self._send(504, b"<html>Gateway Time-out</html>", "text/html")
        if self.path.startswith("/cc/CC-MAIN-2026-44-index") and (
                "retailer" in self.path or "busy" in self.path):
            hit = {"timestamp": "20261025093000", "status": "200", "mime": "text/html",
                   "url": "https://www.next.co.uk/petite", "filename": "crawl-data/t.warc.gz",
                   "offset": "500", "length": str(len(WARC_RECORD))}
            return self._send(200, json.dumps(hit).encode())
        if self.path.startswith("/cc/data/crawl-data/t.warc.gz"):
            start, end = map(int, self.headers["Range"].split("=")[1].split("-"))
            return self._send(206, WARC_FILE[start:end + 1], "application/octet-stream")
        return self._send(404, b"No Captures found")

    def do_GET(self):
        if self.path.startswith("/cc/"):
            return self._commoncrawl()
        routes = {"/robots.txt": (200, "text/plain", "User-agent: *\nDisallow: /private\n"),
                  "/best-petite-jeans": (200, "text/html; charset=utf-8", ARTICLE),
                  "/sienna": (200, "text/html", PRODUCT),
                  "/private/page": (200, "text/html", "<p>secret</p>"),
                  "/challenge": (200, "text/html", CHALLENGE)}
        status, kind, body = routes.get(self.path, (404, "text/html", "not found"))
        data = gzip.compress(body.encode("utf-8"))
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Encoding", "gzip")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@unittest.skipUnless(HAS_TRAF, "trafilatura not installed")
class Scrape(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.server.base = cls.base
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        import sca.scrape as S
        saved = (S.CC_DELAY, S.CC_RETRY_PAUSES, S.CC_INDEX, S.CC_DATA)
        S.CC_DELAY, S.CC_RETRY_PAUSES = 0, (0, 0)
        S._cc_crawls_cache.clear()

        def restore():
            S.CC_DELAY, S.CC_RETRY_PAUSES, S.CC_INDEX, S.CC_DATA = saved
            S._cc_crawls_cache.clear()
        self.addCleanup(restore)
        b = self.base
        rows = [
            ("t1", f"{b}/best-petite-jeans", 1), ("t2", f"{b}/best-petite-jeans", 0),
            ("t1", f"{b}/sienna", 0), ("t1", f"{b}/missing", 0),
            ("t1", f"{b}/private/page", 0), ("t1", f"{b}/guide.pdf", 0),
            ("t1", "https://www.reddit.com/r/AskUK/comments/abc123/jeans/", 0),
            ("t1", "http://127.0.0.1:9/unreachable", 0), ("t1", f"{b}/challenge", 0)]
        A.write_csv(self.tmp / "an" / "source_trials.csv", [
            {"trial_id": t, "prompt_id": "jeans_petite", "url_key": u, "url": u,
             "cited": str(c), "source_usable": "1", "collection_date": "2026-10-29"}
            for t, u, c in rows])

    def run_scrape(self, **kw):
        from sca.scrape import scrape
        return scrape(self.tmp / "an", self.tmp / "pages", workers=2, delay=0, **kw)

    def pages(self):
        return {r["url_key"].rsplit("/", 1)[-1] or r["url_key"]: r
                for r in A.read_csv(self.tmp / "pages" / "pages.csv")}

    def test_statuses_groups_and_metadata(self):
        summary = self.run_scrape()
        self.assertEqual(summary["pages"], 8)
        self.assertEqual(summary["challenge_pages"], 1)
        p = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}
        b = self.base
        article = p[f"{b}/best-petite-jeans"]
        self.assertEqual(article["group"], "A+B")          # cited once, uncited once
        self.assertEqual(article["status"], "ok")
        self.assertEqual(article["author"], "Jane Writer")
        self.assertTrue(article["published"].startswith("2026-05-12"))
        self.assertEqual(article["modified"], "2026-09-01")
        self.assertIn("ItemList", article["jsonld_types"])   # @graph + trailing comma parsed
        self.assertTrue(article["canonical"].endswith("/best-petite-jeans"))
        self.assertEqual(p[f"{b}/sienna"]["group"], "B")
        self.assertEqual(p[f"{b}/missing"]["status"], "failed")
        self.assertEqual(p[f"{b}/missing"]["error"], "HTTP 404")
        self.assertEqual(p[f"{b}/private/page"]["status"], "blocked_robots")
        self.assertEqual(p[f"{b}/guide.pdf"]["status"], "skipped_pdf")
        reddit = p["https://www.reddit.com/r/AskUK/comments/abc123/jeans/"]
        self.assertEqual(reddit["status"], "skipped_reddit")
        self.assertEqual(reddit["subreddit"], "askuk")
        self.assertNotEqual(article["gap_days"], "")
        # a site whose robots.txt cannot be reached is not reported as "blocked"
        self.assertEqual(p["http://127.0.0.1:9/unreachable"]["status"], "robots_unreachable")

    def test_extracted_json_keeps_full_text_links_and_jsonld(self):
        self.run_scrape()
        p = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}
        article = p[f"{self.base}/best-petite-jeans"]
        ex = json.loads((self.tmp / "pages" / "extracted" / f"{article['page_id']}.json")
                        .read_text(encoding="utf-8"))
        self.assertIn("wash well", ex["text"])               # not cut at 2,000 characters
        self.assertNotIn("do not extract me", ex["text"])
        sponsored = [l for l in ex["links"] if "awin1.com" in l["href"]]
        self.assertEqual(len(sponsored), 1)
        self.assertIn("sponsored", sponsored[0]["rel"])
        self.assertTrue(sponsored[0]["external"])
        self.assertIn("Best overall: Levi's 501", ex["headings"]["h2"])
        # BeautifulSoup full text: page body without menus or scripts
        self.assertIn("wash well", ex["text_full"])
        self.assertNotIn("Home Shop", ex["text_full"])           # <nav> removed
        self.assertNotIn("do not extract me", ex["text_full"])   # <script> removed
        self.assertNotIn("Test Mag", ex["text_full"])            # <title> is not body text
        # BeautifulSoup when installed, otherwise the built-in reader; both drop menus
        self.assertIn(ex["text_full_method"], ("beautifulsoup", "visible_text"))
        self.assertGreaterEqual(ex["word_count_full"], ex["word_count"] - 5)
        product = p[f"{self.base}/sienna"]
        pex = json.loads((self.tmp / "pages" / "extracted" / f"{product['page_id']}.json")
                         .read_text(encoding="utf-8"))
        self.assertEqual(pex["jsonld"]["n_products"], 1)
        self.assertEqual(pex["jsonld"]["n_offers"], 1)
        self.assertEqual(pex["jsonld"]["rating_value"], "4.3")
        self.assertEqual(pex["jsonld"]["review_count"], "812")
        self.assertIn("Short leg", pex["text_full"])              # product page text kept

    def test_resume_does_not_refetch_and_extract_only_works(self):
        self.run_scrape()
        log = (self.tmp / "pages" / "fetch_log.jsonl").read_text().splitlines()
        self.run_scrape()                                     # second run: nothing to fetch
        self.assertEqual(len((self.tmp / "pages" / "fetch_log.jsonl").read_text().splitlines()),
                         len(log))
        self.run_scrape(retry_failed=True)                    # only failed/blocked retried
        after = (self.tmp / "pages" / "fetch_log.jsonl").read_text().splitlines()
        self.assertEqual(len(after), len(log) + 4)   # 404, robots, unreachable, challenge
        shutil.rmtree(self.tmp / "pages" / "extracted")
        self.run_scrape(extract_only=True)
        self.assertTrue(any((self.tmp / "pages" / "extracted").iterdir()))

    def test_bot_check_page_is_missing_not_ok(self):
        self.run_scrape()
        p = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}
        row = p[f"{self.base}/challenge"]
        self.assertEqual(row["status"], "challenge_page")
        self.assertEqual(row["extracted"], "0")
        self.assertIn("client challenge", row["error"])

    def test_extract_only_relabels_block_pages_saved_by_older_version(self):
        self.run_scrape()
        log_path = self.tmp / "pages" / "fetch_log.jsonl"
        records = [json.loads(l) for l in log_path.read_text().splitlines()]
        old = next(r for r in records if r["status"] == "challenge_page")
        with log_path.open("a") as handle:              # what scrape-1 would have written
            handle.write(json.dumps({**old, "status": "ok", "error": None}) + "\n")
        self.run_scrape(extract_only=True)
        row = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}[old["url_key"]]
        self.assertEqual(row["status"], "challenge_page")
        self.assertEqual(row["extracted"], "0")

    def test_full_text_keeps_article_header_but_drops_site_header(self):
        from sca.scrape import extract_html, full_text_bs4
        html = ("<html><head><title>T</title></head><body><header>Site menu bar</header>"
                "<main><article><header><h1>Petite jeans tested</h1></header>"
                "<p>Body text here.</p></article></main><footer>Cookie policy</footer>"
                "</body></html>")
        texts = [extract_html(html, "https://x.com/a")["text_full"]]
        if full_text_bs4(html) is not None:
            texts.append(full_text_bs4(html))
        for text in texts:
            self.assertIn("Petite jeans tested", text)
            self.assertNotIn("Site menu bar", text)
            self.assertNotIn("Cookie policy", text)

    def test_old_archive_copy_counts_as_missing_and_limit_can_be_raised(self):
        from sca.scrape import wayback_gap_days
        self.assertEqual(wayback_gap_days("20261019120000", "2026-10-29"), -10)
        self.assertIsNone(wayback_gap_days("", "2026-10-29"))
        self.run_scrape()
        log_path = self.tmp / "pages" / "fetch_log.jsonl"
        records = [json.loads(l) for l in log_path.read_text().splitlines()]
        article = next(r for r in records if r["url_key"].endswith("/best-petite-jeans"))
        with log_path.open("a") as handle:          # pretend it came from a 2020 archive copy
            handle.write(json.dumps({**article, "fetch_method": "wayback",
                                     "wayback_timestamp": "20200101000000"}) + "\n")
        summary = self.run_scrape(extract_only=True)
        row = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}[article["url_key"]]
        self.assertEqual(row["status"], "stale_wayback")
        self.assertEqual(row["extracted"], "0")
        self.assertLess(int(row["wayback_gap_days"]), -180)
        self.assertEqual(summary["stale_wayback_pages"], 1)
        self.run_scrape(extract_only=True, wayback_max_days=5000)   # researcher relaxes it
        row = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}[article["url_key"]]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["extracted"], "1")

    def test_a_worse_retry_never_replaces_a_better_result(self):
        from sca.scrape import merge_record
        stale = {"page_id": "p", "status": "stale_wayback", "fetched_at": "2026-11-07T10:00"}
        blocked = {"page_id": "p", "status": "robots_unreachable", "fetched_at": "2026-11-07T14:00"}
        ok = {"page_id": "p", "status": "ok", "fetched_at": "2026-11-07T15:00"}
        self.assertIs(merge_record(stale, blocked), stale)          # retry got blocked: keep
        self.assertIs(merge_record(stale, ok), ok)                  # retry worked: replace
        relabel = {**ok, "status": "challenge_page"}                # same fetch, new verdict
        self.assertIs(merge_record(ok, relabel), relabel)
        # and the saved log is read the same way
        self.run_scrape()
        log_path = self.tmp / "pages" / "fetch_log.jsonl"
        records = [json.loads(l) for l in log_path.read_text().splitlines()]
        article = next(r for r in records if r["url_key"].endswith("/best-petite-jeans"))
        with log_path.open("a") as handle:
            handle.write(json.dumps({**article, "status": "robots_unreachable",
                                     "fetched_at": "2099-01-01T00:00:00"}) + "\n")
        self.run_scrape(extract_only=True)
        row = {r["url_key"]: r for r in A.read_csv(self.tmp / "pages" / "pages.csv")}[article["url_key"]]
        self.assertEqual(row["status"], "ok")

    def test_commoncrawl_archives_only_never_contacts_the_site(self):
        import sca.scrape as S
        S.CC_INDEX, S.CC_DATA = f"{self.base}/cc", f"{self.base}/cc/data"
        S._cc_crawls_cache.clear()
        self.addCleanup(S._cc_crawls_cache.clear)
        A.write_csv(self.tmp / "an" / "source_trials.csv", [
            {"trial_id": "t1", "prompt_id": "jeans_petite", "url_key": "http://127.0.0.1:9/retailer",
             "url": "http://127.0.0.1:9/retailer", "cited": "1", "source_usable": "1",
             "collection_date": "2026-10-29"}])               # port 9: the site itself is dead
        self.run_scrape(use_commoncrawl=True, archives_only=True)
        row = A.read_csv(self.tmp / "pages" / "pages.csv")[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["fetch_method"], "commoncrawl")
        self.assertEqual(row["wayback_gap_days"], "-4")       # 25 Oct copy, seen 29 Oct
        self.assertEqual(row["robots_allowed"], "")           # robots.txt never requested
        ex = json.loads((self.tmp / "pages" / "extracted" / f"{row['page_id']}.json")
                        .read_text(encoding="utf-8"))
        self.assertIn("28 inch inseam", ex["text"])

    def _cc_setup(self, path, fail_first):
        import sca.scrape as S
        S.CC_INDEX, S.CC_DATA = f"{self.base}/cc", f"{self.base}/cc/data"
        S._cc_crawls_cache.clear()
        self.addCleanup(S._cc_crawls_cache.clear)
        old = S.CC_RETRY_PAUSES
        S.CC_RETRY_PAUSES = (0, 0)
        self.addCleanup(setattr, S, "CC_RETRY_PAUSES", old)
        Handler.busy_hits, Handler.busy_fail_first = 0, fail_first
        A.write_csv(self.tmp / "an" / "source_trials.csv", [
            {"trial_id": "t1", "prompt_id": "jeans_petite", "url_key": f"http://127.0.0.1:9/{path}",
             "url": f"http://127.0.0.1:9/{path}", "cited": "1", "source_usable": "1",
             "collection_date": "2026-10-29"}])

    def test_busy_commoncrawl_index_is_retried(self):
        self._cc_setup("busy", fail_first=2)                  # two 504s, then an answer
        self.run_scrape(use_commoncrawl=True, archives_only=True)
        row = A.read_csv(self.tmp / "pages" / "pages.csv")[0]
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["fetch_method"], "commoncrawl")

    def test_unanswered_commoncrawl_is_not_reported_as_no_copy(self):
        self._cc_setup("busy", fail_first=99)                 # never answers
        summary = self.run_scrape(use_commoncrawl=True, archives_only=True)
        row = A.read_csv(self.tmp / "pages" / "pages.csv")[0]
        self.assertEqual(row["status"], "failed")
        self.assertIn("did not answer", row["error"])
        self.assertEqual(summary["commoncrawl_unanswered"], 1)

    def test_crawl_list_failure_is_not_remembered_and_saved_copy_is_used(self):
        import sca.scrape as S
        from sca.scrape import Politeness, cc_crawls
        pol = Politeness(delay=0, timeout=3)
        S.CC_CACHE_PATH = self.tmp / "crawls.json"
        S._cc_state.update(consecutive_errors=0, disabled=False)
        S.CC_INDEX = "http://127.0.0.1:9/cc"                       # unreachable
        self.assertEqual(cc_crawls(pol), [])
        self.assertNotIn(S.CC_INDEX, S._cc_crawls_cache)           # failure not cached
        S.CC_INDEX = f"{self.base}/cc"                             # service is back
        self.assertEqual(len(cc_crawls(pol)), 2)
        self.assertTrue(S.CC_CACHE_PATH.is_file())                 # saved for next run
        S._cc_crawls_cache.clear()
        S.CC_INDEX = "http://127.0.0.1:9/cc"                       # down again: saved copy
        self.assertEqual(len(cc_crawls(pol)), 2)

    def test_breaker_stops_hammering_an_unresponsive_common_crawl(self):
        import sca.scrape as S
        from sca.scrape import Politeness, _cc_get
        pol = Politeness(delay=0, timeout=3)
        S._cc_state.update(consecutive_errors=0, disabled=False)
        self.addCleanup(S._cc_state.update, consecutive_errors=0, disabled=False)
        for _ in range(S.CC_BREAKER):
            _cc_get("http://127.0.0.1:9/cc/x", pol)
        self.assertTrue(S._cc_state["disabled"])
        self.assertEqual(_cc_get(f"{self.base}/cc/collinfo.json", pol)["status"], None)

    def test_throttling_answer_counts_as_unanswered(self):
        from sca.scrape import _cc_answered
        self.assertTrue(_cc_answered({"status": 404}))             # genuine "no captures"
        for status in (None, 403, 429, 503, 504):
            self.assertFalse(_cc_answered({"status": status}))

    def test_warc_parser_handles_chunked_and_gzip_payloads(self):
        from sca.scrape import parse_warc_response
        body = gzip.compress(b"<p>hello</p>")
        chunked = hex(len(body))[2:].encode() + b"\r\n" + body + b"\r\n0\r\n\r\n"
        raw = gzip.compress(b"WARC/1.0\r\n\r\nHTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\n"
                            b"Transfer-Encoding: chunked\r\nContent-Type: text/html\r\n\r\n"
                            + chunked)
        parsed = parse_warc_response(raw)
        self.assertEqual(parsed["body"], b"<p>hello</p>")
        self.assertEqual(parsed["status"], 200)

    def test_challenge_detector_does_not_flag_real_pages(self):
        from sca.scrape import challenge_reason
        real = ("<html><head><title>Best jeans | Mag</title>"
                "<script src='https://js.captcha-delivery.com/x.js'></script></head><body>"
                + "<p>Real article text about petite jeans. " * 2000 + "</body></html>")
        self.assertIsNone(challenge_reason(real.encode()))           # big page: vendor script ok
        self.assertEqual(challenge_reason(b"<title>Just a moment...</title>"), "cloudflare")
        self.assertEqual(challenge_reason(ARTICLE.encode()), None)

    def test_missing_is_never_empty_text(self):
        self.run_scrape()
        for row in A.read_csv(self.tmp / "pages" / "pages.csv"):
            if row["status"] != "ok":
                self.assertEqual(row["extracted"], "0")
                self.assertEqual(row["word_count"], "")


if __name__ == "__main__":
    unittest.main()
