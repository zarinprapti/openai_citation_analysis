"""Original fixture checks, with revised contracts for conservative identity,
partial inventories, token ceilings and manually reviewed redirect proposals.
See test_reviewed_native.py for the additional reproduced native regressions.
"""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sca import analyse as A                               # noqa: E402
from sca import brands as B                                # noqa: E402
from sca import stats as S                                 # noqa: E402
from sca import study as ST                                # noqa: E402
from sca.providers import GeminiGrounding, OpenAIResponses  # noqa: E402
from sca.urlkey import registrable_host, url_key           # noqa: E402

BRANDS = {"Levi's": ["Levis"], "Uniqlo": [], "Madewell": [], "Good American": []}


# --------------------------------------------------------------------------- #
#  fixtures
# --------------------------------------------------------------------------- #

def openai_response(sources=("https://a.com/1", "https://b.com/2", "https://c.com/3"),
                    cited=("https://a.com/1",), extra_items=(), status="completed",
                    answer="I recommend Levi's and then Uniqlo for most people.",
                    with_phase=True):
    items = [{"type": "reasoning", "id": "rs_1", "summary": []},
             {"type": "web_search_call", "id": "ws_1", "status": "completed",
              "action": {"type": "search", "query": "best jeans",
                         "sources": [{"type": "url", "url": u, "title": f"T {u}"} for u in sources]}}]
    items.extend(extra_items)
    message = {"type": "message", "role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": answer,
                            "annotations": [{"type": "url_citation", "url": u, "title": "t",
                                             "start_index": 12, "end_index": 18} for u in cited]}]}
    if with_phase:
        message["phase"] = "final_answer"
    items.append(message)
    return {"id": "resp_1", "status": status, "model": "gpt-5.5-2026-04-23",
            "output": items, "usage": {"input_tokens": 100, "output_tokens": 200}}


def gemini_response(uris=("https://a.com/1", "https://b.com/2", "https://c.com/3"),
                    used_indices=(0,), answer="Levi's is the best pick overall."):
    return {
        "responseId": "gem_1", "modelVersion": "gemini-3-flash",
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"text": answer}], "role": "model"},
            "groundingMetadata": {
                "webSearchQueries": ["best womens jeans uk"],
                "groundingChunks": [{"web": {"uri": u, "title": u.split("/")[2]}} for u in uris],
                "groundingSupports": [
                    {"segment": {"startIndex": 0, "endIndex": 20, "text": answer[:20]},
                     "groundingChunkIndices": list(used_indices)}],
            }}],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 30},
    }


# --------------------------------------------------------------------------- #
#  URL identity
# --------------------------------------------------------------------------- #

class UrlIdentity(unittest.TestCase):

    def test_url_variants_require_verified_equivalence(self):
        """A matching-looking path is not evidence that hosts or AMP pages are identical."""
        variants = ["https://www.vogue.com/article/jeans",
                    "http://vogue.com/article/jeans/",
                    "https://vogue.com/article/jeans?utm_source=chatgpt.com",
                    "https://vogue.com/article/jeans/amp"]
        self.assertEqual(len({url_key(v) for v in variants}), 4, variants)
        self.assertEqual(url_key(variants[2]), "https://vogue.com/article/jeans")

    def test_meaningful_query_parameters_survive(self):
        self.assertNotEqual(url_key("https://x.com/p?id=1"), url_key("https://x.com/p?id=2"))
        self.assertNotEqual(url_key("https://x.com/p?b=2&a=1"), url_key("https://x.com/p?a=1&b=2"))

    def test_non_documents_rejected(self):
        for bad in ["", None, "mailto:a@b.com", "ftp://x.com/f", "javascript:alert(1)",
                    "https://localhost/x", "https://user:pw@x.com/p"]:
            self.assertIsNone(url_key(bad), bad)

    def test_registrable_host_handles_couk(self):
        self.assertEqual(registrable_host(url_key("https://www.bbc.co.uk/news/x")), "bbc.co.uk")


# --------------------------------------------------------------------------- #
#  OpenAI parsing
# --------------------------------------------------------------------------- #

class OpenAIParsing(unittest.TestCase):

    def parse(self, raw):
        return OpenAIResponses.parse(raw)

    def test_baseline_separates_exposure_from_citation(self):
        obs = self.parse(openai_response())
        self.assertEqual(obs["response_usable"], 1)
        self.assertEqual(obs["n_observed"], 3)
        self.assertEqual(obs["n_cited"], 1)
        self.assertEqual(obs["n_uncited_observed"], 2)

    def test_partial_inventories_preserve_recorded_subset_but_exclude_primary(self):
        """Keep every known source; do not present a partial inventory as complete."""
        anomalies = {
            "bad_open_url": {"type": "web_search_call", "id": "w2", "status": "completed",
                             "action": {"type": "open_page", "url": None}},
            "unknown_action": {"type": "web_search_call", "id": "w3", "status": "completed",
                               "action": {"type": "scroll_page", "url": "https://a.com/1"}},
            "failed_call": {"type": "web_search_call", "id": "w4", "status": "failed",
                            "action": {"type": "search", "query": "x", "sources": []}},
            "search_no_inventory": {"type": "web_search_call", "id": "w5", "status": "completed",
                                    "action": {"type": "search", "query": "y"}},
            "malformed_action": {"type": "web_search_call", "id": "w6", "status": "completed",
                                 "action": "not-a-dict"},
        }
        for label, item in anomalies.items():
            with self.subTest(anomaly=label):
                obs = self.parse(openai_response(extra_items=[item]))
                expected_primary = int(label == "bad_open_url")
                self.assertEqual(obs["response_usable"], expected_primary)
                self.assertEqual(sum(s["recorded_subset_usable"] for s in obs["sources"]), 3)
                self.assertEqual(sum(s["source_usable"] for s in obs["sources"]), 3 * expected_primary)
                self.assertTrue(obs["warnings"], f"{label}: anomaly was not recorded as a warning")

    def test_regression_commentary_is_not_the_final_answer(self):
        """PREVIOUS BUG: mid-run commentary was concatenated into the answer and
        its citations counted as final-answer citations."""
        commentary = {"type": "message", "role": "assistant", "status": "completed",
                      "phase": "commentary",
                      "content": [{"type": "output_text", "text": "Let me check a few sites.",
                                   "annotations": [{"type": "url_citation", "url": "https://c.com/3",
                                                    "title": "t", "start_index": 0, "end_index": 4}]}]}
        obs = self.parse(openai_response(extra_items=[commentary]))
        self.assertNotIn("Let me check", obs["answer"])
        cited = {s["url_key"] for s in obs["sources"] if s["cited"]}
        self.assertNotIn(url_key("https://c.com/3"), cited)

    def test_citation_offsets_map_into_the_stored_answer(self):
        obs = self.parse(openai_response())
        citation = obs["citations"][0]
        self.assertEqual(citation["answer_start"], citation["start_index"])
        self.assertLessEqual(citation["answer_end"], len(obs["answer"]))

    def test_open_and_find_events_recorded_separately(self):
        items = [{"type": "web_search_call", "id": "w2", "status": "completed",
                  "action": {"type": "open_page", "url": "https://b.com/2"}},
                 {"type": "web_search_call", "id": "w3", "status": "completed",
                  "action": {"type": "find_in_page", "url": "https://b.com/2", "pattern": "fit"}}]
        obs = self.parse(openai_response(extra_items=items))
        row = next(s for s in obs["sources"] if s["url_key"] == url_key("https://b.com/2"))
        self.assertEqual((row["retrieved"], row["opened"], row["found_in_page"]), (1, 1, 1))

    def test_incomplete_response_is_flagged_not_silently_kept(self):
        obs = self.parse(openai_response(status="incomplete"))
        self.assertEqual(obs["response_usable"], 0)
        self.assertIn("response_status_incomplete", obs["exclusion_reasons"])

    def test_citation_without_exposure_is_kept_and_labelled(self):
        obs = self.parse(openai_response(cited=("https://z.com/9",)))
        row = next(s for s in obs["sources"] if s["url_key"] == url_key("https://z.com/9"))
        self.assertEqual(row["cited_without_exposure"], 1)
        self.assertEqual(row["source_usable"], 0)

    def test_request_supplies_no_sources_and_no_answer_schema(self):
        config = ST.read_json("config/study.json")
        body = OpenAIResponses.build_request(config, "hello")
        self.assertEqual(body["input"], "hello")
        self.assertNotIn("text", body)
        self.assertNotIn("response_format", body)
        self.assertIn("web_search_call.action.sources", body["include"])
        self.assertNotIn("sources", json.dumps(body["tools"]))


# --------------------------------------------------------------------------- #
#  Gemini parsing
# --------------------------------------------------------------------------- #

class GeminiParsing(unittest.TestCase):

    def test_retrieved_but_unused_chunks_become_the_negative_class(self):
        obs = GeminiGrounding.parse(gemini_response(used_indices=(0,)))
        self.assertEqual(obs["n_observed"], 3)
        self.assertEqual(obs["n_cited"], 1)
        self.assertEqual(obs["n_uncited_observed"], 2)

    def test_redirect_uris_are_flagged_for_resolution(self):
        uri = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc123"
        obs = GeminiGrounding.parse(gemini_response(uris=(uri,), used_indices=(0,)))
        self.assertEqual(obs["sources"][0]["needs_url_resolution"], 1)

    def test_support_pointing_at_a_missing_chunk_warns_without_crashing(self):
        raw = gemini_response(used_indices=(0, 99))
        obs = GeminiGrounding.parse(raw)
        self.assertIn("support_references_unknown_chunk", obs["warnings"])
        self.assertEqual(obs["n_cited"], 1)

    def test_missing_grounding_metadata_is_an_exclusion_not_a_crash(self):
        raw = gemini_response()
        raw["candidates"][0]["groundingMetadata"] = {}
        obs = GeminiGrounding.parse(raw)
        self.assertEqual(obs["response_usable"], 0)
        self.assertIn("grounding_chunks_missing", obs["exclusion_reasons"])


# --------------------------------------------------------------------------- #
#  Brand layer
# --------------------------------------------------------------------------- #

class BrandExtraction(unittest.TestCase):

    def test_brands_and_order_recovered(self):
        answer = "Start with Levi's 501s. Uniqlo is the budget pick. Madewell sits in between."
        rows, _ = B.extract(answer, [], BRANDS)
        self.assertEqual([r["brand"] for r in rows], ["Levi's", "Uniqlo", "Madewell"])
        self.assertEqual(rows[0]["mention_order"], 1)

    def test_citation_is_linked_to_the_brand_it_sits_beside(self):
        answer = "Levi's 501 is the classic choice here. " + "x" * 600 + " Uniqlo is cheaper."
        citations = [{"answer_start": 0, "answer_end": 30, "url_key": "https://a.com/1"}]
        rows, _ = B.extract(answer, citations, BRANDS)
        levis = next(r for r in rows if r["brand"] == "Levi's")
        uniqlo = next(r for r in rows if r["brand"] == "Uniqlo")
        self.assertEqual(levis["has_supporting_citation"], 1)
        self.assertEqual(uniqlo["has_supporting_citation"], 0,
                         "a distant citation must not be read as endorsing this brand")

    def test_aliases_and_word_boundaries(self):
        rows, _ = B.extract("Levis and LEVI'S again; Gapping is not Gap.", [], BRANDS)
        self.assertEqual([r["brand"] for r in rows], ["Levi's"])

    def test_multiword_brand_not_split(self):
        rows, _ = B.extract("Good American makes great curvy jeans.", [], BRANDS)
        self.assertEqual([r["brand"] for r in rows], ["Good American"])

    def test_unknown_brands_are_surfaced_not_dropped(self):
        _, unmatched = B.extract("Try Sezane and Toteme this season.", [], BRANDS)
        self.assertTrue(any("Sezane" in u["text"] for u in unmatched))


# --------------------------------------------------------------------------- #
#  End-to-end
# --------------------------------------------------------------------------- #

class Pipeline(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def build_batch(self, config_path, responder, repeats=3, n_prompts=3):
        config = ST.read_json(config_path)
        config["repeats_per_prompt"] = repeats
        config["prompts"] = config["prompts"][:n_prompts]
        path = self.tmp / f"{config['provider']}.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = self.tmp / f"batch_{config['provider']}"
        manifest = ST.plan(path, batch)
        for index, trial in enumerate(manifest["trials"]):
            attempt = batch / "runs" / trial["trial_id"] / "attempt_01"
            attempt.mkdir(parents=True)
            ST.write_json(attempt / "response.raw.json", responder(index, trial))
            ST.write_json(attempt / "meta.json", {
                **trial, "phase": "received", "http_status": 200,
                "started_at": "2026-09-17T09:00:00+00:00"})
        return batch

    def test_full_openai_pipeline(self):
        pool = [f"https://s{i}.example.com/a" for i in range(10)]

        def responder(index, trial):
            window = [pool[(index + k) % len(pool)] for k in range(5)]
            raw = openai_response(sources=window, cited=window[:2],
                                  answer="Levi's leads, then Uniqlo, then Madewell.")
            raw["id"] = f"resp_{index}"
            return raw

        batch = self.build_batch("config/study.json", responder)
        out = self.tmp / "analysis"
        audit = A.analyse([batch], out, "config/brands.json")
        self.assertEqual(audit["usable_source_trial_rows"], 9 * 5)
        self.assertEqual(audit["cited_rows"], 9 * 2)
        self.assertEqual(audit["uncited_rows"], 9 * 3)
        self.assertEqual(audit["responses_with_both_outcomes"], 9)
        self.assertTrue((out / "brands.csv").exists())
        self.assertTrue((out / "review_source_template.csv").exists())

        # Prompt-independent reviews must be shared across prompts, not duplicated.
        source_reviews = A.read_csv(out / "review_source_template.csv")
        relevance_reviews = A.read_csv(out / "review_relevance_template.csv")
        self.assertLess(len(source_reviews), len(relevance_reviews),
                        "splitting the review sheets should reduce duplicated work")

        report, summary = S.variation(out, self.tmp / "variation")
        self.assertTrue(report)
        self.assertIsNotNone(summary["mean_within_prompt_source_overlap"])

        # Fill the review sheets and run the comparison.
        for index, row in enumerate(source_reviews):
            row.update(content_status="accessible", source_type="publisher",
                       evidence_0_to_2=str(index % 3), first_hand_testing="unclear",
                       reviewer="tester")
        for index, row in enumerate(relevance_reviews):
            row.update(relevance_0_to_2=str((index + 1) % 3), reviewer="tester")
        A.write_csv(self.tmp / "sf.csv", source_reviews, list(source_reviews[0]))
        A.write_csv(self.tmp / "rf.csv", relevance_reviews, list(relevance_reviews[0]))
        result = S.compare(out, self.tmp / "cmp", self.tmp / "sf.csv", self.tmp / "rf.csv",
                           bootstrap=200)
        self.assertEqual(result["coverage"]["join_issues"], 0)
        self.assertEqual(result["coverage"]["score_coverage"], 1.0)
        self.assertTrue(any(e["point"] is not None for e in result["estimates"]))

    def test_full_gemini_pipeline(self):
        pool = [f"https://g{i}.example.com/a" for i in range(8)]

        def responder(index, trial):
            window = [pool[(index + k) % len(pool)] for k in range(4)]
            raw = gemini_response(uris=window, used_indices=(0, 1))
            raw["responseId"] = f"gem_{index}"
            return raw

        batch = self.build_batch("config/study_gemini.json", responder)
        audit = A.analyse([batch], self.tmp / "gem_analysis", "config/brands.json")
        self.assertEqual(audit["cited_rows"], 9 * 2)
        self.assertEqual(audit["uncited_rows"], 9 * 2)

    def test_regression_failed_trial_is_retryable_not_burned(self):
        """PREVIOUS BUG: an attempted-but-unusable trial was excluded from
        `pending` forever, silently shrinking the planned sample."""
        config = ST.read_json("config/study.json")
        config["repeats_per_prompt"], config["prompts"] = 1, config["prompts"][:2]
        path = self.tmp / "s.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = self.tmp / "retry_batch"
        manifest = ST.plan(path, batch)
        trial = manifest["trials"][0]
        attempt = batch / "runs" / trial["trial_id"] / "attempt_01"
        attempt.mkdir(parents=True)
        ST.write_json(attempt / "meta.json", {**trial, "phase": "received", "http_status": 500,
                                              "started_at": "2026-09-17T09:00:00+00:00"})
        from sca.collect import _status
        state, _ = _status(batch / "runs" / trial["trial_id"])
        self.assertEqual(state, "failed")
        # The HTTP-500 trial must reappear in the retry queue.
        queue = [t for t in manifest["trials"]
                 if _status(batch / "runs" / t["trial_id"])[0] in ("none", "failed")]
        self.assertIn(trial["trial_id"], [t["trial_id"] for t in queue])

    def test_regression_duplicate_response_id_detected(self):
        def responder(index, trial):
            raw = openai_response()
            raw["id"] = "same_for_everyone"
            return raw

        batch = self.build_batch("config/study.json", responder, repeats=2, n_prompts=1)
        with self.assertRaises(ValueError):
            A.analyse([batch], self.tmp / "dupe", None)

    def test_regression_excel_date_mangling_warns_instead_of_aborting(self):
        """PREVIOUS BUG: any identity-column drift raised and exited, discarding
        the whole coding effort."""
        pool = [f"https://s{i}.example.com/a" for i in range(6)]

        def responder(index, trial):
            window = [pool[(index + k) % len(pool)] for k in range(4)]
            raw = openai_response(sources=window, cited=window[:1])
            raw["id"] = f"resp_{index}"
            return raw

        batch = self.build_batch("config/study.json", responder, repeats=2, n_prompts=2)
        out = self.tmp / "excel_analysis"
        A.analyse([batch], out, None)
        reviews = A.read_csv(out / "review_source_template.csv")
        for row in reviews:                       # simulate Excel mangling
            year, month, day = row["collection_date"].split("-")
            row["collection_date"] = f"{int(day)}/{int(month)}/{year}"
            row.update(content_status="accessible", source_type="publisher",
                       evidence_0_to_2="2", first_hand_testing="yes")
        A.write_csv(self.tmp / "excel.csv", reviews, list(reviews[0]))
        result = S.compare(out, self.tmp / "excel_cmp", self.tmp / "excel.csv",
                           bootstrap=100)
        self.assertGreater(result["coverage"]["rows_with_any_score"], 0,
                           "the join must survive a reformatted display column")

    def test_regression_invalid_code_is_warned_not_silently_accepted(self):
        pool = [f"https://s{i}.example.com/a" for i in range(4)]

        def responder(index, trial):
            raw = openai_response(sources=pool, cited=pool[:1])
            raw["id"] = f"resp_{index}"
            return raw

        batch = self.build_batch("config/study.json", responder, repeats=2, n_prompts=1)
        out = self.tmp / "bad_codes"
        A.analyse([batch], out, None)
        reviews = A.read_csv(out / "review_source_template.csv")
        for row in reviews:
            row.update(content_status="accessible", source_type="magazine",  # invalid
                       evidence_0_to_2="5")                                   # invalid
        A.write_csv(self.tmp / "bad.csv", reviews, list(reviews[0]))
        result = S.compare(out, self.tmp / "bad_cmp", self.tmp / "bad.csv", bootstrap=50)
        self.assertGreater(result["coverage"]["join_issues"], 0)
        self.assertTrue(all(not r["source_type"] for r in result["coded"]))

    def test_regression_empty_opened_scope_fails_loudly(self):
        """PREVIOUS BUG: --scope opened wrote header-only CSVs and printed success."""
        pool = [f"https://s{i}.example.com/a" for i in range(4)]

        def responder(index, trial):
            raw = openai_response(sources=pool, cited=pool[:1])
            raw["id"] = f"resp_{index}"
            return raw

        batch = self.build_batch("config/study.json", responder, repeats=1, n_prompts=2)
        out = self.tmp / "no_opens"
        A.analyse([batch], out, None)
        with self.assertRaises(ValueError) as caught:
            S.compare(out, self.tmp / "opened_cmp", scope="opened")
        self.assertIn("open_page", str(caught.exception))

    def test_regression_redirect_aliases_merge_split_documents(self):
        redirect = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/xyz"
        real = "https://vogue.com/article/jeans"

        def responder(index, trial):
            raw = gemini_response(uris=(redirect, real, "https://other.com/p"),
                                  used_indices=(1,))
            raw["responseId"] = f"gem_{index}"
            return raw

        batch = self.build_batch("config/study_gemini.json", responder, repeats=1, n_prompts=2)
        aliases = self.tmp / "aliases.json"
        aliases.write_text(json.dumps({url_key(redirect): url_key(real)}), encoding="utf-8")
        plain = A.analyse([batch], self.tmp / "plain", None)
        merged = A.analyse([batch], self.tmp / "merged", None, aliases_path=aliases)
        self.assertEqual(plain["distinct_documents"], 3)
        self.assertEqual(merged["distinct_documents"], 2,
                         "resolved redirect must merge into the publisher document")


class LiveCollection(unittest.TestCase):
    """Exercises the real network path against a mock provider on localhost."""

    @classmethod
    def setUpClass(cls):
        import http.server
        import socketserver
        import threading

        cls.calls = {"n": 0}
        pool = [f"https://site{i}.example.com/a" for i in range(8)]

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                cls.calls["n"] += 1
                n = cls.calls["n"]
                if n == 2:                       # transient failure mid-batch
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"server error"}}')
                    return
                window = [pool[(n + k) % 8] for k in range(5)]
                raw = openai_response(sources=window, cited=window[:2])
                raw["id"] = f"resp_live_{n}"
                payload = json.dumps(raw).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        socketserver.TCPServer.allow_reuse_address = True
        cls.server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_regression_one_failure_does_not_halt_the_batch(self):
        """PREVIOUS BUG: collect returned on the first imperfect response, and the
        attempted trial could never be collected again."""
        import os

        from sca.collect import collect
        from sca.providers import OpenAIResponses as Provider

        original = Provider.url
        Provider.url = staticmethod(lambda cfg: f"http://127.0.0.1:{self.port}/v1/responses")
        self.addCleanup(lambda: setattr(Provider, "url", original))
        os.environ["OPENAI_API_KEY"] = "sk-test-not-real"

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        config = ST.read_json("config/study.json")
        config["repeats_per_prompt"], config["prompts"] = 1, config["prompts"][:4]
        (tmp / "s.json").write_text(json.dumps(config), encoding="utf-8")
        ST.plan(tmp / "s.json", tmp / "b")

        first = collect(tmp / "b", limit=4, sleep_between=0, prompt_for_key=False)
        self.assertEqual(first["attempted"], 4, "the batch stopped early on an HTTP 500")
        self.assertEqual(first["usable"], 3)

        second = collect(tmp / "b", limit=4, retry=True, sleep_between=0, prompt_for_key=False)
        self.assertEqual(second["usable"], 1, "the failed trial was not retryable")

        audit = A.analyse([tmp / "b"], tmp / "out", None)
        self.assertEqual(audit["usable_responses"], 4)
        self.assertEqual(audit["attempted_trials"], 4)


class Enrichment(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        import http.server
        import socketserver
        import threading

        article = ("<html><head>"
                   '<meta property="article:published_time" content="2026-03-14T09:00:00Z">'
                   '<meta name="author" content="Jane Doe"></head><body><article><p>'
                   + ("We tested twelve pairs of jeans over six months. " * 40)
                   + "</p></article></body></html>").encode()
        paywall = (b'<html><body><script type="application/ld+json">'
                   b'{"isAccessibleForFree":false}</script>'
                   b"<p>Subscribe to read the rest.</p></body></html>")

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                routes = {"/good": (200, article), "/paywall": (200, paywall),
                          "/forbidden": (403, b"no"), "/missing": (404, b"gone")}
                if self.path == "/moved":
                    self.send_response(301)
                    self.send_header("Location", f"http://127.0.0.1:{cls.port}/good")
                    self.end_headers()
                    return
                status, body = routes.get(self.path, (404, b"gone"))
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        socketserver.TCPServer.allow_reuse_address = True
        cls.server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def test_content_status_distinguishes_blocked_missing_and_paywalled(self):
        from sca.enrich import enrich
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        rows = [{"source_review_id": f"r{i}", "url": f"http://127.0.0.1:{self.port}{path}",
                 "url_key": url_key(f"http://127.0.0.1:{self.port}{path}") or "",
                 "host": "127.0.0.1", "collection_date": "2026-09-17"}
                for i, path in enumerate(["/good", "/moved", "/paywall", "/forbidden", "/missing"])]
        A.write_csv(tmp / "tpl.csv", rows, A.REVIEW_SOURCE_FIELDS)
        enrich(tmp / "tpl.csv", tmp / "filled.csv", None, delay=0)
        got = {r["url"].rsplit("/", 1)[-1]: r for r in A.read_csv(tmp / "filled.csv")}
        self.assertEqual(got["good"]["content_status"], "accessible")
        self.assertEqual(got["paywall"]["content_status"], "paywalled")
        self.assertEqual(got["forbidden"]["content_status"], "blocked")
        self.assertEqual(got["missing"]["content_status"], "missing")
        self.assertEqual(got["good"]["auto_published_date"], "2026-03-14")
        self.assertEqual(got["good"]["has_author_markup"], "1")

    def test_redirects_are_resolved_and_written_as_an_alias_map(self):
        from sca.enrich import enrich
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        moved = f"http://127.0.0.1:{self.port}/moved"
        A.write_csv(tmp / "tpl.csv", [{"source_review_id": "r0", "url": moved,
                                       "url_key": url_key(moved), "host": "127.0.0.1",
                                       "collection_date": "2026-09-17"}], A.REVIEW_SOURCE_FIELDS)
        enrich(tmp / "tpl.csv", tmp / "filled.csv", None, delay=0)
        mapping = json.loads((tmp / "filled_proposed_url_aliases.json").read_text())
        self.assertEqual(mapping[url_key(moved)], url_key(f"http://127.0.0.1:{self.port}/good"))


class CsvSafety(unittest.TestCase):

    def test_regression_blank_cells_stay_blank(self):
        """PREVIOUS BUG in this rewrite: the formula-injection guard prefixed an
        apostrophe to EMPTY strings, pre-filling every blank review field."""
        self.assertEqual(A._cell(""), "")
        self.assertEqual(A._cell(None), "")

    def test_formula_injection_still_neutralised(self):
        for danger in ("=SUM(A1)", "+1+1", "@SUM(1)", "-lead"):
            self.assertTrue(str(A._cell(danger)).startswith("'"), danger)
        self.assertEqual(A._cell("-5"), "-5")

    def test_blank_template_round_trips_as_blank(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        A.write_csv(tmp / "t.csv", [{"a": "x", "b": "", "c": None}], ["a", "b", "c"])
        row = A.read_csv(tmp / "t.csv")[0]
        self.assertEqual(row, {"a": "x", "b": "", "c": ""})


class ConfigGuards(unittest.TestCase):

    def test_regression_ignored_setting_still_changes_the_protocol(self):
        """Gemini ignores `country`; two locales must still be different protocols
        or their rows would pool into one comparison group."""
        config = ST.read_json("config/study_gemini.json")
        other = {**config, "country": "US"}
        self.assertNotEqual(ST.protocol_id(config), ST.protocol_id(other))

    def test_prompt_set_does_not_change_the_protocol(self):
        config = ST.read_json("config/study.json")
        fewer = {**config, "prompts": config["prompts"][:1]}
        self.assertEqual(ST.protocol_id(config), ST.protocol_id(fewer))


    def test_shipped_configs_validate(self):
        for name in ("config/study.json", "config/study_gemini.json"):
            ST.validate(ST.read_json(name))

    def test_valid_small_token_ceiling_is_a_design_choice(self):
        """A positive cap is allowed; completion is checked on actual responses."""
        config = ST.read_json("config/study.json")
        config["max_output_tokens"] = 6000
        ST.validate(config)
        config["max_output_tokens"] = 0
        with self.assertRaises(ValueError):
            ST.validate(config)

    def test_openrouter_style_model_rejected(self):
        config = ST.read_json("config/study.json")
        config["model"] = "openai/gpt-5.5"
        with self.assertRaises(ValueError):
            ST.validate(config)

    def test_editing_a_frozen_batch_is_caught(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        config = ST.read_json("config/study.json")
        path = tmp / "s.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = tmp / "b"
        ST.plan(path, batch)
        manifest = ST.read_json(batch / "manifest.json")
        manifest["config"]["search_context_size"] = "low"
        ST.write_json(batch / "manifest.json", manifest)
        with self.assertRaises(ValueError):
            ST.load_manifest(batch)


if __name__ == "__main__":
    unittest.main(verbosity=2)
