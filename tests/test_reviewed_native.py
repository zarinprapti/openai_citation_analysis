"""Regression checks for the supported native workflow. All responses are synthetic."""
import contextlib
import os
import shutil

import importlib.util

# Whether this platform can actually exclude a second collector.
_HAS_FILE_LOCK = any(importlib.util.find_spec(m) for m in ("fcntl", "msvcrt"))
import sys
from pathlib import Path as _Path

# The other two test modules do this; without it `python -I -m unittest` and some
# IDE runners fail to import `sca` from this file alone.
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(_Path(__file__).resolve().parent))
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from sca import analyse as A, collect as C, enrich as EN, stats as S, study as ST
from sca import twostage as T, visibility as V
from sca.providers import OpenAIResponses
from sca.urlkey import url_key
from test_sca import openai_response


class NativeRegression(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def batch(self, raw=None, repeats=1):
        cfg = ST.read_json('config/study.json')
        cfg.update(prompts=cfg['prompts'][:1], repeats_per_prompt=repeats)
        spec = self.root/'config.json'
        ST.write_json(spec, cfg)
        batch = self.root/'batch'
        manifest = ST.plan(spec, batch)
        for i, trial in enumerate(manifest['trials']):
            response = json.loads(json.dumps(raw or openai_response()))
            response['id'] = 'synthetic_' + str(i)
            attempt = batch/'runs'/trial['trial_id']/'attempt_01'
            ST.write_json(attempt/'response.raw.json', response)
            ST.write_json(attempt/'meta.json', dict(phase='received',http_status=200,
                                                   started_at='2026-09-17T09:00:00Z'))
        return batch, manifest

    def analysis(self, raw=None, repeats=1):
        batch, _ = self.batch(raw, repeats)
        out = self.root/'analysis'
        A.analyse([batch], out)
        return out

    def test_missing_annotations_never_create_eligible_negatives(self):
        raw = openai_response()
        del raw['output'][-1]['content'][0]['annotations']
        obs = OpenAIResponses.parse(raw)
        self.assertFalse(obs['response_usable'])
        self.assertIn('citation_metadata_missing', obs['exclusion_reasons'])
        self.assertFalse(any(r['source_usable'] for r in obs['sources']))

    def test_empty_annotations_are_a_valid_zero_citation_response(self):
        obs = OpenAIResponses.parse(openai_response(cited=()))
        self.assertEqual(obs['response_usable'], 1)
        self.assertEqual(sum(r['source_usable'] for r in obs['sources']), 3)
        self.assertEqual(obs['n_cited'], 0)

    def test_failed_open_is_not_a_completed_open(self):
        extra = {'type':'web_search_call','status':'failed',
                 'action':{'type':'open_page','url':'https://b.com/2'}}
        obs = OpenAIResponses.parse(openai_response(extra_items=[extra]))
        b = next(r for r in obs['sources'] if r['url_key']=='https://b.com/2')
        self.assertEqual((b['opened'],b['stage2_eligible']), (0,0))
        self.assertEqual(b['failed_open_attempt_recorded'],1)
        self.assertEqual(b['source_usable'],1)

    def test_queries_array_and_missing_titles(self):
        raw = openai_response()
        action = raw['output'][1]['action']
        action.pop('query'); action['queries'] = ['best jeans','jeans reviews']
        for source in action['sources']:
            source.pop('title')
        obs = OpenAIResponses.parse(raw)
        self.assertEqual(obs['search_queries'], action['queries'])
        self.assertEqual(obs['sources'][0]['source_queries'], action['queries'])
        self.assertIsNone(obs['sources'][0]['serve_query'])
        self.assertIsNone(obs['sources'][0]['serve_title'])

    def test_http_200_incomplete_retry_and_attempt_selection(self):
        batch, manifest = self.batch(openai_response(status='incomplete'))
        run = batch/'runs'/manifest['trials'][0]['trial_id']
        self.assertEqual(C._status(run)[0],'failed')
        two = run/'attempt_02'
        ST.write_json(two/'response.raw.json',openai_response())
        ST.write_json(two/'meta.json',dict(phase='received',http_status=200))
        self.assertEqual(C._status(run)[0],'usable')
        self.assertEqual(A._best_attempt(run)[0],two)

    def test_completed_all_cited_is_not_retried(self):
        urls=['https://a.com/1','https://b.com/2']
        batch,_=self.batch(openai_response(sources=urls,cited=urls))
        with patch.object(C,'_load_key',side_effect=AssertionError('no paid call expected')):
            self.assertEqual(C.collect(batch,retry=True)['attempted'],0)

    def test_collection_lock_prevents_overlap(self):
        # Use the package's own portable lock rather than fcntl directly:
        # fcntl does not exist on Windows and this test cannot be skipped there,
        # because the behaviour it checks is exactly what Windows users rely on.
        batch, _ = self.batch()
        handle = (batch / '.collection.lock').open('a+')
        self.addCleanup(handle.close)
        try:
            C._lock_exclusive(handle)
        except ValueError:
            self.skipTest('no locking primitive on this platform')
        if not _HAS_FILE_LOCK:
            self.skipTest('platform provides no file locking; overlap is not prevented')
        with self.assertRaisesRegex(ValueError, 'already running'):
            C.collect(batch)

    def test_url_identity_preserves_semantic_parameters_and_encoding(self):
        for a,b in [('https://x.com/a?ref=one','https://x.com/a?ref=two'),
                    ('https://x.com/a%2Fb','https://x.com/a/b')]:
            self.assertNotEqual(url_key(a),url_key(b))

    def test_bad_review_identity_is_excluded(self):
        out=self.analysis()
        reviews=A.read_csv(out/'review_source_template.csv')
        review_id=reviews[0]['source_review_id']
        reviews[0].update(url_key='https://wrong.com/page',content_status='accessible',evidence_0_to_2='2')
        A.write_csv(self.root/'scores.csv',reviews)
        result=S.compare(out,self.root/'comparison',self.root/'scores.csv',bootstrap=50)
        matched=next(r for r in result['coded'] if r['source_review_id']==review_id)
        self.assertEqual(matched['evidence_0_to_2'],'')
        self.assertGreater(result['coverage']['join_issues'],0)

    def test_snapshots_provenance_and_complete_offline_pipeline(self):
        out=self.analysis(repeats=3)
        html='<html><body>'+'evidence tested price £30 comparison '*80+'</body></html>'
        def fetch(url):
            return dict(status=200,final_url=url,html=html,content_type='text/html')
        with patch.object(EN,'_fetch',side_effect=fetch):
            enriched=EN.enrich(out/'review_source_template.csv',self.root/'features.csv',delay=0)
        first=enriched[0];snapshot=Path(first['snapshot_text'])
        self.assertTrue(snapshot.exists())
        self.assertEqual(first['text_sha256'],hashlib.sha256(snapshot.read_bytes()).hexdigest())
        for row in enriched:
            row.update(evidence_0_to_2='2',source_type='publisher',first_hand_testing='yes')
        A.write_csv(self.root/'coded_features.csv',enriched)
        result=S.compare(out,self.root/'comparison',self.root/'coded_features.csv',bootstrap=50)
        self.assertTrue(all(r['content_origin']=='later_researcher_fetch' for r in result['coded']))
        self.assertTrue(all(float(r['page_word_count'])>0 for r in result['coded']))
        self.assertTrue((out/'attempts.csv').exists())
        report=T.analyse_stages(out,self.root/'stages')
        self.assertEqual(report['status'],'descriptive_only')
        self.assertEqual(report['groups'][0]['recorded_source_rows'],9)
        V.build(out,self.root/'visibility')
        S.variation(out,self.root/'variation')

    def test_comparison_separates_protocols_and_dates(self):
        out=self.analysis(repeats=3)
        rows=A.read_csv(out/'source_trials.csv')
        copies=[{**r,'trial_id':'other_'+r['trial_id'],'group_id':'different_protocol',
                 'protocol_id':'different_protocol','collection_date':'2026-09-18'} for r in rows]
        A.write_csv(out/'source_trials.csv',rows+copies)
        result=S.compare(out,self.root/'comparison',bootstrap=50)
        self.assertEqual(len({(r['group_id'],r['collection_date']) for r in result['estimates']}),2)
        self.assertTrue(all(e['n_trials']<=3 for e in result['estimates']))

    def test_variation_compares_trial_sets_not_prompt_unions(self):
        out=self.root/'analysis';out.mkdir()
        rows=[]
        for trial,prompt,key in [('t1','p1','a'),('t2','p1','b'),('t3','p2','a'),('t4','p2','b')]:
            rows.append(dict(trial_id=trial,prompt_id=prompt,prompt_hash=prompt,protocol_id='same',
                             provider='openai_responses',model_returned='m',arm='a',
                             collection_date='2026-09-17',source_usable=1,cited=1,url_key=key))
        A.write_csv(out/'source_trials.csv',rows)
        _,summary=S.variation(out,self.root/'variation')
        self.assertEqual(summary['mean_within_prompt_source_overlap'],0)
        self.assertEqual(summary['between_prompt_source_overlap'],0.5)

    def test_visibility_deduplicates_and_shares_sentence_credit(self):
        citations=[dict(url_key='a',answer_start=4),dict(url_key='a',answer_start=5),
                   dict(url_key='b',answer_start=6)]
        scores=V.visibility('This has five useful words.',citations)
        self.assertEqual(sum(r['word_count_visibility'] for r in scores),1)
        self.assertTrue(all(r['cited_sentences']==1 for r in scores))
        self.assertTrue(all(r['word_count_visibility']==0.5 for r in scores))

    def test_visibility_keeps_answer_rules_and_excludes_unobserved_citations(self):
        raw=openai_response(cited=['https://a.com/1','https://unseen.com/x'],
                            answer='Beginning.\n\n---\n\nThis sentence cites sources.')
        raw['output'][-1]['content'][0]['annotations'][0]['start_index']=25
        out=self.analysis(raw)
        leaderboard=V.build(out,self.root/'visibility')
        self.assertFalse(any(r['url_key']=='https://unseen.com/x' for r in leaderboard))
        cited=next(r for r in leaderboard if r['url_key']=='https://a.com/1')
        self.assertGreater(cited['total_visibility'],0)
        self.assertLessEqual(cited['citation_rate_when_observed'],1)

    def test_pilot_main_share_request_protocol(self):
        self.assertEqual(ST.protocol_id(ST.read_json('config/study_pilot.json')),
                         ST.protocol_id(ST.read_json('config/study.json')))

    def test_legacy_manifest_needs_no_recollection(self):
        batch,manifest=self.batch();cfg=manifest['config']
        body=OpenAIResponses.build_request(cfg,'');body.pop('input')
        manifest['protocol_id']=ST.digest(dict(schema=ST.SCHEMA,provider=cfg['provider'],
            endpoint=OpenAIResponses.url(cfg),request=body,
            settings={k:v for k,v in sorted(cfg.items()) if k not in {'prompts','study_name'}}))
        ST.write_json(batch/'manifest.json',manifest)
        self.assertEqual(ST.load_manifest(batch)['protocol_id'],manifest['protocol_id'])

if __name__=='__main__':
    unittest.main()


# =========================================================================== #
#  QA additions (verified 22 September 2026)
#  Each test pins a defect found by running the reviewed package, not by
#  reading it. Deleting one re-opens the corresponding failure.
# =========================================================================== #

class QAAdditions(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    # -- 1. unmerged variants of one document must be surfaced -------------- #

    def test_distinct_keys_that_may_be_one_document_are_reported(self):
        """Conservative keys never merge, so near_duplicates.csv stays empty and
        the dangerous case -- two rows for one article -- was invisible."""
        from sca.urlkey import duplicate_candidates
        rows = duplicate_candidates({
            "https://vogue.com/jeans", "https://www.vogue.com/jeans/",
            "https://other.com/p"})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n_distinct_analysis_keys"], 2)
        self.assertIn("REVIEW", rows[0]["action"])

    def test_genuinely_different_pages_are_not_proposed(self):
        from sca.urlkey import duplicate_candidates
        self.assertEqual(duplicate_candidates({
            "https://a.com/p?id=1", "https://a.com/p?id=2",
            "https://a.com/guide-2025", "https://a.com/guide-2026"}), [])

    def test_analyse_writes_the_candidate_report(self):
        batch = _native_batch(self.tmp, [
            ["https://vogue.com/jeans", "https://www.vogue.com/jeans/", "https://b.com/x"],
            ["https://vogue.com/jeans", "https://b.com/x"]])
        out = self.tmp / "an"
        audit = A.analyse([batch], out, None)
        self.assertGreaterEqual(audit["duplicate_candidate_groups"], 1)
        text = (out / "duplicate_candidates.csv").read_text(encoding="utf-8-sig")
        self.assertIn("vogue.com/jeans", text)

    # -- 2. a narrower scope is not a join failure -------------------------- #

    def test_out_of_scope_reviews_are_not_reported_as_join_issues(self):
        batch = _native_batch(self.tmp, [
            ["https://a.com/1", "https://b.com/2", "https://c.com/3"],
            ["https://a.com/1", "https://d.com/4"]], opened_index=0)
        out = self.tmp / "an2"
        A.analyse([batch], out, None)
        reviews = A.read_csv(out / "review_source_template.csv")
        for row in reviews:
            row.update(content_status="accessible", source_type="publisher",
                       evidence_0_to_2="1", first_hand_testing="no", reviewer="qa")
        A.write_csv(self.tmp / "sf.csv", reviews, list(reviews[0]))
        result = S.compare(out, self.tmp / "cmp_opened", self.tmp / "sf.csv",
                           scope="opened", bootstrap=40)
        self.assertEqual(result["coverage"]["join_issues"], 0,
                         "supplying a full review sheet then analysing a subset is normal")

    def test_a_review_id_from_nowhere_is_still_reported(self):
        batch = _native_batch(self.tmp, [["https://a.com/1", "https://b.com/2"]])
        out = self.tmp / "an3"
        A.analyse([batch], out, None)
        reviews = A.read_csv(out / "review_source_template.csv")
        for row in reviews:
            row.update(content_status="accessible", reviewer="qa")
        reviews.append({**reviews[0], "source_review_id": "deadbeefdeadbeefdead"})
        A.write_csv(self.tmp / "sf2.csv", reviews, list(reviews[0]))
        result = S.compare(out, self.tmp / "cmp3", self.tmp / "sf2.csv", bootstrap=40)
        self.assertGreaterEqual(result["coverage"]["join_issues"], 1)

    # -- 3. unknown query is missing, not zero overlap ---------------------- #

    def test_unknown_query_yields_missing_not_zero_coverage(self):
        """A source surfaced by two searches has no single attributable query.
        Scoring it 0.0 would record 'no overlap' for something never measured."""
        from sca.features import REGISTRY
        coverage = REGISTRY["title_query_coverage"].fn
        self.assertIsNone(coverage({"serve_query": None, "serve_title": "Best jeans"}))
        self.assertIsNone(coverage({"serve_query": "", "serve_title": "Best jeans"}))
        self.assertIsNone(coverage({"serve_query": "jeans", "serve_title": None}))
        self.assertEqual(coverage({"serve_query": "best jeans", "serve_title": "Best jeans"}), 1.0)

    def test_missing_coverage_drops_the_row_rather_than_scoring_it(self):
        from sca.features import build_matrix, for_stage
        features = for_stage(1, ["title_query_coverage"], tier="native")
        rows = [{"serve_query": "jeans", "serve_title": "Jeans guide"},
                {"serve_query": None, "serve_title": "Jeans guide"}]
        matrix, kept, _, dropped = build_matrix(rows, features)
        self.assertEqual((len(matrix), dropped), (1, 1))

    # -- 4. visibility counts documents, not cells -------------------------- #

    def test_visibility_reports_documents_and_cells_separately(self):
        batch = _native_batch(self.tmp, [
            ["https://a.com/1", "https://b.com/2"],
            ["https://a.com/1", "https://c.com/3"]], cite_index=0)
        out = self.tmp / "an4"
        A.analyse([batch], out, None)
        V.build(out, self.tmp / "vis")
        notes = json.loads((self.tmp / "vis" / "visibility_notes.json").read_text())
        self.assertEqual(notes["distinct_documents"], 3)
        self.assertIn("NOT per document", notes["leaderboard_rows_are"])
        pooled = A.read_csv(self.tmp / "vis" / "source_leaderboard_pooled.csv")
        self.assertEqual(len(pooled), 3)
        repeated = next(r for r in pooled if r["url_key"] == "https://a.com/1")
        self.assertEqual(repeated["responses_observed"], "2")


def _native_batch(tmp, consulted_per_trial, opened_index=None, cite_index=0):
    """Minimal native batch: one prompt per trial, explicit consulted URL lists."""
    config = ST.read_json("config/study_pilot.json")
    config["repeats_per_prompt"] = 1
    config["prompts"] = [{"id": f"p{i}", "text": f"question number {i} about jeans"}
                         for i in range(len(consulted_per_trial))]
    path = tmp / f"cfg_{len(list(tmp.iterdir()))}.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    batch = tmp / f"batch_{path.stem}"
    manifest = ST.plan(path, batch)
    order = {t["prompt_id"]: t for t in manifest["trials"]}
    for index, (prompt_id, trial) in enumerate(sorted(order.items())):
        urls = consulted_per_trial[index]
        items = [{"type": "web_search_call", "id": "w", "status": "completed", "action": {
            "type": "search", "query": trial["prompt"],
            "sources": [{"type": "url", "url": u, "title": f"Title {u}"} for u in urls]}}]
        if opened_index is not None and opened_index < len(urls):
            items.append({"type": "web_search_call", "id": "o", "status": "completed",
                          "action": {"type": "open_page", "url": urls[opened_index]}})
        text = "First recommendation sentence here. Second sentence follows."
        items.append({"type": "message", "role": "assistant", "status": "completed",
                      "phase": "final_answer", "content": [{
                          "type": "output_text", "text": text,
                          "annotations": [{"type": "url_citation", "url": urls[cite_index],
                                           "title": "t", "start_index": 0, "end_index": 30}]}]})
        attempt = batch / "runs" / trial["trial_id"] / "attempt_01"
        attempt.mkdir(parents=True)
        ST.write_json(attempt / "response.raw.json", {
            "id": f"resp_{path.stem}_{index}", "status": "completed",
            "model": config["model"], "output": items, "usage": {}})
        ST.write_json(attempt / "meta.json", {
            **trial, "phase": "received", "http_status": 200,
            "started_at": "2026-09-22T09:00:00+00:00"})
    return batch


class CrossPlatform(unittest.TestCase):
    """The package is run on Windows as well as macOS/Linux."""

    def setUp(self):
        self.tmp = _Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_lock_works_without_fcntl(self):
        """`import fcntl` used to sit inside collect(), so every Windows run of
        `run.py collect` died with ModuleNotFoundError before sending anything."""
        import builtins
        from sca.collect import _lock_exclusive
        real = builtins.__import__

        def windows(name, *args, **kwargs):
            if name in ("fcntl", "msvcrt"):
                raise ModuleNotFoundError(f"No module named '{name}'")
            return real(name, *args, **kwargs)

        builtins.__import__ = windows
        self.addCleanup(setattr, builtins, "__import__", real)
        with (self.tmp / "l").open("a+") as handle:
            unlock = _lock_exclusive(handle)   # must not raise
            self.assertTrue(callable(unlock))
            unlock()

    def test_lock_still_excludes_a_second_collector_on_posix(self):
        from sca.collect import _lock_exclusive
        first = (self.tmp / "l2").open("a+")
        self.addCleanup(first.close)
        second = (self.tmp / "l2").open("a+")
        self.addCleanup(second.close)
        _lock_exclusive(first)
        with self.assertRaises(ValueError):
            _lock_exclusive(second)


class EnvFileFormats(unittest.TestCase):
    """Windows PowerShell 5.1 writes a BOM for `Out-File -Encoding utf8`.

    The loader used to read .env as plain utf-8, so the BOM landed on the first
    character, startswith() failed, and a perfectly valid key reported as
    "no API key found".
    """

    KEY = "sk-proj-abcdefghijklmnop1234567890"

    def setUp(self):
        self.tmp = _Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cwd = os.getcwd()
        self.addCleanup(os.chdir, self.cwd)
        self.previous = os.environ.pop("OPENAI_API_KEY", None)
        if self.previous is not None:
            self.addCleanup(os.environ.__setitem__, "OPENAI_API_KEY", self.previous)
        os.chdir(self.tmp)

    def _load(self, raw):
        (self.tmp / ".env").write_bytes(raw)
        return C._load_key(OpenAIResponses, prompt_for_key=False)

    def test_utf8_with_bom_and_crlf(self):
        self.assertEqual(
            self._load(b"\xef\xbb\xbf" + f"OPENAI_API_KEY={self.KEY}\r\n".encode()), self.KEY)

    def test_plain_utf8(self):
        self.assertEqual(self._load(f"OPENAI_API_KEY={self.KEY}\n".encode()), self.KEY)

    def test_quoted_value(self):
        self.assertEqual(self._load(f'OPENAI_API_KEY="{self.KEY}"\n'.encode()), self.KEY)

    def test_comment_and_blank_line_first(self):
        self.assertEqual(
            self._load(f"# key\n\nOPENAI_API_KEY={self.KEY}\n".encode()), self.KEY)

    def test_wrong_filename_is_named_in_the_error(self):
        (self.tmp / ".env.txt").write_text("OPENAI_API_KEY=x", encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            C._load_key(OpenAIResponses, prompt_for_key=False)
        self.assertIn(".env.txt", str(caught.exception))

    def test_empty_env_explains_itself(self):
        (self.tmp / ".env").write_text("", encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            C._load_key(OpenAIResponses, prompt_for_key=False)
        self.assertIn("no usable", str(caught.exception))


class Explore(unittest.TestCase):
    """explore() on a synthetic batch shaped like the real API output (queries
    arrays, site: queries, tool_usage billing, PDFs and forum threads)."""

    def test_breadth_recurrence_and_composition(self):
        from sca.explore import explore, page_kind, file_type
        tmp = _Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        config = ST.read_json("config/study_pilot.json")
        config["repeats_per_prompt"] = 1
        config["prompts"] = config["prompts"][:2]
        (tmp / "c.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
        manifest = ST.plan(tmp / "c.json", tmp / "b")
        shared = ["https://www.reddit.com/r/AskUK/comments/x", "https://brand.com/jeans/p/123",
                  "https://corp.example.com/report.pdf"]
        for n, trial in enumerate(manifest["trials"]):
            extra = [f"https://only{n}-{i}.com/best-jeans" for i in range(3 + 3 * n)]
            items = [{"type": "web_search_call", "id": "w", "status": "completed",
                      "action": {"type": "search",
                                 "queries": ["best jeans", "site:brand.com jeans"][: 1 + n],
                                 "sources": [{"type": "url", "url": u} for u in shared + extra]}},
                     {"type": "message", "role": "assistant", "status": "completed",
                      "phase": "final_answer", "content": [{
                          "type": "output_text", "text": "Try Brand jeans.",
                          "annotations": [{"type": "url_citation", "url": shared[1],
                                           "title": "t", "start_index": 0, "end_index": 9}]}]}]
            attempt = tmp / "b" / "runs" / trial["trial_id"] / "attempt_01"
            attempt.mkdir(parents=True)
            ST.write_json(attempt / "response.raw.json", {
                "id": f"r{n}", "status": "completed", "model": config["model"], "output": items,
                "usage": {"input_tokens": 1_000_000, "output_tokens": 0},
                "tool_usage": {"web_search": {"num_requests": 2}}})
            ST.write_json(attempt / "meta.json", {**trial, "phase": "received",
                                                  "http_status": 200,
                                                  "started_at": "2026-10-30T09:00:00+00:00"})
        A.analyse([tmp / "b"], tmp / "an", None)
        summary = explore([tmp / "b"], tmp / "an", tmp / "ex", "config/domain_classes.json")
        self.assertEqual(summary["responses"], 2)
        # cost uses billed searches from tool_usage: 1M input tokens = 5 USD + 2 x 0.01
        self.assertAlmostEqual(summary["mean_cost_per_response_usd"], 5.02, places=2)
        sites = {r["website"]: r for r in A.read_csv(tmp / "ex" / "website_recurrence.csv")}
        self.assertEqual(sites["reddit.com"]["prompts"], "2")
        self.assertEqual(sites["brand.com"]["cited"], "2")
        self.assertEqual(page_kind("https://www.reddit.com/r/x/comments/y"), "forum thread")
        self.assertEqual(file_type("https://a.com/x/report.pdf"), "pdf")
        never = " ".join(summary["categories_never_cited_with_20plus_rows"])
        self.assertEqual(never, "")   # fewer than 20 rows here, so nothing is flagged


class CitationTail(unittest.TestCase):
    """OpenAI appends a copy of exactly the cited URLs to the end of the LAST
    search call's `sources` (seen in 8/8 real pilot responses). Left in, it
    makes every cited source look 'returned twice' and gives cited sources a
    fake late position - an outcome leak. It must be stripped at parse time."""

    @staticmethod
    def _raw(cited, tail=True, extra_last=("https://z.com/a", "https://z.com/b")):
        first = ["https://a.com/1", "https://b.com/2", "https://c.com/3"]
        last = list(extra_last) + (list(cited) if tail else [])
        searches = [{"type": "web_search_call", "id": f"w{i}", "status": "completed",
                     "action": {"type": "search", "queries": [f"q{i}"],
                                "sources": [{"type": "url", "url": u} for u in urls]}}
                    for i, urls in enumerate((first, last))]
        message = {"type": "message", "role": "assistant", "status": "completed",
                   "phase": "final_answer", "content": [{
                       "type": "output_text", "text": "x" * 40,
                       "annotations": [{"type": "url_citation", "url": u, "title": "t",
                                        "start_index": i, "end_index": i + 1}
                                       for i, u in enumerate(cited)]}]}
        return {"id": "r", "status": "completed", "model": "m",
                "output": searches + [message], "usage": {}}

    def test_tail_removed_and_recorded(self):
        cited = ["https://b.com/2", "https://c.com/3"]
        obs = OpenAIResponses.parse(self._raw(cited))
        self.assertEqual(obs["citation_tail_length"], 2)
        self.assertEqual(obs["cited_only_in_citation_tail"], 0)
        rows = {r["url_key"]: r for r in obs["sources"]}
        for url in cited:      # genuinely returned once, not twice
            self.assertEqual(rows[url_key(url)]["retrieved_count"], 1)
            self.assertEqual(rows[url_key(url)]["only_in_citation_tail"], 0)

    def test_source_seen_only_in_tail_is_flagged(self):
        cited = ["https://b.com/2", "https://new.com/x"]
        obs = OpenAIResponses.parse(self._raw(cited))
        self.assertEqual(obs["citation_tail_length"], 2)
        self.assertEqual(obs["cited_only_in_citation_tail"], 1)
        row = {r["url_key"]: r for r in obs["sources"]}[url_key("https://new.com/x")]
        self.assertEqual(row["only_in_citation_tail"], 1)

    def test_no_tail_means_nothing_removed(self):
        cited = ["https://b.com/2"]
        obs = OpenAIResponses.parse(self._raw(cited, tail=False))
        self.assertEqual(obs["citation_tail_length"], 0)
        row = {r["url_key"]: r for r in obs["sources"]}[url_key("https://b.com/2")]
        self.assertEqual(row["retrieved_count"], 1)

    def test_partial_match_is_not_stripped(self):
        # last call ends with ONE cited URL but two were cited: not the tail pattern
        cited = ["https://a.com/1", "https://b.com/2"]
        raw = self._raw(cited, tail=False, extra_last=("https://z.com/a", "https://b.com/2"))
        obs = OpenAIResponses.parse(raw)
        self.assertEqual(obs["citation_tail_length"], 0)
