"""Tests for the instrumented collector, the funnel models and the experiment.

The statistical tests are RECOVERY tests: synthetic data is generated from a
known rule, and the estimator must recover that rule. A regression that only
checks "it returned a number" would not catch a sign error.
"""

import json
import math
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sca import analyse as A                                    # noqa: E402
from sca import experiment as E                                 # noqa: E402
from sca import study as ST                                     # noqa: E402
from sca import twostage as T                                   # noqa: E402
from sca import visibility as V                                 # noqa: E402
from sca.features import (LeakageError, REGISTRY, TelemetryError,  # noqa: E402
                          for_stage, page_metrics)
from sca.instrumented import FixtureBackend, InstrumentedAgent  # noqa: E402
from sca.urlkey import url_key                                  # noqa: E402


# --------------------------------------------------------------------------- #
#  Logistic regression recovery
# --------------------------------------------------------------------------- #

class LogisticRecovery(unittest.TestCase):

    def test_recovers_known_coefficients(self):
        """Generate from a known model; the fit must land near the truth."""
        rng = random.Random(7)
        true_beta = [0.0, 1.5, -1.0]        # intercept, x1, x2 (unit-variance inputs)
        matrix, outcomes = [], []
        for _ in range(4000):
            x1, x2 = rng.gauss(0, 1), rng.gauss(0, 1)
            z = true_beta[0] + true_beta[1] * x1 + true_beta[2] * x2
            probability = 1 / (1 + math.exp(-z))
            matrix.append([x1, x2])
            outcomes.append(1.0 if rng.random() < probability else 0.0)
        fit = T.fit_logistic(matrix, outcomes, ridge=1e-6)
        self.assertAlmostEqual(fit["beta"][1], 1.5, delta=0.2)
        self.assertAlmostEqual(fit["beta"][2], -1.0, delta=0.2)
        self.assertAlmostEqual(fit["beta"][0], 0.0, delta=0.15)

    def test_signs_are_not_flipped(self):
        rng = random.Random(11)
        matrix, outcomes = [], []
        for _ in range(800):
            x = rng.gauss(0, 1)
            matrix.append([x])
            outcomes.append(1.0 if x + rng.gauss(0, 0.4) > 0 else 0.0)
        fit = T.fit_logistic(matrix, outcomes, ridge=1e-6)
        self.assertGreater(fit["beta"][1], 0, "a positively predictive feature got a negative coefficient")

    def test_ridge_keeps_perfect_separation_finite(self):
        """Perfectly separable data sends an unpenalised MLE to infinity."""
        matrix = [[float(i)] for i in range(40)]
        outcomes = [0.0] * 20 + [1.0] * 20
        fit = T.fit_logistic(matrix, outcomes, ridge=1.0)
        self.assertIsNotNone(fit)
        self.assertTrue(all(math.isfinite(b) for b in fit["beta"]))

    def test_intercept_matches_base_rate(self):
        matrix = [[0.0] for _ in range(1000)]
        outcomes = [1.0] * 250 + [0.0] * 750
        fit = T.fit_logistic(matrix, outcomes, ridge=1e-6)
        self.assertAlmostEqual(1 / (1 + math.exp(-fit["beta"][0])), 0.25, delta=0.02)


# --------------------------------------------------------------------------- #
#  Information-set discipline
# --------------------------------------------------------------------------- #

class Collinearity(unittest.TestCase):

    def test_identical_predictors_are_flagged(self):
        """Ridge splits one effect across duplicated features; that must be said
        out loud or it reads as two independent findings."""
        matrix = [[float(i), float(i), float(i % 3)] for i in range(50)]
        pairs = T.collinearity(matrix, ["a", "a_copy", "c"])
        names = {(p["feature_a"], p["feature_b"]) for p in pairs}
        self.assertIn(("a", "a_copy"), names)
        self.assertNotIn(("a", "c"), names)

    def test_flag_appears_in_the_stage_summary(self):
        rows = []
        for trial in range(12):
            for k in range(6):
                strong = k % 2 == 0
                rows.append({"trial_id": f"t{trial}", "serve_rank": k + 1,
                             "serve_query": "jeans", "serve_title": "t",
                             "serve_snippet": "we tested 14 pairs" if strong else "a roundup",
                             "url_key": f"https://d{k}.com/a", "retrieved_count": 1,
                             "opened": 1 if strong else 0})
        fit = T.fit_stage(rows, 1, "opened",
                          ["snippet_has_number", "snippet_has_testing_claim"], draws=50)
        self.assertTrue(fit["collinear_pairs"],
                        "two perfectly aligned snippet features were not flagged")


class InformationSet(unittest.TestCase):

    def test_page_feature_is_refused_at_stage_1(self):
        """The model had not read the page when it decided whether to open it."""
        with self.assertRaises(LeakageError) as caught:
            for_stage(1, ["serve_rank", "page_words"])
        self.assertIn("page_words", str(caught.exception))

    def test_human_codes_are_page_stage_not_serve_stage(self):
        for name in ("relevance_0_to_2", "evidence_0_to_2", "first_hand_testing_yes"):
            self.assertEqual(REGISTRY[name].stage, "page", name)
            with self.assertRaises(LeakageError):
                for_stage(1, [name])

    def test_outcome_features_are_never_predictors(self):
        for stage in (1, 2):
            with self.assertRaises(LeakageError):
                for_stage(stage, ["citation_count"])

    def test_serve_features_allowed_at_both_stages(self):
        for stage in (1, 2):
            names = [f.name for f in for_stage(stage, ["serve_rank", "snippet_has_number"])]
            self.assertEqual(names, ["serve_rank", "snippet_has_number"])

    def test_stage2_may_use_page_features(self):
        names = [f.name for f in for_stage(2, ["serve_rank", "page_words"])]
        self.assertEqual(names, ["serve_rank", "page_words"])

    def test_default_stage1_set_contains_no_page_features(self):
        self.assertTrue(all(f.stage == "serve" for f in for_stage(1)))

    def test_page_metrics_reads_the_served_bytes(self):
        text = ("We tested 12 pairs over 8 weeks. Prices start at £45.\n"
                "# Verdict\n- One\n- Two\n- Three\nThe 501 is better than the 505.")
        metrics = page_metrics(text, "jeans prices tested")
        self.assertEqual(metrics["page_has_testing_claim"], 1)
        self.assertEqual(metrics["page_has_price"], 1)
        self.assertEqual(metrics["page_list_items"], 3)
        self.assertEqual(metrics["page_headings"], 1)
        self.assertGreater(metrics["page_number_density"], 0)


# --------------------------------------------------------------------------- #
#  A scripted model with a known decision rule
# --------------------------------------------------------------------------- #

def make_corpus(n=8, seed=3):
    """Half the documents carry the 'evidence' signal, half do not."""
    rng = random.Random(seed)
    corpus = {}
    for i in range(n):
        strong = i % 2 == 0
        corpus[f"https://doc{i}.example.com/a"] = {
            "title": f"Women's jeans guide {i}",
            "snippet": ("We tested 14 pairs and measured waistband stretch in cm."
                        if strong else "A roundup of jeans we like this season."),
            "text": (("We tested 14 pairs over 8 weeks. Fabric weight 12.5 oz. "
                      "Prices from £49. The 501 is better than the 505. " * 20)
                     if strong else ("Denim is a wardrobe staple and fits vary. " * 20)),
            "evidence_truth": int(strong), "noise": rng.random(),
        }
    return corpus


class ScriptedModel:
    """Stands in for the LLM. Deterministic rules = known ground truth.

    RULE 1 (open):  open a result iff its snippet contains a digit.
    RULE 2 (cite):  cite an opened page iff its text contains a price.
    Both are observable to the pipeline, so the estimators must recover them.
    """

    def __init__(self, open_rule=None, cite_rule=None):
        self.open_rule = open_rule or (lambda r: any(c.isdigit() for c in r["snippet"]))
        self.cite_rule = cite_rule or (lambda text: "£" in text)
        self.state = {}

    def __call__(self, body, key, timeout):
        session = id(body["input"])
        history = body["input"]
        calls = [item for item in history if isinstance(item, dict)
                 and item.get("type") == "function_call"]
        outputs = [item for item in history if isinstance(item, dict)
                   and item.get("type") == "function_call_output"]

        if not calls:                                   # turn 1: search
            return self._call("web_search", {"query": "best women's jeans"}, "c1")

        searched = [o for c, o in zip(calls, outputs) if c["name"] == "web_search"]
        if searched and len(calls) == 1:                # turn 2: choose what to open
            results = json.loads(searched[0]["output"])["results"]
            wanted = [r for r in results if self.open_rule(r)]
            self.state[session] = wanted
            if not wanted:
                return self._answer("Nothing worth opening.")
            return {"id": "r", "status": "completed",
                    "output": [self._fc("open_page", {"url": r["url"]}, f"o{i}")
                               for i, r in enumerate(wanted)]}

        # turn 3: cite the opened pages that pass the cite rule
        opened = [json.loads(o["output"]) for c, o in zip(calls, outputs)
                  if c["name"] == "open_page"]
        cited = [p for p in opened if self.cite_rule(p.get("text", ""))]
        body_text = "Here is what I found. " + " ".join(
            f"[source {i}]({p['url']}) is worth a look." for i, p in enumerate(cited))
        return self._answer(body_text)

    @staticmethod
    def _fc(name, arguments, call_id):
        return {"type": "function_call", "name": name, "call_id": call_id,
                "arguments": json.dumps(arguments)}

    def _call(self, name, arguments, call_id):
        return {"id": "r", "status": "completed", "output": [self._fc(name, arguments, call_id)]}

    @staticmethod
    def _answer(text):
        return {"id": "r", "status": "completed",
                "output": [{"type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": text,
                                         "annotations": []}]}]}


CONFIG = {"model": "gpt-5.5-2026-04-23", "max_output_tokens": 16000,
          "reasoning_effort": "medium", "search_context_size": "high"}


class InstrumentedRun(unittest.TestCase):

    def run_once(self, corpus, model=None, order=None):
        backend = FixtureBackend(corpus, ranker=lambda q, c: order or list(c))
        return InstrumentedAgent.run(CONFIG, "best women's jeans", "sk-test", backend,
                                     transport=model or ScriptedModel())

    def test_transcript_records_every_served_snippet(self):
        corpus = make_corpus()
        transcript = self.run_once(corpus)
        self.assertEqual(len(transcript["served_results"]), len(corpus))
        first = transcript["served_results"][0]
        for field in ("rank", "url", "title", "snippet", "query", "query_index"):
            self.assertIn(field, first)
        self.assertTrue(first["snippet"], "the snippet the decision was made on must be stored")

    def test_served_bytes_are_hashed_so_the_input_is_provable(self):
        transcript = self.run_once(make_corpus())
        for page in transcript["opened_pages"]:
            self.assertEqual(len(page["text_sha256"]), 64)
            self.assertEqual(page["chars_served"], len(page["served_text"]))

    def test_funnel_columns_match_the_known_rule(self):
        corpus = make_corpus()
        observation = InstrumentedAgent.parse(self.run_once(corpus))
        by_key = {s["url_key"]: s for s in observation["sources"]}
        for url, document in corpus.items():
            row = by_key[url_key(url)]
            expected_open = int(any(c.isdigit() for c in document["snippet"]))
            self.assertEqual(row["opened"], expected_open, url)
            self.assertEqual(row["stage1_eligible"], 1)
            if expected_open:
                self.assertEqual(row["cited"], int("£" in document["text"]), url)
            else:
                self.assertEqual(row["cited"], 0, url)

    def test_page_metrics_only_present_for_opened_pages(self):
        observation = InstrumentedAgent.parse(self.run_once(make_corpus()))
        for row in observation["sources"]:
            if row["opened"]:
                self.assertIsNotNone(row.get("page_word_count"))
            else:
                self.assertIsNone(row.get("page_word_count"))

    def test_snippet_only_citation_is_detected_not_dropped(self):
        """A model that cites without opening is a finding, not a parse error."""
        corpus = make_corpus(n=4)
        target = list(corpus)[1]

        class CiteWithoutOpening(ScriptedModel):
            def __call__(self, body, key, timeout):
                calls = [i for i in body["input"] if isinstance(i, dict)
                         and i.get("type") == "function_call"]
                if not calls:
                    return self._call("web_search", {"query": "jeans"}, "c1")
                return self._answer(f"Try this [guide]({target}).")

        observation = InstrumentedAgent.parse(
            self.run_once(corpus, model=CiteWithoutOpening()))
        row = next(s for s in observation["sources"] if s["url_key"] == url_key(target))
        self.assertEqual((row["cited"], row["opened"], row["cited_without_open"]), (1, 0, 1))

    def test_rank_is_recorded_as_served_not_as_corpus_order(self):
        corpus = make_corpus(n=4)
        reversed_order = list(corpus)[::-1]
        transcript = self.run_once(corpus, order=reversed_order)
        observation = InstrumentedAgent.parse(transcript)
        by_key = {s["url_key"]: s for s in observation["sources"]}
        self.assertEqual(by_key[url_key(reversed_order[0])]["serve_rank"], 1)
        self.assertEqual(by_key[url_key(reversed_order[-1])]["serve_rank"], 4)


# --------------------------------------------------------------------------- #
#  Funnel + stage models end to end
# --------------------------------------------------------------------------- #

class FunnelPipeline(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def build(self, n_trials=40, n_docs=10, seed=5):
        config = {"study_name": "instr", "arm": "instr", "provider": "instrumented_agent",
                  "model": "gpt-5.5-2026-04-23", "tool_choice": "auto", "country": "GB",
                  "timezone": "Europe/London", "search_context_size": "high",
                  "max_output_tokens": 16000, "repeats_per_prompt": n_trials,
                  "schedule_seed": 1, "reasoning_effort": "medium",
                  "prompts": [{"id": "jeans", "text": "best women's jeans"}]}
        path = self.tmp / "s.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = self.tmp / "batch"
        manifest = ST.plan(path, batch)
        rng = random.Random(seed)
        for index, trial in enumerate(manifest["trials"]):
            corpus = make_corpus(n=n_docs, seed=index)
            order = list(corpus)
            rng.shuffle(order)
            backend = FixtureBackend(corpus, ranker=lambda q, c, o=order: o)
            transcript = InstrumentedAgent.run(CONFIG, trial["prompt"], "sk-test", backend,
                                               transport=ScriptedModel())
            attempt = batch / "runs" / trial["trial_id"] / "attempt_01"
            attempt.mkdir(parents=True)
            ST.write_json(attempt / "response.raw.json", transcript)
            ST.write_json(attempt / "meta.json", {**trial, "phase": "received",
                                                  "http_status": 200,
                                                  "started_at": "2026-09-17T09:00:00+00:00"})
        return batch

    def test_funnel_counts_are_internally_consistent(self):
        batch = self.build(n_trials=12)
        out = self.tmp / "analysis"
        A.analyse([batch], out, None)
        rows = A.read_csv(out / "source_trials.csv")
        report = T.funnel(rows)
        self.assertEqual(report["served"], report["opened"] + report["skipped_at_stage1"])
        self.assertLessEqual(report["cited_after_open"], report["opened"])
        self.assertAlmostEqual(report["open_rate"],
                               report["opened"] / report["served"], places=4)

    def test_stage1_recovers_the_snippet_rule(self):
        """The scripted model opens iff the snippet has a digit. The stage-1 model
        must find snippet_has_number strongly positive."""
        batch = self.build(n_trials=30)
        out = self.tmp / "a2"
        A.analyse([batch], out, None)
        rows = [r for r in A.read_csv(out / "source_trials.csv")
                if r["source_usable"] == "1" and r["stage1_eligible"] == "1"]
        fit = T.fit_stage(rows, 1, "opened",
                          ["snippet_has_number", "serve_rank"], draws=120)
        self.assertEqual(fit["status"], "fitted")
        coefficient = next(c for c in fit["coefficients"]
                           if c["feature"] == "snippet_has_number")
        self.assertGreater(coefficient["log_odds_per_sd"], 1.0)
        self.assertEqual(coefficient["crosses_zero"], 0,
                         "a deterministic driver must have an interval excluding zero")
        rank = next(c for c in fit["coefficients"] if c["feature"] == "serve_rank")
        self.assertEqual(rank["crosses_zero"], 1,
                         "rank was randomised and does not drive opening here")

    def test_stage1_refuses_a_page_feature_even_via_the_cli_path(self):
        batch = self.build(n_trials=8)
        out = self.tmp / "a3"
        A.analyse([batch], out, None)
        with self.assertRaisesRegex(ValueError, "supported descriptively"):
            T.analyse_stages(out, self.tmp / "ts", stage1_features=["page_words"])

    def test_native_batch_gives_both_stage_outcomes(self):
        """The native API DOES expose both failure modes as outcomes: a source in
        action.sources that never got an open_page, and one opened but not cited.
        What it withholds is the stage-1 evidence, not the stage-1 outcome."""
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_sca import openai_response
        config = ST.read_json("config/study.json")
        config["repeats_per_prompt"], config["prompts"] = 2, config["prompts"][:2]
        path = self.tmp / "native.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = self.tmp / "native_batch"
        manifest = ST.plan(path, batch)
        for index, trial in enumerate(manifest["trials"]):
            attempt = batch / "runs" / trial["trial_id"] / "attempt_01"
            attempt.mkdir(parents=True)
            raw = openai_response()
            raw["id"] = f"resp_{index}"
            ST.write_json(attempt / "response.raw.json", raw)
            ST.write_json(attempt / "meta.json", {**trial, "phase": "received",
                                                  "http_status": 200,
                                                  "started_at": "2026-09-17T09:00:00+00:00"})
        out = self.tmp / "native_analysis"
        A.analyse([batch], out, None)
        rows = A.read_csv(out / "source_trials.csv")
        self.assertTrue(all(r["telemetry_tier"] == "native" for r in rows))
        report = T.funnel(rows)
        self.assertEqual(report["served"], report["opened"] + report["skipped_at_stage1"])
        self.assertGreater(report["served"], 0)
        # ...but a snippet feature must be refused, because the API never sent one.
        with self.assertRaises(TelemetryError) as caught:
            T.fit_stage(rows, 1, "opened", ["snippet_has_number"], draws=10, tier="native")
        self.assertIn("instrumented", str(caught.exception))

    def test_native_and_instrumented_are_not_pooled(self):
        """Their stage-1 feature sets differ, so pooling them would compare
        coefficients estimated from different information."""
        rows = [{"telemetry_tier": "native", "source_usable": "1", "stage1_eligible": "1"},
                {"telemetry_tier": "instrumented", "source_usable": "1", "stage1_eligible": "1"}]
        A.write_csv(self.tmp / "mixed.csv", rows, list(rows[0]))
        mixed_dir = self.tmp / "mixed_analysis"
        mixed_dir.mkdir(parents=True)
        A.write_csv(mixed_dir / "source_trials.csv", rows, list(rows[0]))
        with self.assertRaises(ValueError) as caught:
            T.analyse_stages(mixed_dir, self.tmp / "ts_mixed")
        self.assertIn("mixes telemetry tiers", str(caught.exception))


# --------------------------------------------------------------------------- #
#  Causal experiment
# --------------------------------------------------------------------------- #

class Experiment(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def write_inputs(self, n_docs=6):
        corpus = {url: {**doc, "prompt_ids": ["jeans"]}
                  for url, doc in make_corpus(n=n_docs).items()}
        # Make every document weak so the manipulation is the only signal.
        for doc in corpus.values():
            doc["snippet"] = "A roundup of jeans we like this season."
            doc["text"] = "Denim is a wardrobe staple and fits vary. " * 20
        (self.tmp / "corpus.json").write_text(json.dumps(corpus), encoding="utf-8")
        (self.tmp / "prompts.json").write_text(
            json.dumps([{"id": "jeans", "text": "best women's jeans"}]), encoding="utf-8")
        return corpus

    def test_every_focal_document_appears_in_every_arm(self):
        self.write_inputs()
        manifest = E.plan_experiment(self.tmp / "corpus.json", self.tmp / "prompts.json",
                                     self.tmp / "exp", arms=("control", "evidence"),
                                     replicates=5)
        sets = {}
        for assignment in manifest["assignments"]:
            sets.setdefault(assignment["matched_set"], set()).add(assignment["arm"])
        self.assertTrue(all(arms == {"control", "evidence"} for arms in sets.values()))

    def test_serve_order_is_uncorrelated_with_arm(self):
        self.write_inputs()
        manifest = E.plan_experiment(self.tmp / "corpus.json", self.tmp / "prompts.json",
                                     self.tmp / "exp2", arms=("control", "evidence"),
                                     replicates=40)
        by_arm = {}
        for assignment in manifest["assignments"]:
            by_arm.setdefault(assignment["arm"], []).append(assignment["focal_rank"])
        means = {arm: sum(v) / len(v) for arm, v in by_arm.items()}
        self.assertAlmostEqual(means["control"], means["evidence"], delta=0.001,
                               msg="treatment must not be confounded with position")

    def test_manipulation_actually_changes_the_served_bytes(self):
        corpus = self.write_inputs()
        manifest = E.plan_experiment(self.tmp / "corpus.json", self.tmp / "prompts.json",
                                     self.tmp / "exp3", arms=("control", "evidence"),
                                     replicates=2)
        treated = next(a for a in manifest["assignments"] if a["arm"] == "evidence")
        control = next(a for a in manifest["assignments"]
                       if a["matched_set"] == treated["matched_set"] and a["arm"] == "control")
        t_backend = E.backend_for(treated, corpus)
        c_backend = E.backend_for(control, corpus)
        focal = treated["focal_url"]
        self.assertNotEqual(t_backend.corpus[focal]["snippet"], c_backend.corpus[focal]["snippet"])
        # and nothing else moved
        for url in corpus:
            if url != focal:
                self.assertEqual(t_backend.corpus[url]["text"], c_backend.corpus[url]["text"])

    def test_ate_recovers_a_planted_effect(self):
        """A model that opens only 'tested' snippets should produce a large,
        positive, interval-excluding-zero stage-1 effect for the evidence arm."""
        corpus = self.write_inputs(n_docs=6)
        manifest = E.plan_experiment(self.tmp / "corpus.json", self.tmp / "prompts.json",
                                     self.tmp / "exp4", arms=("control", "evidence"),
                                     replicates=25)
        outcomes = {}
        for assignment in manifest["assignments"]:
            backend = E.backend_for(assignment, corpus)
            transcript = InstrumentedAgent.run(
                CONFIG, assignment["prompt"], "sk-test", backend, transport=ScriptedModel())
            observation = InstrumentedAgent.parse(transcript)
            focal_key = url_key(assignment["focal_url"])
            row = next((s for s in observation["sources"] if s["url_key"] == focal_key), None)
            outcomes[assignment["assignment_id"]] = {
                "served": 1 if row else 0,
                "opened": row["opened"] if row else 0,
                "cited": row["cited"] if row else 0}
        results = E.estimate_ate(manifest["assignments"], outcomes, draws=400)
        stage1 = next(r for r in results if r["stage"] == "stage1_open")
        self.assertGreater(stage1["effect"], 0.5)
        self.assertGreater(stage1["ci_low"], 0, "a planted effect must exclude zero")
        self.assertEqual(stage1["rate_control"], 0.0)
        self.assertEqual(stage1["rate_treated"], 1.0)

    def test_ate_reports_a_null_when_there_is_no_effect(self):
        """The design must be able to return nothing. Otherwise it is not a test."""
        corpus = self.write_inputs(n_docs=6)
        manifest = E.plan_experiment(self.tmp / "corpus.json", self.tmp / "prompts.json",
                                     self.tmp / "exp5", arms=("control", "authority"),
                                     replicates=25)
        # 'authority' adds no digits, so the scripted open-rule is untouched.
        outcomes = {}
        for assignment in manifest["assignments"]:
            backend = E.backend_for(assignment, corpus)
            observation = InstrumentedAgent.parse(InstrumentedAgent.run(
                CONFIG, assignment["prompt"], "sk-test", backend, transport=ScriptedModel()))
            focal_key = url_key(assignment["focal_url"])
            row = next((s for s in observation["sources"] if s["url_key"] == focal_key), None)
            outcomes[assignment["assignment_id"]] = {
                "served": 1 if row else 0, "opened": row["opened"] if row else 0,
                "cited": row["cited"] if row else 0}
        results = E.estimate_ate(manifest["assignments"], outcomes, draws=400)
        stage1 = next(r for r in results if r["stage"] == "stage1_open")
        self.assertEqual(stage1["effect"], 0.0)
        self.assertLessEqual(stage1["ci_low"], 0)
        self.assertGreaterEqual(stage1["ci_high"], 0)

    def test_unknown_manipulation_is_rejected(self):
        self.write_inputs()
        with self.assertRaises(ValueError):
            E.plan_experiment(self.tmp / "corpus.json", self.tmp / "prompts.json",
                              self.tmp / "exp6", arms=("control", "make_it_better"))

    def test_power_note_is_monotonic_in_sample_size(self):
        small = E.power_note(10)["approx_power"]
        large = E.power_note(200)["approx_power"]
        self.assertGreater(large, small)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# --------------------------------------------------------------------------- #
#  Visibility ranking
# --------------------------------------------------------------------------- #

class Visibility(unittest.TestCase):

    def test_earlier_and_longer_citations_rank_higher(self):
        answer = ("Levis makes the most reliable everyday pair and the fit holds up "
                  "over years of wear which is why it tops the list. "
                  "Uniqlo is fine.")
        citations = [{"url_key": "https://a.com/x", "answer_start": 0},
                     {"url_key": "https://b.com/y", "answer_start": answer.find("Uniqlo")}]
        rows = V.visibility(answer, citations)
        ranked = {r["url_key"]: r for r in rows}
        self.assertEqual(ranked["https://a.com/x"]["prominence_rank"], 1)
        self.assertGreater(ranked["https://a.com/x"]["position_adjusted_visibility"],
                           ranked["https://b.com/y"]["position_adjusted_visibility"])

    def test_position_decay_actually_penalises_late_citations(self):
        """Same sentence length, different position -> earlier must win."""
        answer = " ".join([f"Sentence number {i} has exactly six words." for i in range(10)])
        starts = [m[0] for m in V.sentences(answer)]
        rows = V.visibility(answer, [{"url_key": "early", "answer_start": starts[0]},
                                     {"url_key": "late", "answer_start": starts[-1]}])
        ranked = {r["url_key"]: r for r in rows}
        self.assertGreater(ranked["early"]["position_adjusted_visibility"],
                           ranked["late"]["position_adjusted_visibility"])
        self.assertAlmostEqual(ranked["early"]["word_count_visibility"],
                               ranked["late"]["word_count_visibility"], places=5)

    def test_multiple_citations_to_one_source_accumulate(self):
        answer = ("First claim about denim weight. Second claim about fit. "
                  "Third claim about price.")
        starts = [m[0] for m in V.sentences(answer)]
        rows = V.visibility(answer, [{"url_key": "multi", "answer_start": starts[0]},
                                     {"url_key": "multi", "answer_start": starts[1]},
                                     {"url_key": "single", "answer_start": starts[2]}])
        ranked = {r["url_key"]: r for r in rows}
        self.assertEqual(ranked["multi"]["cited_sentences"], 2)
        self.assertEqual(ranked["single"]["cited_sentences"], 1)
        self.assertEqual(ranked["multi"]["prominence_rank"], 1)

    def test_uncited_sources_get_no_visibility_row(self):
        """Visibility is defined only over cited sources; an uncited source is
        not a zero to be averaged in."""
        rows = V.visibility("A sentence.", [])
        self.assertEqual(rows, [])

    def test_citation_outside_any_sentence_is_ignored_not_crashed(self):
        rows = V.visibility("Short.", [{"url_key": "x", "answer_start": 9999},
                                       {"url_key": "y", "answer_start": None}])
        self.assertEqual(rows, [])


class WindowsClockResolution(unittest.TestCase):
    """Windows' time.time() is coarse. Identity must not depend on it.

    Observed on Windows 2026-10-28: two instrumented runs of the same prompt
    finished inside one clock tick, produced the same transcript id, and
    analyse() rejected the entire batch as "run files were copied".
    """

    def test_ids_unique_even_with_a_frozen_clock(self):
        import sca.instrumented as I
        real = I.time.time
        I.time.time = lambda: 1761690000.0          # clock never advances
        self.addCleanup(setattr, I.time, "time", real)
        ids = {I._transcript_id("identical prompt", [1, 2, 3]) for _ in range(500)}
        self.assertEqual(len(ids), 500, "transcript ids collided under a frozen clock")

    def test_two_same_prompt_runs_do_not_collide_in_analyse(self):
        """End to end: the exact failure that broke the Windows suite."""
        import sca.instrumented as I
        real = I.time.time
        I.time.time = lambda: 1761690000.0
        self.addCleanup(setattr, I.time, "time", real)

        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        config = {"study_name": "win", "arm": "win", "provider": "instrumented_agent",
                  "model": "gpt-5.5-2026-04-23", "tool_choice": "auto", "country": "GB",
                  "timezone": "Europe/London", "search_context_size": "high",
                  "max_output_tokens": 16000, "repeats_per_prompt": 4,
                  "schedule_seed": 1, "reasoning_effort": "medium",
                  "prompts": [{"id": "jeans", "text": "best women's jeans"}]}
        path = tmp / "s.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        batch = tmp / "b"
        manifest = ST.plan(path, batch)
        corpus = make_corpus(n=6)
        for trial in manifest["trials"]:
            transcript = InstrumentedAgent.run(
                CONFIG, trial["prompt"], "k",
                FixtureBackend(corpus, ranker=lambda q, c: list(c)),
                transport=ScriptedModel())
            attempt = batch / "runs" / trial["trial_id"] / "attempt_01"
            attempt.mkdir(parents=True)
            ST.write_json(attempt / "response.raw.json", transcript)
            ST.write_json(attempt / "meta.json", {
                **trial, "phase": "received", "http_status": 200,
                "started_at": "2026-10-28T09:00:00+00:00"})
        audit = A.analyse([batch], tmp / "out", None)      # must not raise
        self.assertEqual(audit["attempted_trials"], 4)
