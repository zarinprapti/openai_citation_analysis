#!/usr/bin/env python3
"""Pre-flight check. Run this before spending any money.

The test suite proves the code is correct on synthetic data. It does NOT prove
that *your* key works, that *your* account can reach the configured model, that
your network can reach OpenAI, or that the request body contains the one field
this whole study depends on.

This script checks all of that without sending a single paid request:

  1. environment            python version, platform, package integrity
  2. study config           loads and validates; prints the EXACT request body
  3. the critical field     include: web_search_call.action.sources
  4. API key                present, plausible shape
  5. account access         GET /v1/models  -- free, not an inference call
  6. model availability     is the configured model actually on your account
  7. local end-to-end       full collect -> analyse -> compare against a mock
                            server on 127.0.0.1, exercising the real code path

Usage:
    py preflight.py                 full check
    py preflight.py --offline       skip anything that touches the network
"""

import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

PASS, FAIL, WARN = "  PASS", "  FAIL", "  WARN"
problems, warnings = [], []


def report(status, label, detail=""):
    print(f"{status}  {label}" + (f"\n          {detail}" if detail else ""))
    if status == FAIL:
        problems.append(label)
    elif status == WARN:
        warnings.append(label)


def section(title):
    print(f"\n{title}\n" + "-" * len(title))


# --------------------------------------------------------------------------- #

def check_environment():
    section("1. environment")
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 10):
        report(PASS, f"python {major}.{minor} on {sys.platform}")
    else:
        report(FAIL, f"python {major}.{minor} is too old", "need 3.10 or later")
    missing = [p for p in ("run.py", "sca", "tests", "config") if not (ROOT / p).exists()]
    if missing:
        report(FAIL, "package incomplete", f"missing: {', '.join(missing)}")
    else:
        report(PASS, "package files present")


def load_config(name="config/study_pilot.json"):
    section("2. study configuration")
    from sca.study import read_json, validate
    try:
        config = validate(read_json(name))
    except Exception as error:                                   # noqa: BLE001
        report(FAIL, f"{name} is invalid", str(error))
        return None
    report(PASS, f"{name} valid",
           f"{len(config['prompts'])} prompts x {config['repeats_per_prompt']} repeat(s) "
           f"= {len(config['prompts']) * config['repeats_per_prompt']} planned requests")
    report(PASS, f"model: {config['model']}")
    report(PASS, f"search: tool_choice={config['tool_choice']}, "
                 f"context={config['search_context_size']}, "
                 f"max_tool_calls={config.get('max_tool_calls')}")
    return config


def check_request_body(config):
    section("3. the request body that will be sent")
    from sca.providers import PROVIDERS
    provider = PROVIDERS[config["provider"]]
    body = provider.build_request(config, config["prompts"][0]["text"])
    print(json.dumps(body, indent=2, ensure_ascii=False))
    print()

    include = body.get("include") or []
    if "web_search_call.action.sources" in include:
        report(PASS, "include: web_search_call.action.sources",
               "this is the field that returns consulted-but-uncited sources. "
               "Without it the entire study has no comparison group.")
    else:
        report(FAIL, "include flag MISSING",
               "you would pay for requests that cannot answer your research question")

    if any(t.get("type") == "web_search" for t in body.get("tools", [])):
        report(PASS, "web_search tool enabled")
    else:
        report(FAIL, "no web_search tool in the request")

    if "sources" not in json.dumps(body.get("tools", [])):
        report(PASS, "no sources supplied to the model", "it searches on its own")
    else:
        report(FAIL, "the request pre-supplies sources", "that is not the study design")

    if body.get("store") is False:
        report(PASS, "store=false", "no conversation history carried between trials")
    else:
        report(WARN, "store is not false", "trials may not be independent")
    return body


def check_key():
    section("4. API key")
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    source = "environment variable"
    if not key and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("OPENAI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
                source = ".env file"
                break
    if not key:
        report(FAIL, "no API key found",
               "create a .env file containing OPENAI_API_KEY=sk-...")
        return None
    if not key.startswith("sk-"):
        report(WARN, f"key found in {source} but does not start with 'sk-'")
    else:
        report(PASS, f"key found in {source}", f"starts {key[:7]}..., length {len(key)}")
    if key in ("sk-test", "sk-proj-YOUR-KEY-HERE"):
        report(FAIL, "that is the placeholder key, not a real one")
        return None
    return key


def check_account(key, model):
    section("5. account access and model availability  (free, not an inference call)")
    request = urllib.request.Request(
        "https://api.openai.com/v1/models",
        headers={"Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", "replace")[:300]
        if error.code == 401:
            report(FAIL, "HTTP 401 - the key was rejected",
                   "check you copied it whole, and that it is an API key not a session token")
        else:
            report(FAIL, f"HTTP {error.code} from /v1/models", body)
        return
    except urllib.error.URLError as error:
        report(FAIL, "cannot reach api.openai.com",
               f"{error.reason} - check your network, VPN or university firewall")
        return

    names = {m.get("id") for m in payload.get("data", [])}
    report(PASS, "key accepted", f"{len(names)} models visible on this account")

    if model in names:
        report(PASS, f"{model} is available")
    else:
        close = sorted(n for n in names if n.startswith(model.split("-20")[0]))
        report(FAIL, f"{model} is NOT available on this account",
               ("closest available: " + ", ".join(close[:5])) if close
               else "no similar model found; check your account tier")


# --------------------------------------------------------------------------- #

def mock_openai(prompts):
    """A local stand-in for the Responses API, so the real collect code runs."""
    urls = [f"https://site{i}.example.com/guide" for i in range(6)]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            items = [{"type": "web_search_call", "id": "w", "status": "completed",
                      "action": {"type": "search", "query": "q",
                                 "sources": [{"type": "url", "url": u, "title": f"Guide {i}"}
                                             for i, u in enumerate(urls)]}}]
            for u in urls[:3]:
                items.append({"type": "web_search_call", "id": "o", "status": "completed",
                              "action": {"type": "open_page", "url": u}})
            text = "Brand one is a solid pick. Brand two also works well. "
            items.append({"type": "message", "role": "assistant", "status": "completed",
                          "phase": "final_answer", "content": [{
                              "type": "output_text", "text": text, "annotations": [
                                  {"type": "url_citation", "url": urls[0], "title": "t",
                                   "start_index": 0, "end_index": 28},
                                  {"type": "url_citation", "url": urls[1], "title": "t",
                                   "start_index": 29, "end_index": 52}]}]})
            Handler.counter += 1
            payload = json.dumps({
                "id": f"resp_mock_{Handler.counter}", "status": "completed",
                "model": "gpt-5.5-2026-04-23", "output": items,
                "usage": {"input_tokens": 30000, "output_tokens": 2000}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    Handler.counter = 0
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def check_pipeline(config):
    section("6. end-to-end on a local mock server  (real code path, no cost)")
    from sca import analyse as A
    from sca import stats as S
    from sca import study as ST
    from sca import visibility as V
    from sca.collect import collect
    from sca.providers import OpenAIResponses

    tmp = Path(tempfile.mkdtemp())
    server = mock_openai(config["prompts"])
    port = server.server_address[1]
    original = OpenAIResponses.url
    OpenAIResponses.url = staticmethod(lambda cfg: f"http://127.0.0.1:{port}/v1/responses")
    previous_key = os.environ.get("OPENAI_API_KEY")
    os.environ["OPENAI_API_KEY"] = "sk-mock-not-real"
    try:
        small = dict(config)
        small["repeats_per_prompt"] = 1
        small["prompts"] = config["prompts"][:3]
        (tmp / "c.json").write_text(json.dumps(small, ensure_ascii=False), encoding="utf-8")

        quiet = io.StringIO()      # the pipeline is chatty; we only want the verdict
        with contextlib.redirect_stdout(quiet):
            ST.plan(tmp / "c.json", tmp / "batch")
        report(PASS, "plan")

        with contextlib.redirect_stdout(quiet):
            result = collect(tmp / "batch", limit=3, sleep_between=0, prompt_for_key=False)
        if result["usable"] == 3:
            report(PASS, "collect", "3/3 mock requests completed and saved to disk")
        else:
            report(FAIL, "collect", f"only {result['usable']}/3 succeeded")
            return

        with contextlib.redirect_stdout(quiet):
            audit = A.analyse([tmp / "batch"], tmp / "an", None)
        rows, cited, uncited = (audit["usable_source_trial_rows"],
                                audit["cited_rows"], audit["uncited_rows"])
        if cited > 0 and uncited > 0:
            report(PASS, "analyse", f"{rows} source rows: {cited} cited, {uncited} uncited "
                                    "-- both classes present, which is the whole study")
        else:
            report(FAIL, "analyse", f"{cited} cited / {uncited} uncited; a class is empty")
            return

        reviews = A.read_csv(tmp / "an" / "review_source_template.csv")
        for index, row in enumerate(reviews):
            row.update(content_status="accessible", source_type="publisher",
                       evidence_0_to_2=str(index % 3), first_hand_testing="no",
                       reviewer="preflight")
        A.write_csv(tmp / "sf.csv", reviews, list(reviews[0]))
        with contextlib.redirect_stdout(quiet):
            coverage = S.compare(tmp / "an", tmp / "cmp", tmp / "sf.csv", bootstrap=40)
        report(PASS, "compare", f"{coverage['coverage']['rows']} rows joined, "
                                f"{coverage['coverage']['join_issues']} join issues")

        with contextlib.redirect_stdout(quiet):
            V.build(tmp / "an", tmp / "vis")
        report(PASS, "visibility")

        for name in ("runs.csv", "source_trials.csv", "attempts.csv",
                     "duplicate_candidates.csv", "review_source_template.csv"):
            if not (tmp / "an" / name).exists():
                report(FAIL, f"expected output missing: {name}")
        report(PASS, "all expected output files written")
    except Exception as error:                                   # noqa: BLE001
        report(FAIL, f"pipeline raised {type(error).__name__}", str(error)[:300])
    finally:
        OpenAIResponses.url = original
        if previous_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = previous_key
        server.shutdown()
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true",
                        help="skip the key and account checks")
    parser.add_argument("--config", default="config/study_pilot.json")
    args = parser.parse_args()

    print("=" * 70)
    print("PRE-FLIGHT CHECK - no paid requests are sent by this script")
    print("=" * 70)

    check_environment()
    config = load_config(args.config)
    if config is None:
        return 2
    check_request_body(config)

    if args.offline:
        section("4-5. key and account")
        report(WARN, "skipped (--offline)")
    else:
        key = check_key()
        if key:
            check_account(key, config["model"])

    check_pipeline(config)

    section("verdict")
    if problems:
        print(f"  {len(problems)} blocking problem(s):")
        for item in problems:
            print(f"    - {item}")
        print("\n  Do NOT run collect until these are resolved.")
        return 1
    if warnings:
        print(f"  {len(warnings)} warning(s):")
        for item in warnings:
            print(f"    - {item}")
    print("\n  Ready. The next command spends money:")
    print("      py run.py plan    --config config/study_pilot.json --batch data/pilot")
    print("      py run.py collect --batch data/pilot --limit 1")
    print("\n  Collect ONE request first, check it, then check your billing page.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
