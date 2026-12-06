"""Diagnose the Common Crawl fallback on this computer. Free; contacts Common Crawl only.
Run:  py cc_check.py      and paste everything it prints."""
import csv
from collections import Counter
from pathlib import Path

import sca.scrape as S
from sca.scrape import Politeness, cc_crawls, commoncrawl, http_get

S.CC_DELAY = 10.0                                   # seconds between Common Crawl requests
S.CC_CACHE_PATH = Path("data/pages/commoncrawl_crawls.json")
pol = Politeness(delay=1.0)

first = http_get(S.CC_INDEX + "/collinfo.json", 60)
print("crawl list request: HTTP", first["status"], "| error:", first["error"],
      "| bytes:", len(first["body"]))
if first["status"] not in (200, None):
    print("   server said:", first["body"][:200].decode("utf-8", "replace").replace("\n", " "))
crawls = cc_crawls(pol)
print("crawls listed:", len(crawls), "| newest:", crawls[0]["id"] if crawls else None)
if not crawls:
    print("\nCommon Crawl is not answering this computer right now (see the error above).")
    print("Nothing else can be checked. Wait a few hours and run this again; do not loop it.")
    raise SystemExit(0)

print("\n1. a page Common Crawl should have (Wikipedia):")
diag = {}
copy = commoncrawl(["https://en.wikipedia.org/wiki/Jeans"], "2026-10-29", pol, diagnostics=diag)
print("   ", "found " + copy["wayback_timestamp"] if copy else "no copy",
      "| index answers:", diag["statuses"])

print("\n2. twelve of your missing pages, from different websites:")
rows = [r for r in csv.DictReader(open(Path("data/pages/pages.csv"), encoding="utf-8-sig"))
        if r["status"] in ("failed", "stale_wayback", "challenge_page") and r["kind"] == "html"]
seen, sample = set(), []
for r in sorted(rows, key=lambda r: r["group"] == "B"):          # cited pages first
    if r["host"] not in seen:
        seen.add(r["host"])
        sample.append(r)
tally = Counter()
for row in sample[:12]:
    if S._cc_state["disabled"]:
        print("   stopped: Common Crawl stopped answering (", S._cc_state["last_error"], ")")
        break
    diag = {}
    copy = commoncrawl([row["url_key"]], row["first_collected"], pol, diagnostics=diag)
    outcome = ("found " + copy["wayback_timestamp"][:8] if copy else
               "INDEX DID NOT ANSWER" if diag["index_errors"] else "no copy")
    tally[outcome.split()[0]] += 1
    print(f"   {row['group']:4} {row['host'][:26]:26} {outcome:22} answers: {diag['statuses']}")
print("\nsummary:", dict(tally))
