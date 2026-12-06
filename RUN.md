# How to run this — the only guide you need

**The single file you run is `run.py`.** Everything is a subcommand of it. You never
run anything inside `sca/`; those are the modules `run.py` calls.

Only `collect` spends money. Every other command reads files already on your disk,
so re-running analysis costs nothing and you can do it as often as you like.

---

## 0. Setup (once, ~2 minutes)

First, make sure you are in the folder that **directly contains `run.py`**. After
unzipping you are often one level above it. Check with `dir` (Windows) or `ls`:
you should see `run.py`, `sca`, `tests` and `config` listed. If you instead see a
single `sca_project` folder, `cd sca_project` first.

**macOS / Linux:**

```bash
cd sca_project                       # the folder containing run.py
python3 -m venv .venv
source .venv/bin/activate
python3 run_tests.py
```

**Windows (PowerShell):**

```powershell
cd sca_project
py -m venv .venv
.venv\Scripts\Activate.ps1
py run_tests.py
```

`run_tests.py` works from any directory — it resolves everything relative to its
own location. If you ever see `ImportError: Start directory is not importable:
'tests'`, you ran `unittest discover` from the wrong folder; use `run_tests.py`
instead.

If PowerShell refuses to run the activation script ("running scripts is disabled
on this system"), allow it for your user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

On Windows use `py` (or `python`) everywhere this guide writes `python3`, and
backslashes in paths. Everything else is identical.

**Expected:** `OK - 105 tests passed`, in about 3 seconds (one test may skip if your platform provides no file locking). No network, no API key,
no charges. If this fails, stop — do not collect data until it passes.

Then your key:

macOS / Linux:

```bash
printf 'OPENAI_API_KEY=sk-proj-YOUR-KEY-HERE\n' > .env
echo ".env" >> .gitignore
```

Windows (PowerShell) — use `Set-Content`, not `Out-File`:

```powershell
Set-Content -Path .env -Value "OPENAI_API_KEY=sk-proj-YOUR-KEY-HERE" -NoNewline
Add-Content .gitignore ".env"
```

Then confirm the file is right:

```powershell
Get-Content .env
Get-ChildItem .env | Select-Object Name, Length
```

Two things that catch people out on Windows: the file must be named exactly
`.env` with **no** extension (Explorer hides extensions, so Notepad may silently
save `.env.txt`), and `Out-File -Encoding utf8` in PowerShell 5.1 writes a
byte-order mark. The loader now tolerates the BOM either way, but `Set-Content`
avoids it entirely.

Optional but recommended, better article-text extraction for step 5:

```bash
python -m pip install -r requirements.txt
```

---

## 0b. Pre-flight — free, run this before spending anything

```powershell
py preflight.py
```

Checks your key, whether your account can actually reach the configured model,
and runs the whole pipeline end to end against a local mock server — the real
collect/analyse/compare code, no paid request. It ends with a clear verdict.

`py preflight.py --offline` skips the two checks that touch the network.

The most important line it prints is:

```
PASS  include: web_search_call.action.sources
```

That is the field that returns consulted-but-uncited sources. Without it you
would pay for requests that cannot answer your research question.

---

## 1. Plan the pilot — free, no API call

```bash
python run.py plan --config config/study_pilot.json --batch data/pilot
```

**Expected:**

```
planned 8 requests -> data/pilot
  provider=openai_responses model=gpt-5.5-2026-04-23 prompts=8 repeats=1
  protocol_id=... (frozen; editing the config now only affects a NEW batch)
  no API call was made. Next: run `collect --limit 1` and inspect it.
```

Creates `data/pilot/manifest.json`. The settings are now frozen — editing
`config/study_pilot.json` afterwards only affects a *new* batch.

---

## 2. Collect ONE request — this charges your account

```bash
python run.py collect --batch data/pilot --limit 1
```

**Expected:**

```
provider=openai_responses model=gpt-5.5-2026-04-23 attempting=1 remaining_after=7
  [1/1] jeans_budget r1 3f8a21c4 ... ok  observed=14 cited=3 uncited=11
attempted=1 http_200=1
```

`observed` is how many URLs the model consulted; `cited` how many made the answer;
`uncited` is your negative class. **If `uncited` is 0, stop and investigate** — the
comparison has no denominator.

Then look at it before spending more:

```bash
python run.py analyse --batch data/pilot --out analysis/pilot_first
```

Open four things:

| file | what you are checking |
|---|---|
| `runs.csv` | `response_usable=1`, `exclusion_reasons` empty, `input_tokens` (your real cost driver) |
| `source_trials.csv` | both `cited=1` and `cited=0` rows exist |
| `answers/*.md` | reads like a real answer to a real shopper, not a link dump |
| your OpenAI billing page | what that one request actually cost |

Multiply that cost by 80 before committing to the full study.

---

## 3. Finish the pilot

```bash
python run.py collect  --batch data/pilot --limit 7
python run.py analyse  --batch data/pilot --out analysis/pilot
python run.py twostage --analysis analysis/pilot --out stages/pilot
```

**Expected from `analyse`:**

```
  ! 1 group(s) of DISTINCT url_keys may be the same document ...
usable source rows: 112 (23 cited / 89 uncited observed) across 25 documents
tables in analysis/pilot
```

**Act on that warning.** Open `analysis/pilot/duplicate_candidates.csv`. It lists
pairs like `https://vogue.com/x` and `https://www.vogue.com/x` that are probably one
article held apart. Left alone, each pair invents one fake uncited row and one fake
cited row — precisely the artefact this study measures. Open both URLs; if they are
the same page, add them to an alias file and re-run:

```json
{"https://www.vogue.com/best-womens-jeans": "https://vogue.com/best-womens-jeans"}
```

```bash
python run.py analyse --batch data/pilot --out analysis/pilot_aliased --aliases aliases.json
```

**Expected from `twostage`:** a descriptive funnel per prompt —

```
recorded_source_rows: 13   explicitly_opened_rows: 6   cited_rows: 3
citation_rate_when_recorded: 0.23   citation_rate_when_opened: 0.50
```

This is deliberately descriptive, not a regression. Native telemetry gives you the
open/skip **outcome** but not the **evidence** the model used (no snippet, no rank),
so a fitted stage-1 model would be attributing an effect to variables the model never
saw. Report the rates.

---

## 4. Rank the sources — free

```bash
python run.py visibility --analysis analysis/pilot --out visibility/pilot --top 10
```

**Expected:**

```
ranked 23 source-appearances across 8 responses
25 distinct documents; 16 ever cited; 112 group x date x document cells
top documents pooled across prompts/dates (descriptive):
   1.0709    2/6  cited   6 prompts  reddit.com
   1.0488    3/5  cited   5 prompts  johnlewis.com
```

Two files matter:

- `top_sources_per_response.csv` — your top 10 per answer
- `source_leaderboard_pooled.csv` — which documents dominate across the whole study

Read `2/6 cited` as "observed in 6 responses, cited in 2". Always quote the
denominator. One citation in one appearance is not "always preferred".

---

## 5. Code the sources — free (fetches pages, no model calls)

```bash
mkdir -p features
python run.py enrich --template analysis/pilot/review_source_template.csv \
                     --out features/pilot_sources.csv
cp analysis/pilot/review_relevance_template.csv features/pilot_relevance.csv
```

`enrich` fills `content_status`, word count, dates and domain class automatically and
saves an HTML snapshot of each page. You fill in by hand, in a spreadsheet:

| in `pilot_sources.csv` | values |
|---|---|
| `source_type` | publisher / brand_owned / retailer / forum / aggregator / other / unknown |
| `evidence_0_to_2` | 0 none, 1 some concrete support, 2 substantial with method or traceable detail |
| `first_hand_testing` | yes / no / unclear |

| in `pilot_relevance.csv` | values |
|---|---|
| `relevance_0_to_2` | 0 doesn't address the prompt, 1 partly, 2 directly |

Never edit the ID or URL columns. The templates deliberately omit citation outcomes
so you can code blind — keep it that way until coding is finished.

---

## 6. Compare cited vs uncited — free

```bash
python run.py compare --analysis analysis/pilot \
    --source-features features/pilot_sources.csv \
    --relevance-features features/pilot_relevance.csv \
    --scope observed --out comparisons/pilot_observed

python run.py compare --analysis analysis/pilot \
    --source-features features/pilot_sources.csv \
    --relevance-features features/pilot_relevance.csv \
    --scope opened --out comparisons/pilot_opened
```

**Expected:** `join_issues: 0` and `score_coverage: 1.0`. The `opened` scope will
have far fewer rows; that is correct, not an error.

Read in this order: `coverage.json` → `join_issues.csv` → `within_trial_contrast.csv`
→ `feature_summary.csv`. In an 8-trial pilot most intervals will be empty or
enormous. That is the honest answer at n=8, not a bug.

---

## 7. The main study

Eight prompts × 3 repeats × **three separate real dates**.

```bash
# day 1
python run.py plan    --config config/study.json --batch data/main_day1
python run.py collect --batch data/main_day1 --limit 24
# wait for a genuinely later date, then repeat into data/main_day2, data/main_day3
```

Do not run all three on one afternoon and call them different dates. The recorded
date is the actual UTC request time and anyone can check it.

```bash
python run.py analyse   --batch data/main_day1 data/main_day2 data/main_day3 --out analysis/main
python run.py variation --analysis analysis/main --out variation/main
python run.py twostage  --analysis analysis/main --out stages/main
python run.py visibility --analysis analysis/main --out visibility/main
# then repeat steps 5 and 6 with analysis/main and features/main_*
```

`variation` answers your original complaint with a number: high within-prompt overlap
and low between-prompt overlap means repeats are nearly redundant and your budget
belongs on more prompts and dates.

---

## Command reference

| command | network? | costs money? | what it gives you |
|---|---|---|---|
| `plan` | no | no | a frozen batch schedule |
| `collect` | **yes** | **yes** | raw API responses saved to disk |
| `analyse` | no | no | the analysis tables — the core output |
| `twostage` | no | no | consulted → opened → cited funnel |
| `visibility` | no | no | source ranking and leaderboards |
| `enrich` | yes | no | auto page features + snapshots |
| `compare` | no | no | cited vs uncited contrasts |
| `variation` | no | no | how much results actually vary |

Recover from a failed request with `collect --batch <batch> --limit 1 --retry`.
Failed attempts never consume their trial; every attempt is kept in `attempts.csv`.

---

## What was fixed on 22 September 2026

The reviewing agent found four real defects in the previous version. All confirmed by
re-running both versions on identical inputs:

| defect | consequence | status |
|---|---|---|
| a **failed** `open_page` counted as opened | contaminated the "read and rejected" group | fixed |
| missing citation metadata read as "no citations" | manufactured uncited rows from unknown outcomes | fixed |
| a search returning no inventory still yielded a usable denominator | partial denominator reported as complete | fixed |
| the first query in a session attributed to every source | corrupted query-overlap features | fixed |

Four further defects were found by running the reviewed package and are fixed here:

| defect | consequence | status |
|---|---|---|
| unmerged variants of one document were invisible (`near_duplicates.csv` only lists what *did* merge) | silent fake-uncited/fake-cited pairs | fixed — `duplicate_candidates.csv` |
| `--scope opened` reported 67 spurious "join issues" | a correct narrower analysis looked broken | fixed |
| visibility printed "100 documents observed" for 20 documents | wrong number in your write-up | fixed, plus a pooled per-document view |
| unknown query scored 0.0 overlap instead of missing | unmeasured recorded as measured-zero | fixed |

All eight are pinned by regression tests. `Ran 101 tests ... OK`.

## Exploring the sources you already have (no API spend)

```powershell
py run.py analyse --batch data\pilot --out analysis\pilot_v2
py run.py explore --batch data\pilot --analysis analysis\pilot_v2 --out analysis\pilot_explore_v2 --domain-classes config\domain_classes.json
```

`explore` writes: `search_breadth.csv`, `queries.csv`, `website_recurrence.csv`,
`document_recurrence.csv`, `citation_composition.csv`, `unclassified_websites.csv`,
`source_trail.csv` (where each source sat in the search results), `trail_effects.csv`
(citation odds for each search-trail feature, compared **within** each response) and
`explore_summary.json`.

### Fixed: appended citation tail (outcome leak)

OpenAI appends a copy of exactly the cited URLs to the end of the **last** search
call's `sources` (found in 8/8 pilot responses). Left in, every cited source looks
"returned twice" and gets a fake late position, so "returned by 2+ calls" predicted
citation perfectly (41% vs 0%) by construction. The parser now strips it and records
`citation_tail_length` and `cited_only_in_citation_tail` in `runs.csv`, plus
`only_in_citation_tail` per source. If `cited_only_in_citation_tail` is ever above 0,
that source was cited without appearing in any genuine search result — report it.
Pinned by `CitationTail` tests. `Ran 116 tests ... OK`.

## Saving the pages (groups A and B)

Install once: `py -m pip install trafilatura`

```powershell
# test on 30 pages first
py run.py scrape --analysis analysis\combined --out data\pages --limit 30
# then the rest (resumes where it stopped; safe to interrupt with Ctrl+C)
py run.py scrape --analysis analysis\combined --out data\pages
# second chance for failures: archive copy closest to the collection date
py run.py scrape --analysis analysis\combined --out data\pages --retry-failed --wayback
```

Optional flags: `--browser` (headless Chromium for blocked or near-empty pages; needs
`py -m pip install playwright` then `py -m playwright install chromium`) and
`--reddit-archive` (Reddit thread text from the Arctic Shift archive; skipped by default).

Output in `data\pages`: `pages.csv` (one row per page: group, status, author, dates,
word count, JSON-LD types, gap between collection and scrape), `extracted\<page_id>.json`
(full text, headings, every link with its `rel`, JSON-LD), `html\` (gzipped raw copies)
and `fetch_log.jsonl`. Statuses: `ok`, `failed`, `blocked_robots`, `robots_unreachable`,
`skipped_pdf`, `skipped_reddit`. A page that is not `ok` is **missing**, never "empty".

## BM25: relevance, re-ranking and keywords (after `scrape`)

```powershell
py run.py bm25 --pages data\pages --explore analysis\combined_explore --analysis analysis\combined --out analysis\bm25
```

Writes `bm25_scores.csv` (one row per page in each response: BM25 against the prompt,
against the queries of the search call that found it, and the best query; title and body
scored separately; its BM25 rank inside that call next to OpenAI's position),
`bm25_page_keywords.csv` (top 15 terms per page), `bm25_terms_cited_vs_uncited.csv` and
`bm25_summary.json`. Pages without text get no score (missing, never 0).

Each `extracted\<page_id>.json` holds two texts: `text` (trafilatura: the main article
only) and `text_full` (BeautifulSoup: every visible word except menus, headers, footers,
sidebars and forms, so product grids and size notes survive). `bm25` scores both.
Install: `py -m pip install beautifulsoup4 lxml`

### Common Crawl fallback (free; never contacts the website)

```powershell
py run.py scrape --analysis analysis\combined --out data\pages --retry-failed --commoncrawl --wayback --archives-only
```

For each missing page it checks the 4 Common Crawl monthly crawls nearest the collection
date and the Wayback Machine, and keeps the copy closest to when ChatGPT saw the page.
`--archives-only` skips the live website entirely, so it is safe to run while retailers
are blocking your connection. Copies further than `--wayback-max-days` (default 180) from
the collection date are kept on disk but counted as missing (`stale_wayback`).

## Page features: cited vs never-cited pages (after `scrape`)

```powershell
py run.py features --pages data\pages --explore analysis\combined_explore --out analysis\features
```

Writes `page_features.csv` (about 50 rule-based features per scraped page),
`sample_pages.csv` (the three samples of 20) and three contrast tables:
`contrast_all_cited_vs_never_cited.csv`, `contrast_top_cited_vs_bottom_never_cited.csv`
and `contrast_top_cited_vs_top_never_cited.csv` (the control: same top positions, so a
difference there is about citation, not about search ranking). Columns: `cited` / `uncited`
= share of pages (yes/no features) or mean (numbers); `std_difference` = size of the gap
(0.2 small, 0.5 medium, 0.8 large); `q_value_fdr` above 0.10 = could be chance.
Options: `--sample 20 --seed 20261112 --max-per-site 2`.

## Why pages get cited: correlation, logistic regression, SHAP, flip pages, neighbours

Needs `py -m pip install pandas numpy scipy statsmodels scikit-learn shap matplotlib`.
Run after `explore`, `bm25` and `features` (takes about 2 minutes):

```powershell
py run.py citemodel --explore analysis\combined_explore --features analysis\features --bm25 analysis\bm25 --out analysis\citemodel
```

One row = one page in one response (2,558 rows; 1,209 have page features). Outputs:

| File | What it answers |
|---|---|
| `correlations.csv`, `charts\1_correlations.png` | How strongly each feature goes with being cited. `r_within_response` removes each response's average, so a feature cannot look important just because one prompt has more citations. `ci_low`/`ci_high` = 95% interval from resampling whole prompts |
| `citation_rate_by_feature.csv`, `charts\1_citation_rate_*.png` | Share of appearances cited with vs without a feature, or by quartile |
| `logistic_odds_ratios.csv`, `charts\2_logistic_odds_ratios.png` | 12 pre-chosen features in one model, grouped by response. Odds ratio above 1 = more likely cited holding the others fixed; interval crossing 1 = unclear |
| `logistic_probabilities.csv`, `charts\2_logistic_probabilities.png` | Average probability of being cited with the feature off vs on (numbers: 25th vs 75th percentile) |
| `3_shap_all_*`, `3_shap_content_*` and charts | Tree model on all features (and on page content only, without search position); SHAP shows how much each feature moves the prediction. `lopo_auc` in the summary = accuracy on a prompt the model never saw (0.5 = guessing) |
| `flip_pages.csv`, `flip_effects.csv`, `charts\4_flip_pages.png` | A3: the same page for the same prompt, cited in one repeat and not another. Only the search route can differ |
| `neighbour_sets.csv`, `neighbour_effects.csv`, `charts\5_neighbours.png` | A4: each cited page against up to 4 uncited pages from the same search call within `--window` positions |
| `model_rows.csv`, `citemodel_summary.json` | The joined data and headline numbers |

These are associations, not causes. SHAP splits credit among correlated features (shop
page, prices, no author), and the group chart adds up groups of different sizes, so read
it with the feature chart.
