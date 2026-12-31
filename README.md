# Source-Citation Audit (SCA)

**Why does an AI search assistant cite some of the web pages it looks at and not others?**

This project records every source that OpenAI's web-search model consults while answering a
shopping question. It then compares the pages that made it into the final answer's citations
with the pages that were consulted but left out. The case study is eight UK women's-jeans
shopping prompts sent to `gpt-5.5-2026-04-23` through the OpenAI Responses API.

The study is **observational**. It can show which page and search features go with being
cited. It cannot show the model's private reasons for choosing a source.

---

## Contents

- [Current data](#current-data)
- [Quick start](#quick-start)
- [Pipeline](#pipeline)
- [Command reference](#command-reference)
- [Project layout](#project-layout)
- [Key outputs](#key-outputs)
- [Measurement rules](#measurement-rules)
- [Scope and limitations](#scope-and-limitations)
- [Documentation map](#documentation-map)

---

## Current data

Three collection rounds have been run, each with 8 prompts × 1 response on a separate date:

| batch | collected (UTC) | responses |
|---|---|---|
| `data/pilot` | 2026-10-29 | 8 |
| `data/round2` | 2026-10-31 | 8 |
| `data/round3` | 2026-11-01 | 8 |

Combined analysis in `analysis/combined`:

| measure | value |
|---|---|
| usable responses | 24 of 24 (all had both cited and uncited sources) |
| source rows (one page in one response) | 2,558: 189 cited, 2,369 uncited |
| distinct documents / websites | 1,657 / 450 |
| total API cost | $6.94 (≈ $0.29 per response) |
| pages scraped with usable text | 727 of 1,657 (the rest were PDFs or Reddit threads, which were skipped, or were blocked, failed or had only a stale archive copy) |

The `citemodel` step predicts citation for a prompt it has not seen with an AUC of about 0.70
(0.5 = guessing). Being the brand's own website and appearing high in the search results are
the strongest associations. These are associations, not causes. See
`analysis/citemodel/citemodel_summary.json`.

---

## Quick start

Requires **Python 3.10+**. The core pipeline uses only the standard library.

### 1. Set up and run the tests (free, offline)

Windows (PowerShell):

```powershell
cd sca_project              # the folder that contains run.py
py -m venv .venv
.venv\Scripts\Activate.ps1
py run_tests.py
```

macOS / Linux:

```bash
cd sca_project
python3 -m venv .venv
source .venv/bin/activate
python3 run_tests.py
```

Expected: `OK — 151 tests passed, 23 skipped`. Tests are skipped when an optional package
isn't installed. The tests use synthetic responses and local mock servers. They need no
API key and cost nothing. **Do not collect data until they pass.**

### 2. Add your API key

Create a file named exactly `.env` (no `.txt` extension) next to `run.py`:

```powershell
Set-Content -Path .env -Value "OPENAI_API_KEY=sk-proj-YOUR-KEY-HERE" -NoNewline
```

`.env` is already listed in `.gitignore`. Never commit it.

### 3. Pre-flight (free)

```powershell
py preflight.py            # add --offline to skip the network checks
```

This checks your key and model access, then runs the whole pipeline against a local mock
server. The line that matters is:

```
PASS  include: web_search_call.action.sources
```

That field returns the sources the model consulted but did not cite. Without it, the study
cannot answer its question.

### 4. First paid request

```powershell
py run.py plan    --config config/study_pilot.json --batch data/pilot   # free
py run.py collect --batch data/pilot --limit 1                          # COSTS MONEY
py run.py analyse --batch data/pilot --out analysis/pilot_first         # free
```

Before you send any more requests, check `runs.csv`, `source_trials.csv`, `answers/*.md`
and your OpenAI billing page. Responses where every source was cited, or none were, can be
valid. Do not retry a request just to get a result you prefer.

### 5. Optional packages

```powershell
py -m pip install -r requirements.txt
```

`scrape` and `bm25` need `trafilatura`, `beautifulsoup4` and `lxml`. `citemodel` needs
`pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`, `shap` and `matplotlib`. For
`scrape --browser` you also need `playwright`; then run `py -m playwright install chromium`.

---

## Pipeline

Everything runs through **`run.py`**. You never run the modules in `sca/` directly. Only
`collect` spends money. Every later step reads the raw responses saved on disk, so you can
fix and re-run analysis for free.

```
plan ─► collect ─► analyse ─┬─► twostage      consulted → opened → cited funnel
        ($$)                ├─► visibility    source leaderboards
                            ├─► variation     repeat vs prompt overlap
                            ├─► enrich ─► (hand coding) ─► compare
                            └─► explore ─► scrape ─► bm25 ─┐
                                              └─► features ┴─► citemodel
```

The full sequence used for the current results:

```powershell
# 1. collect (one batch per real date)
py run.py plan    --config config/study_pilot.json --batch data/round2
py run.py collect --batch data/round2 --limit 8

# 2. tables
py run.py analyse --batch data/pilot data/round2 data/round3 --out analysis/combined
py run.py explore --batch data/pilot data/round2 data/round3 --analysis analysis/combined `
                  --out analysis/combined_explore --domain-classes config/domain_classes.json

# 3. page text (resumable; Ctrl+C is safe)
py run.py scrape  --analysis analysis/combined --out data/pages
py run.py scrape  --analysis analysis/combined --out data/pages --retry-failed `
                  --commoncrawl --wayback --archives-only

# 4. page analysis
py run.py bm25      --pages data/pages --explore analysis/combined_explore `
                    --analysis analysis/combined --out analysis/bm25
py run.py features  --pages data/pages --explore analysis/combined_explore --out analysis/features
py run.py citemodel --explore analysis/combined_explore --features analysis/features `
                    --bm25 analysis/bm25 --out analysis/citemodel
```

[RUN.md](RUN.md) walks through every step, with the output you should expect and what to
check at each stage.

---

## Command reference

| command | network | costs money | output |
|---|---|---|---|
| `plan` | no | no | frozen batch schedule (`manifest.json`) |
| `collect` | **yes** | **yes** | raw API responses saved to the batch folder |
| `analyse` | no | no | core tables: runs, attempts, source trials, citations, coding templates |
| `explore` | no | no | search breadth, queries, source recurrence, search-trail position |
| `twostage` | no | no | descriptive consulted → opened → cited funnel |
| `visibility` | no | no | top sources per response and pooled leaderboard |
| `variation` | no | no | within-prompt and between-prompt overlap |
| `enrich` | yes | no | automatic page fields and snapshots for hand coding |
| `compare` | no | no | cited vs uncited contrasts on hand-coded features |
| `scrape` | yes | no | page HTML, extracted text and metadata (live site, Wayback, Common Crawl) |
| `bm25` | no | no | prompt/query relevance scores and keywords per page |
| `features` | no | no | about 50 rule-based page features and cited vs never-cited contrasts |
| `citemodel` | no | no | correlations, logistic regression, SHAP, flip pages, same-call neighbours |
| `experiment` | — | — | **disabled**: retained research draft only |

Run `py run.py <command> --help` for all options. To retry a failed request, use
`collect --batch <batch> --limit 1 --retry`. A failed attempt does not use up its trial, and
every attempt is logged in `attempts.csv`.

---

## Project layout

```
sca_project/
├── run.py                 single entry point (all commands)
├── preflight.py           free key / model / end-to-end check
├── run_tests.py           test runner (works from any directory)
├── cc_check.py            Common Crawl availability check
├── requirements.txt       optional packages (scrape, bm25, citemodel)
├── sca/                   pipeline modules
│   ├── providers.py       OpenAI Responses API call + response parsing
│   ├── study.py           plan: freezes a config into a batch
│   ├── collect.py         collect: sends pending trials, logs attempts
│   ├── analyse.py         analyse: builds source-trial tables
│   ├── urlkey.py          URL normalisation and alias handling
│   ├── brands.py          brand mention detection
│   ├── explore.py         search trail, recurrence, citation-tail removal
│   ├── twostage.py        descriptive open/cite funnel
│   ├── visibility.py      source ranking
│   ├── stats.py           compare + variation
│   ├── enrich.py          page auto-fill for hand coding
│   ├── scrape.py          page capture (live, Wayback, Common Crawl, browser)
│   ├── bm25.py            BM25 relevance and keywords
│   ├── pagefeatures.py    rule-based page features
│   ├── features.py        feature registry (keeps page content out of open-stage models)
│   ├── citemodel.py       correlation / logistic / SHAP / flip / neighbour models
│   ├── instrumented.py    draft (disabled)
│   └── experiment.py      draft (disabled)
├── config/
│   ├── study.json         main design: 8 prompts × 3 repeats
│   ├── study_pilot.json   8 prompts × 1 repeat (used for each collected round)
│   ├── brands.json        brand dictionary
│   ├── aliases.json       manually verified URL equivalences
│   └── domain_classes.json website-type classification
├── tests/                 offline unit and regression tests
├── data/                  raw batches and scraped pages (git-ignored)
├── analysis/              generated tables and charts (git-ignored)
└── docs/original_v4/      archived original instructions (superseded)
```

---

## Key outputs

| file | contents |
|---|---|
| `analysis/<run>/runs.csv` | one row per response: usability, exclusions, tokens, citation-tail counts |
| `analysis/<run>/source_trials.csv` | one row per source per response, with the `cited` outcome. **The main unit of analysis.** |
| `analysis/<run>/attempts.csv` | every API attempt, including failures |
| `analysis/<run>/answers/`, `answer_text/` | readable and exact answer text |
| `analysis/<run>/duplicate_candidates.csv` | URLs that may be the same document. Check these and add them to `aliases.json` |
| `analysis/<run>/review_*_template.csv` | blinded hand-coding templates (citation outcome hidden) |
| `analysis/combined_explore/source_trail.csv` | where each source appeared in the model's search results |
| `data/pages/pages.csv`, `extracted/*.json` | scrape status, metadata and extracted page text |
| `analysis/features/contrast_*.csv` | cited vs never-cited page feature contrasts |
| `analysis/citemodel/page_coverage.csv` | page features available for cited and uncited appearances, overall and by prompt |
| `analysis/citemodel/charts/*.png` | correlation, odds-ratio, SHAP, flip-page and neighbour charts |

---

### Check which pages the model can use

Before interpreting the page features, open `page_coverage.csv`. Each row compares the
percentage of cited and uncited page appearances with usable page features. A page seen in
three responses counts three times. The overall row pools appearances across prompts.

For example, if 2 of 5 cited appearances and 6 of 10 uncited appearances have features,
`gap_pp` is 40% − 60% = −20 percentage points. A negative gap means cited appearances are
underrepresented in the feature analysis. A blank gap means one group was absent.
The gap alone cannot explain why pages were missing or how the results would change.

The `citemodel` command writes this report automatically. To generate just the CSV from
an existing run with Python 3.10+ and the standard library, run the following from the
repository root.

```bash
python -m sca.coverage_report analysis/citemodel
```

## Measurement rules

The code enforces these rules, and regression tests check them.

- **Primary analyses use `source_usable=1` rows only.** Unknown outcomes are excluded. They
  are never counted as uncited.
- **The appended citation tail is removed.** OpenAI appends a copy of the cited URLs to the
  last search call's `sources`. If that copy is left in, "returned twice" predicts citation
  perfectly. It is stripped, and the count is recorded in `runs.csv`.
- **A failed `open_page` is not an open.**
- **Missing is never zero.** A page that wasn't scraped has no features. A query that wasn't
  recorded has no overlap score. Neither is treated as 0.
- **Near-duplicate URLs** are merged conservatively. Possible duplicates are listed for
  manual review instead of being merged automatically.
- **Snapshots are later researcher fetches.** They are not a record of what the model saw
  when it answered.

---

## Scope and limitations

- **Associations only.** No result here shows why the model chose a source.
- **Small sample.** There are 24 responses from 8 prompts. Repeats of one prompt are not
  independent, so confidence intervals resample whole prompts and are approximate.
- **Scrape coverage is uneven.** Cited pages were missing more often than uncited ones,
  mostly because retailers blocked the scraper. PDFs and Reddit threads were skipped by
  default.
- **Native telemetry is limited.** The API reports which pages were opened but not the
  snippet or rank evidence the model used. So `twostage` reports rates and does not fit a
  regression.
- **Disabled paths.** The instrumented/Gemini collector and the randomised `experiment`
  command are kept as research drafts and are switched off until they are separately
  validated.

---

## Documentation map

| document | read it for |
|---|---|
| [RUN.md](RUN.md) | step-by-step guide with expected output for every command, plus a list of fixed defects |
| [REVIEW.md](REVIEW.md) | full review: measurement definitions, provider limitations, budgeting, coding pipeline, migration of v2/v4 batches |
| [RESEARCH.md](RESEARCH.md) | research scope of this reviewed copy |
| [VALIDATION.md](VALIDATION.md) | test validation record |
| [WORKFLOW.md](WORKFLOW.md) | short pointer to the documents to follow |
| `docs/original_v4/` | archived original instructions. Some of their claims were corrected in the review |
