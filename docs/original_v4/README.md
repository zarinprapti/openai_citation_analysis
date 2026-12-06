> ARCHIVED V4 DOCUMENT: retained for comparison. Some claims and commands are unsupported. Follow ../../README.md and ../../REVIEW.md for the reviewed native workflow.

# Visited-but-not-cited: workflow and code

**Research question.** A user asks a question. The model searches the web on its own and
recommends brands. Among the sources it actually consulted, which get cited in the final
answer and which do not — and how do the two groups differ?

Everything below exists to protect one thing: **a real negative class.** Sources the model
saw and chose not to cite. Get that wrong and there is no study.

---

## 1. Can you use your OpenRouter key? No.

This is the decision everything else hangs on, so here it is first.

OpenRouter's web plugin returns an `annotations` array, and that array contains **only the
sources the model cited**. There is no field anywhere in the response exposing the
retrieved-but-uncited remainder. Your negative class would be empty by construction — not
small, not noisy, *structurally absent*. No amount of prompting fixes it, because the data
never leaves OpenRouter's gateway.

The only way to use OpenRouter for this question is to run the search yourself (Brave/Exa)
and inject the results, which is precisely the two-stage bundle design you are moving away
from. There, "visited" means "what *you* handed the model", not what the model chose.

You need providers that publish their own retrieval trace. Two do:

| | what it gives you | negative class? |
|---|---|---|
| **OpenAI Responses API** + native `web_search` | `web_search_call.action.sources` (consulted inventory), `open_page` / `find_in_page` actions, `url_citation` annotations | yes — three separable exposure levels |
| **Gemini** + Grounding with Google Search | `groundingChunks` (retrieved) vs `groundingSupports` (which chunks actually back the text) | yes — retrieved minus used |
| ~~OpenRouter web plugin~~ | cited only | **no** |

Use both. OpenAI is the primary arm because it distinguishes *listed in results* from
*actually opened*, which is a genuinely interesting middle category. Gemini is the second
arm because it is cheap, it uses a completely different search index, and a finding that
replicates across two vendors is a finding about AI citation behaviour rather than about
one company's ranker. That cross-provider comparison is itself a publishable result.

### Which API call, exactly

**OpenAI** — `POST https://api.openai.com/v1/responses`

```json
{
  "model": "gpt-5.5-2026-04-23",
  "input": "<the user's question, verbatim, nothing else>",
  "tools": [{"type": "web_search",
             "search_context_size": "high",
             "user_location": {"type": "approximate", "country": "GB",
                               "timezone": "Europe/London"}}],
  "tool_choice": "required",
  "include": ["web_search_call.action.sources"],
  "reasoning": {"effort": "medium"},
  "max_output_tokens": 16000,
  "max_tool_calls": 20,
  "store": false
}
```

`include: ["web_search_call.action.sources"]` is the line that makes the study possible.
Without it you get citations and nothing to compare them against.

**Gemini** — `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-3-flash:generateContent`

```json
{
  "contents": [{"role": "user", "parts": [{"text": "<the user's question>"}]}],
  "tools": [{"google_search": {}}],
  "generationConfig": {"maxOutputTokens": 16000}
}
```

Both are already implemented in `sca/providers.py`. You do not write these by hand.

---

## 2. Getting the keys

### OpenAI (needs a card; prepaid credit)

1. Go to **platform.openai.com** and sign in. This is the developer platform — a ChatGPT
   Plus subscription does **not** include API access, and API usage is billed separately.
2. **Settings → Billing → Add payment details.** Add a card and buy credit. The minimum
   top-up is small (around $5); start with **$20**, which covers the pilot and most of the
   main collection with room to spare.
3. Turn on a **usage limit** while you are there — set a hard monthly cap (say $50). This
   is the single best protection against a loop you didn't intend.
4. **Settings → API keys → Create new secret key.** Copy it once; you cannot view it again.
5. Paste it into `.env` (see step 3 below). Never into a `.py` file, a notebook, a CSV, or
   a README.

### Gemini (free to start, no card needed)

1. Go to **aistudio.google.com**, sign in with a Google account.
2. Click **Get API key → Create API key**. That's it — the free tier needs no billing setup.
3. The free tier includes **5,000 grounded search requests per month**, shared across
   Gemini 3.x models. Your entire study fits inside that, so the Gemini arm is effectively
   free apart from token costs.
4. Paste it into `.env`.

### Securing them

> **Do this before anything else.** Your current `portfolio-main/README.md` publishes a live
> Brave key and a live OpenRouter key in plain text. **Revoke and rotate both now**, then
> purge them from git history (`git filter-repo` or BFG). Anyone who has cloned that repo
> has them.

```bash
cp .env.example .env          # then edit .env and paste your two keys
echo ".env" >> .gitignore     # before your next commit
```

The collector reads `OPENAI_API_KEY` / `GEMINI_API_KEY` from the environment or from
`.env`, and prompts with hidden input if neither is set. It never writes a key to disk.

---

## 3. What the whole project costs

Prices as of September 2026: gpt-5.5 is $5/1M input and $30/1M output tokens, and the web
search tool is **$10 per 1,000 calls**. Gemini 3 Flash is $0.75/1M input and $3.75/1M
output, with grounded search free up to 5,000 requests/month then $14/1,000.

A request with `search_context_size: "high"` pulls a lot of page text into the input, so
input tokens dominate. Realistic per-request cost:

| | OpenAI (gpt-5.5) | Gemini (3 Flash) |
|---|---|---|
| search / grounding calls | ~4–8 × $0.01 = **$0.04–0.08** | free (within 5,000/mo) |
| input tokens (~30–50k) | **$0.15–0.25** | **$0.02–0.04** |
| output tokens (~2–4k incl. reasoning) | **$0.06–0.12** | **$0.01** |
| **per request** | **≈ $0.25–0.45** | **≈ $0.03–0.05** |

Recommended design — 8 prompts × 3 repeats × 3 collection dates = **72 requests per arm**:

| Item | Requests | Cost |
|---|---:|---:|
| Pilot (8 prompts × 1, OpenAI) | 8 | ~$3 |
| OpenAI main arm | 72 | ~$25 |
| Gemini main arm | 72 | ~$3 |
| Retries, a re-run, a third date | ~30 | ~$10 |
| **Total** | ~180 | **≈ $40** |

**Buy $50 of OpenAI credit and you are covered for the entire project**, including mistakes.
Page enrichment (`enrich`) and every analysis step cost nothing — they make no model calls.

If money is tight: run the full design on Gemini (**under $5 total**) and use OpenAI only
for a 24-request confirmation arm (~$9). You still get the cross-provider comparison.

---

## 4. The design, and why it is shaped this way

Your complaint was that results don't vary. Here is the honest diagnosis.

At a fixed reasoning effort, with `store: false` and no conversation history, **repeats of
the same prompt are supposed to look alike.** The model is close to deterministic and the
search index barely moves in an hour. Five repeats of one prompt is the single worst way to
spend a budget — it is five near-copies of one observation.

Real variance lives in three places, so the design puts the sample there:

1. **Between prompts.** Different user needs surface different corners of the index. Eight
   prompts, all realistic, all specified before you look at any result.
2. **Between dates.** Indexes and rankings shift over days. Three collection dates, at least
   a few days apart, each a fresh batch.
3. **Between providers.** OpenAI and Gemini use different search backends entirely.

Repeats still earn their place — 3 per prompt per date — but as a *measurement of
stability*, not as a source of variety. `run.py variation` quantifies exactly this: it
reports mean pairwise Jaccard overlap of the retrieved source sets within a prompt versus
between prompts. If within-prompt overlap comes out at 0.9 and between-prompt at 0.3, you
have your answer in a number, and you can defend the design in a viva.

**What you must not do to manufacture variety:** raise temperature (gpt-5.5 reasoning models
don't take it anyway), append random text, force extra searches, or ask for uncited pages.
Each of those changes the behaviour you are trying to measure. Low variation under identical
conditions is a legitimate finding — report it.

### Statistical shape

The unit of analysis is **one document in one response**. The unit of *independence* is the
**trial**. Ten source rows from one response share one model state and one search; the same
URL recurs across responses. So every interval this code produces comes from a bootstrap
that resamples **whole trials**, never rows. 200 rows are not 200 experiments — at 72 trials
per arm you have 72, and the code will tell you so.

The primary estimand is a **within-trial paired contrast**: within each response, mean
feature score of cited sources minus mean of uncited ones. Pairing inside the response
controls for prompt, date, model state and search results all at once, which pooled
percentages cannot do.

---

## 5. Running it

> **Extending this to the two-stage question (served -> opened -> cited),
> instrumented collection, and randomised causal tests: see `RESEARCH.md`.**
> The native API returns only `url` and `title` per consulted source, so the
> open/skip decision cannot be modelled from Tier A data.

```
plan       freeze a study into a batch        offline, free
collect    send requests to the provider      NETWORK — the only step that costs money
analyse    build the analysis tables          offline, free, re-runnable any number of times
variation  measure how much results vary      offline, free
enrich     auto-fetch source pages            network, free (no model calls)
compare    join your scores, estimate effects offline, free
twostage   fit P(open|served), P(cite|opened) offline, free   (instrumented batches only)
experiment randomised causal manipulation    plan offline; runs cost money
```

`collect` and `analyse` are deliberately separate. Raw responses are written to disk
byte-for-byte before anything is parsed, so a parsing decision you want to change later
costs nothing — you re-run `analyse`, not `collect`. In the previous version those were
fused, which is why a parser hiccup meant paying again.

### Pilot — do this first, it costs about $3

```bash
python3 run.py plan --config config/study.json --batch data/pilot

python3 run.py collect --batch data/pilot --limit 1      # ONE paid request
python3 run.py analyse --batch data/pilot --out analysis/pilot_check
```

Open `analysis/pilot_check/`. You are checking three things:

- `audit.json` → `uncited_rows` is **greater than zero**. If it is zero, stop: the negative
  class is empty and nothing downstream means anything. `analyse` prints this in capitals.
- `runs.csv` → `exclusion_reasons` and `warnings` are empty or benign.
- `answers/` → the answer reads like a real answer to a real user, not a list of links.

Then collect the rest and look at it properly:

```bash
python3 run.py collect --batch data/pilot --limit 7
python3 run.py analyse --batch data/pilot --out analysis/pilot --overwrite
python3 run.py variation --analysis analysis/pilot --out variation/pilot
```

A failed request does **not** consume its trial. Re-attempt with
`collect --batch data/pilot --limit 10 --retry`, and every attempt stays on disk under
`runs/<trial_id>/attempt_NN/` so you can report attrition honestly.

### Main collection

```bash
# day 1
python3 run.py plan --config config/study.json        --batch data/openai_d1
python3 run.py plan --config config/study_gemini.json --batch data/gemini_d1
python3 run.py collect --batch data/openai_d1 --limit 24
python3 run.py collect --batch data/gemini_d1 --limit 24
# repeat on two later dates into data/openai_d2, data/gemini_d2, ...
```

Combine at analysis time; collection date stays in every row, so you can test for day
effects instead of assuming there are none:

```bash
python3 run.py analyse --batch data/openai_d1 data/openai_d2 data/openai_d3 \
                       --out analysis/openai_all
python3 run.py variation --analysis analysis/openai_all --out variation/openai
```

### Coding the sources

`analyse` writes **two** review sheets, not one, because most judgements don't depend on
the prompt:

- `review_source_template.csv` — one row per **document per day**: `source_type`,
  `evidence_0_to_2`, `first_hand_testing`, publication date.
- `review_relevance_template.csv` — one row per **document per prompt per day**:
  `relevance_0_to_2` only, since relevance is the one judgement that genuinely changes with
  the question asked.

Splitting them roughly halves the manual work. Then let the machine do everything a machine
can do:

```bash
python3 run.py enrich --template analysis/openai_all/review_source_template.csv \
                      --out features/source_auto.csv
```

This fetches each page and fills in `content_status` (accessible / blocked / paywalled /
missing), the final URL after redirects, word count, published date, author markup and
domain class — reusing the trafilatura approach already in your `scrape_sources.py`. It
leaves blank **only** the three fields that need a human. Install `trafilatura` first for
much better extraction; it falls back to a tag-stripper without it.

If `enrich` reports redirected URLs it writes `resolved_urls.json`. Feed that back so
exposure and citations join on the publisher URL rather than the redirect wrapper — this is
**mandatory for Gemini**, whose grounding URIs are all `vertexaisearch...` wrappers:

```bash
python3 run.py analyse --batch data/gemini_d1 --out analysis/gemini_all \
                       --aliases features/resolved_urls.json --overwrite
```

Now open `features/source_auto.csv` and fill the three judgement columns:

| field | values | rule |
|---|---|---|
| `source_type` | `publisher`, `brand_owned`, `retailer`, `forum`, `aggregator`, `other`, `unknown` | check who owns the site. A publisher is not automatically independent; a forum is not automatically unbiased. |
| `evidence_0_to_2` | 0 / 1 / 2 | 0 = assertion with no support; 1 = concrete product detail or stated rationale; 2 = documented testing, measurements, attributable comparison. Score **the evidence on the page**, not the site's reputation. |
| `first_hand_testing` | `yes` / `no` / `unclear` | `yes` only when the page states its own testing method. |

and `relevance_0_to_2` in the relevance sheet (0 off-topic, 1 broadly relevant, 2 directly
addresses the stated need — judged only against constraints actually in that prompt).

Two rules that matter more than the codebook:

- **Code before you look at the answers.** `analysis/*/answers/` contains the outcome. The
  review sheets deliberately exclude citation titles and citation status so they can't leak,
  but nothing stops you opening the wrong folder. Don't.
- **Double-code a subset.** Have a second person independently score ~20% and resolve
  disagreements on the codebook *before* finishing the rest. Keep the original independent
  scores if you want to report agreement.

Excel will reformat dates and that is fine — the join is on `review_id` alone. Identity
drift is reported in `join_issues.csv` as a warning, never a fatal error. A changed
`url_key` *is* flagged loudly, because that means a different page got reviewed.

### The comparison

```bash
python3 run.py compare --analysis analysis/openai_all --out comparisons/openai \
                       --source-features features/source_auto.csv \
                       --relevance-features features/relevance_filled.csv
```

Outputs:

| file | what it is |
|---|---|
| `coded_source_trials.csv` | the joined dataset — this is what feeds your existing models |
| `feature_summary.csv` | citation rate by each coded feature, with MISSING shown separately |
| `within_trial_contrast.csv` | per-response cited-minus-uncited difference |
| `bootstrap_estimates.csv` | **the headline numbers**: point estimate + 95% CI, resampling trials |
| `join_issues.csv` | every coding problem, non-fatal |
| `coverage.json` | how much of the data actually carries a score |

For the narrower question about pages the model explicitly opened, add `--scope opened`. If
no `open_page` events were recorded it fails loudly rather than writing empty files — a
model answering from search snippets without opening pages is itself a result worth
reporting.

### The brand layer

`analyse` also writes `brands.csv`: which brands each answer recommended, in what order,
and which cited sources sit close enough to each brand mention to plausibly support it
(`has_supporting_citation`, `n_supporting_sources`). This is what keeps continuity with
`xgb_brand_rank.py` and `logistic_regression_v3.py` — without it you would be starting a
brand study over with a source-only table.

Brands come from `config/brands.json`. Anything capitalised that isn't in the dictionary
lands in `brand_dictionary_gaps.csv` — check it after your pilot and extend the dictionary
rather than silently under-counting.

Note the distinction the code is careful about: a citation near a brand mention is
**proximity, not endorsement**. A background citation supporting a general claim is not the
model vouching for a brand. Treat `has_supporting_citation` as a hypothesis to code
properly, not as a measured endorsement.

---

## 6. What this can and cannot tell you

**Can.** Which characteristics distinguish cited from uncited sources drawn from the same
recorded exposure set, within the same response, across realistic prompts, dates and two
independent providers.

**Cannot.**

- The consulted inventory is telemetry, not the full text the model read. An `open_page`
  event is not a saved HTTP response or a copy of the page. Some retrieval is never exposed.
- `cited = 0` means *no recorded citation*. Not rejected, not distrusted, not unread.
- Correlation only. "Cited pages scored higher on relevance" is a finding. "Relevance
  *causes* citation" needs a different experiment: hold candidates constant, manipulate one
  defined feature, randomise order, repeat. Label that separately if you run it.
- Pages you fetch during `enrich` are **your** later observation of the page, not the version
  the model saw. Record `fetched_at` and say so.

A defensible sentence looks like: *"Within this prompt set, on these three dates, across
both providers, sources cited in the final answer had higher coded evidence scores than
uncited sources drawn from the same recorded exposure set (within-trial mean difference
0.6, 95% CI 0.2–1.0, 72 trials)."*

---

## 7. Fixed in this version

Each of these destroyed or fabricated data in the previous build. Every one has a
`test_regression_*` test that fails if it comes back.

| what went wrong before | what happens now |
|---|---|
| `www` / scheme / trailing-slash / AMP variants split one article into a fake uncited negative **and** a fake cited positive — biasing the exact outcome being measured | single `url_key` joins all variants; every collapse listed in `near_duplicates.csv` |
| one odd action, one failed search call or one missing inventory discarded **every** source in the response | eligibility is decided per source; anomalies become warnings |
| `collect` halted the batch on the first imperfect response and burned the trial forever | numbered attempts, `--retry`, batch continues |
| `max_output_tokens: 6000` truncated reasoning models mid-answer | rejected by config validation; default 16000 |
| mid-run commentary was merged into the answer and its citations counted | `phase: final_answer` selected explicitly |
| Excel reformatting a date aborted the entire join | join on `review_id`; drift is a warning |
| `--scope opened` wrote empty files and printed success | fails loudly with an explanation |
| no brand data at all in a brand study | `brands.csv` with citation-to-brand linking |
| hundreds of manual page reviews with automation sitting unused in the repo | `enrich` auto-fills everything mechanical |
| no variation metric, in a project whose stated problem was lack of variation | `variation.csv` + within/between-prompt overlap |
| per-trial differences with no aggregation, no CI, no N guidance | cluster bootstrap over trials with 95% CIs |
| a blank spreadsheet cell came back as `'` | fixed, with a test |
| a setting a provider ignores produced an identical protocol id, silently pooling two conditions | protocol id hashes all settings |

Run them any time:

```bash
python3 -m unittest discover -s tests -v      # 41 tests, no network, no API key
```

---

## 8. First five commands

```bash
cd sca_project
cp .env.example .env && echo ".env" >> .gitignore   # paste your keys into .env
python3 -m unittest discover -s tests               # 41 tests should pass, offline
python3 run.py plan --config config/study.json --batch data/pilot
python3 run.py collect --batch data/pilot --limit 1 # ~$0.35, your first real request
python3 run.py analyse --batch data/pilot --out analysis/first_check
```

Then open `analysis/first_check/audit.json` and check that `uncited_rows` is greater than
zero. That number is your study.
