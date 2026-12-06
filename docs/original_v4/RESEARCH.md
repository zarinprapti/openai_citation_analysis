> ARCHIVED V4 DOCUMENT: retained for comparison. Some claims and commands are unsupported. Follow ../../README.md and ../../REVIEW.md for the reviewed native workflow.

# Two-stage source selection: what the literature shows, what your pipeline can and cannot do, and what I built

This answers your five questions in order. Everything described as "built" is in
the package with tests; everything described as impossible is impossible for a
stated technical reason, not a hedge.

---

## 1. Does the existing pipeline fulfil the cited-vs-non-cited comparison?

**Partly, and its limitation is exactly the thing you just put your finger on.**

It does deliver a real negative class — sources the model consulted and did not
cite — which, as section 6 shows, is more than the published work in this area
currently does. But it treats "not cited" as one outcome when it is two:

```
        served in results ──┬──▶ opened and read ──┬──▶ cited
                            │                      │
                            └──▶ never opened      └──▶ read but not cited
                                 (stage-1 failure)      (stage-2 failure)
```

A source that was listed and ignored, and a source that was read and rejected,
are different events with different causes. Pooling them gives you an average
over two populations and answers neither question. Worse, the mix is unstable:
if the model opens more pages on one prompt than another, your "uncited" group
changes composition and your coefficients move for reasons that have nothing to
do with source quality.

So the pipeline was answering "cited vs consulted-but-not-cited". Your actual
question is two questions, and I have rebuilt it to fit them separately.

---

## 2. Can we see what ChatGPT checks before opening a page?

**Not through the native API. This is a hard ceiling, not a configuration problem.**

I checked the response schema directly. `web_search_call.action.sources` returns
**`url` and `title` per entry. That is all.** No snippet. No rank or position. No
page content from `open_page`. So the native telemetry tells you *that* a page
was opened but never *what the model was looking at when it decided to open it*.

That matters because the open decision is made on the search impression — the
snippet, the title, the position — and none of that reaches you. Any stage-1
model you fit on native data would be regressing an open/skip outcome on
variables the model did not condition on, while the actual deciding evidence sits
in an unobserved term. The coefficient on "domain is a publisher" would then be
absorbing whatever the snippet said. It would look like a result and be an
artefact.

**The fix is to stop asking the provider to search and give the model your own
search tools instead.** Define `web_search(query)` and `open_page(url)` as
function tools. The model still drives — it writes its own queries, picks what to
open, decides what to cite — but every byte it sees passes through your code
first. Then stage 1 is fully observed, because you wrote the snippet.

This is built: `sca/instrumented.py`, provider `instrumented_agent`, backed by
the Brave search you already have wired up in `portfolio-main/code/python
codes/web_search.py`.

### The honest trade-off

This is **not** the real ChatGPT experience any more. Your ranker is Brave's, not
OpenAI's; the wrapper prompt is yours; result formatting differs. You buy total
observability and pay in ecological validity. That is why it is a second tier
rather than a replacement — run both and report where they agree.

| | Tier A: native | Tier B: instrumented | Tier C: experiment |
|---|---|---|---|
| provider | `openai_responses`, `gemini_grounding` | `instrumented_agent` + Brave | `instrumented_agent` + fixed corpus |
| realism | real product behaviour | model is real, search is yours | fully synthetic corpus |
| stage 1 observable? | **no** (url + title only) | **yes** (exact snippet, rank, query) | yes |
| exact bytes read? | **no** | **yes** (hashed and stored) | yes |
| supports causal claims? | no | no | **yes** |
| answers | "which consulted sources get cited" | "what earns an open, then a citation" | "does feature X *cause* citation" |

---

## 3. Solving "the consulted inventory is not the full text the model read"

**Tier B solves this completely.** In an instrumented run, the text handed to the
model is the text your fetcher produced, so the transcript stores:

- `served_text` — the exact string passed into the model's context
- `text_sha256` — a hash of it, so you can prove later what was read
- `chars_served` and a `page_truncated` flag when the serving cap was hit

There is no reconstruction and no "we fetched it afterwards and hope it hadn't
changed". The page-body metrics (`page_word_count`, `page_number_density`,
`page_has_testing_claim`, …) are computed at parse time from those exact bytes
and then the text is dropped so the CSVs stay usable.

**In Tier A it stays unsolved and always will be.** Keep the caveat. The two
tiers together let you say: *"in the instrumented condition, where the input is
known exactly, the pattern was X; in the native condition, where exposure is
observed but content is not, the same pattern appeared at Y strength."* That is a
much stronger paper than either alone.

---

## 4. How do you get from correlation to "relevance causes citation"?

You need two worlds identical except for the feature. Observation can never give
you that; a randomised manipulation can.

The template already exists in this literature. Aggarwal et al.'s **GEO** paper
(KDD 2024) did exactly this: for each query, pick **one** candidate document at
random, modify **only** that document, leave all other candidates untouched, and
average over several random seeds. Because the focal document is randomly chosen
and everything else is held fixed, the outcome difference between treated and
control runs is an average treatment effect.

Their result is also a useful sanity anchor: fluency optimisation (+24.7%),
citing sources (+24.6%) and authoritative tone (+21.3%) raised visibility, while
**keyword stuffing made things worse**. A design that can produce a negative
result is a design worth trusting.

Built in `sca/experiment.py`, with two additions the original protocol needs here:

**Serve-order randomisation.** Position is a serious confounder in retrieval
settings, and the reproducibility work on this is blunt: position effects are
*inconsistent and hard to reproduce* across models and datasets, and small topic
sets can mask or exaggerate them. So position is randomised between matched sets
and held constant within them, never assumed away. There is a test asserting that
mean focal rank is identical across arms.

**Two outcomes.** A manipulation can raise opens while lowering citations — a
punchier snippet earns a click, a thin page loses the citation. Every effect is
reported at both stages.

Manipulations shipped: `evidence`, `recency`, `specificity`, `authority`,
`length_only`, and `keyword_stuffing` as a **negative control** carried over from
GEO. Include it. If your design "finds" an effect for keyword stuffing, your
design is broken and you want to know that before you write it up.

Estimation is a paired bootstrap over matched sets. Validated two ways: it
recovers a planted effect (`effect > 0.5`, interval excluding zero) and it
returns a clean null when no effect exists.

### What the causal result licenses

*"Adding measured evidence to a page's snippet raised its probability of being
opened by 0.62 (95% CI 0.48–0.74) in a randomised within-query design."*

Not: *"pages with evidence are more likely to be cited by ChatGPT."* The corpus
was yours, so you have identified how the **model** responds to the manipulation,
not how a production ranker would rank the manipulated page. That distinction
belongs in your limitations section, and `experiment_coverage.json` writes it out
for you.

---

## 5. The literature, and where your contribution sits

| Work | What it does | What it leaves for you |
|---|---|---|
| **GEO: Generative Engine Optimization**, Aggarwal et al., KDD 2024 ([arXiv 2311.09735](https://arxiv.org/abs/2311.09735), [code](https://github.com/GEO-optim/GEO)) | Randomised content manipulation, 10K queries, 9 methods, visibility up to +40% | Visibility only — no open/skip stage, no uncited denominator |
| **From Citation Selection to Citation Absorption** ([arXiv 2604.25707](https://arxiv.org/abs/2604.25707), [geo-citation-lab](https://github.com/yaojingang/geo-citation-lab)) | 21,143 citations, 18,151 pages, 72 features, ChatGPT/Gemini/Perplexity. Finds cited pages are longer, more structured, richer in extractable evidence | **Does not capture retrieved-but-uncited sources.** Everything in it conditions on already being cited |
| **How Do LLMs Cite?** ([arXiv 2606.28358](https://arxiv.org/html/2606.28358v1)) | Activation patching inside an open model. Citation runs on **shallow entity co-reference matching**, not deep semantic engagement | Needs open weights — not available for GPT-5.5 |
| **Lost in the Evidence?** ([arXiv 2605.27105](https://arxiv.org/abs/2605.27105)) | Position and context-size effects in RAG are unstable and hard to reproduce | Tells you to randomise position rather than control for it |
| **Evaluating Verifiability in Generative Search Engines** ([Liu et al., EMNLP Findings 2023](https://aclanthology.org/2023.findings-emnlp.467/)) | Citation precision/recall; existing engines frequently cite unsupported statements | Citation ≠ support — code what each citation actually backs |

**The gap is yours.** The closest work, geo-citation-lab, samples on the
dependent variable: it analyses cited pages and has no uncited comparison group.
Every feature it reports ("cited pages are longer") is therefore uncontrolled —
maybe long pages are cited more, or maybe long pages are simply retrieved more.
Without the sources that were retrieved and passed over, there is no way to tell.

Your study supplies that denominator, splits it by decision stage, and adds a
randomised arm. As far as I can find, **nobody has published the served → opened
→ cited funnel with the full impression recorded at each step.**

One finding to carry into your hypotheses: the mechanistic work suggests citation
leans on shallow entity matching rather than deep quality assessment. That
predicts `snippet_query_coverage` and `title_query_coverage` will outperform
`evidence_0_to_2` at stage 1. If your data says otherwise, that is interesting
and worth foregrounding.

---

## 6. What the code now does

Three new commands, all offline and free except `collect`.

```bash
# Tier B: instrumented collection (provider: instrumented_agent, Brave-backed)
python3 run.py plan    --config config/study_instrumented.json --batch data/instr_d1
python3 run.py collect --batch data/instr_d1 --limit 1
python3 run.py analyse --batch data/instr_d1 --out analysis/instr

# the funnel and the two stage models
python3 run.py twostage --analysis analysis/instr --out models/instr \
    --stage1-features serve_rank snippet_query_coverage snippet_has_number \
                      snippet_has_testing_claim host_is_forum \
    --stage2-features page_words_log page_number_density page_has_testing_claim \
                      relevance_0_to_2 evidence_0_to_2

# Tier C: the randomised experiment
python3 run.py experiment plan --corpus config/corpus.json \
    --prompts config/experiment_prompts.json --experiment experiments/evidence \
    --arms control evidence keyword_stuffing --replicates 8
python3 run.py experiment analyse --experiment experiments/evidence \
    --analysis analysis/experiment_run --out experiments/evidence/effects
```

`twostage` prints the funnel first, then each stage:

```
served 450 -> opened 248 (55%) -> cited 162 (65% of opened)
cited without opening: 0

stage1_open_given_served: fitted (450 rows, 248 events, 45 trials)
 * snippet_has_number           OR/SD=1.772  [0.480, 0.668]
   serve_rank                   OR/SD=1.094  [-0.119, 0.330]
```

`*` marks an interval excluding zero. Note `serve_rank` correctly comes back null
there because position was randomised — the estimator is not just labelling
everything significant.

### Four guards that will stop you publishing something wrong

**Information-set discipline.** Every feature is tagged with the earliest moment
it became visible: `serve`, `page`, or `outcome`. Asking a stage-1 model for a
page feature raises `LeakageError` with an explanation. The model had not read
the page when it decided whether to open it, so `evidence_0_to_2` cannot predict
opening — and human codes are tagged `page` precisely because they are
page-reading judgements. This is the single most likely way to produce a
confident, wrong, publishable-looking number, and it is now impossible.

**Collinearity reporting.** I caught this by running the pipeline rather than by
reasoning about it: three snippet features came back with *identical* coefficients
and *identical* intervals. Ridge does not drop a redundant predictor — it splits
one effect across the group. Two perfectly correlated features therefore look like
two independent findings and are one. Any pair correlating above 0.9 is now
flagged in the output.

**Sample-size refusal.** Below 8 events of each outcome or 5 trials, the fit is
not reported at all; you get the descriptive rates and a note saying why. Better
an honest gap than a coefficient built on eleven rows.

**Snippet-only citation as a first-class outcome.** If the model cites a page it
never opened, `cite_rate_given_skip` records it. That is not a parsing error, it
is evidence about how shallow the citation decision can be — and it lines up with
the mechanistic finding that citation runs on surface matching.

### Statistical validation

The estimators are tested by **recovery**, not by "did it return a number":
synthetic data is generated from a known rule and the estimator must find that
rule. The logistic regression recovers planted coefficients of 1.5 and −1.0 to
within 0.2 from 4,000 observations, keeps a finite fit under perfect separation,
and matches the base rate at the intercept. The stage-1 model recovers a planted
snippet rule while correctly returning null on the randomised rank. The ATE
estimator recovers a planted effect and returns a clean null when none exists.

71 tests, no network, no API key: `python3 -m unittest discover -s tests`

---

## 7. Suggested order of work

1. **Tier A first**, as planned. It is the ecologically valid arm and the one your
   readers will care about most. 72 requests, ~$25.
2. **Tier B next**, same prompts, same dates. ~72 requests plus Brave calls; the
   model cost is similar and Brave's free tier covers the searches. This is where
   the two-stage answer comes from.
3. **Tier C last**, once Tier B has told you *which* feature is worth
   manipulating. Do not guess the treatment — let stage 1 and stage 2 point at it.

### Size Tier C from power, not from budget

I ran `power_note` rather than estimating, and the honest numbers are sobering:

| true effect | matched sets for 80% power | runs at 2 arms |
|---|---:|---:|
| 15 points (0.35 → 0.50) | **~155** | ~310 |
| 25 points (0.35 → 0.60) | **~58** | ~116 |
| 40 points (GEO-scale) | **~22** | ~44 |

So a small effect is out of reach on a student budget, and there is no point
pretending otherwise: at 40 matched sets you have roughly **29%** power against a
15-point effect, which means a null result would tell you nothing.

Two ways to live with this. Either **target a large manipulation** — GEO's best
methods moved visibility by 20–40%, so a strong `evidence` treatment is a
realistic target at ~25 matched sets per arm (~$35) — or **pre-register the
15-point version as underpowered** and report the estimate with its interval
rather than a significance verdict. Both are defensible. Running 40 sets and
calling a null "no effect" is not.

Always run `E.power_note(n, baseline, effect)` before committing.

One scoping note, since your time is the real constraint: Tier A plus Tier B is a
complete, defensible project on its own, and the funnel decomposition is the novel
part. Tier C is what turns a strong dissertation into a publishable one. Treat it
as the stretch goal, not the requirement.


---

## 8. Revisions for the OpenAI-only, uncapped design

### The 72 was never a source cap

72 was the number of **API requests** (8 prompts x 3 repeats x 3 dates). Each
request let the model consult as many sources as it wanted. The real throttle was
one line in `config/study.json`:

```json
"max_tool_calls": 20      // <- this was the cap
```

That bounded the model to ~20 search/open actions per request. It is now `null`,
`reasoning_effort` is `high` and `max_output_tokens` is 32000 so a longer session
does not truncate. The config validator now **rejects** any `max_tool_calls`
below 10, because throttling tool use suppresses the source discovery this study
exists to measure.

Cost consequence: uncapping raises per-request cost, since each search call is
$0.01 and more page text enters the input. Budget **$0.60-1.20 per request**
rather than $0.25-0.45. For 72 requests that is roughly **$50-85**. Run five
requests first and read the actual `input_tokens` and `n_search_events` in
`runs.csv` before committing to the full batch.

### Ranking the top 10 sources, without touching the prompt

Asking the model "now rank the top 10 sources you used" would change the task.
Answering a shopper's question and appraising a document set are different jobs,
and the ranking would be a post-hoc account of a decision already made -- the
same thing the audit warned against treating as evidence.

The answer already contains a ranking, and a better one. A source supporting four
sentences near the top is more visible than one cited once in a closing aside.
GEO formalised this, and `sca/visibility.py` computes it:

| metric | meaning |
|---|---|
| `word_count_visibility` | share of the answer's words this source's citations attach to |
| `position_adjusted_visibility` | the same, weighted by e^(-position/n) so earlier sentences count more |
| `prominence_rank` | the resulting 1..N ordering within one response |

```bash
python3 run.py visibility --analysis analysis/openai_all --out ranking/openai --top 10
```

produces `top_sources_per_response.csv` (your top 10 per answer) and
`source_leaderboard.csv` (which documents dominate across the whole study).
Nothing is asked of the model; the prompt is untouched; the measure is continuous
rather than binary.

Visibility is defined **only over cited sources**. An uncited source has no
visibility -- that is the cited/uncited contrast, not a zero to average in.

### Both failure modes, in native telemetry

Yes, you get both, and this was understated earlier. The native API does return
`open_page` actions, so all three outcomes are observable:

| outcome | native telemetry | meaning |
|---|---|---|
| in `action.sources`, no `open_page` | **observed** | selected and ignored |
| `open_page`, no citation | **observed** | read and rejected |
| `open_page` + citation | **observed** | read and used |

A demonstration run on simulated native responses:

```
served 468 -> opened 177 (38%) -> cited 96 (54% of opened)
skipped at stage 1: 291
```

What native telemetry withholds is not the stage-1 **outcome**, it is the stage-1
**evidence**. The API returns `url` and `title` per source and no snippet or rank,
so you can see that a page was skipped but not what it was skipped on the basis
of. The code now enforces that distinction rather than papering over it:

- every row carries `telemetry_tier`
- `for_stage(..., tier="native")` offers **6** stage-1 features (title-query
  overlap, url depth, url year, domain class, times served, inventory order)
  against **22** for an instrumented run
- asking a native batch for `snippet_has_number` raises `TelemetryError` naming
  what is missing and why
- `twostage` refuses to pool native and instrumented rows, since their stage-1
  coefficients are estimated from different information
- a native run prints a caveat telling you to report the descriptive open rate as
  the main stage-1 result and treat coefficients as exploratory

`inventory_order` deserves a warning of its own. It is the position of a source
within the `action.sources` array. OpenAI does **not** document it as a relevance
rank, so it is named for what it is. Use it, but describe it as array order in the
write-up, never as "search rank".

### Does the v2 workflow follow the papers' findings?

Partly. Honest scorecard, now that the literature has been read:

| finding | v2 | now |
|---|---|---|
| GEO visibility metrics (position-adjusted word count) | absent | **added** (`visibility.py`) |
| geo-citation-lab: cited pages longer / more structured / evidence-rich | partly — `enrich` captured length | page structure metrics added (`page_headings`, `page_list_items`, `page_number_density`, `page_comparison_density`) |
| mechanistic: citation runs on entity/query surface matching | absent | `title_query_coverage` and `page_query_coverage` added, both native-computable |
| retrieved-but-uncited denominator | **present** — the one thing v2 already did better than the published work | unchanged |
| position bias | not observable natively (no rank) | `inventory_order` as a labelled proxy; true rank needs instrumentation |
| two-stage funnel | absent | **added**, and it works on native batches |

### Your first five commands

```bash
python3 run.py plan    --config config/study.json --batch data/pilot
python3 run.py collect --batch data/pilot --limit 5          # ~$3-6, uncapped
python3 run.py analyse --batch data/pilot --out analysis/pilot
python3 run.py visibility --analysis analysis/pilot --out ranking/pilot --top 10
python3 run.py twostage   --analysis analysis/pilot --out models/pilot
```

After the five pilot requests, check three numbers in `runs.csv` before scaling:
`n_search_events` and `n_open_events` (is it actually browsing widely now?),
`observed_sources` (how many per response?), and `input_tokens` (what is this
really costing?). Those three decide your final sample size and budget.
