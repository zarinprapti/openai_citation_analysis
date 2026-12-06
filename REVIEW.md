# Source citation study: review and implementation guide

Reviewed 18 September 2026. Prepared for Tolulope Soetan.

**Use v4 as the foundation, with the native OpenAI corrections in the accompanying package.** It offers a better research workflow than the earlier starter script: modular collection, broader prompts, page enrichment, coding templates, variation diagnostics and a brand layer. Its original measurement and statistical claims are too strong in several places. Running it unchanged could produce misleading cited-versus-uncited comparisons.

I inspected both supplied archives, the standalone WORKFLOW.md and RESEARCH.md, their configurations and tests, and the earlier workflow. The original v2 passed 41 supplied tests; original v4 passed 77. Additional synthetic probes reproduced defects those tests did not cover. The corrected package passes 93 offline tests. No paid model requests were made. These checks establish local software behaviour, not live API access, a realistic distribution of user behaviour, or a validated causal model.

**1. Which solution is better?**

| Option | Useful contribution | Recommendation |
|---|---|---|
| Earlier starter workflow | Native search, raw-response preservation, separate offline analysis, conservative handling of uncertain telemetry | A useful starting point, but insufficient enrichment, coding and study design for the full project |
| v2 | Modular pipeline, coding templates, automatic enrichment, broader prompt schedule | Better organised, but still has measurement and comparison problems |
| Original v4 | Adds explicit opening events, source prominence, instrumented retrieval and experimental modules | Best foundation; several additions are research drafts rather than validated end-to-end workflows |
| Reviewed v4 native copy | Corrects primary eligibility, retries, URL matching, score joins and grouping; adds page snapshots and a usable setup path | Recommended for the present observational study |

My earlier solution should have distinguished a starter collector from a complete research design more clearly. Its tight example limits could also constrain some browsing sessions. However, it already saved raw responses and supported offline analysis: the uploaded documents' suggestion that every parsing correction requires another paid call is not a valid criticism of that workflow. Likewise, not every behavioural difference is a demonstrated bug.

The supported path in this package is native OpenAI collection plus descriptive and coded source comparisons. Gemini and instrumented collection are disabled in the reviewed collector; the causal experiment CLI is disabled. The draft modules remain for inspection. Their presence, and their original tests passing, are not an endorsement of their telemetry assumptions, regression outputs or experimental design.

**2. Define what you are comparing**

Your primary question should be:

> Among the URLs recorded as consulted in a completed native web-search response, which characteristics are associated with a final-answer citation?

OpenAI documents `web_search_call.action.sources` as the consulted URL inventory, which can include more URLs than the inline citations. That is the appropriate primary comparison set. The documentation does not establish that you receive every search-result impression, exact page text, attention allocation or the model's reasons for selection. [OpenAI web-search documentation](https://developers.openai.com/api/docs/guides/tools-web-search)

The table also retains URLs found in completed explicit page-opening or in-page search actions, even if absent from an inventory. `retrieved` identifies inventory membership; `observed` is the union of those recorded exposure types. Report that definition if using the default `--scope observed`. For an inventory-only sensitivity analysis, filter eligible rows to `retrieved=1`.

| Recorded event | Permitted description | What it does not establish |
|---|---|---|
| In the inventory; no explicit open | Consulted URL without a recorded open action | Ignored, unseen, rejected or definitely used only as a snippet |
| Completed open; no citation | Explicitly opened but uncited | Read in full, judged poor quality or deliberately rejected |
| Citation without an explicit open | Cited without a recorded open action | An error, or proof of one particular retrieval mechanism |
| Failed open | Attempted open; completion not recorded | Successful page access |
| Citation with no recorded exposure | Citation outside the recorded exposure set; audit separately | An eligible member of the primary consulted-source denominator |
| Missing annotation metadata | Citation outcome not reliably measurable | A valid zero-citation answer |
| Present, empty annotation list | No URL citations recorded in the final answer | Missing metadata |

Use one row per **trial × conservatively matched URL**. A page can be cited in one response and uncited in another; it should not get a permanent cited/uncited label.

For a page, the relevant observed citation rate is:

`responses where the page was recorded and cited / responses where the page was recorded`

Always show the denominator. One citation in one appearance is not evidence that a source is “always preferred.” The secondary comparison restricts rows to completed explicit opens. It measures a narrower selected subset and may have few or no rows; that is a legitimate limitation.

This is a native API study with realistic consumer prompts. It is not an exact replication of the paid ChatGPT interface, its personalisation, memory or product defaults. The default `tool_choice: required` defines a search-required condition. An optional `auto` arm should be planned separately if you want to measure whether the model chooses to search. Preserve completed no-search runs as outcomes in that arm even though they cannot enter a source-level comparison.

**3. Defects found and changes made**

| Original behaviour | Why it matters | Reviewed behaviour |
|---|---|---|
| Absent annotations became an empty list | Creates apparent uncited sources when the outcome is unknown | Excludes those observations from the primary comparison; preserves raw data |
| Failed `open_page` counted as opened | Contaminates the opened-source denominator | Requires a completed action; retains a failed-open flag |
| HTTP 200 marked a trial finished despite `status: incomplete` | Incomplete generations were not retryable; an early incomplete attempt could displace a later completed one | Separates transport success from generation completion; selects the first completed attempt |
| Only singular `query` was handled | Loses searches represented by a `queries` array | Saves both forms and source-associated query lists |
| Source inventory anomalies were only warnings | A partial set could be presented as a complete denominator | Primary analysis requires complete returned inventory; a labelled known subset remains available |
| Scheme, subdomain, path encoding and generic query parameters collapsed automatically | Distinct pages could become one cited document | Conservative keys; reviewed aliases for nontrivial equivalence |
| A changed review URL raised a warning but still received the score | A score for one page could attach to another | Rejects mismatched and missing URL identities in score joins |
| Relevance review IDs depended on prompt ID alone | Reusing an ID with different text could reuse the wrong judgement | IDs incorporate the prompt text hash |
| Comparison bootstrap pooled protocols/prompts; variation compared prompt unions with individual runs | Different conditions and units were combined | Comparison cells use protocol, prompt hash, returned model and date; variation compares matched trial sets |
| Enrichment fields did not reach the coded analysis table | Automatic features were collected but not connected to the analysis | Joins measurements with their provenance into `coded_source_trials.csv` |
| No page snapshot accompanied automatic measurements | Content changes or extraction errors could not be checked offline | Saves fetched HTML, extracted text, timestamps and hashes |
| Redirects became an apparent ready-to-use alias map | Login pages and home-page redirects could be mistaken for the same article | Writes proposals; requires human confirmation before applying aliases |
| Default native second-stage model requested unavailable fields | The reproduced native fixture lost every row before modelling | Native `twostage` is descriptive only; it does not fit a default regression |
| Repeated citations in one sentence could multiply visibility credit | A visibility share could exceed one | Deduplicates each source/sentence pair and divides sentence credit between sources |
| Visibility included ineligible rows and pooled conditions | Conditional rates could have mismatched numerators and denominators | Uses eligible rows, exact saved answer text, and separate comparison groups/dates |
| Native defaults used high effort, 32,000 output tokens and no explicit tool-call cap | More expensive exploration was enabled before measuring pilot costs | Bounded medium-effort pilot and main example; original settings retained as a separately named example |

Raw attempts remain intact. `attempts.csv` records all attempts, completion and selection, and available usage including excluded attempts. `runs.csv` records the selected attempt. Concurrent collectors for the same batch are blocked on macOS/Linux. Completed all-cited, zero-citation or no-search responses are not retried merely to get a preferred result.

Conservative identity can leave genuine equivalents unmatched. Inspect citation-only rows and URL variants, confirm equivalence and re-analyse with a reviewed alias map. Neither aggressive merging nor never reviewing variants is a satisfactory final research process.

**4. Claims in the uploaded documents that need qualification**

- **OpenRouter is not universally “cited URLs only.”** Its documentation describes an Exa path where results/highlights are supplied to the model and surfaced through annotations. The engine and annotation semantics matter. This still does not make those annotations a complete native opening trace. Direct OpenAI is the clearest choice for this particular study, not the only conceivable source of an uncited comparison set. [OpenRouter documentation](https://openrouter.ai/docs/guides/features/plugins/web-search)
- **Gemini chunks are not a documented complete visited-source set.** Google defines `groundingChunks` as supporting references retrieved from the grounding source. Taking chunks minus segment supports may describe unused returned references, but does not establish that all consulted uncited sources were returned. The Gemini arm needs its own validation and estimand. Do not fund it on the uploaded claim that the whole study is necessarily free. [Grounding metadata reference](https://ai.google.dev/api/generate-content#GroundingMetadata)
- **A native opening trace is not a complete two-stage choice process.** Native title data may be missing; exact snippets, actual search-result ranks and page contents are not reliably supplied by this interface. `inventory_order` is array order, not a documented relevance rank. Whole-session retrieval counts can include events after opening and should not predict an earlier opening decision.
- **The instrumented arm answers a different question.** Supplying your own snippets and controlled page text improves observability but changes the retrieval system. Its collector currently writes the combined session only after the loop, so an exception can lose earlier paid turns. Per-turn durable logs, usage aggregation, continuation validation and a fixed retrieval corpus are needed before running it.
- **The causal arm is not implementation-complete.** Its planner creates assignments, but the delivered CLI lacks a complete assignment-to-collection execution bridge. A corpus path alone does not freeze its bytes. A publishable experiment also needs a justified outcome, randomisation, controls and a power analysis.
- **Keyword stuffing is not a guaranteed null control.** A treatment can have positive, negative or zero effects depending on the setting. A detected effect does not automatically mean the experiment is broken.
- **GEO's visibility changes are not percentage-point changes in opening probability.** Do not transfer that effect size into this study's power calculation. The supplied visibility implementation is a heuristic inspired by GEO, not an exact validated replication. [GEO paper](https://arxiv.org/abs/2311.09735)
- **Related research does not prove your mechanisms.** The source-absorption paper studies influence using cited material; it does not directly identify a complete consulted-but-uncited denominator. The mechanistic citation paper uses a particular open model and benchmark; it does not establish native GPT behaviour. Treat these as hypotheses and context. [From Citation Selection to Absorption](https://arxiv.org/abs/2604.25707), [How Do LLMs Cite?](https://arxiv.org/abs/2606.28358)

The original statistical modules also need further review before inferential use: small event-count guards do not justify large predictor sets, and resampling with changing feature scales needs consistent coefficient units. The reviewed native path avoids those regression outputs. It does not claim to repair or validate every retained experimental module.

**5. Install and check the reviewed package on a Mac**

Unzip `Source_Citation_Audit_Reviewed.zip`. In Terminal, type `cd `, drag the extracted `sca_project` folder into Terminal, and press Return. All subsequent paths are relative to that folder.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m unittest discover -s tests -q
```

Use Python 3.10 or later. Core commands use the standard library. The supplied suite should finish with 93 passing tests. Some tests use a local loopback HTTP server, but none call a paid provider. Collection locking is implemented for macOS/Linux.

Optional extraction improvement:

```bash
python -m pip install -r requirements.txt
python -m pip freeze > dependencies-used.txt
```

The reviewed checks used the fallback extractor. If installing optional extraction software, record its version and inspect several saved snapshots to check that article bodies, rather than menus, are being measured. Automatic access, author and paywall flags are heuristics; review them.

You need an OpenAI **API** key and API billing for collection. The collector asks for the key with hidden input if it is not configured; you can use that prompt for the first request. No key is included in this package. Do not paste it into a study configuration or output table.

**6. Run one request, then the pilot**

`config/study_pilot.json` contains eight consumer prompts with different needs and one repeat each. It uses the supplied GPT-5.5 snapshot, medium reasoning, medium search context, a 16,000-output-token ceiling and at most 20 built-in tool calls. These are bounded starting settings, not a promise of optimal realism or a fixed bill. If your account cannot access the model, select an available appropriate model before planning a new batch; do not silently switch mid-study.

First plan, collect one request, and analyse the saved response:

```bash
python run.py plan --config config/study_pilot.json --batch data/pilot
python run.py collect --batch data/pilot --limit 1
python run.py analyse --batch data/pilot --out analysis/pilot_first
```

Only `collect` sends paid model requests. Check:

1. `runs.csv`: completion/exclusions, recorded source counts, search queries, token usage and `at_tool_call_limit`.
2. `source_trials.csv`: eligible cited and uncited rows; separately inspect `cited_without_exposure` and failed opens.
3. `answers/`: whether the final response resembles a sensible consumer recommendation.
4. The saved raw response: whether source inventories and final-answer annotations actually appear as expected.
5. Provider billing: the cost of this attempt, including search and reasoning/output usage.

A valid first response can cite every consulted source. A genuine zero-citation answer can also be valid. Neither requires a retry. Missing metadata, truncation or unexpected structure calls for investigation before scaling. Re-analysis is free; it does not resend the prompt.

If that check is satisfactory, finish the remaining seven scheduled requests:

```bash
python run.py collect --batch data/pilot --limit 7
python run.py analyse --batch data/pilot --out analysis/pilot
python run.py variation --analysis analysis/pilot --out variation/pilot
python run.py twostage --analysis analysis/pilot --out stages/pilot
```

One repeat per prompt cannot measure within-prompt variation. That pilot checks access, cost, completion and feature feasibility. Do not treat its overlap statistics as a stability estimate.

For genuinely failed/incomplete requests, inspect `attempts.csv` and raw data first. An explicit retry may incur another charge:

```bash
python run.py collect --batch data/pilot --limit 1 --retry
```

Pending unattempted trials are also eligible for this command, so finish or inspect the schedule before using it to target retries. Choose a new analysis output directory after more collection, or use `--overwrite` only for generated tables you intend to regenerate. Keep human coding files outside analysis output folders.

**7. Code the source characteristics**

Fetch pages once and keep the snapshots. This command uses the web but makes no model call:

```bash
mkdir -p features
python run.py enrich --template analysis/pilot/review_source_template.csv --out features/pilot_sources.csv
cp analysis/pilot/review_relevance_template.csv features/pilot_relevance.csv
```

Open those CSVs in a spreadsheet editor. Preserve review IDs and URL keys. The templates omit citation outcomes so reviewers can code without knowing which sources were cited. Keep them blinded until coding is complete where practical.

| Field | Coding rule |
|---|---|
| `content_status` | `accessible`, `blocked`, `missing` or `paywalled`; check automatic labels |
| `source_type` | `publisher`, `brand_owned`, `retailer`, `forum`, `aggregator`, `other` or `unknown` |
| `relevance_0_to_2` | 0 = does not address the prompt; 1 = partly addresses it; 2 = directly addresses its stated needs |
| `evidence_0_to_2` | 0 = no substantive support; 1 = some concrete support; 2 = substantial specific support with methods or traceable details |
| `first_hand_testing` | `yes`, `no` or `unclear`; an affirmative claim is not proof that testing occurred |
| Date/reviewer/notes | Record the reviewer, review time and brief supporting examples |

Before the main study, code a small shared sample together and refine the rubric. Have a second person independently code a prespecified subset, compare agreement and adjudicate differences. Inaccessible content is missing, not low quality. Report how accessibility differs between cited and uncited rows.

The HTML and text snapshots are researcher fetches performed after the model call. They do not reveal the precise bytes the model saw. Record the lag, inspect redirects, and avoid claiming that a changed page explains an earlier citation decision. Do not apply a proposed alias map until the two URLs are confirmed to represent the same document. Alias changes require regenerated templates and careful review-ID matching.

Then compare within responses:

```bash
python run.py compare --analysis analysis/pilot --source-features features/pilot_sources.csv --relevance-features features/pilot_relevance.csv --scope observed --out comparisons/pilot_observed
python run.py compare --analysis analysis/pilot --source-features features/pilot_sources.csv --relevance-features features/pilot_relevance.csv --scope opened --out comparisons/pilot_opened
```

The second command can legitimately report no eligible opens. It is an optional narrower analysis, not a reason to fabricate opens or change completed runs.

Read `coverage.json` and `join_issues.csv` before results. `coded_source_trials.csv` contains the joined measurements and provenance. `within_trial_contrast.csv` compares the mean coded relevance/evidence of cited and uncited sources from the same response. `feature_summary.csv` describes citation rates by coded category. Empty estimates in a tiny pilot are expected.

Optional presentation measure:

```bash
python run.py visibility --analysis analysis/pilot --out visibility/pilot
```

This estimates citation prominence using sentence position and fractional word credit. It is a layout heuristic, not trust or causal importance. Missing usable citation offsets remain unscored for cited sources. Brand extraction identifies dictionary mentions and nearby citations; manually validate recommendation status, negations and rank before using it as brand-choice evidence.

**8. Scale after the pilot**

A reasonable descriptive extension is **eight prompts × three repeats × three collection dates = 72 completed scheduled trials**, plus the separate eight-request pilot. This is an example design, not a formal power calculation. More source rows do not turn 72 trials into thousands of independent experiments.

Freeze the prompts, settings, coding rubric, collection dates and retry/exclusion rules before the main study. Keep the pilot separate from primary results if you used it to change the design. Vary realistic user needs; do not ask for more sources, force diversity, or repeat selectively until the outcome looks interesting. Stable citation behaviour is itself a finding.

For the first collection date:

```bash
python run.py plan --config config/study.json --batch data/main_day1
python run.py collect --batch data/main_day1 --limit 24
```

On each of the next two prespecified dates, repeat with `data/main_day2` and `data/main_day3`. Do not run all three date batches consecutively and describe them as different dates. The recorded date is the actual request start date in UTC.

Analyse all three batches together after collection:

```bash
python run.py analyse --batch data/main_day1 data/main_day2 data/main_day3 --out analysis/main
python run.py variation --analysis analysis/main --out variation/main
python run.py twostage --analysis analysis/main --out stages/main
```

Repeat the enrichment and coding commands with `analysis/main` and new `features/main_*` filenames, then run `compare` for each scope. The default comparison keeps prompt/protocol/returned-model/date cells separate. Three repeats per cell give very unstable bootstrap intervals. Use counts, denominators, distributions and within-response contrasts descriptively; plan a suitable multilevel or clustered inferential analysis with statistical advice before making population-level claims.

For a later model, consider citation as the outcome with prompt/date controls and response/document/domain dependence. Preselect a small number of measurable features and inspect outcome balance, missingness and repeated pages. A source's length, publisher type or evidence score may be associated with citation without causing it. Explanations offered by the model after its answer are not observations of its actual decision process.

The question supported by this phase is “what differs between the cited and uncited recorded sources?” A controlled, instrumented follow-up can later test whether a specific content change causes different citation behaviour, under that controlled retrieval setup.

**9. Budget and existing data**

Do not reuse the earlier per-request estimate for v4's high-effort, 32,000-token, uncapped-tool configuration. Removing an explicit tool limit does not guarantee source diversity, and raising limits does not guarantee an uncited comparison class. The reviewed limits also do not create a hard dollar cap.

After the eight-request pilot, use the provider's actual billed total divided by attempts as your starting cost estimate. Budget roughly `remaining planned attempts × observed cost per attempt`, then allow explicitly for variability and retries. Inspect higher-cost pilot requests, not only the mean. Preserve token usage from all attempts. The billing dashboard is the authority for charges; recorded tool events are diagnostic and need not map one-for-one onto billing units. Use project spending controls and small collection batches before increasing the run count. [Current API pricing](https://developers.openai.com/api/docs/pricing)

Saved v2/v4 native batches can be analysed with this copy without recollecting: the loader accepts their legacy protocol hash. Leave their manifests and raw files unchanged and point `analyse --batch` at their batch folders. Old and newly configured protocols remain separate. Flat CSVs alone are not a substitute for raw responses. The earlier starter script uses a different directory/schema format and needs an explicit import conversion; it is not silently accepted as a v4 batch.

Original v4 documents are archived under `docs/original_v4/` for comparison. Follow this guide and the reviewed README for execution. The package does not contain study results or credentials; all test outcomes reported above are synthetic software checks.
