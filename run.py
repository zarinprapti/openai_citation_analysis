#!/usr/bin/env python3
"""Source-citation audit: why are some visited sources cited and others not?

Pipeline (each step is a separate command on purpose):

    plan       freeze a study      offline, free
    collect    call the model      NETWORK, COSTS MONEY
    analyse    build tables        offline, free, re-runnable
    variation  measure variety     offline, free
    enrich     auto-fetch pages    network, free (no model calls)
    compare    join scores + stats offline, free

Only `collect` spends money. Everything downstream reads saved raw responses,
so a parsing or analysis bug is always fixable for free.
"""

import argparse
import sys
from pathlib import Path

from sca.analyse import analyse
from sca.collect import collect
from sca.enrich import enrich
from sca.explore import explore
from sca.experiment import analyse_experiment, plan_experiment
from sca.twostage import analyse_stages
from sca.visibility import build as build_visibility
from sca.stats import compare, variation
from sca.study import plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="freeze a study into a batch (offline, free)")
    p.add_argument("--config", default="config/study.json")
    p.add_argument("--batch", required=True)

    p = sub.add_parser("collect", help="send pending requests (NETWORK, COSTS MONEY)")
    p.add_argument("--batch", required=True)
    p.add_argument("--limit", type=int, default=1, help="how many requests to send now")
    p.add_argument("--retry", action="store_true", help="also re-attempt previously failed trials")
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--stop-on-error", action="store_true")
    p.add_argument("--sleep", type=float, default=2.0)

    p = sub.add_parser("analyse", help="build analysis tables from saved responses (offline)")
    p.add_argument("--batch", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--brands", default="config/brands.json")
    p.add_argument("--aliases", default=None, help="manually verified URL-equivalence map")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("variation", help="measure how much results actually vary (offline)")
    p.add_argument("--analysis", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("enrich", help="auto-fetch source pages and pre-fill review fields")
    p.add_argument("--template", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--domain-classes", default="config/domain_classes.json")
    p.add_argument("--delay", type=float, default=1.5)
    p.add_argument("--limit", type=int, default=None)

    p = sub.add_parser("visibility", help="rank sources by how much of the answer they carry")
    p.add_argument("--analysis", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("explore", help="why responses differ; which sources recur (offline)")
    p.add_argument("--batch", nargs="+", required=True)
    p.add_argument("--analysis", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--domain-classes", default="config/domain_classes.json")
    p.add_argument("--aliases", default=None, help="the same aliases file given to analyse")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("scrape", help="save every cited and retrieved page, then extract text "
                                      "and metadata (network, free)")
    p.add_argument("--analysis", required=True, help="folder with source_trials.csv")
    p.add_argument("--out", required=True, help="e.g. data\\pages")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--delay", type=float, default=1.0, help="seconds between requests to one website")
    p.add_argument("--wayback", action="store_true", help="fall back to the Internet Archive copy "
                   "closest to the collection date")
    p.add_argument("--browser", action="store_true", help="retry blocked or near-empty pages in "
                   "headless Chromium (needs playwright)")
    p.add_argument("--reddit-archive", action="store_true", help="fetch Reddit threads from the "
                   "Arctic Shift archive instead of skipping them")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--extract-only", action="store_true", help="re-run extraction on saved copies")
    p.add_argument("--commoncrawl", action="store_true", help="fall back to the Common Crawl "
                   "copy closest to the collection date (free; never contacts the website)")
    p.add_argument("--archives-only", action="store_true", help="with --retry-failed: use "
                   "archive copies only and do not contact the websites at all")
    p.add_argument("--wayback-max-days", type=int, default=180, help="archive copies further "
                   "than this from the collection date count as missing (default 180)")
    p.add_argument("--limit", type=int, default=None, help="fetch at most N pages (for a test)")

    p = sub.add_parser("bm25", help="BM25 relevance, re-ranking and keywords for scraped pages (offline)")
    p.add_argument("--pages", required=True, help="scrape output folder, e.g. data\\pages")
    p.add_argument("--explore", required=True, help="explore output (source_trail.csv, queries.csv)")
    p.add_argument("--analysis", required=True, help="analyse output (source_trials.csv)")
    p.add_argument("--out", required=True)
    p.add_argument("--keywords", type=int, default=15, help="keywords kept per page")

    p = sub.add_parser("features", help="page features and cited-vs-uncited contrasts (offline)")
    p.add_argument("--pages", required=True, help="scrape output folder, e.g. data\\pages")
    p.add_argument("--explore", required=True, help="explore output (source_trail.csv)")
    p.add_argument("--out", required=True)
    p.add_argument("--brands", default="config/brands.json")
    p.add_argument("--domain-classes", default="config/domain_classes.json")
    p.add_argument("--sample", type=int, default=20, help="pages per group in the samples")
    p.add_argument("--seed", type=int, default=20261112)
    p.add_argument("--max-per-site", type=int, default=2, help="pages per website in a sample")

    p = sub.add_parser("citemodel", help="correlation, logistic regression, SHAP, flip pages and "
                                         "same-call neighbours (offline)")
    p.add_argument("--explore", required=True, help="explore output (source_trail.csv, queries.csv)")
    p.add_argument("--features", required=True, help="features output (page_features.csv)")
    p.add_argument("--bm25", default=None, help="bm25 output (bm25_scores.csv), optional")
    p.add_argument("--out", required=True)
    p.add_argument("--brands", default="config/brands.json")
    p.add_argument("--window", type=int, default=3, help="neighbour positions either side")
    p.add_argument("--bootstrap", type=int, default=1000, help="prompt resamples for intervals")
    p.add_argument("--seed", type=int, default=20261205)

    p = sub.add_parser("twostage", help="describe recorded native opening and citation actions (offline)")
    p.add_argument("--analysis", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage1-features", nargs="*", default=None)
    p.add_argument("--stage2-features", nargs="*", default=None)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("experiment", help="randomised causal test of a content manipulation")
    p.add_argument("action", choices=["plan", "analyse"])
    p.add_argument("--corpus", default="config/corpus.json")
    p.add_argument("--prompts", default="config/experiment_prompts.json")
    p.add_argument("--experiment", default="experiments/run1")
    p.add_argument("--analysis", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--arms", nargs="+", default=["control", "evidence"])
    p.add_argument("--replicates", type=int, default=6)
    p.add_argument("--seed", type=int, default=20260917)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("compare", help="join coded features and estimate contrasts (offline)")
    p.add_argument("--analysis", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--source-features", default=None)
    p.add_argument("--relevance-features", default=None)
    p.add_argument("--scope", choices=["observed", "opened"], default="observed")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            manifest = plan(args.config, args.batch)
            config = manifest["config"]
            print(f"planned {len(manifest['trials'])} requests -> {args.batch}")
            print(f"  provider={config['provider']} model={config['model']} "
                  f"prompts={len(config['prompts'])} repeats={config['repeats_per_prompt']}")
            print(f"  protocol_id={manifest['protocol_id']} (frozen; editing the config "
                  "now only affects a NEW batch)")
            print("  no API call was made. Next: run `collect --limit 1` and inspect it.")
        elif args.command == "collect":
            collect(args.batch, args.limit, args.retry, args.timeout,
                    args.stop_on_error, args.sleep)
        elif args.command == "analyse":
            brands = args.brands if args.brands and Path(args.brands).exists() else None
            audit = analyse(args.batch, args.out, brands, args.overwrite, args.aliases)
            print(f"\nusable source rows: {audit['usable_source_trial_rows']} "
                  f"({audit['cited_rows']} cited / {audit['uncited_rows']} uncited observed) "
                  f"across {audit['distinct_documents']} documents")
            print(f"tables in {args.out}")
        elif args.command == "variation":
            variation(args.analysis, args.out)
        elif args.command == "enrich":
            classes = args.domain_classes if Path(args.domain_classes).exists() else None
            enrich(args.template, args.out, classes, args.delay, args.limit)
        elif args.command == "visibility":
            build_visibility(args.analysis, args.out, args.top, args.overwrite)
        elif args.command == "scrape":
            from sca.scrape import scrape
            scrape(args.analysis, args.out, args.workers, args.delay, args.wayback,
                   args.browser, args.reddit_archive, args.retry_failed,
                   args.extract_only, args.limit, wayback_max_days=args.wayback_max_days,
                   use_commoncrawl=args.commoncrawl, archives_only=args.archives_only)
        elif args.command == "features":
            from sca.pagefeatures import run_features
            run_features(args.pages, args.explore, args.out, args.brands, args.domain_classes,
                         args.sample, args.seed, args.max_per_site)
        elif args.command == "citemodel":
            from sca.citemodel import run_citemodel
            run_citemodel(args.explore, args.features, args.out, args.bm25, args.brands,
                          args.window, args.bootstrap, args.seed)
        elif args.command == "bm25":
            from sca.bm25 import run_bm25
            run_bm25(args.pages, args.explore, args.analysis, args.out, args.keywords)
        elif args.command == "explore":
            classes = args.domain_classes if Path(args.domain_classes).exists() else None
            explore(args.batch, args.analysis, args.out, classes, args.overwrite, args.aliases)
        elif args.command == "twostage":
            analyse_stages(args.analysis, args.out, args.stage1_features,
                           args.stage2_features, args.bootstrap, overwrite=args.overwrite)
        elif args.command == "experiment":
            raise ValueError("The experimental causal arm is a retained research draft, not an executable "
                             "validated study. See REVIEW.md; use the native workflow first.")
            if args.action == "plan":
                plan_experiment(args.corpus, args.prompts, args.experiment,
                                tuple(args.arms), args.replicates, args.seed)
            else:
                analyse_experiment(args.experiment, args.analysis,
                                   args.out or (args.experiment + "/effects"),
                                   args.bootstrap, args.overwrite)
        else:
            compare(args.analysis, args.out, args.source_features, args.relevance_features,
                    args.scope, args.bootstrap, overwrite=args.overwrite)
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
